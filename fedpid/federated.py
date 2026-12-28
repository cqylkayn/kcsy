from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from fedpid.data import FederatedData
from fedpid.model import SoftmaxRegression, accuracy, aggregate_models
from fedpid.pid import estimate_client_profiles, profiles_to_weights


@dataclass
class ExperimentConfig:
    rounds: int = 60
    clients_per_round: int = 6
    local_epochs: int = 2
    local_lr: float = 0.40
    l2: float = 1e-3
    target_accuracy: float = 0.82
    pid_bins: int = 3
    pid_smoothing: float = 4.0
    profile_ema: float = 0.45
    unique_factor: float = 1.0
    redundant_factor: float = 0.10
    synergy_factor: float = 0.5
    profile_floor_ratio: float = 0.20
    balancer_sample_ratio: float = 0.70
    balancer_high_loss_quantile: float = 0.50
    balancer_min_clients: int = 3
    comm_delay: float = 0.25


def _select_high_loss_samples(
    model: SoftmaxRegression,
    x: np.ndarray,
    y: np.ndarray,
    sample_ratio: float,
    high_loss_quantile: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Keep all high-loss samples and a fraction of low-loss samples.

    This follows the FedBalancer intuition from the presentation: samples above
    the loss threshold are retained, while only part of the low-loss group is
    sampled. It is a compact simulation rather than a line-by-line paper clone.
    """
    n = len(y)
    target = max(1, int(round(sample_ratio * n)))
    if target >= n:
        return np.arange(n)

    losses = model.per_sample_loss(x, y)
    threshold = float(np.quantile(losses, high_loss_quantile))
    high = np.flatnonzero(losses >= threshold)
    low = np.flatnonzero(losses < threshold)
    if len(high) > target:
        high = high[np.argsort(losses[high])[-target:]]
    remaining = target - len(high)
    if remaining > 0 and len(low) > 0:
        low_keep = min(remaining, len(low))
        chosen_low = rng.choice(low, size=low_keep, replace=False)
        selected = np.concatenate([high, chosen_low])
    else:
        selected = high
    return np.sort(selected.astype(int))


def _choose_balancer_deadline(
    scheduled_samples: list[int],
    speeds: np.ndarray,
    local_epochs: int,
    min_clients: int,
) -> tuple[float, np.ndarray]:
    """Choose a deadline with a simplified DDL-E criterion.

    Candidate deadlines are clients' predicted completion times. For each
    candidate we compute ``completed_samples / deadline`` and keep the best
    deadline that still lets at least ``min_clients`` upload. This is the
    course-level simplification of DDL-E described in the deck.
    """
    predicted_times = np.array(
        [local_epochs * samples / speed for samples, speed in zip(scheduled_samples, speeds)],
        dtype=float,
    )
    order = np.argsort(predicted_times)
    sorted_times = predicted_times[order]
    sorted_samples = np.array(scheduled_samples, dtype=float)[order]

    candidates: list[tuple[float, int]] = []
    running_samples = 0.0
    for idx, finish_time in enumerate(sorted_times):
        running_samples += sorted_samples[idx]
        completed = idx + 1
        if completed >= min_clients:
            score = running_samples / max(finish_time, 1e-9)
            candidates.append((score, idx))

    if not candidates:
        chosen_idx = len(order) - 1
        deadline = float(sorted_times[chosen_idx])
    else:
        _, chosen_idx = max(candidates, key=lambda item: item[0])
        deadline = float(sorted_times[chosen_idx])

    keep = predicted_times <= deadline + 1e-9
    if int(keep.sum()) < min(min_clients, len(speeds)):
        fastest = order[: min(min_clients, len(speeds))]
        keep = np.zeros(len(speeds), dtype=bool)
        keep[fastest] = True
        deadline = float(predicted_times[keep].max())
    return deadline, keep


@dataclass
class RunResult:
    method: str
    seed: int
    accuracy: list[float]
    cumulative_time: list[float]
    cumulative_samples: list[int]
    round_time: list[float]
    weight_history: list[dict[str, object]] = field(default_factory=list)
    final_profiles: dict[str, list[float]] = field(default_factory=dict)
    final_profile_initialized: list[bool] = field(default_factory=list)

    @property
    def final_accuracy(self) -> float:
        return float(self.accuracy[-1])


def run_method(
    method: str,
    data: FederatedData,
    config: ExperimentConfig,
    seed: int = 42,
) -> RunResult:
    """Run FedAvg, FedPID, FedBalancer, or FedBalancer+FedPID."""
    valid_methods = {"fedavg", "fedpid", "fedbalancer", "fedbalancer_fedpid"}
    if method not in valid_methods:
        raise ValueError(f"method must be one of {sorted(valid_methods)}")

    use_pid = method in {"fedpid", "fedbalancer_fedpid"}
    use_balancer = method in {"fedbalancer", "fedbalancer_fedpid"}
    rng = np.random.default_rng(seed)
    model = SoftmaxRegression(data.n_features, data.n_classes)
    n_clients = len(data.client_x)

    running_u = np.zeros(n_clients, dtype=float)
    running_r = np.zeros(n_clients, dtype=float)
    running_s = np.zeros(n_clients, dtype=float)
    profile_initialized = np.zeros(n_clients, dtype=bool)

    acc_history: list[float] = []
    time_history: list[float] = []
    sample_history: list[int] = []
    round_time_history: list[float] = []
    weight_history: list[dict[str, object]] = []
    cumulative_time = 0.0
    cumulative_samples = 0

    if config.clients_per_round >= n_clients:
        all_clients = np.arange(n_clients)
    else:
        all_clients = None

    for round_idx in range(config.rounds):
        if all_clients is None:
            active = np.sort(
                rng.choice(n_clients, size=config.clients_per_round, replace=False)
            )
        else:
            active = all_clients

        if use_balancer:
            scheduled_counts = [
                max(1, int(round(config.balancer_sample_ratio * len(data.client_x[i]))))
                for i in active
            ]
            speeds = data.client_speeds[active]
            deadline, keep_mask = _choose_balancer_deadline(
                scheduled_counts,
                speeds,
                config.local_epochs,
                min_clients=min(config.balancer_min_clients, len(active)),
            )
            upload_clients = active[keep_mask]
            upload_scheduled = [c for c, keep in zip(scheduled_counts, keep_mask) if keep]
            round_time = deadline + config.comm_delay
        else:
            upload_clients = active
            upload_scheduled = [len(data.client_x[i]) for i in active]
            predicted = np.array(
                [
                    config.local_epochs * len(data.client_x[i]) / data.client_speeds[i]
                    for i in active
                ],
                dtype=float,
            )
            round_time = float(predicted.max()) + config.comm_delay

        local_models: list[SoftmaxRegression] = []
        local_sample_counts: list[int] = []
        for client_id, scheduled_count in zip(upload_clients, upload_scheduled):
            x_local = data.client_x[client_id]
            y_local = data.client_y[client_id]
            if use_balancer:
                chosen = _select_high_loss_samples(
                    model,
                    x_local,
                    y_local,
                    sample_ratio=config.balancer_sample_ratio,
                    high_loss_quantile=config.balancer_high_loss_quantile,
                    rng=rng,
                )
                x_train = x_local[chosen]
                y_train = y_local[chosen]
            else:
                x_train = x_local
                y_train = y_local

            local_model = model.local_update(
                x_train,
                y_train,
                epochs=config.local_epochs,
                lr=config.local_lr,
                l2=config.l2,
            )
            local_models.append(local_model)
            local_sample_counts.append(int(len(y_train)))

        upload_clients = np.asarray(upload_clients, dtype=int)

        if use_pid:
            if len(local_models) < 2:
                raw_weights = np.ones(len(local_models), dtype=float)
                current_profile = {
                    "unique": np.zeros(len(local_models)),
                    "redundant": np.zeros(len(local_models)),
                    "synergy": np.zeros(len(local_models)),
                }
            else:
                probs = np.stack(
                    [local_model.predict_proba(data.val_x) for local_model in local_models],
                    axis=0,
                )
                current_profile = estimate_client_profiles(
                    probs,
                    data.val_y,
                    n_classes=data.n_classes,
                    bins=config.pid_bins,
                    smoothing=config.pid_smoothing,
                )
                for local_idx, client_id in enumerate(upload_clients):
                    if profile_initialized[client_id]:
                        alpha = config.profile_ema
                        running_u[client_id] = (
                            (1.0 - alpha) * running_u[client_id]
                            + alpha * current_profile["unique"][local_idx]
                        )
                        running_r[client_id] = (
                            (1.0 - alpha) * running_r[client_id]
                            + alpha * current_profile["redundant"][local_idx]
                        )
                        running_s[client_id] = (
                            (1.0 - alpha) * running_s[client_id]
                            + alpha * current_profile["synergy"][local_idx]
                        )
                    else:
                        running_u[client_id] = current_profile["unique"][local_idx]
                        running_r[client_id] = current_profile["redundant"][local_idx]
                        running_s[client_id] = current_profile["synergy"][local_idx]
                        profile_initialized[client_id] = True

                raw_weights = profiles_to_weights(
                    running_u[upload_clients],
                    running_r[upload_clients],
                    running_s[upload_clients],
                    unique_factor=config.unique_factor,
                    redundant_factor=config.redundant_factor,
                    synergy_factor=config.synergy_factor,
                    floor_ratio=config.profile_floor_ratio,
                )
            agg_weights = raw_weights / max(raw_weights.sum(), 1e-12)
        else:
            sample_weights = np.asarray(local_sample_counts, dtype=float)
            agg_weights = sample_weights / sample_weights.sum()

        model = aggregate_models(local_models, agg_weights)
        current_accuracy = accuracy(model, data.test_x, data.test_y)

        cumulative_time += round_time
        cumulative_samples += int(
            config.local_epochs * sum(local_sample_counts)
        )
        acc_history.append(current_accuracy)
        time_history.append(cumulative_time)
        sample_history.append(cumulative_samples)
        round_time_history.append(round_time)
        weight_history.append(
            {
                "round": round_idx + 1,
                "clients": upload_clients.tolist(),
                "weights": [float(w) for w in agg_weights],
            }
        )

    return RunResult(
        method=method,
        seed=seed,
        accuracy=acc_history,
        cumulative_time=time_history,
        cumulative_samples=sample_history,
        round_time=round_time_history,
        weight_history=weight_history,
        final_profiles={
            "unique": running_u.tolist(),
            "redundant": running_r.tolist(),
            "synergy": running_s.tolist(),
        },
        final_profile_initialized=profile_initialized.tolist(),
    )
