from __future__ import annotations

import numpy as np


def _discretize(proba: np.ndarray, bins: int) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    return np.digitize(proba, edges, right=False).astype(int)


def _state_index(states: np.ndarray) -> tuple[np.ndarray, int]:
    _, inverse = np.unique(states, axis=0, return_inverse=True)
    return inverse.astype(int), int(inverse.max()) + 1


def _conditional_entropy_binary(
    y: np.ndarray,
    states: np.ndarray,
    prior_pos: float,
    smoothing: float,
) -> float:
    state_idx, n_states = _state_index(states)
    counts = np.zeros((n_states, 2), dtype=float)
    np.add.at(counts, (state_idx, y), 1.0)
    state_mass = counts.sum(axis=1) / len(y)

    # Dirichlet smoothing toward the validation class prior prevents rare
    # high-dimensional tuple states from acting as perfect predictors.
    pos_prob = (counts[:, 1] + smoothing * prior_pos) / (counts.sum(axis=1) + smoothing)
    neg_prob = 1.0 - pos_prob
    ent = np.zeros(n_states, dtype=float)
    for prob in (pos_prob, neg_prob):
        mask = (prob > 0.0) & (prob < 1.0)
        ent[mask] -= prob[mask] * np.log2(prob[mask])
    return float(np.sum(state_mass * ent))


def _mutual_information_binary(
    y: np.ndarray,
    states: np.ndarray,
    prior_pos: float,
    smoothing: float,
) -> float:
    prior = np.array([1.0 - prior_pos, prior_pos])
    h_y = -sum(p * np.log2(p) for p in prior if p > 0.0)
    h_y_given_s = _conditional_entropy_binary(y, states, prior_pos, smoothing)
    return float(max(0.0, h_y - h_y_given_s))


def _specific_information_by_outcome(
    y: np.ndarray,
    states: np.ndarray,
    prior_pos: float,
    smoothing: float,
) -> np.ndarray:
    """Return KL(p(state|Y=y) || p(state)) averaged over states for y=0,1."""
    state_idx, n_states = _state_index(states)
    counts = np.zeros((n_states, 2), dtype=float)
    np.add.at(counts, (state_idx, y), 1.0)
    pos_given_state = (counts[:, 1] + smoothing * prior_pos) / (
        counts.sum(axis=1) + smoothing
    )
    prob_given_state = np.stack([1.0 - pos_given_state, pos_given_state], axis=1)
    prior_outcome = np.array([1.0 - prior_pos, prior_pos], dtype=float)

    result = np.zeros(2, dtype=float)
    for outcome in (0, 1):
        outcome_mass = counts[:, outcome].sum()
        if outcome_mass == 0:
            continue
        p_state_given_outcome = counts[:, outcome] / outcome_mass
        ratio = prob_given_state[:, outcome] / max(prior_outcome[outcome], 1e-12)
        mask = (p_state_given_outcome > 0.0) & (ratio > 0.0)
        result[outcome] = float(
            np.sum(p_state_given_outcome[mask] * np.log2(ratio[mask]))
        )
    return result


def _imin(
    y: np.ndarray,
    source_a: np.ndarray,
    source_b: np.ndarray,
    prior_pos: float,
    smoothing: float,
) -> float:
    kl_a = _specific_information_by_outcome(y, source_a, prior_pos, smoothing)
    kl_b = _specific_information_by_outcome(y, source_b, prior_pos, smoothing)
    prior_outcome = np.array([1.0 - prior_pos, prior_pos])
    return float(np.sum(prior_outcome * np.minimum(kl_a, kl_b)))


def two_source_pid(
    y: np.ndarray,
    source_a: np.ndarray,
    source_b: np.ndarray,
    smoothing: float = 0.0,
) -> dict[str, float]:
    """Williams-Beer style two-source partial information decomposition.

    The returned values are unique information from source A, unique
    information from source B (not used for the current client's profile),
    redundancy, and synergy.
    """
    y = np.asarray(y, dtype=int)
    source_a = np.asarray(source_a)
    source_b = np.asarray(source_b)
    prior_pos = float(np.mean(y))
    if prior_pos in (0.0, 1.0):
        return {"unique_a": 0.0, "unique_b": 0.0, "redundancy": 0.0, "synergy": 0.0}

    info_a = _mutual_information_binary(y, source_a, prior_pos, smoothing)
    info_b = _mutual_information_binary(y, source_b, prior_pos, smoothing)
    joint_states = np.stack([source_a, source_b], axis=1)
    info_ab = _mutual_information_binary(y, joint_states, prior_pos, smoothing)
    redundancy = _imin(y, source_a, source_b, prior_pos, smoothing)

    return {
        "unique_a": float(max(0.0, info_a - redundancy)),
        "unique_b": float(max(0.0, info_b - redundancy)),
        "redundancy": float(redundancy),
        "synergy": float(max(0.0, info_ab - info_a - info_b + redundancy)),
    }


def estimate_client_profiles(
    probs: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    bins: int = 3,
    smoothing: float = 5.0,
) -> dict[str, np.ndarray]:
    """Estimate per-client U/R/S profiles with class-conditional two-source PID.

    Parameters
    ----------
    probs:
        Shape ``(n_active_clients, n_validation_samples, n_classes)``.
    labels:
        Validation labels with shape ``(n_validation_samples,)``.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 3:
        raise ValueError("probs must have shape (clients, samples, classes)")
    n_clients, n_samples, n_probs_classes = probs.shape
    if n_probs_classes != n_classes:
        raise ValueError("n_classes does not match probs")
    if n_clients < 2:
        raise ValueError("PID needs at least two participating clients")

    labels = np.asarray(labels, dtype=int)
    class_prior = np.array([np.mean(labels == c) for c in range(n_classes)])

    unique = np.zeros(n_clients, dtype=float)
    redundant = np.zeros(n_clients, dtype=float)
    synergy = np.zeros(n_clients, dtype=float)

    for c in range(n_classes):
        y = (labels == c).astype(int)
        prior_pos = float(np.mean(y))
        if prior_pos in (0.0, 1.0):
            continue
        quantized = np.stack(
            [_discretize(probs[k, :, c], bins=bins) for k in range(n_clients)],
            axis=0,
        )

        for k in range(n_clients):
            source_a = quantized[k]
            other_rows = [quantized[j] for j in range(n_clients) if j != k]
            source_b = np.zeros(n_samples, dtype=int)
            for row in other_rows:
                source_b = source_b * bins + row

            pid = two_source_pid(
                y, source_a, source_b, smoothing=smoothing
            )
            weight = class_prior[c]
            unique[k] += weight * pid["unique_a"]
            redundant[k] += weight * pid["redundancy"]
            synergy[k] += weight * pid["synergy"]

    return {"unique": unique, "redundant": redundant, "synergy": synergy}


def profiles_to_weights(
    unique: np.ndarray,
    redundant: np.ndarray,
    synergy: np.ndarray,
    unique_factor: float = 1.0,
    redundant_factor: float = 0.15,
    synergy_factor: float = 0.5,
    floor_ratio: float = 0.08,
) -> np.ndarray:
    """Convert U/R/S profiles to normalized aggregation weights."""
    raw = (
        unique_factor * np.asarray(unique, dtype=float)
        + redundant_factor * np.asarray(redundant, dtype=float)
        + synergy_factor * np.asarray(synergy, dtype=float)
    )
    positive = raw[raw > 0.0]
    floor = floor_ratio * (positive.mean() if len(positive) else 1.0)
    raw = raw + max(floor, 1e-8)
    return raw / raw.sum()
