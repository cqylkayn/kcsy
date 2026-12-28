from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from fedpid import ExperimentConfig, make_synthetic_data, run_method

METHODS = ["fedavg", "fedpid", "fedbalancer", "fedbalancer_fedpid"]
DISPLAY_NAMES = {
    "fedavg": "FedAvg",
    "fedpid": "FedPID",
    "fedbalancer": "FedBalancer (simplified)",
    "fedbalancer_fedpid": "FedBalancer + FedPID",
}
COLORS = {
    "fedavg": "#6B7280",
    "fedpid": "#2563EB",
    "fedbalancer": "#D97706",
    "fedbalancer_fedpid": "#059669",
}
MARKERS = {
    "fedavg": "o",
    "fedpid": "s",
    "fedbalancer": "^",
    "fedbalancer_fedpid": "D",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lightweight FedBalancer/PID experiments")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def target_metrics(result, target_accuracy: float) -> tuple[bool, float, float]:
    for idx, value in enumerate(result.accuracy):
        if value >= target_accuracy:
            return True, float(idx + 1), float(result.cumulative_time[idx])
    return False, float("nan"), float("nan")


def summarize(rows: list[dict[str, object]], methods: list[str]) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for method in methods:
        subset = [row for row in rows if row["method"] == method]

        def values(key: str, where_hit: bool = False) -> np.ndarray:
            raw = []
            for row in subset:
                if where_hit and not row["target_reached"]:
                    continue
                value = row[key]
                if value != "":
                    raw.append(float(value))
            return np.asarray(raw, dtype=float)

        def stat(key: str, where_hit: bool = False) -> tuple[float, float]:
            arr = values(key, where_hit=where_hit)
            if len(arr) == 0:
                return float("nan"), float("nan")
            return float(np.mean(arr)), float(np.std(arr, ddof=0))

        final_mean, final_std = stat("final_accuracy")
        auc_mean, auc_std = stat("accuracy_auc_normalized")
        best_mean, _ = stat("best_accuracy")
        hit_rate = float(np.mean([row["target_reached"] for row in subset]))
        target_round_mean, target_round_std = stat("target_round", where_hit=True)
        target_time_mean, target_time_std = stat("target_time", where_hit=True)
        total_time_mean, _ = stat("total_time")
        target_time_censored_mean, _ = stat("target_time_censored")
        target_round_censored_mean, _ = stat("target_round_censored")
        total_samples_mean, _ = stat("total_samples")
        round_time_mean, _ = stat("mean_round_time")
        summary.append(
            {
                "method": method,
                "display_name": DISPLAY_NAMES[method],
                "final_accuracy_mean": final_mean,
                "final_accuracy_std": final_std,
                "best_accuracy_mean": best_mean,
                "accuracy_auc_normalized_mean": auc_mean,
                "accuracy_auc_normalized_std": auc_std,
                "target_reached_rate": hit_rate,
                "target_round_mean": target_round_mean,
                "target_round_std": target_round_std,
                "target_time_mean": target_time_mean,
                "target_time_std": target_time_std,
                "target_time_censored_mean": target_time_censored_mean,
                "target_round_censored_mean": target_round_censored_mean,
                "total_time_mean": total_time_mean,
                "total_samples_mean": total_samples_mean,
                "mean_round_time": round_time_mean,
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_accuracy_vs_round(results: dict[str, list], rounds: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(1, rounds + 1)
    for method in METHODS:
        runs = results[method]
        acc = np.stack([run.accuracy for run in runs], axis=0)
        mean = acc.mean(axis=0)
        std = acc.std(axis=0)
        ax.plot(
            x,
            mean,
            label=DISPLAY_NAMES[method],
            color=COLORS[method],
            linewidth=2.2,
            marker=MARKERS[method],
            markevery=max(1, rounds // 8),
            markersize=4,
        )
        ax.fill_between(x, mean - std, mean + std, color=COLORS[method], alpha=0.12)
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy by round (mean ± std over seeds)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_accuracy_vs_time(results: dict[str, list], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for method in METHODS:
        runs = results[method]
        time = np.stack([run.cumulative_time for run in runs], axis=0)
        acc = np.stack([run.accuracy for run in runs], axis=0)
        time_mean = time.mean(axis=0)
        acc_mean = acc.mean(axis=0)
        acc_std = acc.std(axis=0)
        ax.plot(
            time_mean,
            acc_mean,
            label=DISPLAY_NAMES[method],
            color=COLORS[method],
            linewidth=2.2,
        )
        ax.fill_between(
            time_mean,
            acc_mean - acc_std,
            acc_mean + acc_std,
            color=COLORS[method],
            alpha=0.12,
        )
    ax.set_xlabel("Cumulative simulated time (s)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy versus simulated wall-clock time")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def representative_weight_analysis(result, data) -> dict[str, object]:
    n_clients = len(data.client_x)
    collected: list[list[float]] = [[] for _ in range(n_clients)]
    weight_share = np.zeros(n_clients, dtype=float)
    participation_counts = np.zeros(n_clients, dtype=int)
    for entry in result.weight_history:
        for client_id, weight in zip(entry["clients"], entry["weights"]):
            client_id = int(client_id)
            collected[client_id].append(float(weight))
            weight_share[client_id] += float(weight) / len(result.weight_history)
            participation_counts[client_id] += 1
    mean_pid_weights = [
        float(np.mean(values)) if values else 0.0 for values in collected
    ]
    sample_size_weights = data.client_sizes / data.client_sizes.sum()
    return {
        "mean_pid_weight_given_participation": mean_pid_weights,
        "pid_weight_share_all_rounds": weight_share.tolist(),
        "sample_size_weight": sample_size_weights.tolist(),
        "participation_counts": participation_counts.tolist(),
        "final_profiles": result.final_profiles,
        "final_profile_initialized": result.final_profile_initialized,
    }


def plot_pid_profiles(analysis: dict[str, object], path: Path) -> None:
    profiles = analysis["final_profiles"]
    unique = np.asarray(profiles["unique"], dtype=float)
    redundant = np.asarray(profiles["redundant"], dtype=float)
    synergy = np.asarray(profiles["synergy"], dtype=float)
    clients = np.arange(len(unique))

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.8), sharex=True)
    for ax in axes:
        ax.axvspan(-0.5, 4.5, color="#FEE2E2", alpha=0.55)
        ax.axvspan(4.5, 8.5, color="#DBEAFE", alpha=0.55)
        ax.axvspan(8.5, 9.5, color="#DCFCE7", alpha=0.55)
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    width = 0.36
    axes[0].bar(
        clients - width / 2,
        unique * 1000.0,
        width=width,
        color="#2563EB",
        label="Unique U",
    )
    axes[0].bar(
        clients + width / 2,
        synergy * 1000.0,
        width=width,
        color="#059669",
        label="Synergy S",
    )
    axes[0].set_ylabel("Millibits")
    axes[0].set_title("Unique and synergistic information by client (millibits)")
    axes[0].legend(frameon=False, ncol=2)

    axes[1].bar(clients, redundant, color="#DC2626", alpha=0.82, label="Redundant R")
    axes[1].set_ylabel("PID bits")
    axes[1].set_xlabel("Client ID (C0-C4 redundant | C5-C8 specialist | C9 mixed)")
    axes[1].set_title("Redundant information by client")
    axes[1].set_xticks(clients)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_pid_weights(analysis: dict[str, object], path: Path) -> None:
    sample_weights = np.asarray(analysis["sample_size_weight"], dtype=float)
    pid_weights = np.asarray(analysis["pid_weight_share_all_rounds"], dtype=float)
    clients = np.arange(len(sample_weights))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.axvspan(-0.5, 4.5, color="#FEE2E2", alpha=0.45)
    ax.axvspan(4.5, 8.5, color="#DBEAFE", alpha=0.45)
    ax.axvspan(8.5, 9.5, color="#DCFCE7", alpha=0.45)
    ax.bar(
        clients - width / 2,
        sample_weights,
        width=width,
        label="Sample-size weight",
        color="#9CA3AF",
    )
    ax.bar(
        clients + width / 2,
        pid_weights,
        width=width,
        label="FedPID weight share",
        color="#2563EB",
    )
    ax.set_xticks(clients)
    ax.set_xlabel("Client ID (C0-C4 redundant | C5-C8 specialist | C9 mixed)")
    ax.set_ylabel("Aggregation weight")
    ax.set_title("FedPID shifts weight from redundant to information-rich clients")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    config = ExperimentConfig(rounds=args.rounds)
    methods = METHODS

    all_results: dict[str, list] = {method: [] for method in methods}
    rows: list[dict[str, object]] = []

    for seed in args.seeds:
        data = make_synthetic_data(seed=seed)
        for method in methods:
            result = run_method(method, data, config, seed=seed)
            all_results[method].append(result)

            reached, target_round, target_time = target_metrics(
                result, config.target_accuracy
            )
            accuracy_curve = np.asarray(result.accuracy, dtype=float)
            accuracy_auc = (
                float(np.trapezoid(accuracy_curve, dx=1.0) / (len(accuracy_curve) - 1))
                if len(accuracy_curve) > 1
                else float(accuracy_curve[0])
            )
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "final_accuracy": result.final_accuracy,
                    "best_accuracy": float(np.max(accuracy_curve)),
                    "accuracy_auc_normalized": accuracy_auc,
                    "target_reached": reached,
                    "target_round": "" if np.isnan(target_round) else int(target_round),
                    "target_time": "" if np.isnan(target_time) else target_time,
                    "target_time_censored": (
                        float(result.cumulative_time[-1])
                        if np.isnan(target_time)
                        else target_time
                    ),
                    "target_round_censored": (
                        int(args.rounds + 1)
                        if np.isnan(target_round)
                        else int(target_round)
                    ),
                    "total_time": float(result.cumulative_time[-1]),
                    "total_samples": int(result.cumulative_samples[-1]),
                    "mean_round_time": float(np.mean(result.round_time)),
                }
            )

    summary = summarize(rows, methods)
    write_csv(args.results_dir / "raw_runs.csv", rows)
    write_csv(args.results_dir / "summary.csv", summary)

    representative_seed = args.seeds[0]
    representative_result = next(
        result
        for result, row in zip(
            all_results["fedpid"], [r for r in rows if r["method"] == "fedpid"]
        )
        if row["seed"] == representative_seed
    )
    representative_data = make_synthetic_data(seed=representative_seed)
    analysis = representative_weight_analysis(representative_result, representative_data)
    analysis["representative_seed"] = representative_seed
    with (args.results_dir / "pid_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2)

    plot_accuracy_vs_round(all_results, args.rounds, args.results_dir / "accuracy_vs_round.png")
    plot_accuracy_vs_time(all_results, args.results_dir / "accuracy_vs_time.png")
    plot_pid_profiles(analysis, args.results_dir / "pid_profiles.png")
    plot_pid_weights(analysis, args.results_dir / "pid_weights.png")

    config_payload = {
        "seeds": args.seeds,
        "methods": methods,
        "experiment_config": config.__dict__,
        "dataset": "synthetic 5-class, 8-feature, 10-client non-IID classification",
    }
    with (args.results_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, ensure_ascii=False, indent=2)

    print("\nExperiment summary (mean +/- std over seeds)")
    print("=" * 88)
    for row in summary:
        hit_rate = 100.0 * float(row["target_reached_rate"])
        target_time = f"{row['target_time_censored_mean']:.0f}s"
        print(
            f"{row['display_name']:<24} "
            f"final={row['final_accuracy_mean']:.3f}+/-{row['final_accuracy_std']:.3f}  "
            f"AUC={row['accuracy_auc_normalized_mean']:.3f}  "
            f"hit={hit_rate:5.1f}%  capped-time-to-target={target_time}"
        )
    print(f"\nResults written to {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
