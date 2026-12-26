"""Reproducible time-complexity benchmark: decision_tree vs decision_tree_optimized.

Compares fit() runtime across synthetic datasets up to 5000 samples (with duplicates)
for both DecisionTreeClassifier and DecisionTreeRegressor, then saves a comparison plot.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from decision_tree import (
    DecisionTreeClassifier as NaiveClassifier,
    DecisionTreeRegressor as NaiveRegressor,
)
from decision_tree_optimized import (
    DecisionTreeClassifier as OptClassifier,
    DecisionTreeRegressor as OptRegressor,
)


SEED = 42
SAMPLE_SIZES = [100, 250, 500, 1000, 2000, 3500, 5000]
N_FEATURES = 5
MAX_DEPTH = 5
N_REPEATS = 3
DUPLICATE_FRACTION = 0.4  # Fraction of rows drawn with replacement (duplicates)
OUTPUT_PLOT = Path(__file__).with_name("benchmark_decision_trees.png")


def make_synthetic_data(
    n_samples: int,
    n_features: int,
    rng: np.random.Generator,
    task: str = "classification",
    duplicate_fraction: float = DUPLICATE_FRACTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic tabular data containing exact and feature-level duplicates."""
    n_unique = max(2, int(n_samples * (1.0 - duplicate_fraction)))
    X_base = rng.normal(loc=0.0, scale=1.0, size=(n_unique, n_features))

    # Add discrete/repeated values in the last two columns to stress duplicate handling
    if n_features >= 2:
        X_base[:, -1] = rng.integers(0, 10, size=n_unique)
        X_base[:, -2] = np.round(X_base[:, -2], decimals=1)

    if task == "classification":
        # Non-linear boundary with mild noise
        logits = X_base[:, 0] + 0.8 * X_base[:, 1] ** 2 - 0.5 * X_base[:, 2]
        probs = 1.0 / (1.0 + np.exp(-logits))
        y_base = (rng.random(n_unique) < probs).astype(int)
    elif task == "regression":
        y_base = (
            2.0 * X_base[:, 0]
            - 1.5 * X_base[:, 1] ** 2
            + 0.5 * X_base[:, -1]
            + rng.normal(0.0, 0.3, size=n_unique)
        )
    else:
        raise ValueError(f"Unknown task: {task}")

    # Inject exact row duplicates to reach n_samples
    n_dups = n_samples - n_unique
    if n_dups > 0:
        dup_idx = rng.integers(0, n_unique, size=n_dups)
        X = np.vstack([X_base, X_base[dup_idx]])
        y = np.concatenate([y_base, y_base[dup_idx]])
    else:
        X, y = X_base, y_base

    # Shuffle deterministically
    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def time_fit(model_cls, X: np.ndarray, y: np.ndarray, max_depth: int, n_repeats: int):
    """Return (mean_time_s, std_time_s, last_predictions)."""
    times = []
    preds = None
    for _ in range(n_repeats):
        model = model_cls(max_depth=max_depth)
        t0 = time.perf_counter()
        model.fit(X, y)
        times.append(time.perf_counter() - t0)
        preds = model.predict(X)
    return float(np.mean(times)), float(np.std(times)), preds


def run_benchmark():
    rng = np.random.default_rng(SEED)
    results = {
        "classification": {"naive": [], "naive_std": [], "opt": [], "opt_std": []},
        "regression": {"naive": [], "naive_std": [], "opt": [], "opt_std": []},
    }

    print(
        f"Benchmarking DecisionTree (naive vs optimized) | seed={SEED}, "
        f"features={N_FEATURES}, max_depth={MAX_DEPTH}, repeats={N_REPEATS}, "
        f"duplicates={DUPLICATE_FRACTION:.0%}\n"
    )

    for task, naive_cls, opt_cls in [
        ("classification", NaiveClassifier, OptClassifier),
        ("regression", NaiveRegressor, OptRegressor),
    ]:
        print(f"=== {task.upper()} ===")
        print(f"{'n':>6} | {'Naive (s)':>12} | {'Opt (s)':>12} | {'Speedup':>8} | {'Pred match':>10}")
        print("-" * 60)

        for n in SAMPLE_SIZES:
            X, y = make_synthetic_data(n, N_FEATURES, rng, task=task)
            t_naive, s_naive, p_naive = time_fit(naive_cls, X, y, MAX_DEPTH, N_REPEATS)
            t_opt, s_opt, p_opt = time_fit(opt_cls, X, y, MAX_DEPTH, N_REPEATS)

            results[task]["naive"].append(t_naive)
            results[task]["naive_std"].append(s_naive)
            results[task]["opt"].append(t_opt)
            results[task]["opt_std"].append(s_opt)

            speedup = t_naive / t_opt if t_opt > 0 else float("inf")
            if task == "classification":
                match = f"{np.mean(p_naive == p_opt) * 100:.1f}%"
            else:
                max_diff = np.max(np.abs(p_naive - p_opt))
                match = f"Δ={max_diff:.2e}"

            print(
                f"{n:>6} | {t_naive:>10.4f}s  | {t_opt:>10.4f}s  | {speedup:>7.1f}x | {match:>10}"
            )
        print()

    return results


def plot_results(results: dict, output_path: Path):
    sizes = np.array(SAMPLE_SIZES, dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Decision Tree Time Complexity: Naive vs Optimized\n"
        f"(seed={SEED}, d={N_FEATURES}, max_depth={MAX_DEPTH}, "
        f"{DUPLICATE_FRACTION:.0%} duplicate rows, {N_REPEATS} repeats)",
        fontsize=13,
        fontweight="bold",
    )

    for row, task in enumerate(["classification", "regression"]):
        naive = np.array(results[task]["naive"])
        naive_std = np.array(results[task]["naive_std"])
        opt = np.array(results[task]["opt"])
        opt_std = np.array(results[task]["opt_std"])

        # Left column: linear scale runtime
        ax = axes[row, 0]
        ax.plot(sizes, naive, "o-", label="decision_tree (naive)", color="#d62728", linewidth=2)
        ax.fill_between(sizes, naive - naive_std, naive + naive_std, color="#d62728", alpha=0.15)
        ax.plot(sizes, opt, "s-", label="decision_tree_optimized", color="#1f77b4", linewidth=2)
        ax.fill_between(sizes, opt - opt_std, opt + opt_std, color="#1f77b4", alpha=0.15)
        ax.set_title(f"{task.capitalize()} — Fit Time (Linear)")
        ax.set_xlabel("Number of samples (n)")
        ax.set_ylabel("Fit time (seconds)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

        # Right column: log-log scale runtime
        ax = axes[row, 1]
        ax.loglog(sizes, naive, "o-", label="decision_tree (naive)", color="#d62728", linewidth=2)
        ax.loglog(sizes, opt, "s-", label="decision_tree_optimized", color="#1f77b4", linewidth=2)

        # Reference complexity slopes anchored at the last point (asymptotic regime)
        c_n2 = naive[-1] / (sizes[-1] ** 2)
        c_nlogn = opt[-1] / (sizes[-1] * np.log2(sizes[-1]))
        ax.loglog(
            sizes,
            c_n2 * (sizes ** 2),
            ":",
            color="#d62728",
            alpha=0.6,
            label="O(n²) slope",
        )
        ax.loglog(
            sizes,
            c_nlogn * (sizes * np.log2(sizes)),
            ":",
            color="#1f77b4",
            alpha=0.6,
            label="O(n log n) slope",
        )
        ax.set_title(f"{task.capitalize()} — Fit Time (Log-Log)")
        ax.set_xlabel("Number of samples (n)")
        ax.set_ylabel("Fit time (seconds)")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend()

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")
    plt.show()


if __name__ == "__main__":
    benchmark_results = run_benchmark()
    plot_results(benchmark_results, OUTPUT_PLOT)
