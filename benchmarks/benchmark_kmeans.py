"""Reproducible benchmark: KMeans random initialization vs K-Means++.

Compares final inertia (WCSS), convergence speed (iterations), wall-clock fit time,
and local-minimum failure rate across multiple runs on synthetic clustered data.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Allow importing from ../code regardless of current working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from kmeans import KMeans


SEED = 42
N_CLUSTERS = 8
POINTS_PER_CLUSTER = 100
CLUSTER_STD = 0.65
N_RUNS = 50
MAX_ITER = 100
OUTPUT_PLOT = Path(__file__).with_name("benchmark_kmeans.png")


def make_blobs(
    n_clusters: int = N_CLUSTERS,
    points_per_cluster: int = POINTS_PER_CLUSTER,
    cluster_std: float = CLUSTER_STD,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate well-separated 2D Gaussian clusters arranged in a ring + inner pair."""
    rng = np.random.default_rng(seed)

    # Spread centers widely so random init occasionally places 2 centers in one blob
    angles = np.linspace(0, 2 * np.pi, n_clusters, endpoint=False)
    radii = rng.uniform(4.5, 9.0, size=n_clusters)
    centers = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    X_parts = []
    y_parts = []
    for k, center in enumerate(centers):
        pts = rng.normal(loc=center, scale=cluster_std, size=(points_per_cluster, 2))
        X_parts.append(pts)
        y_parts.append(np.full(points_per_cluster, k))

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


class TimedKMeans(KMeans):
    """Thin subclass that records initialization time vs Lloyd loop time."""

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.wcss_history_ = []

        t0 = time.perf_counter()
        if self.init == "random":
            idx = np.random.choice(X.shape[0], self.n_clusters, replace=False)
            self.centroids = X[idx]
        else:
            self.centroids = self.kmeans_pp(X)
        self.init_time_ms_ = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        for _ in range(self.max_iter):
            labels = self.predict(X)
            self.wcss_history_.append(self._inertia(X, labels))

            old_centroids = self.centroids.copy()
            for j in range(self.n_clusters):
                points_du_cluster = X[labels == j]
                if len(points_du_cluster) > 0:
                    self.centroids[j] = np.mean(points_du_cluster, axis=0)

            self.wcss_history_.append(self._inertia(X, labels))
            if np.allclose(old_centroids, self.centroids, atol=self.tol):
                break
        self.lloyd_time_ms_ = (time.perf_counter() - t1) * 1000.0

        self.inertia_ = self._inertia(X, self.predict(X))


def run_benchmark(X: np.ndarray) -> dict:
    results = {}

    for init in ("random", "kmeans++"):
        inertias = []
        iters = []
        init_times_ms = []
        lloyd_times_ms = []
        times_ms = []
        models = []

        for run_idx in range(N_RUNS):
            # Seed global NumPy RNG because code/kmeans.py uses np.random.choice
            np.random.seed(SEED + run_idx)

            model = TimedKMeans(n_clusters=N_CLUSTERS, max_iter=MAX_ITER, init=init)
            model.fit(X)

            inertias.append(model.inertia_)
            iters.append(len(model.wcss_history_) // 2)
            init_times_ms.append(model.init_time_ms_)
            lloyd_times_ms.append(model.lloyd_time_ms_)
            times_ms.append(model.init_time_ms_ + model.lloyd_time_ms_)
            models.append(model)

        results[init] = {
            "inertias": np.array(inertias),
            "iters": np.array(iters),
            "init_ms": np.array(init_times_ms),
            "lloyd_ms": np.array(lloyd_times_ms),
            "times_ms": np.array(times_ms),
            "models": models,
        }

    return results


def print_summary(results: dict) -> None:
    best_inertia = min(
        results["random"]["inertias"].min(),
        results["kmeans++"]["inertias"].min(),
    )
    tol_threshold = best_inertia * 1.01  # Within 1% of the best found solution

    print(
        f"KMeans Benchmark: random vs kmeans++ | "
        f"n={N_CLUSTERS * POINTS_PER_CLUSTER}, k={N_CLUSTERS}, runs={N_RUNS}, seed={SEED}\n"
    )
    print(
        f"{'Init':<10} | {'Mean WCSS':>9} | {'Std WCSS':>8} | {'Iters':>5} | "
        f"{'Init (ms)':>9} | {'Lloyd (ms)':>10} | {'Total (ms)':>10} | {'Opt %':>6}"
    )
    print("-" * 89)

    for init in ("random", "kmeans++"):
        r = results[init]
        opt_rate = np.mean(r["inertias"] <= tol_threshold) * 100.0
        print(
            f"{init:<10} | {r['inertias'].mean():>9.1f} | {r['inertias'].std():>8.1f} | "
            f"{r['iters'].mean():>5.2f} | {r['init_ms'].mean():>9.2f} | "
            f"{r['lloyd_ms'].mean():>10.2f} | {r['times_ms'].mean():>10.2f} | {opt_rate:>5.1f}%"
        )
    print()


def plot_results(X: np.ndarray, results: dict, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"KMeans Initialization: Random vs K-Means++\n"
        f"(n={len(X)}, k={N_CLUSTERS}, {N_RUNS} runs, seed={SEED})",
        fontsize=13,
        fontweight="bold",
    )

    r_rand = results["random"]
    r_kpp = results["kmeans++"]

    # 1. Final inertia (WCSS) histogram
    ax = axes[0, 0]
    bins = np.histogram_bin_edges(
        np.concatenate([r_rand["inertias"], r_kpp["inertias"]]), bins=20
    )
    ax.hist(r_rand["inertias"], bins=bins, alpha=0.65, color="#d62728", label="random")
    ax.hist(r_kpp["inertias"], bins=bins, alpha=0.75, color="#1f77b4", label="kmeans++")
    ax.set_title("Final Inertia (WCSS) Distribution")
    ax.set_xlabel("Final inertia (lower is better)")
    ax.set_ylabel("Count")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    # 2. Iterations to converge (boxplot)
    ax = axes[0, 1]
    bp = ax.boxplot(
        [r_rand["iters"], r_kpp["iters"]],
        tick_labels=["random", "kmeans++"],
        patch_artist=True,
    )
    for patch, color in zip(bp["boxes"], ["#d62728", "#1f77b4"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_title("Iterations to Converge")
    ax.set_ylabel("Iterations")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 3. Worst random init run
    worst_rand_idx = int(np.argmax(r_rand["inertias"]))
    worst_rand_model = r_rand["models"][worst_rand_idx]
    ax = axes[1, 0]
    ax.scatter(X[:, 0], X[:, 1], c=worst_rand_model.predict(X), cmap="tab10", s=15, alpha=0.7)
    ax.scatter(
        worst_rand_model.centroids[:, 0],
        worst_rand_model.centroids[:, 1],
        c="black",
        marker="X",
        s=140,
        linewidths=1.2,
        edgecolor="white",
        label="Centroids",
    )
    ax.set_title(f"Worst 'random' run (WCSS={worst_rand_model.inertia_:.1f})")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()

    # 4. Worst kmeans++ run
    worst_kpp_idx = int(np.argmax(r_kpp["inertias"]))
    worst_kpp_model = r_kpp["models"][worst_kpp_idx]
    ax = axes[1, 1]
    ax.scatter(X[:, 0], X[:, 1], c=worst_kpp_model.predict(X), cmap="tab10", s=15, alpha=0.7)
    ax.scatter(
        worst_kpp_model.centroids[:, 0],
        worst_kpp_model.centroids[:, 1],
        c="black",
        marker="X",
        s=140,
        linewidths=1.2,
        edgecolor="white",
        label="Centroids",
    )
    ax.set_title(f"Worst 'kmeans++' run (WCSS={worst_kpp_model.inertia_:.1f})")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")
    plt.show()


if __name__ == "__main__":
    X_blobs, _ = make_blobs()
    benchmark_results = run_benchmark(X_blobs)
    print_summary(benchmark_results)
    plot_results(X_blobs, benchmark_results, OUTPUT_PLOT)
