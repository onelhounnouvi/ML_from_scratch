# Machine Learning from Scratch

This repository contains NumPy implementations of fundamental Machine Learning algorithms built entirely from scratch (for learning purpose). 

The primary goal is to demystify the "black box" of Machine Learning by manually programming the underlying mathematics, optimization algorithms, and data structures, without relying on high-level frameworks like Scikit-Learn.

## Implemented Algorithms

*   **Decision Tree**
*   **Random Forest**
*   **Gradient Boosting**
*   **KMeans Clustering**
*   **Multi-Layer Perceptron**

## Structure 
* [`docs/`](./docs/) contains mathematical reports and documentation for each algorithm.
* [`src/`](./src/) contains Python implementations.
* [`benchmarks/`](./benchmarks/) contains runtime benchmark scripts and comparison plots.
* [`demos.ipynb`](./demos.ipynb) showcases usage examples for the implemented algorithms.
  
## Benchmarks

### Decision Tree: Naive vs. Optimized

Comparison of `fit()` runtime between `decision_tree.py` (naive) and `decision_tree_optimized.py` (vectorized prefix sums) on synthetic data with duplicates (`d=5`, `max_depth=5`, `40%` duplicate rows, `3` repeats, `seed=42`).

**Classification**

| `n` | Naive (s) | Opt (s) | Speedup |
| ---: | ---: | ---: | ---: |
| 100 | 0.0558s | 0.0069s | 8.0x |
| 1000 | 0.6545s | 0.0170s | 38.4x |
| 3500 | 2.4470s | 0.0351s | 69.8x |
| 5000 | 3.6278s | 0.0397s | 91.5x |

**Regression**

| `n` | Naive (s) | Opt (s) | Speedup |
| ---: | ---: | ---: | ---: |
| 100 | 0.0516s | 0.0052s | 9.9x |
| 1000 | 0.4918s | 0.0086s | 57.3x |
| 3500 | 1.6679s | 0.0144s | 115.8x |
| 5000 | 2.2704s | 0.0144s | 157.3x |

### KMeans: Random Init vs. K-Means++

Comparison across `50` runs on synthetic 2D Gaussian blobs (`n=800`, `k=8`, `seed=42`). `Opt %` is the percentage of runs finishing within `1%` of the best WCSS found.

| Init | Mean WCSS | Std WCSS | Iters | Init (ms) | Lloyd (ms) | Total (ms) | Opt % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random` | 2273.9 | 1339.1 | 9.58 | 0.07 | 7.48 | 7.55 | 32.0% |
| `kmeans++` | 1170.1 | 819.8 | 4.72 | 0.80 | 3.71 | 4.50 | 72.0% |

*`kmeans++` spends more time in initialization (`0.80 ms` vs. `0.07 ms`), but halves the number of Lloyd iterations (`4.72` vs. `9.58`), making total `fit()` faster overall while more than doubling the rate of reaching the optimal clustering.*

### From Scratch vs. scikit-learn

Comparison of every implemented model against its `scikit-learn` counterpart with matched hyperparameters (`seed=42`; `RandomForest` and `KMeans` averaged over `10` seeds). Full reproducible notebook: [`benchmarks/benchmark_sklearn.ipynb`](./benchmarks/benchmark_sklearn.ipynb).

![From Scratch vs scikit-learn Benchmark](./benchmarks/benchmark_sklearn.png)

## Resource
* Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.
