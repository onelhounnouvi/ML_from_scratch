# Machine Learning from Scratch

This repository contains NumPy implementations of fundamental Machine Learning algorithms built entirely from scratch. 

The primary goal is to demystify the "black box" of Machine Learning by manually programming the underlying mathematics, optimization algorithms, and data structures, without relying on high-level frameworks like Scikit-Learn.

## Implemented Algorithms

*   **Decision Tree**
*   **Random Forest**
*   **Gradient Boosting**
*   **KMeans Clustering**
*   **Multi-Layer Perceptron**

## Structure 
* [`docs/`](./docs/) contains mathematical reports and documentation for each algorithm.
* [`code/`](./code/) contains Python implementations.
* [`benchmarks/`](./benchmarks/) contains runtime benchmark scripts and comparison plots.
* [`demos.ipynb`](./demos.ipynb) showcases usage examples for the implemented algorithms.
  
## Benchmarks

### Decision Tree: Naive vs. Optimized

Comparison of `fit()` runtime between `decision_tree.py` (naive) and `decision_tree_optimized.py` (vectorized prefix sums) on synthetic data with duplicates (`d=5`, `max_depth=5`, `40%` duplicate rows, `3` repeats, `seed=42`).

**Classification**

| `n` | Naive (s) | Opt (s) | Speedup |
| ---: | ---: | ---: | ---: |
| 100 | 0.0558s | 0.0069s | 8.0x |
| 500 | 0.3357s | 0.0154s | 21.8x |
| 1000 | 0.6545s | 0.0170s | 38.4x |
| 3500 | 2.4470s | 0.0351s | 69.8x |
| 5000 | 3.6278s | 0.0397s | 91.5x |

**Regression**

| `n` | Naive (s) | Opt (s) | Speedup |
| ---: | ---: | ---: | ---: |
| 100 | 0.0516s | 0.0052s | 9.9x |
| 500 | 0.2288s | 0.0063s | 36.4x |
| 1000 | 0.4918s | 0.0086s | 57.3x |
| 3500 | 1.6679s | 0.0144s | 115.8x |
| 5000 | 2.2704s | 0.0144s | 157.3x |

## In Progress

*   **PCA**
*   **documentation for MLP**

## Resource
* Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.
