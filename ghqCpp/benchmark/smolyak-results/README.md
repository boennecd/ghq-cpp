# Mixed-logit runtime and accuracy

The [plot](mixed-logit.pdf) compares the four combinations of grid and adaptation. Each point gives the median of 51 calls. The [data](mixed-logit.csv) include the timing quartiles, maximum absolute gradient error or absolute likelihood error, reference discrepancy, evaluation counts, distinct nodes, and positivity of the likelihood estimate.

The three-effect case uses the package benchmark. The five-effect case adds two independent effects with variances 0.2 and 0.15 and offsets of −1.5 and −2. Both cases use four outcomes. Timing includes conversion of the R rule, model and covariance setup, mode finding for adaptive calls, grid traversal, and integrand evaluation. Both methods reuse a scratch workspace. One-dimensional rule generation and point counting run outside the timed calls. Each method uses a target batch size of 128.

The reference uses adaptive tensor quadrature. Orders 40 and 56 agreed to 8.7e−19 for the three-effect likelihood and 3.7e−18 for its gradient. Orders 20 and 26 agreed to 2.1e−13 and 4.4e−13 for the five-effect case. These are empirical resolution estimates. The gradient timings cover one call that returns the likelihood and all derivatives with respect to the offsets.

## Accuracy at a runtime budget

Each cell gives the smallest observed absolute error among the settings whose median runtime fits the budget. Parentheses give the tensor order or sparse level and its median runtime. These are retrospective choices for these fixtures. Check nearby levels before choosing one for a new model.

| Effects | Quantity | Budget (µs) | Tensor | Gaussian Smolyak |
|---:|---|---:|---:|---:|
| 3 | Likelihood | 50 | 1.34e-08 (8, 38.4 µs) | 4.33e-07 (6, 35.9 µs) |
| 3 | Likelihood | 500 | 8.38e-13 (18, 391.7 µs) | 8.41e-10 (10, 252.0 µs) |
| 3 | Likelihood | 5000 | 9.65e-15 (24, 900.4 µs) | 2.16e-10 (16, 2161.2 µs) |
| 3 | Gradient | 50 | 6.03e-08 (7, 40.1 µs) | 8.01e-07 (6, 49.6 µs) |
| 3 | Gradient | 500 | 4.34e-11 (14, 293.6 µs) | 2.61e-08 (10, 377.9 µs) |
| 3 | Gradient | 5000 | 2.77e-14 (24, 1335.7 µs) | 6.54e-10 (16, 3650.7 µs) |
| 5 | Likelihood | 50 | 8.61e-06 (3, 32.8 µs) | 3.99e-06 (4, 39.5 µs) |
| 5 | Likelihood | 500 | 6.99e-07 (5, 285.2 µs) | 2.32e-07 (6, 297.8 µs) |
| 5 | Likelihood | 5000 | 8.85e-09 (8, 3007.0 µs) | 9.54e-11 (8, 1889.6 µs) |
| 5 | Gradient | 50 | 7e-06 (3, 44.5 µs) | 6.6e-06 (3, 20.8 µs) |
| 5 | Gradient | 500 | 5.47e-07 (5, 434.7 µs) | 4.96e-07 (6, 447.8 µs) |
| 5 | Gradient | 5000 | 6.78e-09 (8, 4755.1 µs) | 7.03e-08 (8, 2836.9 µs) |

On the original fixture, adaptive tensor quadrature reached tighter likelihood and gradient tolerances sooner. The five-effect case favored sparse quadrature at several coarse budgets. Its level-eight adaptive likelihood had an absolute error of 9.5e−11, which rose to 5.2e−8 at level nine. The gradient showed a different pattern. Some fixed Smolyak settings returned a nonpositive likelihood. The CSV records each occurrence.

## Native profile and repeated points

A separate gperftools CPU profile sampled repeated adaptive gradient calls at order or level 10 on the three-effect fixture. The tensor run used 60,000 calls and produced 1,502 samples. The sparse run used 18,000 calls and produced 1,836 samples. The mixed-logit evaluation routine itself accounted for 46.1% and 45.5% of the samples respectively. The exponential function accounted for a further 19.3% and 19.6%.

The tensor rule evaluated 1,000 distinct points. Direct sparse evaluation used 4,081 points of which 3,407 were distinct. Merging would remove 674 evaluations (16.5%) before accounting for its own cost. In five dimensions at level eight, 13,073 of 19,382 evaluations were distinct. The preceding runtime–accuracy curves use direct evaluation.

## Reusing a prepared rule

A second benchmark reuses the standardized grid across adaptive gradient calls. It rebuilds the mixed-logit problem, covariance transformation, and adaptive mode on every call. The caller supplies the one-dimensional rules before timing. Each column gives the median of 101 native timings with rotating measurement order. Construction includes destruction of the temporary grid. The last column estimates how many calls recover this cost for each fixture. The [measurements](prepared.csv) include the largest observed discrepancy across the likelihood and all gradient outputs.

| Effects | Level | Build (µs) | Direct (µs) | Prepared (µs) | Time saved per call | Calls to recover build |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 6 | 49.3 | 45.0 | 34.8 | 23% | 5 |
| 3 | 10 | 805.6 | 396.7 | 309.6 | 22% | 10 |
| 5 | 3 | 6.0 | 15.9 | 14.4 | 9% | 5 |
| 5 | 6 | 586.5 | 436.3 | 298.6 | 32% | 5 |
| 5 | 8 | 4326.2 | 2890.8 | 1891.3 | 35% | 5 |

## Nested-rule experiment

A prototype used tabulated one-dimensional Genz–Keister extensions in the prepared Smolyak evaluator. At each one-dimensional level i it selected the smallest rule with precision at least 2i−1. For the first ten levels, the respective node counts are 1, 3, 3, 7, 9, 9, 9, 9, 17, and 19. Repeated levels are intentional. Shared abscissae are identical across the tables. The pilot checked the one-dimensional Gaussian moments and nesting. The pilot preceded the built-in `genz_keister()` implementation. See the [production benchmarks](../genz-keister-results/README.md) for all built-in integrands. [Genz and Keister (1996)](https://doi.org/10.1016/0377-0427(95)00232-4) · [Tabulated rules](https://github.com/jonathf/chaospy/blob/ec8cd460bf1440eca4b409d996cfdb104d24ae06/chaospy/quadrature/genz_keister.py)

Both series use an owned, merged grid and recompute the adaptive mode on each call. Every call returns the likelihood and the full gradient. Each point gives the median of 51 native calls after one warm-up. Grid construction ran separately. The [pilot data](nested-pilot.csv) give the distinct-point count, runtime, absolute likelihood and maximum gradient error, and a single observation of preparation time. The ordinary and nested rules share the same finer tensor references as the main study. The curves show error at each tested level, including rises in error on refinement.

![Adaptive mixed-logit runtime versus likelihood and gradient error with prepared ordinary and nested Hermite rules](nested-pilot.png)

## Mixed-logit gradient loop experiment

A separate prototype batched the gradient across consecutive points. It reused the likelihood-only batch layout and computed one likelihood-to-denominator ratio per point and outcome. GCC reported 16-byte vector instructions for the gradient write loops. The test used the direct adaptive GH Smolyak path on both sides, the same compiler flags, and 101 timings per case. The largest observed absolute output difference was zero on these fixtures.

| Effects | Sparse level | Current (µs) | Batched gradient (µs) |
|---:|---:|---:|---:|
| 3 | 5 | 28.4 | 23.1 |
| 3 | 10 | 405.0 | 302.5 |
| 5 | 3 | 20.0 | 18.0 |
| 5 | 6 | 470.7 | 360.7 |
| 5 | 8 | 2925.2 | 2174.4 |

The prototype used contiguous loads and stores through ordinary C++ loops. It also reduced repeated division. These timings measure their combined effect. The gradient benchmark ran separately from the nested-rule experiment.

## Reproduce

Install the feature branch. Run this command from the `ghqCpp` package directory. The script writes the CSV, the plot, and R session details to the specified directory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark/bench-smolyak.R results
```

Measured on Linux x86-64, AMD EPYC 9V74, R 4.5.3, GCC 16.2.0 with `-O3`, and OpenBLAS 0.3.34 with one thread. Timings depend on the machine and integrand.
