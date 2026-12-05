# Genz–Keister performance

The [updated constructor and cache study](../grid-construction-results/README.md) measures the revised grid builder, cache hits and misses, and calls that change dimension. The timings below are the original five-model study before that constructor change.

The first four rows compare adaptive calls on the five-effect fixtures. The fifth row shows the three-effect Poisson vignette with a prepared grid and with fresh preparation. Poisson returns the likelihood. The other models return the integral and its derivatives. Every panel includes a fresh mode fit. The final panel also includes nested-grid preparation. Each point gives the median after one warm-up, with 31 calls for the four gradient models and 101 for Poisson. Lines connect levels 3, 5, 7, 9 and 12 for the gradient models and all levels 1–16 for Poisson. Errors below the discrepancy between the two reference rules are shown at that discrepancy.

![Adaptive runtime versus error for four five-effect models and the three-effect Poisson vignette](accuracy.png)

## All integrands

The [phase measurements](profile.csv) cover the three built-in integrands and the package's logit–probit product, each with three and five random effects. They include fixed and adaptive runs, tensor node counts, and the number of unique nested points. The gradient metric is the largest absolute error across integrand parameters. The reference uses adaptive tensor quadrature at orders 40 and 56 in three dimensions, and 20 and 26 in five. The CSV includes the discrepancy for each model and output metric. The same CSV includes the three-effect Poisson vignette model. Its gradient columns are empty.

The table gives the fastest measured adaptive call that met a maximum gradient error of 1e−7 in five dimensions. Each cell gives median microseconds and the order or level in parentheses. A dash means the tested levels did not reach that tolerance.

| Model | Tensor | Genz–Keister |
|---|---:|---:|
| logit | 1740.1 (7) | 205.6 (7) |
| probit | 127.5 (5) | 79.9 (7) |
| survival | 2754.7 (9) | — |
| logit × probit | 2357.8 (7) | 272.0 (7) |

At level seven on the five-effect expected-survival fixture, adaptive tensor quadrature had maximum gradient error 3.97e−7. Adaptive Genz–Keister had error 2.16e−4.

## Mode finding, grid construction and reuse

These are independently timed stages for the five-effect mixed-logit gradient. The mode column includes BFGS, the Hessian, its inverse and Cholesky factor. Tensor traversal performs the real standardization, coordinate writes and weight products into batches. A compiler barrier consumes each batch without running the integrand or BLAS sum. Tensor integration already includes this traversal. Nested build constructs and destroys the reusable grid. The last two columns include a fresh mode fit and integration, starting with a prepared grid or building it on demand.

| Level | Mode and curvature (µs) | Tensor traversal (µs) | Nested build (µs) | Nested reused (µs) | Nested cold (µs) |
|---:|---:|---:|---:|---:|---:|
| 3 | 6.0 | 0.5 | 2.9 | 11.6 | 14.4 |
| 5 | 6.4 | 2.0 | 13.3 | 46.0 | 59.5 |
| 7 | 6.6 | 8.7 | 42.5 | 205.6 | 249.4 |
| 9 | 7.4 | 25.0 | 118.2 | 695.1 | 818.3 |
| 12 | 8.9 | 177.9 | 409.3 | 2744.2 | 3124.3 |

The nested constructor computes signed Smolyak weights from differences of the tabulated rules. Each distinct absolute-coordinate tuple has a single weight. The constructor writes all its sign variants using that weight. A separate 51-repetition construction benchmark compared this implementation with recomputing the same weight for each sign. In five dimensions, level-seven preparation fell from 114 to 41 µs and level twelve fell from 1,398 to 376 µs. The evaluator applies the same adaptive transformation as the tensor path.

## Changes to the existing gradient kernel

The mixed-logit kernel processes contiguous points for each outcome and category. It reuses the gradient output for exponentials and computes the likelihood-to-denominator ratio once per outcome and point. The [before/after timings](logit-kernel.csv) cover the existing R entry points on the Gaussian Smolyak prototype and the optimized implementation. The largest observed absolute output change was zero across both fixtures, both adaptation settings and all three tested orders. The five-effect adaptive tensor gradient at order seven went from 2,378 to 1,793 µs; the value-only call went from 1,601 to 1,590 µs. Timings are machine-specific.

A gperftools CPU profile sampled 3,500 five-effect adaptive tensor gradient calls at order seven per build, at 500 Hz. The prototype produced 2,240 samples, with 47.2% directly in the mixed-logit evaluation routine. The revised build produced 1,630 samples, with 19.1% directly in that routine. The exponential function remained a major cost. Samples measure CPU time; the wall-clock results above come from separate uninstrumented runs.

## Reproduce

From the package root, run these commands against the installed package on a GCC or Clang toolchain. The comparison of existing R entry points uses separate installations of the parent and candidate. The scripts keep model fixtures, compiler settings and thread counts constant.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark/profile-genz-keister.R results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark/bench-logit-kernel.R results
```

The [three-rule comparison](https://github.com/boennecd/ghq-cpp/tree/628e4c14a5070fd22738fc6eefeb673c89018266/ghqCpp/benchmark/genz-keister-results) records the measurements used to retire the ordinary Gaussian Smolyak rule.

For native CPU sampling, use `benchmark/profile-logit-cpu.R` with gperftools installed and its link flags in `PKG_LIBS`. Runs used Debian 13 on AMD EPYC 9V74, R 4.5.3, GCC 16.2.0 with `-O3` and single-thread OpenBLAS 0.3.34.

## Vignette Poisson cluster

Run `Rscript benchmark/profile-poisson.R results` from the package root. The script executes the model and inputs from the vignette and uses adaptive tensor orders 64 and 80 to check the reference (absolute discrepancy 1.4e−17). It records native timings for all orders or levels 1–16, with 101 repetitions. The [full measurements](poisson.csv) include fixed and adaptive calls. Timings below are medians on the benchmark machine.

| Adaptive at order or level 8 | Points | ns/point, fitted mode | Fresh fit + integration (µs) | Absolute error |
|---|---:|---:|---:|---:|
| Tensor | 512 | 36.0 | 24.7 | 2.03e−8 |
| Genz–Keister, prepared | 381 | 34.1 | 19.3 | 6.87e−7 |
| Genz–Keister, freshly built | 381 | — | 28.4 | 6.87e−7 |

The fitted-mode column divides integration time by the number of distinct points. This includes coordinate traversal, transformation, the Poisson callback, weighting and reduction. The isolated mode fit took 5.9 µs and grid construction took 9.4 µs. Native cold timings include a fresh mode fit and grid. The vignette additionally times the R wrapper and covariance setup.

Three effects explain the plot. First, the vignette rebuilds the nested grid for each call. Second, in three dimensions the level-eight grid saves only 26% of the points. Third, the sparse rule omits simultaneous refinements along several axes. The Poisson likelihood contains exponentials of linear predictors that mix the effects. Tensor and sparse quadrature therefore integrate different higher-order terms. At level eight the sparse absolute error is 34 times larger despite a lower integration cost per point. The experiment measures the error difference without assigning it to a particular mixed derivative.

The sparse error varies irregularly. The table gives the fastest measured adaptive calls meeting each absolute likelihood error target. Each cell gives median microseconds and the order or level in parentheses.

| Target | Tensor | Genz–Keister, prepared | Genz–Keister, freshly built |
|---|---:|---:|---:|
| 1e-07 | 20.5 (7) | 12.3 (6) | 17.1 (6) |
| 1e-08 | 33.7 (9) | 23.9 (9) | 36.4 (9) |
| 1e-09 | 53.6 (11) | — | — |

## Cache lookup under OpenMP

Run `Rscript benchmark/bench-grid-cache.R` from the package root to compare a mutex-only shared index, shared grids with two worker-local weak references, a keyed worker-private map that owns separate grids, and handles acquired before the loop. Each run preloads the grids before timing and makes 100,000 acquisitions per worker. The table gives median elapsed nanoseconds divided by the total acquisitions across workers, over 11 runs. It measures aggregate throughput. The benchmark constructs grids before timing and times only handle acquisition. [All timings](cache.csv)

| Warm lookup | One worker, same key | Two workers, same key | Two workers, alternating keys |
|---|---:|---:|---:|
| Shared, mutex on each lookup | 21.0 | 62.7 | 65.8 |
| Shared, two worker-local slots | 19.1 | 40.0 | 50.6 |
| Worker-private keyed map | 9.0 | 4.4 | 4.7 |

Worker-local hits remove map contention. Acquiring ownership still updates a shared reference count. Fully private grids avoid that traffic at the cost of constructing and retaining copies per worker. Use an acquired handle across the loop when the grid is known in advance. The pre-acquired control measured under 1 ns per iteration on this machine.
