# Constructing grids and reusing them with changing dimensions

The uncached Genz–Keister constructor compares against the [previous PR build](https://github.com/boennecd/ghq-cpp/commit/8bf1e47b2ee0e33908a98a3992c6eb7eaccf4584). Both builds provide the same shared cache and use the same integrand kernels. The comparisons below measure the constructor directly and in complete calls.

## Where the construction time goes

The one-dimensional nodes are tabulated. To produce a grid, the builder must still compute multidimensional signed weights and pack the coordinates. The previous builder computed a polynomial of possible remaining budgets even at the last coordinate, where only one coefficient is used. It also recursed through every sign combination, writing every axis of each point individually into a column-major batch. A native gperftools profile of repeated 5D level-12 builds attributed 34% of its 741 samples directly to the recursive sign emitter and its compiler clones. Other construction work was largely inlined into the constructor.

The revised builder shares the one-dimensional weight differences, computes just the final coefficient at each leaf, and writes each group of sign variants by column. Zero-initialized coordinates can be left untouched. If the remaining budget is zero, every remaining coordinate must be zero. Node order, sign order, batch layout, and long-double accumulation order are preserved.

| D | Level | Nodes | Previous (µs) | Weight changes only (µs) | Revised (µs) |
|---:|---:|---:|---:|---:|---:|
| 2 | 7 | 61 | 2.14 | 0.80 | 0.65 |
| 3 | 7 | 237 | 6.69 | 3.53 | 2.80 |
| 5 | 7 | 2,033 | 41.92 | 27.98 | 21.16 |
| 8 | 7 | 19,441 | 336.50 | 288.65 | 218.89 |
| 3 | 8 | 381 | 9.34 | 4.98 | 3.77 |
| 5 | 12 | 27,003 | 387.26 | 257.98 | 186.99 |
| 8 | 12 | 919,697 | 28,014.07 | 26,684.92 | 23,332.96 |

The intermediate version keeps the original sign emitter and traversal, changes one-dimensional setup and computes only the requested leaf weight. The last column also includes the zero-budget shortcut. Timings are median microseconds per uninstrumented construction and destruction, multiplied up into batches for short operations. Each of 31 rounds randomizes configuration order. [All 16 construction comparisons](builder.csv)

## Full integration and the shared cache

The table shows adaptive calls in µs at level seven in five dimensions, except the three-dimensional vignette Poisson model at level eight. A fresh mode fit runs in every timed call. The same timing harness ran against each build in three fresh R processes per build. Each process took medians across 31 native calls after warm-up (101 for Poisson). Tables show the median of those three medians. A hit includes cache lookup and integration. A forced miss additionally constructs and inserts its grid. Cache clearing is outside that interval. Explicit reuse keeps the grid outside the timed interval.

| Model | Previous rebuild | Revised rebuild | Revised forced miss | Revised hit | Explicit reuse | Hit saving vs revised rebuild |
|---|---:|---:|---:|---:|---:|---:|
| logit | 244.4 | 227.4 | 227.7 | 204.5 | 205.6 | 10% |
| probit | 119.7 | 102.3 | 101.8 | 79.5 | 80.5 | 22% |
| survival | 133.2 | 118.0 | 117.2 | 94.6 | 94.6 | 20% |
| logit × probit | 312.9 | 296.4 | 294.2 | 269.0 | 270.2 | 9% |
| poisson | 26.7 | 22.9 | 23.0 | 19.0 | 18.9 | 17% |

The [complete measurements](profile.csv) also include fixed-mode calls, tensor baselines, all tested levels, value and gradient errors, reference gaps and the individual run medians. [Runtime versus error](accuracy.png) compares the revised paths. The four five-effect panels show maximum gradient error. Poisson shows likelihood error. The floor is the discrepancy between the two refined tensor references.

With adaptation disabled, the same representative levels give these complete-call timings:

| Model | Revised rebuild (µs) | Revised forced miss (µs) | Revised hit (µs) | Explicit reuse (µs) |
|---|---:|---:|---:|---:|
| logit | 194.9 | 194.5 | 172.1 | 173.8 |
| probit | 80.2 | 80.0 | 60.0 | 59.6 |
| survival | 86.1 | 85.0 | 63.1 | 63.8 |
| logit × probit | 265.7 | 265.0 | 243.1 | 243.6 |
| poisson | 15.2 | 15.1 | 10.8 | 10.9 |

## Runtime at matched error

Each cell gives the fastest measured adaptive time (µs) that attained 1e−7 maximum absolute gradient error in the five-effect models, or 1e−7 absolute likelihood error for the Poisson vignette. Parentheses give the order or level. A dash means the tested levels did not attain the target. For the gradient models this sweep uses levels 3, 5, 7, 9 and 12; Poisson uses all levels 1–16.

| Model | Tensor | Explicit GK reuse | GK rebuild | GK cache miss | GK cache hit |
|---|---:|---:|---:|---:|---:|
| logit | 1,744.8 (7) | 205.6 (7) | 227.4 (7) | 227.7 (7) | 204.5 (7) |
| probit | 128.1 (5) | 80.5 (7) | 102.3 (7) | 101.8 (7) | 79.5 (7) |
| survival | 2,825.6 (9) | — | — | — | — |
| logit × probit | 2,358.8 (7) | 270.2 (7) | 296.4 (7) | 294.2 (7) | 269.0 (7) |
| poisson | 19.2 (7) | 11.6 (6) | 14.1 (6) | 14.0 (6) | 11.7 (6) |

## Fixed level, changing dimension

Each stream contains 24 adaptive calls. Its dimensions follow 3, 5, 3, 3, 5, 5 four times. Each fixture has its own model and covariance; level stays fixed. The empty-start cache encounters two misses and 22 hits, while the warm-start cache already holds both grids. Each request includes fresh mode fitting. The four timings below are mean µs per request within each stream, summarized across 31 rotated trials in each of three processes. Requests with permanently new dimensions would continue to pay miss costs.

| Model | Level | Rebuild per request | Cache empty at start | Cache warm at start | Explicit reuse |
|---|---:|---:|---:|---:|---:|
| logit | 7 | 125.2 | 114.7 | 113.0 | 116.1 |
| logit | 12 | 1494.1 | 1403.7 | 1404.5 | 1397.0 |
| probit | 7 | 58.1 | 45.6 | 44.9 | 44.2 |
| probit | 12 | 697.3 | 599.9 | 592.6 | 594.8 |
| survival | 7 | 65.9 | 55.0 | 53.3 | 53.3 |
| survival | 12 | 719.0 | 635.7 | 624.9 | 622.1 |
| logit × probit | 7 | 163.9 | 152.8 | 150.2 | 150.5 |
| logit × probit | 12 | 2007.6 | 1905.4 | 1889.5 | 1896.6 |

Poisson uses the actual three-dimensional vignette fixture in the full benchmark. The dimension stream uses models with both a 3D and a 5D fixture. [Stream measurements for both builds](dimension-stream.csv)

## Reproduction and numerical checks

Use the same benchmark scripts with separate installations of the baseline and revised headers. From the package root, run `benchmark/bench-grid-construction.R` with an output CSV path and run `benchmark/profile-genz-keister.R` and `benchmark/bench-changing-dimension.R` with an output directory, using `Rscript`. The latter two scripts check equality of the complete output vectors outside the timed intervals. The run used R 4.5.3, GCC 16.2.0 at -O3, and one OpenBLAS thread. Timings are machine-specific.

A separate comparison on this toolchain found byte-identical packed coordinates and weights for 316 grids against the original constructor. It covered all levels in dimensions 1, 2, 3 and 5, levels 1–10 in 8D, and feasible low levels in 64D and 512D. Each case used batch sizes 1, 7, 128 and 193. A package test checks all 32 sign variants of a five-coordinate interaction against their independent analytic weights across batch boundaries.
