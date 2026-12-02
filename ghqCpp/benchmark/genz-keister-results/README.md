# Genz–Keister performance

The plot compares adaptive calls on the five-effect fixtures. Each call computes the integral and all integrand derivatives. The sparse grids are ready before timing, and mode finding runs on every call. Each point gives the median of 31 calls after one warm-up. Lines connect tested levels 3, 5, 7, 9 and 12. Errors below the discrepancy between the two reference rules are shown at that discrepancy.

![Five-dimensional adaptive quadrature runtime versus error](accuracy.png)

## All integrands

The [phase measurements](profile.csv) cover the three built-in integrands and the package's logit–probit product, each with three and five random effects. They include fixed and adaptive runs, input-derived sparse rule sizes, and the number of unique prepared points. The gradient metric is the largest absolute error across integrand parameters. The reference uses adaptive tensor quadrature at orders 40 and 56 in three dimensions, and 20 and 26 in five. The CSV includes the discrepancy for each model and output metric. The vignette separately measures its custom Poisson cluster model.

The table gives the fastest measured adaptive call that met a maximum gradient error of 1e−7 in five dimensions. Each cell gives median microseconds and the order or level in parentheses. A dash means the tested levels did not reach that tolerance.

| Model | Tensor | Ordinary Smolyak | Genz–Keister |
|---|---:|---:|---:|
| logit | 1731.8 (7) | 2845.6 (9) | 203.2 (7) |
| probit | 131.1 (5) | 190.1 (7) | 80.7 (7) |
| survival | 2931.2 (9) | — | — |
| logit × probit | 2478.6 (7) | 3768.4 (9) | 273.4 (7) |

At level seven on the five-effect expected-survival fixture, adaptive tensor quadrature had maximum gradient error 3.97e−7. Adaptive Genz–Keister had error 2.16e−4.

## Mode finding, grid construction and reuse

These are independently timed stages for the five-effect mixed-logit gradient. The mode column includes BFGS, the Hessian, its inverse and Cholesky factor. Tensor traversal performs the real standardization, coordinate writes and weight products into batches. A compiler barrier consumes each batch without running the integrand or BLAS sum. Tensor integration already includes this traversal. Nested build constructs and destroys the reusable grid. The last two columns include a fresh mode fit and integration, starting with a prepared grid or building it on demand.

| Level | Mode and curvature (µs) | Tensor traversal (µs) | Nested build (µs) | Nested reused (µs) | Nested cold (µs) |
|---:|---:|---:|---:|---:|---:|
| 3 | 6.0 | 0.6 | 3.9 | 11.3 | 14.3 |
| 5 | 6.3 | 2.1 | 36.0 | 45.2 | 59.4 |
| 7 | 6.5 | 11.8 | 155.0 | 203.2 | 249.4 |
| 9 | 7.5 | 26.6 | 301.0 | 689.9 | 822.8 |
| 12 | 10.0 | 179.8 | 856.4 | 2826.0 | 3131.3 |

The nested constructor computes signed Smolyak weights from differences of the tabulated rules. Each distinct absolute-coordinate tuple has a single weight. The constructor writes all its sign variants using that weight. A separate 51-repetition construction benchmark compared this implementation with recomputing the same weight for each sign. In five dimensions, level-seven preparation fell from 114 to 41 µs and level twelve fell from 1,398 to 376 µs. The evaluator applies the same adaptive transformation as the tensor path.

## Changes to the existing gradient kernel

The mixed-logit kernel processes contiguous points for each outcome and category. It reuses the gradient output for exponentials and computes the likelihood-to-denominator ratio once per outcome and point. The [before/after timings](logit-kernel.csv) cover the existing R entry points on the parent PR and this implementation. The largest observed absolute output change was zero across both fixtures, both adaptation settings and all three tested orders. The five-effect adaptive tensor gradient at order seven went from 2,378 to 1,793 µs; the value-only call went from 1,601 to 1,590 µs. Timings are machine-specific.

A gperftools CPU profile sampled 3,500 five-effect adaptive tensor gradient calls at order seven per build, at 500 Hz. The parent produced 2,240 samples, with 47.2% directly in the mixed-logit evaluation routine. The revised build produced 1,630 samples, with 19.1% directly in that routine. The exponential function remained a major cost. Samples measure CPU time; the wall-clock results above come from separate uninstrumented runs.

## Reproduce

From the package root, run these commands against the installed package on a GCC or Clang toolchain. The comparison of existing R entry points uses separate installations of the parent and candidate. The scripts keep model fixtures, compiler settings and thread counts constant.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark/profile-genz-keister.R results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark/bench-logit-kernel.R results
```

For native CPU sampling, use `benchmark/profile-logit-cpu.R` with gperftools installed and its link flags in `PKG_LIBS`. Runs used Debian 13 on AMD EPYC 9V74, R 4.5.3, GCC 16.2.0 with `-O3` and single-thread OpenBLAS 0.3.34.
