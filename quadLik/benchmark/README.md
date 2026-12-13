# Benchmark quadLik

Run these commands from the package directory with R, a C++17 GCC or Clang
toolchain, the package dependencies installed. The drivers
compile against the **installed headers**. Reinstall after changing the checkout.

```sh
R CMD INSTALL --preclean .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Rscript --vanilla benchmark/profile-genz-keister.R
Rscript --vanilla benchmark/matched-accuracy.R
```

The main sweep runs fixed and adaptive tensor and Genz–Keister
quadrature on mixed logit, probit, expected survival, the logit–probit
product, and the Poisson vignette. The first four cases use three and five
random effects. Poisson uses three. Output is written to `benchmark/results/`.
Pass another directory to both scripts to retain runs from different revisions.

- `accuracy.png` plots error against median runtime for the adaptive rules.
- `profile.csv` includes fixed and adaptive timings in microseconds, evaluation
  counts, likelihood and maximum absolute gradient errors, and the discrepancy
  between two fine tensor references. The gradient-model calls return both
  values and gradients. Poisson returns only the likelihood.
- `matched-accuracy.csv` gives the fastest measured adaptive setting per
  model and method at a target of 1e-7. It uses maximum gradient error for the
  first four models and likelihood error for Poisson. Missing times mean
  no sampled setting qualified. The reference discrepancy must also be below
  the target. Pass a directory and a different tolerance to
  `matched-accuracy.R` to repeat the comparison without rerunning the sweep.

Compare `tensor_full` with `nested_full` for repeated calls using prepared
rules. Both include mode finding. Use `nested_cold` for a fresh sparse grid
on each call, or `cached_full` and `cached_full_miss` for cache hits and misses.
For a phase breakdown, inspect `mode_curvature`, `tensor_grid` (batch traversal),
and `nested_build`. The Poisson-only CSV also gives nanoseconds per evaluated
point. For comparisons across revisions, use the same fixtures, compiler,
optimization flags, BLAS and thread counts.

## Example at matched accuracy

Single-threaded Linux runs (R 4.5.3) gave the following median times in
microseconds at 1e-7. Parentheses give the tensor order or sparse level.
These are the fastest **sampled** settings. The gradient models use five
effects and settings 1 through 12. A separate run for the Poisson example uses levels 1 through 16
with the intercept set to 0 and the slope set to 1.

| Model | Tensor | Prepared Genz–Keister |
| --- | ---: | ---: |
| Mixed logit | 1,757.2 (7) | 206.9 (7) |
| Probit | 127.6 (5) | 39.1 (6) |
| Expected survival | 2,759.3 (9) | Target missed |
| Logit × probit | 2,352.6 (7) | 271.6 (7) |
| Poisson | 21.0 (7) | 9.1 (6) |

## Focused measurements

| Question | Command from the package directory |
| --- | --- |
| What does constructing a sparse grid cost as dimension and level increase? | `Rscript benchmark/bench-grid-construction.R benchmark/results/builder.csv` |
| What happens when dimension changes at a fixed level? | `Rscript benchmark/bench-changing-dimension.R` |
| What does a warm cache lookup cost versus retaining a grid handle, with one or two workers? | `Rscript benchmark/bench-grid-cache.R` (OpenMP required) |
| What overhead do the pointer and Armadillo interfaces add for small kernels? | `Rscript benchmark/bench-armadillo.R` |
| How does the Poisson example behave over all 16 levels? | `Rscript benchmark/profile-poisson.R` |

The package vignette includes runtime–error plots for Poisson and adaptive mixed
logit, and an independent Monte Carlo check of the Poisson likelihood.
