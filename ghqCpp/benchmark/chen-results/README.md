# Dimension-adaptive sparse quadrature

This benchmark tests Peng Chen’s goal-oriented refinement (Algorithm 1, §4.2) with the seven distinct nested Genz–Keister tables in ghqCpp. It adds no installed headers or public quadrature rule. [Chen (2018)](https://doi.org/10.1051/m2an/2018012)

![Runtime against value and gradient error for the five models](accuracy.png)

## Experiment

Start with the center point. Form forward neighbors by increasing the one-dimensional table index along one axis. A neighbor is admissible when every immediate predecessor has been accepted. Evaluate each admissible candidate’s tensor product of rule differences. Its signed contribution estimates how much accepting it would change each output. Accept the candidate with the largest absolute likelihood contribution (value-guided) or the largest absolute contribution across the likelihood and all gradient components (joint). Joint scoring uses the same absolute tolerance for each output. Both variants compute all requested outputs. Poisson returns only a likelihood and uses the value indicator.

The benchmark explores all axes from the start. It uses a cap on unique integrand evaluation points. The five-dimensional expected-survival experiment extends to 131,072 points. Before scoring a new frontier, reserve enough budget for every new candidate, then stop if the complete frontier does not fit. This avoids dependence on which axis is visited first. The estimate sums only accepted contributions. The node count charges every candidate evaluated, including candidates still on the frontier. Coordinates have integer identifiers. Each newly born point is evaluated once per run in batches of up to 128 and its output vector is cached. Scoring a tensor difference also visits cached points. The integral uses the ordinary package post-processing step.

## Results

The table gives the fastest measured adaptive call in microseconds that met the target. For the four five-effect models the target is maximum absolute gradient error. For the three-effect Poisson vignette it is absolute likelihood error. A dash means no tested setting attained the target. Each call includes a fresh mode fit. The cold GK and both Chen columns also charge all grid construction and selection work.

| Model | Target | Tensor | Prepared GK | Cold GK | Chen, value | Chen, joint |
|---|---:|---:|---:|---:|---:|---:|
| logit | 1e-05 | 30.9 | 46.0 | 59.5 | 70.6 | 69.7 |
| logit | 1e-07 | 1,740.1 | 205.6 | 249.4 | 535.6 | 515.8 |
| probit | 1e-05 | 12.0 | 17.1 | 30.3 | 1,644.0 | 81.7 |
| probit | 1e-07 | 127.5 | 79.9 | 122.8 | 1,644.0 | 399.3 |
| survival | 1e-05 | 808.5 | 1,236.1 | 1,625.0 | 9,297.2 | 1,964.4 |
| survival | 1e-07 | 2,754.7 | — | — | — | 178,833.2 |
| logit × probit | 1e-05 | 38.5 | 13.3 | 16.0 | 602.5 | 213.6 |
| logit × probit | 1e-07 | 2,357.8 | 272.0 | 315.1 | 602.5 | 2,457.7 |
| poisson | 1e-05 | 6.3 | 6.2 | 6.7 | 6.7 | — |
| poisson | 1e-07 | 20.5 | 12.3 | 17.1 | 271.0 | — |

On expected survival, joint scoring spent fewer evaluations to reach moderate gradient accuracy. Tensor still reached that accuracy faster on this machine. The cost of the Chen prototype includes repeated tensor-difference summation, cache lookups, frontier management and candidate batches that can be small. These operations are part of the end-to-end times. The timings do not isolate how much each operation costs.

| Five-effect expected survival, joint scoring | Actual evaluations | Accepted indices | Unaccepted scored indices | Median µs | Max gradient error |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 0 | 6.1 | 0.0834 |
| 16 | 15 | 3 | 4 | 11.9 | 0.0134 |
| 64 | 51 | 6 | 10 | 29.2 | 0.0101 |
| 256 | 243 | 29 | 14 | 109.9 | 0.000664 |
| 1024 | 943 | 80 | 18 | 429.0 | 0.000119 |
| 4096 | 4065 | 210 | 20 | 1,964.4 | 8.8e-06 |
| 16384 | 16195 | 503 | 25 | 9,218.3 | 1.6e-06 |
| 32768 | 32697 | 814 | 31 | 21,816.4 | 8.52e-07 |
| 65536 | 65321 | 1178 | 35 | 55,639.4 | 2.42e-07 |
| 131072 | 131035 | 1753 | 29 | 178,833.2 | 4.04e-08 |

## Reproduce

From the package root, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark/bench-chen.R benchmark/chen-results`. The driver first checks exact moments, counts, priority choice, exclusion of the unaccepted frontier, and agreement with the production isotropic grid on common index sets. It runs both fixed and mode-adapted quadrature on the [same five models as the parent benchmark](../genz-keister-results/README.md).

The [Chen measurements](chen.csv) are medians of seven native calls after a warm-up. The [tensor and isotropic measurements](../genz-keister-results/profile.csv) come from a separate run on the same machine and toolchain with the same fixtures, single-thread BLAS, and refined tensor references. The [supplemental five-effect survival baseline](survival-baseline.csv) extends both rules through level 16 with seven calls. The parent gradient-model baseline uses 31 calls and Poisson uses 101. Runtime ratios are machine-specific. The plot floors errors at reference resolution. In the fixed Poisson panel the nested baseline uses a prepared grid. Tiny changes of level or budget can reverse the error ordering; the indicator is a refinement heuristic.
