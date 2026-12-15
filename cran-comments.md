## New submission

I am submitting quadLik for the first time. The package provides C++ headers
for fixed and adaptive quadrature under multivariate normal distributions.

## Test environments

I ran `R CMD check --as-cran` with incoming checks enabled. The check
reported no errors and no warnings. The only NOTE identified quadLik
as a new submission.

**Test environment**

- Debian GNU/Linux 13 on x86_64, R 4.5.0, g++ 14.2.0 with
  `-std=gnu++17 -O1 -g0` and `OMP_NUM_THREADS=1`. The new submission
  NOTE occurred here.
