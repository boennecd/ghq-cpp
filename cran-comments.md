## New submission

I am submitting quadLik for the first time. The package provides C++ headers
for fixed and adaptive quadrature under multivariate normal distributions.

## Test environments

I ran `R CMD check --as-cran`. There were no errors or warnings. The local
Debian check reported two notes.

- New submission. This is the first CRAN submission of quadLik.
- Clock check. R could not verify the current time on the build machine.

**Test environment**

- Debian GNU/Linux 13 on x86_64, R 4.5.0, g++ 14.2.0 with
  `-std=gnu++17 -O1 -g0` and `OMP_NUM_THREADS=1`. I enabled incoming
  checks and checked the PDF manual. Both notes occurred here.

I also ran `R CMD check --as-cran --no-manual` on these systems. All five
checks completed with no errors, warnings or notes.

- Ubuntu 26.04.1 LTS on x86_64, g++ 15.2.0 with R 4.5.3, R 4.6.2
  and R-devel (r91092).
- macOS 26.7.3 on arm64, R 4.6.2, Apple clang 21.0.0.
- Windows Server 2022 on x86_64, R 4.6.2, GCC 14.3.0.
