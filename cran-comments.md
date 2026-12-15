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
- Win-builder, Windows Server 2022 on x86_64, R-devel r91093,
  GCC 14.3.0 with `-std=gnu++20`. The one incoming note identified the
  new submission and flagged three words in DESCRIPTION. Genz and Keister
  are surnames. Integrands is the plural of integrand.
- macOS 15.2 on arm64, R 4.6.2, Apple clang 16.0.0 with
  `--as-cran --no-manual`. There were no errors, warnings or notes.
  R could not reach one CRAN mirror during the dependency check.
  The check completed with status OK.

I also ran `R CMD check --as-cran --no-manual` on these systems. All five
checks completed with no errors, warnings or notes.

- Ubuntu 26.04.1 LTS on x86_64, g++ 15.2.0 with R 4.5.3, R 4.6.2
  and R-devel (r91092).
- macOS 26.7.3 on arm64, R 4.6.2, Apple clang 21.0.0.
- Windows Server 2022 on x86_64, R 4.6.2, GCC 14.3.0.

I ran the examples and tests with R-devel on x86_64 under R-hub.
All 83 tests passed in each sanitizer build. R reported no errors,
warnings or notes. The sanitizers reported no issues under the runner
settings below.

- Fedora 44, R-devel r91077, GCC 16.2.1 with address, undefined behaviour
  and strict bounds checks. The runner disabled leak detection and skipped
  the manual and vignette builds.
- Ubuntu 26.04.1 LTS, R-devel r91090, clang 23.1.8. Both builds used
  `--no-manual --no-stop-on-test-error`. The address and undefined
  behaviour build excluded alignment and floating-point division by zero.
  The runner disabled leak and allocation mismatch checks. The separate
  undefined behaviour build excluded function type checks.

I also ran Valgrind 3.27.1 on Fedora 44, x86_64, R-devel r91090 with
GCC 16.2.1. I used `--use-valgrind --no-manual --no-stop-on-test-error`
with `--track-origins=yes --leak-check=full`. The examples and all 83
tests passed. R reported no errors, warnings or notes. Valgrind reported
no errors and zero bytes classified as definitely, indirectly or
possibly lost.

The win-builder and R-hub checks preceded a change to the Genz–Keister
grid code. GCC 14 warned that a weight table used inside a generic lambda
was unused. I made the reference explicit and verified with GCC 14 that
the warning was gone. The nodes and weights were byte-for-byte identical
at levels 1 through 16 in dimensions 1 through 5.
