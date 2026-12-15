## New submission

I am submitting quadLik 0.1.0 to CRAN for the first time.

## Test environments

I ran `R CMD check --as-cran`. R reported no errors or warnings and two
notes on Debian only.

- **New submission**. R identified the first submission of quadLik.
- **Clock**. R could not verify the current time.

**Test environment**

- Debian 13 x86_64, R 4.5.0, g++ 14.2.0, `-std=gnu++17 -O1 -g0`,
  `OMP_NUM_THREADS=1`. Both notes.
- Ubuntu 26.04.1 x86_64, R 4.5.3, 4.6.2 and R-devel r91092, g++ 15.2.0,
  `--no-manual`. No notes.
- macOS 26.7.3 arm64, R 4.6.2, Apple clang 21.0.0, `--no-manual`. No notes.
- Windows Server 2022 x86_64, R 4.6.2, GCC 14.3.0, `--no-manual`. No notes.
