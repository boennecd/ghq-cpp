ghqCpp
================

<!-- Generated from vignettes/ghqCpp.Rmd. Run Rscript tools/render-readme.R. -->

[![R-CMD-check](https://github.com/boennecd/ghq-cpp/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/boennecd/ghq-cpp/actions/workflows/R-CMD-check.yaml)

ghqCpp provides C++ headers for fixed and adaptive Gauss-Hermite
quadrature. Use them to approximate the expectation of an integrand
under a multivariate normal distribution.

## Install

Install the development version from GitHub with `remotes`.

``` r
remotes::install_github(repo = "boennecd/ghq-cpp", subdir = "ghqCpp")
```

## Use the Armadillo interface

Derive from `arma_problem` to define callbacks with Armadillo vectors
and matrices. Each row of `points` contains one point. The callbacks
receive const views of the input buffers. Treat the views and their
aliases as read-only. Use them only during the call. Return owning
results by value.

This example approximates the expectation of $\exp(-x^2)$ under a
standard normal distribution. Its exact value is $1 / \sqrt{3}$. The
vignette compiles the code with `Rcpp::sourceCpp()`. To try it locally,
save it as `gaussian.cpp` and use a C++17 compiler and the R package
build tools for your platform.

``` cpp
// Request Fortran character lengths on older R versions.
#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif

#include <ghqCpp/ghq-armadillo.h>
#include <ghqCpp/derivative-check.h>
#include <chrono>
#include <cmath>

// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

class gaussian final : public ghqCpp::arma_problem {
public:
  std::size_t n_vars() const override { return 1; }
  std::size_t n_out() const override { return 1; }

protected:
  arma::mat eval(const arma::mat &points,
                 ghqCpp::simple_mem_stack<double> &) const override {
    return arma::exp(-arma::square(points));
  }

  double log_integrand(const arma::vec &point,
                       ghqCpp::simple_mem_stack<double> &) const override {
    return -point[0] * point[0];
  }

  ghqCpp::log_integrand_gradient log_integrand_grad(
      const arma::vec &point,
      ghqCpp::simple_mem_stack<double> &workspace) const override {
    return {log_integrand(point, workspace), -2 * point};
  }

  arma::mat log_integrand_hess(
      const arma::vec &,
      ghqCpp::simple_mem_stack<double> &) const override {
    return -2 * arma::eye(1, 1);
  }
};

// [[Rcpp::export(rng = false)]]
double gaussian_integral(const arma::vec &nodes, const arma::vec &weights,
                         bool adaptive) {
  ghqCpp::simple_mem_stack<double> workspace;
  const gaussian problem;
  if (adaptive) {
    const ghqCpp::adaptive_problem adapted(problem, workspace);
    return ghqCpp::ghq(nodes, weights, adapted, workspace)[0];
  }
  return ghqCpp::ghq(nodes, weights, problem, workspace)[0];
}

// [[Rcpp::export(rng = false)]]
bool check_gaussian_derivatives() {
  ghqCpp::simple_mem_stack<double> workspace;
  const auto result =
    ghqCpp::check_adaptive_ghq(gaussian{}, {{0.0}, {0.5}}, workspace);
  return result.passed();
}

// [[Rcpp::export(rng = false)]]
double time_gaussian_integral(const arma::vec &nodes, const arma::vec &weights,
                              bool adaptive, int calls) {
  if (calls < 1)
    Rcpp::stop("Use at least one call per batch");

  using clock = std::chrono::steady_clock;
  double total = 0.0;
  const auto start = clock::now();
  for (int i = 0; i < calls; ++i)
    total += gaussian_integral(nodes, weights, adaptive);
  const auto elapsed =
    std::chrono::duration<double, std::micro>(clock::now() - start);
  if (!std::isfinite(total))
    Rcpp::stop("Quadrature returned a non-finite result");
  return elapsed.count() / calls;
}
```

For these deterministic functions, `rng = false` skips Rcpp’s RNG setup.

Compile the file from its directory in R.

``` r
Rcpp::sourceCpp(file = "gaussian.cpp")
```

Pass the same two-node rule to both methods. In the adaptive call,
`adaptive_problem` uses the derivatives to find the mode and scale the
rule.

``` r
nodes <- c(-1, 1) / sqrt(x = 2)
weights <- rep(x = sqrt(x = pi) / 2, times = 2L)
c(
  fixed = gaussian_integral(nodes = nodes, weights = weights, adaptive = FALSE),
  adaptive = gaussian_integral(nodes = nodes, weights = weights, adaptive = TRUE)
)
```

The fixed rule returns $\exp(-1)$. The adaptive rule reaches the exact
value to within rounding error because the transformed integrand is
constant.

To evaluate the integrand at specific points, use
`ghqCpp::eval(problem, points, workspace)`. The checked functions raise
`std::invalid_argument` for incompatible dimensions. The checked `ghq()`
overload accepts up to 512 variables to limit recursion. Use the pointer
interface when you need to avoid the wrapper’s allocations and copies.

## Check the adaptive derivatives

The C++ function `check_gaussian_derivatives()` passes the same Gaussian
problem to `check_adaptive_ghq()`. The checker uses finite differences
to compare the values and derivatives of the adaptive objective. Choose
points where the selected integrand output is positive and finite.

``` r
check_gaussian_derivatives()
```

The call returns `TRUE` in R. If it returns `FALSE`, inspect
`result.failures` in the C++ function. Each failure records the point
and component indices, derivative order, and both values.

## Compare runtime and error

Compare both methods with 1 to 64 nodes. Build each rule from the
Hermite Jacobi matrix for the weight function $\exp(-x^2)$.

``` r
hermite_rule <- function(n) {
  jacobi <- matrix(data = 0, nrow = n, ncol = n)
  i <- seq_len(length.out = n - 1L)
  jacobi[cbind(i, i + 1L)] <- jacobi[cbind(i + 1L, i)] <- sqrt(x = i / 2)
  eig <- eigen(x = jacobi, symmetric = TRUE)
  list(nodes = eig$values, weights = sqrt(x = pi) * eig$vectors[1L, ]^2)
}
```

The C++ timer measures batches of calls and includes the setup in
`gaussian_integral()`. Rule construction, compilation, and conversion of
the R arguments happen before timing. The plot reports the median time
per call and the absolute difference from $1 / \sqrt{3}$.

``` r
measure_rule <- function(rule, adaptive) {
  estimate <- gaussian_integral(
    nodes = rule$nodes, weights = rule$weights, adaptive = adaptive
  )
  time_us <- replicate(n = 3L, expr = time_gaussian_integral(
    nodes = rule$nodes, weights = rule$weights, adaptive = adaptive, calls = 500L
  ))
  c(time_us = median(x = time_us), error = abs(x = estimate - 1 / sqrt(x = 3)))
}

node_counts <- c(1L, 2L, 4L, 8L, 16L, 32L, 64L)
rules <- lapply(X = node_counts, FUN = hermite_rule)
fixed <- vapply(X = rules, FUN = measure_rule, FUN.VALUE = numeric(length = 2L),
                adaptive = FALSE)
adaptive <- vapply(X = rules, FUN = measure_rule, FUN.VALUE = numeric(length = 2L),
                   adaptive = TRUE)
```

The error plot uses machine epsilon as its lower limit. The fixed-rule
error falls as the number of nodes increases. For this integrand, the
adaptive rule reaches rounding-level error with one node.

``` r
old_par <- par(mfrow = c(1, 2), mar = c(4, 4.7, 1, 1), las = 1)
colors <- c("#1F5A8A", "#AF5021")
symbols <- c(16, 17)
draw_comparison <- function(fixed, adaptive, ylab, log) {
  matplot(
    x = node_counts, y = cbind(fixed, adaptive), type = "b", log = log,
    col = colors, pch = symbols, lty = 1:2, xaxt = "n",
    xlab = "Number of nodes", ylab = ylab
  )
  axis(side = 1, at = node_counts)
}
draw_comparison(fixed = fixed["time_us", ], adaptive = adaptive["time_us", ],
                ylab = "Runtime per call (microseconds)", log = "x")
draw_comparison(fixed = pmax(fixed["error", ], .Machine$double.eps),
                adaptive = pmax(adaptive["error", ], .Machine$double.eps),
                ylab = "Absolute error", log = "xy")
legend(x = "left", legend = c("Fixed", "Adaptive"), col = colors,
       pch = symbols, lty = 1:2, bty = "n")
par(old_par)
```

## Use the pointer interface

Give `ghq_data` the nodes and weights for the weight function
$\exp(-x^2)$. Keep the arrays alive while you use the rule. The `ghq()`
function scales the rule for a standard normal distribution and uses the
same rule for each dimension.

To integrate $x^2$, put this code in `second-moment.cpp`. The callback
receives a column-major matrix with one row per point and one column per
variable. Write one column of outputs per quantity you want to
integrate.

``` cpp
#include <ghqCpp/ghq.h>

// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

class squared final : public ghqCpp::ghq_problem {
public:
  std::size_t n_vars() const override { return 1; }
  std::size_t n_out() const override { return 1; }

  void eval(const double *points, std::size_t n_points, double *out,
            ghqCpp::simple_mem_stack<double> &) const override {
    for (std::size_t i = 0; i < n_points; ++i)
      out[i] = points[i] * points[i];
  }
};

// [[Rcpp::export(rng = false)]]
double second_moment() {
  const double node = 1 / std::sqrt(2.0);
  const double weight = std::sqrt(arma::datum::pi) / 2;
  const double nodes[] = {-node, node};
  const double weights[] = {weight, weight};
  const ghqCpp::ghq_data rule{nodes, weights, 2};
  ghqCpp::simple_mem_stack<double> workspace;

  return ghqCpp::ghq(rule, squared{}, workspace)[0];
}
```

Compile the file, then call the exported function.

``` r
Rcpp::sourceCpp(file = "second-moment.cpp")
second_moment()
```

The function `second_moment()` returns 1, the second moment of a
standard normal distribution.

Use `rescale_problem` for a centered normal distribution with a
covariance matrix. Use `rescale_shift_problem` to also supply a mean
vector. To use `adaptive_problem`, implement the log integrand, its
gradient, and its Hessian for the output that determines the adaptation.

## Try a built-in integrand from R

This example uses the two-point rule to integrate the survival term with
a zero random-effects coefficient. The result is $\exp(-1)$.

``` r
ghqCpp::expected_survival_term(
  eta = 0,
  ws = 1,
  M = matrix(data = 0),
  Sigma = matrix(data = 1),
  nodes = c(-1, 1) / sqrt(x = 2),
  weights = rep(x = sqrt(x = pi) / 2, times = 2L),
  use_adaptive = FALSE
)
```

    ## [1] 0.3678794

## Use the C++ headers in an R package

Copy the C++ files you tried with `sourceCpp()` into the package’s `src`
directory. Keep the `Rcpp::export` attributes.

Add the following fields to `DESCRIPTION`. Merge the dependencies with
the package’s existing entries.

```dcf
Imports: Rcpp
LinkingTo: ghqCpp, psqn, Rcpp, RcppArmadillo
SystemRequirements: C++17
```

Add the following settings to `src/Makevars` and to `src/Makevars.win`
if you use that file. Keep any existing compiler flags and libraries.

```make
CXX_STD = CXX17
PKG_CPPFLAGS = -DUSE_FC_LEN_T
PKG_LIBS = $(LAPACK_LIBS) $(BLAS_LIBS) $(FLIBS)
```

Add these lines to `NAMESPACE`. Replace `yourPackage` with the package
name in `DESCRIPTION`.

``` r
useDynLib(yourPackage, .registration = TRUE)
importFrom(Rcpp, sourceCpp)
```

Run `Rcpp::compileAttributes()` from the package root to generate the R
and C++ bindings. To make the examples available to users of your
package, add the exports for the functions you included.

``` r
export(gaussian_integral)
export(check_gaussian_derivatives)
export(time_gaussian_integral)
export(second_moment)
```

If you use roxygen2, add the namespace directives and exports in roxygen
comments and regenerate `NAMESPACE`. Install the package to call the
exported functions from R.
