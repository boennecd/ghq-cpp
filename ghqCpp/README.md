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
install.packages(pkgs = c("fastGHQuad", "microbenchmark"))
```

## Use the Armadillo interface

Derive from `arma_problem` to define callbacks with Armadillo vectors
and matrices. Each row of `points` contains one point. The callbacks
receive const views of the input buffers. Treat the views and their
aliases as read-only. Use them only during the call. Return owning
results by value.

Consider a cluster of four Poisson counts with three random effects.
Given $u \sim N(0, \Sigma)$, the counts are independent with means
$\exp(\eta_i + z_i^\top u)$. The marginal likelihood is the integral of
the product of the four conditional probabilities over $u$.

The vignette compiles the code with `Rcpp::sourceCpp()`. To try it
locally, save it as `poisson.cpp` and use a C++17 compiler and the R
package build tools for your platform.

``` cpp
// Request Fortran character lengths on older R versions.
#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif

#include <ghqCpp/ghq-armadillo.h>
#include <ghqCpp/derivative-check.h>

// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

class poisson_cluster final : public ghqCpp::arma_problem {
  const arma::vec y, eta;
  const arma::mat Z;
  const double log_factorial;

public:
  poisson_cluster(const arma::vec &y, const arma::vec &eta, const arma::mat &Z)
    : y(y), eta(eta), Z(Z), log_factorial(arma::accu(arma::lgamma(y + 1))) {
    if (y.is_empty() || eta.n_elem != y.n_elem || Z.n_rows != y.n_elem)
      throw std::invalid_argument("Supply one offset and design row per count");
  }

  std::size_t n_vars() const override { return Z.n_cols; }
  std::size_t n_out() const override { return 1; }

protected:
  arma::mat eval(const arma::mat &points,
                 ghqCpp::simple_mem_stack<double> &) const override {
    arma::mat predictor = points * Z.t();
    predictor.each_row() += eta.t();
    return arma::exp(predictor * y - arma::sum(arma::exp(predictor), 1)
                     - log_factorial);
  }

  double log_integrand(const arma::vec &u,
                       ghqCpp::simple_mem_stack<double> &) const override {
    const arma::vec predictor = eta + Z * u;
    return arma::dot(y, predictor) - arma::accu(arma::exp(predictor))
      - log_factorial;
  }

  ghqCpp::log_integrand_gradient log_integrand_grad(
      const arma::vec &u, ghqCpp::simple_mem_stack<double> &) const override {
    const arma::vec predictor = eta + Z * u;
    const arma::vec mean = arma::exp(predictor);
    return {arma::dot(y, predictor) - arma::accu(mean) - log_factorial,
            Z.t() * (y - mean)};
  }

  arma::mat log_integrand_hess(
      const arma::vec &u, ghqCpp::simple_mem_stack<double> &) const override {
    const arma::vec mean = arma::exp(eta + Z * u);
    arma::mat weighted_Z = Z;
    weighted_Z.each_col() %= mean;
    return -Z.t() * weighted_Z;
  }
};

// [[Rcpp::export(rng = false)]]
double poisson_integral(const arma::vec &y, const arma::vec &eta,
                        const arma::mat &Z, const arma::mat &Sigma,
                        const arma::vec &nodes, const arma::vec &weights,
                        bool adaptive) {
  ghqCpp::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta, Z);
  const ghqCpp::rescale_problem<> problem(Sigma, cluster);
  if (adaptive) {
    const ghqCpp::adaptive_problem adapted(problem, workspace);
    return ghqCpp::ghq(nodes, weights, adapted, workspace)[0];
  }
  return ghqCpp::ghq(nodes, weights, problem, workspace)[0];
}

// [[Rcpp::export(rng = false)]]
bool check_poisson_derivatives(const arma::vec &y, const arma::vec &eta,
                               const arma::mat &Z, const arma::mat &Sigma) {
  ghqCpp::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta, Z);
  const ghqCpp::rescale_problem<> problem(Sigma, cluster);
  const auto result =
    ghqCpp::check_adaptive_ghq(problem, {{0., 0., 0.}, {0.5, -0.4, 0.2}}, workspace);
  return result.passed();
}
```

For these deterministic functions, `rng = false` skips Rcpp’s RNG setup.

Compile the file from its directory in R.

``` r
Rcpp::sourceCpp(file = "poisson.cpp")
```

Specify the counts, random-effect design, and covariance. Set the fixed
effects so the marginal means range from 0.9 to 1.1.

``` r
y <- c(0, 2, 1, 1)
Z <- cbind(intercept = 1, time = c(-1, -0.4, 0.35, 1), group = c(0, 1, 0, 1))
Sigma <- matrix(data = c(0.7, 0.16, -0.1,
                         0.16, 0.6, 0.09,
                         -0.1, 0.09, 0.45), nrow = 3)
eta <- log(x = c(0.9, 1, 1.1, 1)) - rowSums(x = (Z %*% Sigma) * Z) / 2
```

`rescale_problem` applies the covariance. `adaptive_problem` uses the
derivatives to find the mode and scale the rule around it.

Use the same eight-node rule for both methods.
`fastGHQuad::gaussHermiteData()` supplies nodes and weights for the
weight function $\exp(-x^2)$. The kernel scales them for a standard
normal distribution. There are eight nodes in each dimension, so this
three-dimensional rule has $8^3$ points.

``` r
cluster_likelihood <- function(rule, adaptive) {
  poisson_integral(y = y, eta = eta, Z = Z, Sigma = Sigma,
                   nodes = rule$x, weights = rule$w, adaptive = adaptive)
}

rule8 <- fastGHQuad::gaussHermiteData(n = 8L)
data.frame(
  method = c("Fixed", "Adaptive"),
  likelihood = c(
    cluster_likelihood(rule = rule8, adaptive = FALSE),
    cluster_likelihood(rule = rule8, adaptive = TRUE)
  )
)
```

    ##     method  likelihood
    ## 1    Fixed 0.003919389
    ## 2 Adaptive 0.003904998

To evaluate the integrand at specific points, use
`ghqCpp::eval(problem, points, workspace)`. The checked functions raise
`std::invalid_argument` for incompatible dimensions. The checked `ghq()`
overload accepts up to 512 variables to limit recursion. Use the pointer
interface when you need to avoid the wrapper’s allocations and copies.

## Check the adaptive derivatives

Compare the analytic derivatives against finite differences at two
points in the standardized random-effect coordinates. At each point, the
selected integrand output must be positive and finite.

``` r
check_poisson_derivatives(y = y, eta = eta, Z = Z, Sigma = Sigma)
```

    ## [1] TRUE

The call returns `TRUE` in R. If it returns `FALSE`, inspect
`result.failures` in the C++ function. Each failure records the point
and component indices, derivative order, and both values.

## Compare runtime and error

Use the adaptive rule with 64 nodes per dimension as the reference.
Check it against a fixed rule with 80 nodes per dimension before
comparing errors for smaller rules.

``` r
reference <- cluster_likelihood(
  rule = fastGHQuad::gaussHermiteData(n = 64L), adaptive = TRUE
)
reference_check <- cluster_likelihood(
  rule = fastGHQuad::gaussHermiteData(n = 80L), adaptive = FALSE
)
stopifnot(abs(x = reference - reference_check) < 1e-12)
```

`microbenchmark` reports elapsed time per call. The plot uses the median
of ten runs for each method and node count. Timing includes the R call,
covariance setup, and mode finding for the adaptive method. The rules
are ready before timing starts.

``` r
measure_rule <- function(n) {
  rule <- fastGHQuad::gaussHermiteData(n = n)
  timing <- microbenchmark::microbenchmark(
    fixed = cluster_likelihood(rule = rule, adaptive = FALSE),
    adaptive = cluster_likelihood(rule = rule, adaptive = TRUE),
    times = 10L
  )
  medians <- tapply(X = timing$time, INDEX = timing$expr, FUN = median) / 1e3
  c(
    fixed_us = medians[["fixed"]],
    adaptive_us = medians[["adaptive"]],
    fixed_error = abs(x = cluster_likelihood(rule = rule, adaptive = FALSE) - reference),
    adaptive_error = abs(x = cluster_likelihood(rule = rule, adaptive = TRUE) - reference)
  )
}

node_counts <- c(2L, 4L, 8L, 16L, 32L)
results <- vapply(X = node_counts, FUN = measure_rule, FUN.VALUE = numeric(length = 4L))
```

Both methods need to refine the rule for this cluster. The error plot
shows the absolute difference from the reference, with machine epsilon
as the lower limit.

<img src="man/figures/README-speed-and-error-1.png" alt="Runtime and absolute likelihood error by nodes per dimension for fixed and adaptive quadrature"  />

## Use the pointer interface

Give `ghq_data` the nodes and weights for the weight function
$\exp(-x^2)$. Keep the arrays alive while you use the rule. The `ghq()`
function scales the rule for a standard normal distribution and uses the
same rule for each dimension.

To integrate $x_1^2 + x_2^2 + x_3^2$, put this code in
`second-moment.cpp`. The callback receives a column-major matrix with
one row per point and one column per variable. Write one column of
outputs per quantity you want to integrate.

``` cpp
#include <ghqCpp/ghq.h>

// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

class squared final : public ghqCpp::ghq_problem {
public:
  std::size_t n_vars() const override { return 3; }
  std::size_t n_out() const override { return 1; }

  void eval(const double *points, std::size_t n_points, double *out,
            ghqCpp::simple_mem_stack<double> &) const override {
    for (std::size_t i = 0; i < n_points; ++i) {
      out[i] = 0.0;
      for (std::size_t j = 0; j < n_vars(); ++j) {
        const double x = points[i + j * n_points];
        out[i] += x * x;
      }
    }
  }
};

// [[Rcpp::export(rng = false)]]
double second_moment(const arma::vec &nodes, const arma::vec &weights) {
  if (nodes.is_empty() || nodes.n_elem != weights.n_elem)
    throw std::invalid_argument("Supply one weight per node");
  const ghqCpp::ghq_data rule{nodes.memptr(), weights.memptr(), nodes.n_elem};
  ghqCpp::simple_mem_stack<double> workspace;

  return ghqCpp::ghq(rule, squared{}, workspace)[0];
}
```

Compile the file, then call the exported function.

``` r
Rcpp::sourceCpp(file = "second-moment.cpp")
second_moment(nodes = rule8$x, weights = rule8$w)
```

The function `second_moment()` returns 3, the expected squared norm of a
three-dimensional standard normal vector.

Use `rescale_problem` for a centered normal distribution with a
covariance matrix. Use `rescale_shift_problem` to also supply a mean
vector. To use `adaptive_problem`, implement the log integrand, its
gradient, and its Hessian for the output that determines the adaptation.

## Try a built-in integrand from R

Reuse the eight-node rule and the three-dimensional covariance to
integrate a survival term with zero random-effect coefficients. The
result is $\exp(-1)$.

``` r
ghqCpp::expected_survival_term(
  eta = 0,
  ws = 1,
  M = matrix(data = 0, nrow = 1L, ncol = 3L),
  Sigma = Sigma,
  nodes = rule8$x,
  weights = rule8$w,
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
export(poisson_integral)
export(check_poisson_derivatives)
export(second_moment)
```

If you use roxygen2, add the namespace directives and exports in roxygen
comments and regenerate `NAMESPACE`. Install the package to call the
exported functions from R.
