quadLik
================

<!-- Generated from vignettes/quadLik.Rmd. Run Rscript tools/render-readme.R. -->

[![R-CMD-check](https://github.com/boennecd/ghq-cpp/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/boennecd/ghq-cpp/actions/workflows/R-CMD-check.yaml)

Compute expectations under multivariate normal distributions using fixed
or adaptive Gauss–Hermite quadrature. Define your own integrand in C++,
choose a tensor or Genz–Keister sparse grid, and check the approximation
against a reference.

## Install

Install the development version from GitHub with `remotes`.

``` r
remotes::install_github(repo = "boennecd/ghq-cpp", subdir = "quadLik")
install.packages(pkgs = "microbenchmark")
```

## Choose the integration measure

Derive from `quadLik::integrand` or `quadLik::arma_integrand`. The
callback evaluates the function at the supplied points. The rule defines
the domain and the weights. Pass the rule to `quadLik::integrate()`.

For a Gaussian expectation, use a rule from `quadLik::gaussian`. That
namespace also provides covariance transformations and mode adaptation.
A downstream rule for another measure can define
`integrate_rule(out, rule, problem, workspace)` in its own C++ namespace
and use the same integrand.

Use `quadLik::integrands::likelihood_product` to multiply likelihood
factors. For parameter derivatives, each factor must be strictly
positive. Supply its value first, followed by its derivatives.

## Use the Armadillo interface

Derive from `arma_integrand` to define callbacks with Armadillo vectors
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

#include <quadLik/gaussian/transform.h>
#include <quadLik/quadrature-armadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/genz-keister.h>
#include <quadLik/gaussian/derivative-check.h>
#include <quadLik/gaussian/extended-derivative-check.h>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

class poisson_cluster final : public quadLik::arma_integrand {
  const arma::vec y, eta;
  const arma::mat Z;
  const double log_factorial;
  const bool intercept_derivatives;

public:
  poisson_cluster(const arma::vec &y, const arma::vec &eta, const arma::mat &Z,
                  bool intercept_derivatives = false)
    : y(y), eta(eta), Z(Z), log_factorial(arma::accu(arma::lgamma(y + 1))),
      intercept_derivatives(intercept_derivatives) {
    if (y.is_empty() || eta.n_elem != y.n_elem || Z.n_rows != y.n_elem)
      throw std::invalid_argument("Supply one offset and design row per count");
  }

  std::size_t n_vars() const override { return Z.n_cols; }
  std::size_t n_out() const override { return intercept_derivatives ? 3 : 1; }

protected:
  arma::mat eval(const arma::mat &points,
                 quadLik::simple_mem_stack<double> &) const override {
    arma::mat predictor = points * Z.t();
    predictor.each_row() += eta.t();
    const arma::vec total_mean = arma::sum(arma::exp(predictor), 1);
    const arma::vec value = arma::exp(predictor * y - total_mean - log_factorial);
    if (!intercept_derivatives) return value;
    const arma::vec score = arma::accu(y) - total_mean;
    return arma::join_rows(value, value % score,
                           value % (arma::square(score) - total_mean));
  }

  double log_integrand(const arma::vec &u,
                       quadLik::simple_mem_stack<double> &) const override {
    const arma::vec predictor = eta + Z * u;
    return arma::dot(y, predictor) - arma::accu(arma::exp(predictor))
      - log_factorial;
  }

  quadLik::log_integrand_gradient log_integrand_grad(
      const arma::vec &u, quadLik::simple_mem_stack<double> &) const override {
    const arma::vec predictor = eta + Z * u;
    const arma::vec mean = arma::exp(predictor);
    return {arma::dot(y, predictor) - arma::accu(mean) - log_factorial,
            Z.t() * (y - mean)};
  }

  arma::mat log_integrand_hess(
      const arma::vec &u, quadLik::simple_mem_stack<double> &) const override {
    const arma::vec mean = arma::exp(eta + Z * u);
    arma::mat weighted_Z = Z;
    weighted_Z.each_col() %= mean;
    return -Z.t() * weighted_Z;
  }
};

std::vector<double> integrate_cluster(const quadLik::integrand &cluster,
                                      const arma::mat &Sigma, int k, bool nested,
                                      bool adaptive, quadLik::simple_mem_stack<double> &workspace) {
  const quadLik::gaussian::rescale_problem<> problem(Sigma, cluster);
  auto integrate = [&](const quadLik::integrand &model) {
    using namespace quadLik::gaussian;
    if (nested)
      return quadLik::integrate(genz_keister{static_cast<std::size_t>(k)}, model, workspace);
    return quadLik::integrate(hermite{k}, model, workspace);
  };
  if (adaptive) {
    const quadLik::gaussian::adaptive_problem adapted(problem, workspace);
    return integrate(adapted);
  }
  return integrate(problem);
}

// [[Rcpp::export(rng = false)]]
double poisson_integral(const arma::vec &y, const arma::vec &eta,
                        const arma::mat &Z, const arma::mat &Sigma,
                        int k, bool nested, bool adaptive) {
  quadLik::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta, Z);
  return integrate_cluster(cluster, Sigma, k, nested, adaptive, workspace)[0];
}

// [[Rcpp::export(rng = false)]]
bool check_poisson_derivatives(const arma::vec &y, const arma::vec &eta,
                               const arma::mat &Z, const arma::mat &Sigma) {
  quadLik::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta, Z);
  const quadLik::gaussian::rescale_problem<> problem(Sigma, cluster);
  const auto result =
    quadLik::gaussian::check_adaptive_derivatives(problem, {{0., 0., 0.}, {0.5, -0.4, 0.2}}, workspace);
  return result.passed();
}

// [[Rcpp::export(rng = false)]]
std::vector<double> poisson_intercept(double beta, const arma::vec &y,
                                      const arma::vec &eta, const arma::mat &Z,
                                      const arma::mat &Sigma, int k, bool nested,
                                      bool adaptive) {
  quadLik::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta + beta, Z, true);
  return integrate_cluster(cluster, Sigma, k, nested, adaptive, workspace);
}

// [[Rcpp::export(rng = false)]]
bool check_intercept(const std::vector<double> &intercepts, const arma::vec &y,
                     const arma::vec &eta, const arma::mat &Z, const arma::mat &Sigma,
                     int k, bool nested, bool adaptive) {
  quadLik::simple_mem_stack<double> workspace;
  auto make_problem = [&](const std::vector<double> &b) {
    return poisson_cluster(y, eta + b[0], Z, true);
  };
  auto integrate_at = [&](const quadLik::integrand &cluster) {
    return integrate_cluster(cluster, Sigma, k, nested, adaptive, workspace);
  };
  std::vector<std::vector<double>> parameters;
  for (double beta : intercepts) parameters.push_back({beta});
  return quadLik::gaussian::check_extended_derivatives(
    make_problem, integrate_at, quadLik::gaussian::likelihood_outputs::value_gradient_hessian,
    parameters, {{0., 0., 0.}, {0.5, -0.4, 0.2}}, workspace).passed();
}
```

For these deterministic functions, `rng = false` skips Rcpp’s RNG setup.

Compile the file from its directory in R.

``` r
Rcpp::sourceCpp(file = "poisson.cpp")
```

``` r
y <- c(0, 2, 1, 1)
Z <- cbind(intercept = 1, time = c(-1, -0.4, 0.35, 1), group = c(0, 1, 0, 1))
Sigma <- matrix(data = c(0.7, 0.16, -0.1,
                         0.16, 0.6, 0.09,
                         -0.1, 0.09, 0.45), nrow = 3)
eta <- log(x = c(0.9, 1, 1.1, 1)) - rowSums(x = (Z %*% Sigma) * Z) / 2
```

`quadLik::gaussian::rescale_problem` applies the covariance.
`quadLik::gaussian::adaptive_problem` uses the derivatives to find the
mode and scale the rule around it.

Choose the grid and adaptation separately. By default, `k` is the number
of Gauss–Hermite nodes per dimension. With `nested = TRUE`, `k` is the
Genz–Keister level.

Genz–Keister rules extend earlier Hermite rules and share their nodes.
The package supplies the tables and evaluates each distinct point once.
Levels 1 through 16 use the smallest available one-dimensional rule
exact through degree $2k-1$. [Genz and Keister
(1996)](https://doi.org/10.1016/0377-0427(95)00232-4)

The tensor rule evaluates all $k^D$ combinations. The nested sparse grid
uses signed weights. A coarse grid can give a nonpositive likelihood
estimate. Check convergence before taking its logarithm.

``` r
cluster_likelihood <- function(k, adaptive, nested = FALSE) {
  poisson_integral(y = y, eta = eta, Z = Z, Sigma = Sigma,
                   k = k, nested = nested, adaptive = adaptive)
}
data.frame(
  grid = rep(x = c("Tensor", "Genz–Keister"), each = 2L),
  adaptive = rep(x = c(FALSE, TRUE), times = 2L),
  likelihood = c(cluster_likelihood(k = 8L, adaptive = FALSE),
                 cluster_likelihood(k = 8L, adaptive = TRUE),
                 cluster_likelihood(k = 8L, nested = TRUE, adaptive = FALSE),
                 cluster_likelihood(k = 8L, nested = TRUE, adaptive = TRUE))
)
```

    ##           grid adaptive  likelihood
    ## 1       Tensor    FALSE 0.003919389
    ## 2       Tensor     TRUE 0.003904998
    ## 3 Genz–Keister    FALSE 0.003935338
    ## 4 Genz–Keister     TRUE 0.003905705

To evaluate the integrand at specific points, use
`quadLik::eval(problem, points, workspace)`. The checked functions raise
`std::invalid_argument` for incompatible dimensions. The checked
`gaussian::integrate_hermite()` function accepts up to 512 variables to
limit recursion. Use the pointer interface when you need to avoid the
wrapper’s allocations and copies.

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

## Check the likelihood derivatives before fitting

Add a common intercept $\beta$ to the offsets. At each node, let $f$ be
the conditional likelihood, $m$ the sum of the Poisson means, and
$s = \sum_i y_i - m$. The three columns of `eval()` contain $f$, $fs$,
and $f(s^2-m)$. Integrating them gives the cluster likelihood $L$, its
derivative $g$, and its second derivative $H$ with respect to the
intercept. The adaptive mode callbacks still differentiate with respect
to the random effects.

`check_intercept()` runs the existing adaptive callback check at two
random-effect points for each trial intercept. It then checks the
intercept derivatives at those points and after integration. Both the
gradient and Hessian references come from finite differences of the
first output. Adaptive integration finds the mode and scale again at
each perturbed intercept. Use enough nodes for the derivatives to
converge.

``` r
k <- 32L
timing <- system.time(expr = {
  checks <- vapply(X = c(fixed = FALSE, adaptive = TRUE), FUN = function(adaptive) {
    check_intercept(intercepts = c(-0.2, 0.1, 0.4), y = y, eta = eta, Z = Z, Sigma = Sigma,
                    k = k, nested = FALSE, adaptive = adaptive)
  }, FUN.VALUE = logical(length = 1L))
})
stopifnot(all(checks))
checks
```

    ##    fixed adaptive
    ##     TRUE     TRUE

``` r
timing[["elapsed"]]
```

    ## [1] 0.732

Both entries should be `TRUE`. The last number is the elapsed time in
seconds for both checks together on the machine that rendered the
vignette. For several parameters, supply the gradient in parameter order
and the full Hessian in column-major order. Select `value_gradient` when
the model supplies only the value and gradient. For a failed check,
inspect `result.by_parameter[i].failures`. Each entry identifies the
check, derivative order, component, and both values. For a positive
cluster likelihood, the log-likelihood score is $g/L$ and its Hessian is
$H/L - (g/L)(g/L)^\top$. Sum these contributions across independent
clusters.

Fit the intercept by minimizing the negative log likelihood with
`stats::nlminb()`. Supply the checked derivatives, then inspect the
optimizer’s iteration count and its counts of objective and gradient
evaluations. These counts cover the fit.

``` r
negative_log_likelihood <- function(beta) {
  value <- poisson_integral(y = y, eta = eta + beta, Z = Z, Sigma = Sigma,
                            k = k, nested = FALSE, adaptive = TRUE)
  -log(x = value)
}
likelihood_derivatives <- function(beta) {
  poisson_intercept(beta = beta, y = y, eta = eta, Z = Z, Sigma = Sigma,
                    k = k, nested = FALSE, adaptive = TRUE)
}
gradient <- function(beta) {
  z <- likelihood_derivatives(beta = beta)
  -z[2L] / z[1L]
}
hessian <- function(beta) {
  z <- likelihood_derivatives(beta = beta)
  matrix(data = (z[2L] / z[1L])^2 - z[3L] / z[1L])
}
fit <- stats::nlminb(start = 0.1, objective = negative_log_likelihood,
                     gradient = gradient, hessian = hessian)
stopifnot(fit$convergence == 0L, abs(x = gradient(beta = fit$par)) < 1e-5)
fit[c("par", "iterations", "evaluations", "message")]
```

    ## $par
    ## [1] 0.2270282
    ##
    ## $iterations
    ## [1] 3
    ##
    ## $evaluations
    ## function gradient
    ##        4        3
    ##
    ## $message
    ## [1] "relative convergence (4)"

## Compare runtime and error

Use the adaptive rule with 64 nodes per dimension as the reference.
Check it against a fixed rule with 80 nodes per dimension before
comparing errors for smaller rules.

``` r
reference <- cluster_likelihood(
  k = 64L, adaptive = TRUE
)
reference_check <- cluster_likelihood(
  k = 80L, adaptive = FALSE
)
stopifnot(abs(x = reference - reference_check) < 1e-12)
```

Check the likelihood independently by drawing the random effects
directly and averaging the conditional Poisson probabilities. Batch
means give a Monte Carlo standard error and keep the memory requirement
small.

``` r
set.seed(317)
L <- chol(Sigma)
batch_means <- replicate(100L, {
  u <- matrix(rnorm(20000L * ncol(Z)), ncol = ncol(Z)) %*% L
  lambda <- exp(sweep(u %*% t(Z), 2L, eta, "+"))
  log_prob <- vapply(seq_along(y), function(j)
    dpois(y[j], lambda[, j], log = TRUE), numeric(nrow(u)))
  mean(exp(rowSums(log_prob)))
})
estimate <- mean(batch_means)
mc_se <- sd(batch_means) / sqrt(length(batch_means))
data.frame(reference, refinement_gap = abs(reference - reference_check),
           monte_carlo = estimate, mc_se, difference_in_se = (estimate - reference) / mc_se)
```

    ##     reference refinement_gap monte_carlo        mc_se difference_in_se
    ## 1 0.003905018   2.558717e-17 0.003903462 3.130707e-06       -0.4970456

The two million independent draws check the scale of the reference. The
Monte Carlo uncertainty exceeds the differences between the most
accurate rules. The plot therefore uses the refined tensor reference and
reports its discrepancy on refinement.

`microbenchmark` reports elapsed time per call. Each point shows the
median of ten calls. Timing includes the R call, covariance setup, grid
traversal, and mode finding for adaptive quadrature. The Genz–Keister
timing includes preparation on every call. For repeated calls, keep the
grid as shown below. Use the horizontal axis to compare accuracy at a
given runtime. Points at the reference discrepancy are unresolved.

``` r
settings <- expand.grid(grid = c("Tensor", "Genz–Keister"), adaptive = c(FALSE, TRUE),
                        stringsAsFactors = FALSE)
resolution <- max(abs(x = reference - reference_check),
                  .Machine$double.eps * abs(x = reference))
measure_setting <- function(grid, adaptive) {
  orders <- if (grid == "Tensor") c(2L, 4L, 8L, 16L, 32L) else c(2L, 4L, 6L, 8L, 12L)
  vapply(X = orders, FUN.VALUE = c(us = 0, error = 0), FUN = function(k) {
    nested <- grid == "Genz–Keister"
    value <- cluster_likelihood(k = k, adaptive = adaptive, nested = nested)
    timing <- microbenchmark::microbenchmark(
      cluster_likelihood(k = k, adaptive = adaptive, nested = nested), times = 10L)
    c(us = median(x = timing$time) / 1e3, error = abs(x = value - reference))
  })
}
results <- Map(f = measure_setting, grid = settings$grid, adaptive = settings$adaptive)
```

<img src="man/figures/README-speed-and-error-1.png" alt="Absolute Poisson likelihood error versus median runtime for fixed and adaptive tensor and Genz–Keister rules"  />

The plot uses selected levels. The signed sparse-grid error can rise on
refinement. On this cluster, adaptive Genz–Keister has absolute
likelihood error about $2.7 \times 10^{-8}$ at level 6 and
$6.9 \times 10^{-7}$ at level 8. A separate benchmark checks every level
from 1 through 16 against a finer tensor reference. At level 8 the
sparse rule uses 381 points. The tensor rule uses 512. Reusing the
sparse grid reduces runtime, but gives the same estimate. For absolute
error below $10^{-9}$, only the tensor rule met the target on this
fixture. See the [Poisson benchmark](benchmark/README.md).

## Compare mixed logit at a fixed gradient accuracy

Here four observations share five random effects. Each effect shifts one
nonreference category in a multinomial logit model. The observed
categories are 0 through 3, with 0 denoting the reference category. We
want every derivative of the likelihood with respect to the offsets to
have absolute error below $10^{-7}$.

Both methods use the same gradient integrand and fit a fresh adaptive
mode. The first output is the likelihood. The remaining outputs are the
derivatives in column order of the offset matrix.

``` cpp
#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <quadLik/gaussian/transform.h>
#include <quadLik/gaussian/genz-keister-cache.h>
#include <quadLik/integrand-mixed-mult-logit-term.h>
#include <quadLik/gaussian/hermite.h>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]
// [[Rcpp::export(rng = false)]]
std::vector<double> logit_example(const arma::mat &eta, const arma::mat &Sigma,
                                  const arma::uvec &category, int k, bool nested) {
  quadLik::simple_mem_stack<double> mem;
  quadLik::mixed_mult_logit_term<true> term(eta, category);
  quadLik::gaussian::rescale_problem<> model(Sigma, term);
  quadLik::gaussian::adaptive_problem adapted(model, mem);
  using namespace quadLik::gaussian;
  if (nested)
    return quadLik::integrate(genz_keister_cached{static_cast<std::size_t>(k)}, adapted, mem);
  return quadLik::integrate(hermite{k}, adapted, mem);
}
```

``` r
offsets <- rbind(c(-0.232,  0.435,  0.555,  0.303),
                 c( 0.540,  0.984,  0.869, -0.749),
                 c(-0.005, -0.240, -0.576, -0.466),
                 rep(x = -1.5, times = 4L), rep(x = -2, times = 4L))
covariance <- diag(x = c(1, 1, 1, 0.2, 0.15))
covariance[1:3, 1:3] <- matrix(data = c(1.072, 0.761, -0.920,
                                        0.761, 3.421, -1.563,
                                       -0.920, -1.563, 2.445), nrow = 3L)
fit_logit <- function(k, nested = FALSE) {
  logit_example(eta = offsets, Sigma = covariance, category = 0:3, k = k, nested = nested)
}
```

Check the reference by increasing the adaptive tensor order from 13 to
15. For each rule, try orders or levels 1 through 7 and time the first
that meets the target. The accuracy sweep prepares the one-dimensional
tensor rules and warms the Genz–Keister cache before timing.

``` r
reference13 <- fit_logit(k = 13L)
reference15 <- fit_logit(k = 15L)
target <- 1e-7
stopifnot(max(abs(x = reference15[-1L] - reference13[-1L])) < target / 100)
gradient_error <- function(k, nested = FALSE) {
  max(abs(x = fit_logit(k = k, nested = nested)[-1L] - reference15[-1L]))
}
tensor_errors <- vapply(X = 1:7, FUN = gradient_error, FUN.VALUE = 0.)
nested_errors <- vapply(X = 1:7, FUN = gradient_error, FUN.VALUE = 0., nested = TRUE)
order <- which(tensor_errors < target)[1L]
level <- which(nested_errors < target)[1L]
stopifnot(!is.na(order), level == 7L)
logit_times <- microbenchmark::microbenchmark(
  tensor = fit_logit(k = order), nested = fit_logit(k = level, nested = TRUE), times = 31L)
logit_us <- vapply(X = c("tensor", "nested"), FUN.VALUE = 0., FUN = function(method) {
  median(x = logit_times$time[logit_times$expr == method]) / 1e3
})
data.frame(rule = c("Tensor", "Genz–Keister"), order_or_level = c(order, level),
           points = c(order^nrow(offsets), 2033),
           max_gradient_error = c(tensor_errors[order], nested_errors[level]), median_us = unname(obj = logit_us))
```

    ##           rule order_or_level points max_gradient_error median_us
    ## 1       Tensor              6   7776       9.992947e-08  1360.014
    ## 2 Genz–Keister              7   2033       4.850810e-08   280.478

Both rules meet the gradient target. Genz–Keister visits 2,033 points
per call and tensor visits 7,776. At this accuracy, Genz–Keister was 4.8
times as fast in this run. The [five-model
benchmark](benchmark/README.md) also compares other orders and includes
grid construction.

The plot follows both adaptive rules from 1 through 9 nodes per
dimension or sparse-grid levels. The dotted line marks the gradient
target. Each point is the median of 31 calls with a fresh mode fit and a
prepared rule. Errors below the discrepancy between the two reference
gradients are unresolved.

<img src="man/figures/README-logit-speed-and-error-1.png" alt="Maximum absolute mixed-logit gradient error versus median runtime for adaptive tensor and Genz–Keister quadrature. A horizontal line marks the target of 1e-7."  />

## Use the pointer interface

Pass a rule specification to `quadLik::integrate()`. The function gets
the dimension from `problem.n_vars()`. Both forms accept an optional
final argument for the target batch size.

``` cpp
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/genz-keister-cache.h>

using namespace quadLik::gaussian;
auto tensor = quadLik::integrate(hermite{15}, problem, workspace);
auto sparse = quadLik::integrate(genz_keister{5}, problem, workspace);
auto shared = quadLik::integrate(genz_keister_cached{5}, problem, workspace);

// Write into a buffer with space for problem.n_out() doubles.
quadLik::integrate(out, genz_keister_cached{5}, problem, workspace, 64);
```

- `hermite{15}` uses 15 nodes per dimension.
- `genz_keister{5}` builds a temporary level-5 grid for each call.
- `genz_keister_cached{5}` requests the same grid from the shared cache.

For an Armadillo result, call
`quadLik::gaussian::integrate_hermite(15, problem, workspace)` from
`<quadLik/gaussian/hermite-armadillo.h>`.

### Standard normal convention

Both Hermite and Genz–Keister rules integrate under a standard normal
distribution before covariance transformations or adaptation. In R and
C++, `hermite_rule` returns the one-dimensional nodes and probability
weights for $Z \sim N(0,1)$. Use them directly to approximate $E[f(Z)]$.

``` r
rule3 <- quadLik::hermite_rule(order = 3L)
c(mass = sum(rule3$w), second = sum(rule3$w * rule3$x^2),
  fourth = sum(rule3$w * rule3$x^4))
```

    ##   mass second fourth
    ##      1      1      3

The three nodes are $-\sqrt{3}, 0, \sqrt{3}$ and the weights are
$1/6, 2/3, 1/6$. A classical Hermite table for $\exp(-t^2)$ uses a
different scale. Its nodes $t_i$ and weights $a_i$ correspond to
$x_i = \sqrt{2}t_i$ and $w_i = a_i/\sqrt{\pi}$ in this package.

### Reuse quadrature rules

Gauss–Hermite rules are reused automatically. Orders 1 through 64 use
precomputed tables. For larger orders, the library computes each rule
once and caches it for the lifetime of the loaded library.

``` cpp
using namespace quadLik::gaussian;
auto tensor = quadLik::integrate(hermite{15}, problem, workspace);
```

For repeated Genz–Keister integrations, use the shared cache. Calls with
the same dimension, level and batch size can share a grid even when the
problems have different modes and curvatures.

``` cpp
auto shared = quadLik::integrate(genz_keister_cached{5}, problem, workspace);
```

To manage the grid yourself, build it once and pass it to each call.

``` cpp
#include <quadLik/gaussian/genz-keister.h>

auto grid = quadLik::gaussian::make_genz_keister_grid(problem.n_vars(), 8);
auto result = quadLik::integrate(grid, problem, workspace);
```

To hold a cached grid across several calls, acquire a handle with
`cached_genz_keister()`. Each worker keeps weak references to its two
most recent grids so that a cache hit can bypass the map mutex.

``` cpp
#include <quadLik/gaussian/genz-keister-cache.h>

auto grid = quadLik::gaussian::cached_genz_keister(problem.n_vars(), 8);
auto result = quadLik::integrate(*grid, problem, workspace);
quadLik::gaussian::clear_genz_keister_cache();  // grid remains usable by this caller
```

For an OpenMP loop over one grid, acquire the handle before the loop and
use a separate workspace for each worker. Clear the cache when you
finish a series of calls and want to release its ownership. Other owners
keep their grids alive. The cache uses a 100 MB retention budget and
evicts the oldest inserted grids first. An oversized grid is returned
directly. Construction and active handles can use additional memory. The
cache is header-defined. Separately loaded libraries can have separate
instances. Call the release function from the same library that acquired
the grids.

To integrate $x_1^2 + x_2^2 + x_3^2$, put this code in
`second-moment.cpp`. The callback receives a column-major matrix with
one row per point and one column per variable. Write one column of
outputs per quantity you want to integrate.

``` cpp
#include <quadLik/gaussian/hermite.h>
#include <quadLik/quadrature.h>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

class squared final : public quadLik::integrand {
public:
  std::size_t n_vars() const override { return 3; }
  std::size_t n_out() const override { return 1; }

  void eval(const double *points, std::size_t n_points, double *out,
            quadLik::simple_mem_stack<double> &) const override {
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
double second_moment(int order) {
  quadLik::simple_mem_stack<double> workspace;

  return quadLik::integrate(quadLik::gaussian::hermite{order}, squared{}, workspace)[0];
}
```

Compile the file, then call the exported function.

``` r
Rcpp::sourceCpp(file = "second-moment.cpp")
second_moment(order = 8L)
```

The function `second_moment()` returns 3, the expected squared norm of a
three-dimensional standard normal vector.

Use `quadLik::gaussian::rescale_problem` for a centered normal
distribution with a covariance matrix. Use
`quadLik::gaussian::rescale_shift_problem` to also supply a mean vector.
To use `quadLik::gaussian::adaptive_problem`, implement the log
integrand, its gradient, and its Hessian for the output that determines
the adaptation.

For the [mixed-probit example](src/probit-example.cpp), the checked
Armadillo interface took about 1.4% longer than the pointer interface
when both evaluated the same kernel on a 144-point tensor grid.

## Try a built-in integrand from R

Reuse the eight-node rule and the three-dimensional covariance to
integrate a survival term with zero random-effect coefficients. The
result is $\exp(-1)$.

``` r
quadLik::expected_survival_term(
  eta = 0,
  ws = 1,
  M = matrix(data = 0, nrow = 1L, ncol = 3L),
  Sigma = Sigma,
  order = 8L,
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
LinkingTo: quadLik, psqn, Rcpp, RcppArmadillo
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
export(check_intercept)
export(poisson_intercept)
export(second_moment)
```

If you use roxygen2, add the namespace directives and exports in roxygen
comments and regenerate `NAMESPACE`. Install the package to call the
exported functions from R.
