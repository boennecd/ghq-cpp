quadLik
================

<!-- Generated from vignettes/quadLik.Rmd. Run Rscript tools/render-readme.R. -->

[![R-CMD-check](https://github.com/boennecd/ghq-cpp/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/boennecd/ghq-cpp/actions/workflows/R-CMD-check.yaml)

Compute expectations under multivariate normal distributions using fixed or
adaptive Gauss–Hermite quadrature. Define your own integrand in C++, choose
a tensor or Genz–Keister sparse grid, and check the approximation against
a reference.

## Install

Install the development version from GitHub with `remotes`.

``` r
remotes::install_github(repo = "boennecd/ghq-cpp", subdir = "quadLik")
install.packages(pkgs = c("fastGHQuad", "microbenchmark"))
```

## Choose the integration measure

Derive from `quadLik::integrand` or `quadLik::arma_integrand`.
The callback evaluates the function at the supplied points. The rule defines
the domain and the weights. Pass the rule to `quadLik::integrate()`.

For a Gaussian expectation, use a rule from `quadLik::gaussian`. That
namespace also provides covariance transformations and mode adaptation.
A downstream rule for another measure can define `integrate_rule(out, rule,
problem, workspace)` in its own C++ namespace and use the same integrand.

Use `quadLik::integrands::likelihood_product` to multiply likelihood factors.
For parameter derivatives, each factor must be strictly positive. Supply its
value first, followed by its derivatives.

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
#include <quadLik/gaussian/rcpp-rule.h>
#include <quadLik/gaussian/genz-keister.h>
#include <quadLik/gaussian/derivative-check.h>
#include <quadLik/gaussian/extended-derivative-check.h>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

struct evaluation_counts {
  std::size_t integrals = 0, eval_points = 0, log_callbacks = 0;
};

class poisson_cluster final : public quadLik::arma_integrand {
  const arma::vec y, eta;
  const arma::mat Z;
  const double log_factorial;
  const bool intercept_derivatives;
  evaluation_counts *counts;

public:
  poisson_cluster(const arma::vec &y, const arma::vec &eta, const arma::mat &Z,
                  bool intercept_derivatives = false, evaluation_counts *counts = nullptr)
    : y(y), eta(eta), Z(Z), log_factorial(arma::accu(arma::lgamma(y + 1))),
      intercept_derivatives(intercept_derivatives), counts(counts) {
    if (y.is_empty() || eta.n_elem != y.n_elem || Z.n_rows != y.n_elem)
      throw std::invalid_argument("Supply one offset and design row per count");
  }

  std::size_t n_vars() const override { return Z.n_cols; }
  std::size_t n_out() const override { return intercept_derivatives ? 3 : 1; }

protected:
  arma::mat eval(const arma::mat &points,
                 quadLik::simple_mem_stack<double> &) const override {
    if (counts) counts->eval_points += points.n_rows;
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
    if (counts) ++counts->log_callbacks;
    const arma::vec predictor = eta + Z * u;
    return arma::dot(y, predictor) - arma::accu(arma::exp(predictor))
      - log_factorial;
  }

  quadLik::log_integrand_gradient log_integrand_grad(
      const arma::vec &u, quadLik::simple_mem_stack<double> &) const override {
    if (counts) ++counts->log_callbacks;
    const arma::vec predictor = eta + Z * u;
    const arma::vec mean = arma::exp(predictor);
    return {arma::dot(y, predictor) - arma::accu(mean) - log_factorial,
            Z.t() * (y - mean)};
  }

  arma::mat log_integrand_hess(
      const arma::vec &u, quadLik::simple_mem_stack<double> &) const override {
    if (counts) ++counts->log_callbacks;
    const arma::vec mean = arma::exp(eta + Z * u);
    arma::mat weighted_Z = Z;
    weighted_Z.each_col() %= mean;
    return -Z.t() * weighted_Z;
  }
};

std::vector<double> integrate_cluster(const quadLik::integrand &cluster,
                                      const arma::mat &Sigma, const Rcpp::List &rule,
                                      bool adaptive, quadLik::simple_mem_stack<double> &workspace) {
  const quadLik::gaussian::rescale_problem<> problem(Sigma, cluster);
  auto integrate = [&](const quadLik::integrand &model) {
    if (rule.containsElementNamed("gk_level")) {
      const auto grid = quadLik::gaussian::genz_keister(model.n_vars(), Rcpp::as<int>(rule["gk_level"]));
      return quadLik::integrate(grid, model, workspace);
    }
    return quadLik::gaussian::integrate_hermite_r_rule(rule, model, workspace);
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
                        const Rcpp::List &rule, bool adaptive) {
  quadLik::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta, Z);
  return integrate_cluster(cluster, Sigma, rule, adaptive, workspace)[0];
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
                                      const arma::mat &Sigma, const Rcpp::List &rule,
                                      bool adaptive) {
  quadLik::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta + beta, Z, true);
  return integrate_cluster(cluster, Sigma, rule, adaptive, workspace);
}

// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame check_intercept(const std::vector<double> &intercepts, const arma::vec &y,
                     const arma::vec &eta, const arma::mat &Z, const arma::mat &Sigma,
                     const Rcpp::List &rule, bool adaptive) {
  quadLik::simple_mem_stack<double> workspace;
  evaluation_counts counts;
  auto make_problem = [&](const std::vector<double> &b) {
    return poisson_cluster(y, eta + b[0], Z, true, &counts);
  };
  auto integrate_at = [&](const quadLik::integrand &cluster) {
    ++counts.integrals;
    return integrate_cluster(cluster, Sigma, rule, adaptive, workspace);
  };
  std::vector<std::vector<double>> parameters;
  for (double beta : intercepts) parameters.push_back({beta});
  const auto result = quadLik::gaussian::check_extended_derivatives(
    make_problem, integrate_at, quadLik::gaussian::likelihood_outputs::value_gradient_hessian,
    parameters, {{0., 0., 0.}, {0.5, -0.4, 0.2}}, workspace);
  return Rcpp::DataFrame::create(
    Rcpp::Named("rule") = (adaptive ? "adaptive" : "fixed"),
    Rcpp::Named("passed") = result.passed(),
    Rcpp::Named("integrals") = counts.integrals,
    Rcpp::Named("eval_points") = counts.eval_points,
    Rcpp::Named("log_callbacks") = counts.log_callbacks);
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

`quadLik::gaussian::rescale_problem` applies the covariance. `quadLik::gaussian::adaptive_problem` uses the
derivatives to find the mode and scale the rule around it.

Choose the grid and adaptation separately. Pass one Hermite rule for a
tensor grid. Supply nodes and weights for $\exp(-x^2)$.

For a nested sparse grid, pass `list(gk_level = k)` to this example. The
Genz–Keister rules extend earlier Hermite rules and share their nodes.
The package supplies the tables and evaluates each distinct point once.
Levels 1 through 16 use the smallest available one-dimensional rule
exact through degree $2k-1$. [Genz and Keister
(1996)](https://doi.org/10.1016/0377-0427(95)00232-4)

The tensor rule evaluates all $k^D$ combinations. The nested sparse grid
uses signed weights. A coarse grid can give a nonpositive likelihood
estimate. Check convergence before taking its logarithm.

``` r
cluster_likelihood <- function(rule, adaptive) {
  poisson_integral(y = y, eta = eta, Z = Z, Sigma = Sigma,
                   rule = rule, adaptive = adaptive)
}
tensor8 <- fastGHQuad::gaussHermiteData(n = 8L)
data.frame(
  grid = rep(x = c("Tensor", "Genz–Keister"), each = 2L),
  adaptive = rep(x = c(FALSE, TRUE), times = 2L),
  likelihood = c(cluster_likelihood(rule = tensor8, adaptive = FALSE),
                 cluster_likelihood(rule = tensor8, adaptive = TRUE),
                 cluster_likelihood(rule = list(gk_level = 8L), adaptive = FALSE),
                 cluster_likelihood(rule = list(gk_level = 8L), adaptive = TRUE))
)
```

    ##           grid adaptive  likelihood
    ## 1       Tensor    FALSE 0.003919389
    ## 2       Tensor     TRUE 0.003904998
    ## 3 Genz–Keister    FALSE 0.003935338
    ## 4 Genz–Keister     TRUE 0.003905705

To evaluate the integrand at specific points, use
`quadLik::eval(problem, points, workspace)`. The checked functions raise
`std::invalid_argument` for incompatible dimensions. The checked `gaussian::integrate_hermite()`
function accepts up to 512 variables to limit recursion. Use the pointer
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
rule <- fastGHQuad::gaussHermiteData(n = 32L)
timing <- system.time(expr = {
  rows <- lapply(X = c(FALSE, TRUE), FUN = function(adaptive) {
    check_intercept(intercepts = c(-0.2, 0.1, 0.4), y = y, eta = eta, Z = Z, Sigma = Sigma,
                    rule = rule, adaptive = adaptive)
  })
})
checks <- do.call(what = rbind, args = rows)
stopifnot(all(checks$passed))
checks
```

    ##       rule passed integrals eval_points log_callbacks
    ## 1    fixed   TRUE       171     5603802           270
    ## 2 adaptive   TRUE       171     5603802          3120

``` r
timing[["elapsed"]]
```

    ## [1] 0.647

Each row covers all three intercepts. `integrals` counts complete
quadrature calls. `eval_points` counts every point passed to `eval()`,
including direct checks and quadrature nodes. A batch of 128 points
contributes 128. `log_callbacks` counts calls to the log integrand, its
gradient, or its Hessian during callback checks and adaptive mode
fitting. The last number is elapsed time in seconds for both checks
together.

For several parameters, supply the gradient in parameter order and the
full Hessian in column-major order. Select `value_gradient` when the
model supplies only the value and gradient. For a failed check, inspect
`result.by_parameter[i].failures`. Each entry identifies the check,
derivative order, component, and both values. For a positive cluster
likelihood, the log-likelihood score is $g/L$ and its Hessian is
$H/L - (g/L)(g/L)^\top$. Sum these contributions across independent
clusters.

Fit the intercept by minimizing the negative log likelihood. Supply its
gradient and Hessian to `stats::nlm()` and check that the fitted score
is close to zero.

``` r
negative_log_likelihood <- function(beta) {
  z <- poisson_intercept(beta = beta, y = y, eta = eta, Z = Z, Sigma = Sigma,
                         rule = rule, adaptive = TRUE)
  score <- z[2L] / z[1L]
  objective <- -log(x = z[1L])
  attr(x = objective, which = "gradient") <- -score
  attr(x = objective, which = "hessian") <- matrix(data = score^2 - z[3L] / z[1L])
  objective
}
fit <- stats::nlm(f = negative_log_likelihood, p = 0.1)
stopifnot(fit$code %in% 1:2, abs(x = fit$gradient) < 1e-5)
fit$estimate
```

    ## [1] 0.2270282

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
    ## 1 0.003905018   2.602085e-17 0.003903462 3.130707e-06       -0.4970456

The two million independent draws check the scale of the reference. The
Monte Carlo uncertainty exceeds the differences between the most
accurate rules. The plot therefore uses the refined tensor reference and
reports its discrepancy on refinement.

`microbenchmark` reports elapsed time per call. Each point shows the
median of ten calls. Timing includes the R call, covariance setup, grid
traversal, and mode finding for adaptive quadrature. The Genz–Keister
timing includes preparation on every call. For repeated calls, keep the
grid as shown below. Generate the one-dimensional rules before timing.
Use the horizontal axis to compare accuracy at a given runtime. Points
at the reference discrepancy are unresolved.

``` r
settings <- expand.grid(grid = c("Tensor", "Genz–Keister"), adaptive = c(FALSE, TRUE),
                        stringsAsFactors = FALSE)
resolution <- max(abs(x = reference - reference_check),
                  .Machine$double.eps * abs(x = reference))
measure_setting <- function(grid, adaptive) {
  orders <- if (grid == "Tensor") c(2L, 4L, 8L, 16L, 32L) else c(2L, 4L, 6L, 8L, 12L)
  vapply(X = orders, FUN.VALUE = c(us = 0, error = 0), FUN = function(k) {
    rule <- switch(grid, Tensor = fastGHQuad::gaussHermiteData(n = k),
                   list(gk_level = k))
    value <- cluster_likelihood(rule = rule, adaptive = adaptive)
    timing <- microbenchmark::microbenchmark(
      cluster_likelihood(rule = rule, adaptive = adaptive), times = 10L)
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
#include <quadLik/gaussian/rcpp-rule.h>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]
// [[Rcpp::export(rng = false)]]
std::vector<double> logit_example(const arma::mat &eta, const arma::mat &Sigma,
                                  const arma::uvec &category, Rcpp::List rule) {
  quadLik::simple_mem_stack<double> mem;
  quadLik::mixed_mult_logit_term<true> term(eta, category);
  quadLik::gaussian::rescale_problem<> model(Sigma, term);
  quadLik::gaussian::adaptive_problem adapted(model, mem);
  if (rule.containsElementNamed("gk_level")) {
    auto grid = quadLik::gaussian::cached_genz_keister(model.n_vars(), Rcpp::as<int>(rule["gk_level"]));
    return quadLik::integrate(*grid, adapted, mem);
  }
  return quadLik::gaussian::integrate_hermite_r_rule(rule, adapted, mem);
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
fit_logit <- function(rule) {
  logit_example(eta = offsets, Sigma = covariance, category = 0:3, rule = rule)
}
```

Check the reference by increasing the adaptive tensor order from 13 to
15. For each rule, try orders or levels 1 through 7 and time the first
that meets the target. The accuracy sweep prepares the one-dimensional
tensor rules and warms the Genz–Keister cache before timing.

``` r
reference13 <- fit_logit(rule = fastGHQuad::gaussHermiteData(n = 13L))
reference15 <- fit_logit(rule = fastGHQuad::gaussHermiteData(n = 15L))
target <- 1e-7
stopifnot(max(abs(x = reference15[-1L] - reference13[-1L])) < target / 100)
gradient_error <- function(rule) {
  max(abs(x = fit_logit(rule = rule)[-1L] - reference15[-1L]))
}
tensor_rules <- lapply(X = 1:7, FUN = fastGHQuad::gaussHermiteData)
nested_rules <- lapply(X = 1:7, FUN = function(i) list(gk_level = i))
tensor_errors <- vapply(X = tensor_rules, FUN = gradient_error, FUN.VALUE = 0.)
nested_errors <- vapply(X = nested_rules, FUN = gradient_error, FUN.VALUE = 0.)
order <- which(tensor_errors < target)[1L]
level <- which(nested_errors < target)[1L]
stopifnot(!is.na(order), level == 7L)
tensor_rule <- tensor_rules[[order]]
nested_rule <- nested_rules[[level]]
logit_times <- microbenchmark::microbenchmark(
  tensor = fit_logit(rule = tensor_rule), nested = fit_logit(rule = nested_rule), times = 31L)
logit_us <- vapply(X = c("tensor", "nested"), FUN.VALUE = 0., FUN = function(method) {
  median(x = logit_times$time[logit_times$expr == method]) / 1e3
})
data.frame(rule = c("Tensor", "Genz–Keister"), order_or_level = c(order, level),
           points = c(order^nrow(offsets), 2033),
           max_gradient_error = c(tensor_errors[order], nested_errors[level]), median_us = unname(obj = logit_us))
```

    ##           rule order_or_level points max_gradient_error median_us
    ## 1       Tensor              6   7776       9.992947e-08   819.105
    ## 2 Genz–Keister              7   2033       4.850810e-08   209.501

Both rules meet the gradient target. Genz–Keister visits 2,033 points
per call and tensor visits 7,776. At this accuracy, Genz–Keister was 3.9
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

Give `quadLik::gaussian::hermite_rule_view` the nodes and weights for the weight function
$\exp(-x^2)$. Keep the arrays alive while you use the rule. The `integrate()`
function scales the rule for a standard normal distribution and uses the
same rule for each dimension.

For repeated Genz–Keister integrations, prepare the grid once. Reuse it
for problems of the same dimension. Each problem can use its own mode
and curvature.

``` cpp
#include <quadLik/gaussian/genz-keister.h>

auto grid = quadLik::gaussian::genz_keister(problem.n_vars(), 8);
auto result = quadLik::integrate(grid, problem, workspace);
```

When independent calls need the same grid, use the shared cache. It keys
grids by dimension, level, and batch size. Each worker keeps two recent
grid keys and weak references. A hit in either slot bypasses the map
mutex. Workers can share the same grid storage.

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
double second_moment(const arma::vec &nodes, const arma::vec &weights) {
  if (nodes.is_empty() || nodes.n_elem != weights.n_elem)
    throw std::invalid_argument("Supply one weight per node");
  const quadLik::gaussian::hermite_rule_view rule{nodes.memptr(), weights.memptr(), nodes.n_elem};
  quadLik::simple_mem_stack<double> workspace;

  return quadLik::integrate(rule, squared{}, workspace)[0];
}
```

Compile the file, then call the exported function.

``` r
Rcpp::sourceCpp(file = "second-moment.cpp")
second_moment(nodes = tensor8$x, weights = tensor8$w)
```

The function `second_moment()` returns 3, the expected squared norm of a
three-dimensional standard normal vector.

Use `quadLik::gaussian::rescale_problem` for a centered normal distribution with a
covariance matrix. Use `quadLik::gaussian::rescale_shift_problem` to also supply a mean
vector. To use `quadLik::gaussian::adaptive_problem`, implement the log integrand, its
gradient, and its Hessian for the output that determines the adaptation.

For the [mixed-probit example](src/probit-example.cpp),
the checked Armadillo interface took about 1.4% longer than the pointer
interface when both evaluated the same kernel on a 144-point tensor grid.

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
  nodes = tensor8$x,
  weights = tensor8$w,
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
