Integrate out Gaussian random effects with quadLik
================

<!-- Generated from quadLik/vignettes/quadLik.Rmd. Run Rscript create-vignette.R. -->

[![R-CMD-check](https://github.com/boennecd/quadLik/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/boennecd/quadLik/actions/workflows/R-CMD-check.yaml)
[![CRAN
version](https://www.r-pkg.org/badges/version/quadLik)](https://CRAN.R-project.org/package=quadLik)
[![CRAN
downloads](https://cranlogs.r-pkg.org/badges/last-month/quadLik)](https://cranlogs.r-pkg.org/)

You have a custom model with Gaussian random effects. To fit it by
maximum likelihood, you need to integrate out the random effects for
each cluster at every step of the optimizer. For a marginal prediction,
you need to average the conditional prediction over the random effects.

quadLik provides fast, fixed and adaptive Gauss–Hermite quadrature (GHQ)
for both tasks. You supply the conditional likelihood or prediction and
the distribution of the random effects.

For model fitting and repeated predictions, start with C++. Put the
model and its Rcpp wrapper in one file and compile it once from R with
`Rcpp::sourceCpp(file = "model.cpp")`. At each step of the optimizer,
call the compiled function with the current parameters. It can process
all clusters in one call, so the cost of compilation is spread over the
entire fit.

quadLik passes a batch of nodes to your model at a time. If you supply
derivatives, your code can reuse intermediate calculations for the
likelihood, gradient and Hessian at each node. quadLik integrates all
three in one pass. You can compare tensor GHQ and Genz–Keister sparse
grids with the same model code.

For a one-off integral, you can skip compilation and use the nodes and
weights directly in R, as in the first example below.

## Install

Use R 4.4.0 or later and the R package build tools for your platform.
Install the development version from GitHub with `remotes`. Include the
suggested packages to run the benchmarks. The package includes an HTML
copy of this guide.

``` r
if (!requireNamespace(package = "remotes", quietly = TRUE))
  install.packages(pkgs = "remotes")
remotes::install_github(repo = "boennecd/quadLik", subdir = "quadLik",
                        dependencies = TRUE)
vignette(topic = "quadLik", package = "quadLik")
```

## Average a probability in R

Let the random intercept $U$ have a standard normal distribution. For a
subject with $U = u$, the probability of a positive response is
`plogis(-1 + u)`. At the mean intercept, the probability is about 0.269.
To predict for a new subject, evaluate the probability at each node and
multiply by the corresponding weight.

``` r
rule <- quadLik::hermite_rule(order = 8L)
probability <- plogis(q = -1 + rule$x)
sum(rule$w * probability)
```

    ## [1] 0.3032645

The population average is about 0.303. The weights already include the
normal distribution. For a random intercept with mean $m$ and standard
deviation $s$, use `m + s * rule$x` as the nodes.

## Compare fixed and adaptive GHQ

For likelihoods, start with adaptive GHQ. It centers the nodes at the
mode of the conditional likelihood times the Gaussian density and scales
them using the curvature there. This can save many evaluations when the
observations tell you a lot about the random effects.

Fixed GHQ uses the same standard normal nodes for every cluster. It can
be faster for a smooth prediction or a small cluster when a few nodes
already suffice. It also needs no derivatives with respect to the random
effects. Compare the total time at the accuracy you need, including the
time to find the mode.

How many nodes do you need? Increase the order and compare the results.
Here the built-in logit example evaluates the same probability with
either rule. Category 1 is the positive response. The two one-element
matrices give the logit offset and the variance of the random intercept.

``` r
predict_positive <- function(order, adaptive) {
  quadLik::mixed_mult_logit_term(
    eta = matrix(data = -1), Sigma = matrix(data = 1),
    which_category = 1L, order = order, use_adaptive = adaptive
  )
}
orders <- c(4L, 8L, 16L, 32L)
data.frame(
  nodes = orders,
  fixed = vapply(X = orders, FUN = predict_positive, FUN.VALUE = 0., adaptive = FALSE),
  adaptive = vapply(X = orders, FUN = predict_positive, FUN.VALUE = 0., adaptive = TRUE)
)
```

    ##   nodes     fixed  adaptive
    ## 1     4 0.3035143 0.3032408
    ## 2     8 0.3032645 0.3032653
    ## 3    16 0.3032653 0.3032653
    ## 4    32 0.3032653 0.3032653

Both rules agree to six decimal places at 16 and 32 nodes. Check the
accuracy again when you change the model or the parameter values. For a
fitted model, also check the gradient and any Hessian you use.

If four or more integration dimensions remain after you simplify the
model, try an adaptive Genz–Keister sparse grid early. A tensor rule
with 10 nodes per dimension needs 10,000 points in four dimensions and
100,000 in five. A sparse grid can use far fewer points. Its weights can
be negative, so errors can increase as you refine the grid.

For repeated calls, benchmark both rules on representative clusters and
parameter values. Reuse the sparse grid and include the time to find the
mode. Compare the fastest settings that meet your accuracy target for
the likelihood and each derivative you need. The five-dimensional mixed
logit example below shows the potential speedup. In the five-dimensional
expected survival benchmark, only the tensor rule met the gradient
target among the settings tested.

In the R integration functions, set `method = "genz_keister"` and supply
a level from 1 to 16 as `order`. With the default `method = "hermite"`,
`order` counts nodes per dimension. Use `use_adaptive` to control
adaptation separately where the function supports it.

## Apply quadrature to your model

1.  Write down what to average for a given random effect. For a cluster
    of conditionally independent observations, multiply their
    conditional likelihoods **before** you integrate over the shared
    random effects.
2.  Specify the distribution of the random effects. Include the
    covariance matrix if they are correlated.
3.  For adaptive GHQ, supply the gradient and Hessian of the conditional
    log likelihood with respect to the random effects. These determine
    where to place the nodes. If you have four or more integration
    dimensions, compare adaptive tensor GHQ with adaptive Genz–Keister.
4.  Compare the result with a finer rule or an independent calculation.
    For independent clusters, sum the log of each cluster integral.

### Ask a coding agent to implement the model

If your agent can run R, it can find the installed guide itself.
Describe the model and what you want to estimate. If the equations and
data are already in your project, point the agent to them. A small
example helps when the data layout is unclear.

If the agent needs a file path, run this in R.

``` r
system.file("AGENTS.md", package = "quadLik", mustWork = TRUE)
```

For the Poisson model below, you could ask the agent to do the
following.

> Read the installed guide at the path returned by
> `system.file("AGENTS.md", package = "quadLik")`. My Poisson counts are
> independent within each cluster given a Gaussian random effect u with
> mean zero and known covariance Sigma. The log means are X beta + Z u.
> Write an R function that returns the total log-likelihood, gradient
> and Hessian for beta. Compare fixed and adaptive GHQ at increasing
> orders. Check the derivatives against finite differences at several
> parameter values. Show me the errors before you fit the model with
> nlminb().

If you also want to estimate the covariance, ask the agent to include
the covariance derivatives and the mixed derivatives with the
coefficients.

## Fit a custom Poisson model

The next example shows how to implement the model yourself. First define
the conditional likelihood. Then use quadLik to average it over the
random effects. Finally, pass the log-likelihood and its derivatives to
an R optimizer.

### Use the Armadillo interface

Consider four Poisson counts in one cluster. Given
$u \sim N(0, \Sigma)$, the counts are independent with means
$\mu_i = \exp(x_i^\top \beta + z_i^\top u)$. Each row of $X$ and $Z$
corresponds to one count. The covariance $\Sigma$ is known. We estimate
the coefficients $\beta$ by integrating the conditional likelihood over
$u$.

Derive from `arma_integrand` to define callbacks with Armadillo vectors
and matrices. Each row of `points` contains one point. The callbacks
receive const views of the input buffers. Treat the views and their
aliases as read-only. Use them only during the call. Return owning
results by value.

At each node, let $f$ be the conditional likelihood and
$s = X^\top(y - \mu)$. The gradient of $f$ is $fs$ and its Hessian is
$f(ss^\top - X^\top \mathrm{diag}(\mu)X)$. The `eval()` callback can
return just $f$ or append these derivatives in column-major order. The
adaptive callbacks differentiate with respect to $u$.

The vignette compiles the code with `Rcpp::sourceCpp()`. To try it
locally, save it as `poisson.cpp`.

``` cpp
#include <quadLik.h>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]

class poisson_cluster final : public quadLik::arma_integrand {
  const arma::vec y, fixed;
  const arma::mat X, Z;
  const double log_factorial;
  const bool derivatives;

public:
  poisson_cluster(const arma::vec &beta, const arma::vec &y,
                  const arma::mat &X, const arma::mat &Z, bool derivatives)
    : y(y), fixed(X * beta), X(X), Z(Z),
      log_factorial(arma::accu(arma::lgamma(y + 1))), derivatives(derivatives) {
    if (y.is_empty() || X.n_cols == 0 || fixed.n_elem != y.n_elem || Z.n_rows != y.n_elem)
      throw std::invalid_argument("Supply one row in X and Z per count");
  }

  std::size_t n_vars() const override { return Z.n_cols; }
  std::size_t n_out() const override {
    const auto p = X.n_cols;
    return derivatives ? 1 + p + p * p : 1;
  }

protected:
  arma::mat eval(const arma::mat &points,
                 quadLik::simple_mem_stack<double> &) const override {
    arma::mat predictor = points * Z.t();
    predictor.each_row() += fixed.t();
    const arma::mat mean = arma::exp(predictor);
    const arma::vec value = arma::exp(predictor * y - arma::sum(mean, 1) - log_factorial);
    if (!derivatives) return value;

    const auto p = X.n_cols;
    arma::mat score = -mean * X;
    score.each_row() += y.t() * X;
    arma::mat out(points.n_rows, n_out());
    out.col(0) = value;
    for (arma::uword j = 0; j < p; ++j) {
      out.col(1 + j) = value % score.col(j);
      for (arma::uword i = 0; i < p; ++i) {
        const arma::vec curvature = mean * (X.col(i) % X.col(j));
        out.col(1 + p + i + j * p) = value % (score.col(i) % score.col(j) - curvature);
      }
    }
    return out;
  }

  double log_integrand(const arma::vec &u,
                       quadLik::simple_mem_stack<double> &) const override {
    const arma::vec predictor = fixed + Z * u;
    return arma::dot(y, predictor) - arma::accu(arma::exp(predictor))
      - log_factorial;
  }

  quadLik::log_integrand_gradient log_integrand_grad(
      const arma::vec &u, quadLik::simple_mem_stack<double> &) const override {
    const arma::vec predictor = fixed + Z * u;
    const arma::vec mean = arma::exp(predictor);
    return {arma::dot(y, predictor) - arma::accu(mean) - log_factorial,
            Z.t() * (y - mean)};
  }

  arma::mat log_integrand_hess(
      const arma::vec &u, quadLik::simple_mem_stack<double> &) const override {
    const arma::vec mean = arma::exp(fixed + Z * u);
    arma::mat weighted_Z = Z;
    weighted_Z.each_col() %= mean;
    return -Z.t() * weighted_Z;
  }
};

std::vector<double> integrate_cluster(const quadLik::integrand &cluster,
                                      const arma::mat &Sigma, int k, bool nested,
                                      bool adaptive, quadLik::simple_mem_stack<double> &workspace) {
  const quadLik::gaussian::rescale_problem problem(Sigma, cluster);
  auto integrate = [&](const quadLik::integrand &model) {
    using namespace quadLik::gaussian;
    if (nested)
      return quadLik::integrate(genz_keister_cached{static_cast<std::size_t>(k)}, model, workspace);
    return quadLik::integrate(hermite{k}, model, workspace);
  };
  if (adaptive) {
    const quadLik::gaussian::adaptive_problem adapted(problem, workspace);
    return integrate(adapted);
  }
  return integrate(problem);
}

// [[Rcpp::export(rng = false)]]
std::vector<double> poisson_likelihood(
    const arma::vec &beta, const arma::vec &y,
    const arma::mat &X, const arma::mat &Z, const arma::mat &Sigma,
    int k, bool nested, bool adaptive, bool derivatives, bool log_scale) {
  quadLik::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(beta, y, X, Z, derivatives);
  auto result = integrate_cluster(cluster, Sigma, k, nested, adaptive, workspace);
  if (log_scale)
    quadLik::log_likelihood(result.data(), result.size(), beta.n_elem);
  return result;
}

// [[Rcpp::export(rng = false)]]
bool check_poisson_derivatives(
    const arma::vec &beta, const arma::vec &y,
    const arma::mat &X, const arma::mat &Z, const arma::mat &Sigma) {
  quadLik::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(beta, y, X, Z, false);
  const quadLik::gaussian::rescale_problem problem(Sigma, cluster);
  const auto result = quadLik::gaussian::check_adaptive_derivatives(
    problem, {{0., 0., 0.}, {0.5, -0.4, 0.2}}, workspace);
  return result.passed();
}

// [[Rcpp::export(rng = false)]]
bool check_likelihood(
    const std::vector<double> &beta, const arma::vec &y,
    const arma::mat &X, const arma::mat &Z, const arma::mat &Sigma,
    int k, bool adaptive) {
  using namespace quadLik::gaussian;
  quadLik::simple_mem_stack<double> workspace;
  auto make_problem = [&](const std::vector<double> &par) {
    return poisson_cluster(arma::vec(par), y, X, Z, true);
  };
  auto integrate_at = [&](const quadLik::integrand &cluster) {
    return integrate_cluster(cluster, Sigma, k, false, adaptive, workspace);
  };
  const auto result = check_extended_derivatives(
    make_problem, integrate_at, likelihood_outputs::value_gradient_hessian,
    beta, {{0., 0., 0.}, {0.5, -0.4, 0.2}}, workspace);
  return result.passed();
}
```

For these deterministic functions, `rng = false` skips Rcpp’s RNG setup.

Compile the file from its directory in R.

``` r
Rcpp::sourceCpp(file = "poisson.cpp")
```

Estimate the intercept and the slope for `x`, starting at 0 and 1. The
random effects are an intercept, a time slope and a group effect.

``` r
y <- c(0, 2, 1, 1)
x <- c(-0.5953605156578262, -0.423, -0.34743982019567504, -1.025)
X <- cbind(intercept = 1, x = x)
beta0 <- c(intercept = 0, x = 1)

time <- c(-1, -0.4, 0.35, 1)
Z <- cbind(intercept = 1, time = time, group = c(0, 1, 0, 1))
Sigma <- matrix(data = c(0.7, 0.16, -0.1,
                         0.16, 0.6, 0.09,
                         -0.1, 0.09, 0.45), nrow = 3)
```

`quadLik::gaussian::rescale_problem` applies the covariance.
`quadLik::gaussian::adaptive_problem` uses the derivatives to find the
mode and scale the rule around it.

Choose the grid and adaptation separately. By default, `k` is the number
of Gauss–Hermite nodes per dimension. With `nested = TRUE`, `k` is the
Genz–Keister level. The first call builds the grid. Later calls with the
same dimension, level, and batch size can reuse it.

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
  poisson_likelihood(beta = beta0, y = y, X = X, Z = Z, Sigma = Sigma,
                     k = k, nested = nested, adaptive = adaptive,
                     derivatives = FALSE, log_scale = FALSE)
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
check_poisson_derivatives(beta = beta0, y = y, X = X, Z = Z, Sigma = Sigma)
```

    ## [1] TRUE

The call returns `TRUE` in R. If it returns `FALSE`, inspect
`result.failures` in the C++ function. Each failure records the point
and component indices, derivative order, and both values.

## Check the likelihood derivatives before fitting

Check several coefficient vectors before fitting. Each call to
`check_extended_derivatives()` checks the adaptive callbacks and the
derivatives with respect to one $\beta$. It numerically differentiates
the first output at the supplied random-effect points and again after
integration. For adaptive quadrature, each perturbation of $\beta$
requires a new mode and scale. Increase the order if the quadrature
error exceeds the tolerance.

``` r
trial <- list(start = beta0, positive_slope = c(-0.2, 0.1),
              negative_slope = c(0.1, -0.2))
check_rule <- function(adaptive) {
  vapply(X = trial, FUN = function(beta) {
    check_likelihood(beta = beta, y = y, X = X, Z = Z, Sigma = Sigma,
                     k = 20L, adaptive = adaptive)
  }, FUN.VALUE = logical(length = 1L))
}
timing <- system.time(expr = {
  checks <- cbind(fixed = check_rule(adaptive = FALSE),
                  adaptive = check_rule(adaptive = TRUE))
})
stopifnot(all(checks))
checks
```

    ##                fixed adaptive
    ## start           TRUE     TRUE
    ## positive_slope  TRUE     TRUE
    ## negative_slope  TRUE     TRUE

``` r
timing[["elapsed"]]
```

    ## [1] 1.011

Each row shows the results for one coefficient vector. The last number
gives the elapsed time in seconds for all six checks. If a check fails,
inspect `result.failures` in `check_likelihood()` for the derivative
order, component and both values. Use
`likelihood_outputs::value_gradient` for a model that supplies only the
value and gradient.

## Fit the intercept and slope

With `log_scale = TRUE`, the C++ function calls
`quadLik::log_likelihood()` after integration. It replaces the
likelihood and its derivatives in place. For two coefficients, entry 1
is the log-likelihood, entries 2 and 3 are the score and entries 4
through 7 are the Hessian in column-major order. Negate the result
because `nlminb()` minimizes its objective.

``` r
nll <- function(beta, derivatives) {
  -poisson_likelihood(beta = beta, y = y, X = X, Z = Z, Sigma = Sigma,
                      k = 20L, nested = FALSE, adaptive = TRUE,
                      derivatives = derivatives, log_scale = TRUE)
}
gradient <- function(beta) nll(beta = beta, derivatives = TRUE)[2:3]
fit <- stats::nlminb(
  start = beta0,
  objective = function(beta) nll(beta = beta, derivatives = FALSE),
  gradient = gradient,
  hessian = function(beta) matrix(data = nll(beta = beta, derivatives = TRUE)[4:7],
                                  nrow = 2L)
)
stopifnot(fit$convergence == 0L, max(abs(x = gradient(beta = fit$par))) < 1e-5)
fit[c("par", "iterations", "evaluations", "message")]
```

    ## $par
    ## intercept         x
    ## 0.5464128 1.6312915
    ##
    ## $iterations
    ## [1] 3
    ##
    ## $evaluations
    ## function gradient
    ##        4        4
    ##
    ## $message
    ## [1] "relative convergence (4)"

If you have a rule and a problem, use
`quadLik::log_likelihood(rule, problem, workspace, p)` to integrate and
transform the result in one call. Here `p` is the number of
coefficients. The adaptive callback `log_integrand()` evaluates the log
of the integrand at one point. The log-likelihood is the log of the
integral.

### Sum independent cluster contributions

Call `quadLik::add_log_likelihood()` once per cluster. Pass the **raw**
integral and its derivatives. The function converts them to the log
scale and adds them to `total`. Calling `log_likelihood()` first would
transform the same contribution twice.

Initialize `total` once. Use the same parameter order for every cluster.
For $p$ coefficients, the Poisson example returns either the likelihood
alone or all `1 + p + p * p` entries with the gradient and Hessian. If
your integrand returns the likelihood and gradient only,
`add_log_likelihood()` also accepts those `1 + p` entries.

For a nonempty collection of clusters, get the output size from the
first cluster.

``` cpp
const auto n_out = clusters.front().n_out();
std::vector<double> total(n_out, 0.);
for (const auto &cluster : clusters) {
  if (cluster.n_out() != n_out)
    throw std::invalid_argument("Inconsistent cluster output dimensions");
  auto raw = integrate_cluster(cluster, Sigma, k, nested, adaptive, workspace);
  quadLik::add_log_likelihood(total.data(), raw.data(), n_out, p);
}
```

## Compare runtime and error

Return to the starting coefficients `beta0` for the comparisons below.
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
  lambda <- exp(x = sweep(x = u %*% t(x = Z), MARGIN = 2L,
                          STATS = drop(x = X %*% beta0), FUN = "+"))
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
    ## 1 0.003905018   2.428613e-17 0.003903462 3.130707e-06       -0.4970456

The two million independent draws check the scale of the reference. The
Monte Carlo uncertainty exceeds the differences between the most
accurate rules. The plot therefore uses the refined tensor reference and
reports its discrepancy on refinement.

`microbenchmark` reports elapsed time per call. Each point shows the
median of ten calls. Timing includes the R call, covariance setup, grid
traversal, and mode finding for adaptive quadrature. For each
Genz–Keister level, the call that computes the error warms the cache
before timing. The timed calls include the cache lookup and reuse the
grid. Use the horizontal axis to compare accuracy at a given runtime.
Points at the reference discrepancy are unresolved.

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

<img src="quadLik/man/figures/README-speed-and-error-1.png" alt="Absolute Poisson likelihood error versus median runtime for fixed and adaptive tensor and Genz–Keister rules"  />

The plot uses selected levels. The signed sparse-grid error can rise on
refinement. On this cluster, adaptive Genz–Keister has absolute
likelihood error about $2.7 \times 10^{-8}$ at level 6 and
$6.9 \times 10^{-7}$ at level 8. A separate benchmark checks every level
from 1 through 16 against a finer tensor reference. At level 8 the
sparse rule uses 381 points. The tensor rule uses 512. Reusing the
sparse grid reduces runtime, but gives the same estimate. For absolute
error below $10^{-9}$, only the tensor rule met the target on this
fixture. See the [Poisson benchmark](quadLik/benchmark/README.md).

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
#include <quadLik.h>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::export(rng = false)]]
std::vector<double> logit_example(const arma::mat &eta, const arma::mat &Sigma,
                                  const arma::uvec &category, int k, bool nested) {
  quadLik::simple_mem_stack<double> mem;
  quadLik::mixed_mult_logit_term<true> term(eta, category);
  quadLik::gaussian::rescale_problem model(Sigma, term);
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
    ## 1       Tensor              6   7776       9.992947e-08  1901.401
    ## 2 Genz–Keister              7   2033       4.850810e-08   516.747

Both rules meet the gradient target. Genz–Keister visits 2,033 points
per call and tensor visits 7,776. At this accuracy, Genz–Keister was 3.7
times as fast in this run. The [five-model
benchmark](quadLik/benchmark/README.md) also compares other orders and
includes grid construction.

The plot follows both adaptive rules from 1 through 9 nodes per
dimension or sparse-grid levels. The dotted line marks the gradient
target. Each point is the median of 31 calls with a fresh mode fit and a
prepared rule. Errors below the discrepancy between the two reference
gradients are unresolved.

<img src="quadLik/man/figures/README-logit-speed-and-error-1.png" alt="Maximum absolute mixed-logit gradient error versus median runtime for adaptive tensor and Genz–Keister quadrature. A horizontal line marks the target of 1e-7."  />

## Use the pointer interface

Pass a rule specification to `quadLik::integrate()`. The function gets
the dimension from `problem.n_vars()`. Both forms accept an optional
final argument for the target batch size.

``` cpp
#include <quadLik.h>

using namespace quadLik::gaussian;
auto tensor = quadLik::integrate(hermite{15}, problem, workspace);
auto sparse = quadLik::integrate(genz_keister_cached{5}, problem, workspace);

// Write into a buffer with space for problem.n_out() doubles.
quadLik::integrate(out, genz_keister_cached{5}, problem, workspace, 64);
```

- `hermite{15}` uses 15 nodes per dimension.
- `genz_keister_cached{5}` requests a level-5 grid from the shared
  cache.

For an Armadillo result, call
`quadLik::gaussian::integrate_hermite(15, problem, workspace)`.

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
#include <quadLik.h>

using namespace quadLik::gaussian;
auto tensor = quadLik::integrate(hermite{15}, problem, workspace);
```

For repeated Genz–Keister integrations, use the shared cache. Calls with
the same dimension, level and batch size can share a grid even when the
problems have different modes and curvatures.

``` cpp
#include <quadLik.h>

auto shared = quadLik::integrate(quadLik::gaussian::genz_keister_cached{5},
                                 problem, workspace);
```

To manage the grid yourself, build it once and pass it to each call.

``` cpp
#include <quadLik.h>

auto grid = quadLik::gaussian::make_genz_keister_grid(problem.n_vars(), 8);
auto result = quadLik::integrate(grid, problem, workspace);
```

To hold a cached grid across several calls, acquire a handle with
`cached_genz_keister()`. Each worker keeps weak references to its two
most recent grids so that a cache hit can bypass the map mutex.

``` cpp
#include <quadLik.h>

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
#include <quadLik.h>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]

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

## Use the C++ headers in an R package

With `<quadLik.h>`, you can pass an R list to
`integrate_hermite_r_rule()`. If you include individual core headers,
include `<RcppArmadillo.h>` first.

Copy the C++ files you tried with `sourceCpp()` into the package’s `src`
directory. Keep the `Rcpp::export` attributes.

Add the following fields to `DESCRIPTION`. Merge the dependencies with
the package’s existing entries.

``` dcf
Imports: Rcpp
LinkingTo: quadLik, psqn, Rcpp, RcppArmadillo
```

Add the following line to `src/Makevars` and to `src/Makevars.win` if
you use that file. Keep any existing compiler flags and libraries.

``` make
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
export(poisson_likelihood)
export(check_poisson_derivatives)
export(check_likelihood)
export(second_moment)
```

If you use roxygen2, add the namespace directives and exports in roxygen
comments and regenerate `NAMESPACE`. Install the package to call the
exported functions from R.

## License and standalone C++ use

The [C++ core](quadLik/inst/include/quadLik/LICENSE) in
`inst/include/quadLik/` uses Apache License 2.0. The R package,
including the R API and the adapters in `inst/include/quadLikR/`, uses
GPL version 3 or later. Each dependency retains its own license.

For standalone C++, include `<quadLik/core.h>`. Install Armadillo and
BLAS. Set `PSQN_INCLUDE` to the `inst/include` directory of the psqn
0.3.2 source tree. Leave `PSQN_W_LAPACK` undefined. From the `quadLik`
directory in a repository checkout, compile and run the [standalone
example](quadLik/tools/standalone.cpp).

``` sh
g++ -std=c++17 -Iinst/include -I"$PSQN_INCLUDE" tools/standalone.cpp -larmadillo -lblas -o standalone
./standalone
```

## Choose the integration measure

For Rcpp, include `<quadLik.h>`. This GPL-licensed header includes
`<RcppArmadillo.h>` before the core and provides the R adapters.

Derive from `quadLik::integrand` or `quadLik::arma_integrand`. The
callback evaluates the function at the supplied points. The rule defines
the domain and the weights. Pass the rule to `quadLik::integrate()`.

For a Gaussian expectation, use a rule from `quadLik::gaussian`. That
namespace also provides covariance transformations and mode adaptation.
A downstream rule for another measure can define
`integrate_rule(out, rule, problem, workspace)` in its own C++ namespace
and use the same integrand.

Use `quadLik::integrands::likelihood_product` to multiply positive
likelihood factors. In each factor’s `eval()`, return the value first
and then its parameter derivatives. For two factors $f$ and $g$, the
product returns $fg$, $g\nabla f$ and $f\nabla g$, in that order. Add
the corresponding gradient entries for parameters that both factors use.

For a full parameter Hessian, each factor must return its value,
gradient and full column-major Hessian from `eval()`. Select the Hessian
layout explicitly. The product then includes the mixed derivatives
between factors. To estimate the covariance matrix `S`, pass the same
layout to `rescale_problem` and the product.

``` cpp
using namespace quadLik::gaussian;
constexpr auto layout = quadLik::likelihood_outputs::value_gradient_hessian;
quadLik::integrands::likelihood_product cluster({&first, &second}, layout);
rescale_problem model(S, cluster, layout);
auto result = quadLik::log_likelihood(hermite{order}, model, workspace,
                                      model.n_parameters());
```

The parameter order is the first factor, the second factor and then the
lower triangle of `S`, including the diagonal, in column order. Each
off-diagonal derivative accounts for both symmetric entries. For
gradients alone, use `quadLik::likelihood_outputs::value_gradient` in
both constructors and supply the value and gradient for each factor. For
known `S`, use `rescale_problem model(S, cluster)` and pass the number
of conditional parameters to `log_likelihood()`.

For shared coefficients, apply the chain rule to the combined gradient
and Hessian. The installed agent guide shows how to check these
derivatives.

For adaptation, `log_integrand_grad()` and `log_integrand_hess()` sum
the derivatives of the log factors with respect to the integration
variables.
