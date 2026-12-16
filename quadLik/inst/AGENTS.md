# Approximate integrals with quadLik

Start with the quantity the user wants. Examples include moments, marginal
predictions, survival probabilities and likelihoods. For a Gaussian expectation,
the rule supplies the standard normal density. For other measures, see the
custom `integrate_rule` interface in `quadLik/quadrature.h`.

## Turn a mixed model into a likelihood

The exported R models are examples. If their design matrices or parameter
constraints do not match the user's model, implement the conditional
likelihood in C++. You can still use quadLik for mode finding, adaptive
quadrature and covariance derivatives.

When a user describes a model and asks for a likelihood approximation,
give them a runnable function and an example. For estimation, return the
marginal log likelihood, analytic gradient and full Hessian for all unknown
parameters, including covariance entries. Document the input shapes and
parameter order. Let the caller change the quadrature order for checks.
Run both derivative checks below. Keep the checks outside the fitting loop.

For model fitting and repeated predictions, use C++ by default. Put the
model and its Rcpp wrapper in one file, such as `model.cpp`. Compile it
once with `Rcpp::sourceCpp(file = "model.cpp")` before starting the
optimizer or prediction loop. Keep the data and optimizer in R.

For marginal predictions, have `eval()` return the conditional prediction
at each supplied random effect vector. Integrate over the random effects
and return one expectation per requested prediction on its original scale.

For maximum likelihood, call the compiled function once per trial parameter
vector and loop over the clusters in C++. Have `eval()` return the conditional
likelihood of a cluster and its parameter derivatives at each supplied
random effect vector. quadLik integrates these quantities together.
Use `quadLik::log_likelihood()` to convert the integrated results to the
log scale before summing over independent clusters.

If you estimate both coefficients and a covariance matrix, wrap the
conditional model in `rescale_problem(S, cluster, layout)`. It adds derivatives for
the unique covariance entries, including the mixed second derivatives
with the coefficients when you request a Hessian. For a known covariance,
omit the layout and use `rescale_problem(S, cluster)`.

For a one-off fixed GHQ calculation in R, `quadLik::hermite_rule()` gives
you standard normal nodes and weights. You evaluate your function at
those nodes and take the weighted sum yourself.

## Find the interface

Read the worked examples in the installed Markdown file. It includes
the R and C++ code and the results for the second moment and Poisson examples.

```r
system.file("quadLik.md", package = "quadLik", mustWork = TRUE)
```

For plots, open `vignette(topic = "quadLik", package = "quadLik")`.
Find the C++ interfaces under `system.file("include", package = "quadLik")`.
For `Rcpp::sourceCpp()`, use C++17 and these lines.

```cpp
// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
#include <quadLik.h>
```

## Choose the rule and whether to adapt it

For fixed quadrature, implement `n_vars()`, `n_out()` and `eval()`.
Use one output per quantity. For example, integrate x and its square together
to estimate a mean and variance. Signed outputs are valid.

- In low dimensions, try tensor Gauss-Hermite quadrature (GHQ) with
  `quadLik::gaussian::hermite{order}`. It uses `order^dimension` nodes.
- For likelihoods, start with **adaptive GHQ**.
  Centering and scaling the nodes around the mode often reduces the order
  needed for a given accuracy. Include the cost of adaptation in timings.
- If four or more dimensions remain after reduction, benchmark adaptive
  Genz-Keister against adaptive tensor GHQ early. Compare representative
  clusters and parameter values at the same accuracy for each output.
  Use `genz_keister{level}` for a single call or `genz_keister_cached{level}`
  for repeated calls in `quadLik::gaussian`. Warm the cache before timing
  repeated calls. Levels range from 1 to 16.
  You can adapt either grid. Signed weights can give nonpositive likelihoods.

Compare rules at the same accuracy. Refine the order or level until each
requested output stabilizes. For a sign-changing integrand, use a fixed rule
unless a smooth positive component can guide adaptation.

## Plan each cluster before you integrate

1. Write the conditional log likelihood as a sum. Include each observation's
   support and normalization. Specify the link and the meaning of each parameter.
   Evaluate log probabilities directly. Omit terms that do not apply to an observation.
2. Combine all factors that share random effects **before** integration.
   Stack the rows of the fixed and random designs in the same predictor order.
   Write the predictors as `X beta + Z u`, where `u ~ N(0, Sigma)`.
3. Count the active predictor rows q. For m observations, a binary mixed
   logit has `q = m`, so reduce when `m < K`. Two predictors per observation
   give at most `2 m` rows.
   Drop rows for terms that do not enter the likelihood.
   For K random effects, use `q < K` to decide when to integrate over
   `v = Z u` with covariance `S = Z Sigma Z'` and identity random design.
   Check row rank first. If rows are dependent,
   use a full row rank basis B with `Z = A B`. Integrate with design A and
   `S = B Sigma B'`. Alternatively, keep the original coordinates.
   Never add jitter to change the model. Skip integration if Z is zero.
4. Independently, if X has fewer rows than columns, differentiate with respect
   to `eta = X beta` with identity fixed design. Otherwise use beta directly.
   Make both decisions per cluster. Save the linear maps for the derivatives.

## Return likelihood derivatives at each node

Use `quadLik::arma_integrand`. In `eval()`, each row of points is one node.
Return one row per node. For p conditional parameters, use
`n_out() = 1 + p + p*p`. Exclude the covariance entries here.
Let f be the positive integrand, s the parameter gradient of log f, and H
its parameter Hessian. Return these columns in order.

```text
f,  f s,  vec(f (H + s s'))
```

Use the full Hessian in column-major order, including both mixed blocks.
For stability, subtract a fixed log scale per cluster and restore it after
taking the log. Hold the scale fixed during differentiation.

Implement `log_integrand`, `log_integrand_grad` (value and gradient), and
`log_integrand_hess` for adaptation. These derivatives are with respect to the
**integration variables**. Keep the conditional model and its inputs alive
until integration finishes. Give each worker a separate workspace.

## Combine conditional factors

If the conditional model already returns the full likelihood and its
derivatives, use it directly as `cluster`. For separate factors, each
must return the raw layout above from `eval()`. No factor should need
`post_process()` to produce the derivatives.

```cpp
constexpr auto layout = quadLik::likelihood_outputs::value_gradient_hessian;
quadLik::integrands::likelihood_product cluster({&first, &second}, layout);
```

This forms the product and all mixed Hessian blocks at each node.
The parameters of `first` precede those of `second`. For a shared coefficient,
keep both copies and map them to the same parameter with the Jacobian below.
Omitting the layout selects the original gradient-only product.

## Differentiate a full covariance

Supply only the conditional model derivatives. Use `rescale_problem`
once per cluster to apply the covariance S and add its derivatives.
This wrapper already takes standard normal nodes. Do not add a Gaussian
density, a density ratio or a second covariance transformation.

```cpp
using namespace quadLik::gaussian;
quadLik::simple_mem_stack<double> workspace;
rescale_problem model(S, cluster,
  quadLik::likelihood_outputs::value_gradient_hessian);
adaptive_problem adapted(model, workspace);
auto result = quadLik::integrate(hermite{order}, adapted, workspace);
quadLik::log_likelihood(result.data(), result.size(), model.n_parameters());
```

For fixed GHQ, pass `model` directly. For a sparse grid, substitute
`genz_keister_cached{level}` for `hermite{order}`. If S is known and you
only need the conditional parameters, use `rescale_problem model(S, cluster)`
and pass the conditional parameter count to `log_likelihood()`.

For K random effects, `model.n_parameters()` returns d = p + K(K+1)/2.
The first p parameters are the conditional parameters. Next come
`S[lower.tri(x = S, diag = TRUE)]` in column order. For K = 2 these are
S11, S21 and S22. The S21 derivative already accounts for both symmetric
entries. The full d by d Hessian includes both mixed blocks.

For gradients alone, return the value and p derivatives from `eval()` and
select `quadLik::likelihood_outputs::value_gradient`. Use the same layout
for all factors. The wrapper assumes the conditional likelihood has no
additional direct dependence on S. If it does, expose that dependence
as conditional parameters and apply the chain rule.

## Transform the integrated result

Use the C++ helpers in `quadLik/likelihood.h` after integration. They check
the likelihood and handle numerical extremes in the Hessian. Supply the
number d of local parameters, including the unique covariance entries.

- For the raw vector from `integrate()`, call
  `quadLik::log_likelihood(result.data(), result.size(), d)` once, in place.
  Alternatively, use `quadLik::log_likelihood(rule, problem, workspace, d)`
  to integrate and transform in one call.
- For independent clusters in the same parameter coordinates, initialize a
  separate vector `total` to zero. Call
  `quadLik::add_log_likelihood(total.data(), raw.data(), raw.size(), d)`
  for each **raw** integral. This helper transforms and adds in one step.
- When the cluster uses local coordinates, transform with `log_likelihood()`
  first. Map its derivatives back as shown below. Then sum the mapped results.

For integrated outputs L, D and Q, the transform gives `log L`,
`g = D / L` and `H = Q / L - g g'`. Restore any fixed log scale once per
cluster. Keep `integrate_at` in the derivative check on the raw likelihood scale.

For `S = B Sigma B'`, form one Jacobian column per unique entry of Sigma.
Set E to zero except for a one at that entry and its reflection. Set a
diagonal entry only once. The column is the lower triangle of `B E B'`
in column order. Here B is Z for the full row rank reduction.
Combine this Jacobian with X for eta in a block diagonal matrix J.
Use identity blocks for unchanged parameters. Return `J' g` and `J' H J`.
A nonlinear map such as a log Cholesky parameterization also needs
the second derivatives of the map.

## Run both derivative checks before fitting

Check several parameter vectors with correlated positive definite covariances.
Use zero and nonzero standardized points. Keep perturbations inside the
positive definite cone. Run these checks outside the fitting loop.

Use the four-argument constructor for finite differences. Set S to the
covariance at the parameter vector you want to check. Build T from each
trial vector the checker supplies. For example, when checking a variance
of 0.4, S stays at 0.4 while T takes values such as 0.4 + h and 0.4 - h.

In `rescale_problem(T, inner, layout, S)`, S maps a standardized node
to the same random effect at every trial. The wrapper multiplies the
conditional likelihood there by the ratio of the Gaussian densities
under T and S. This checks the covariance derivatives without moving the
random effect. When T equals S, the ratio is one. For ordinary fitting,
use the three-argument constructor with the current covariance.

`rescale_problem` borrows the conditional model. Keep both in the same
object during a check. Return that object directly from the factory.
C++17 constructs it in place. Disable copying so the reference stays
valid. The conversion operator gives the checker access to the model.

```cpp
using namespace quadLik::gaussian;
constexpr auto layout = quadLik::likelihood_outputs::value_gradient_hessian;
struct Trial {
  Cluster inner;
  rescale_problem model;

  // Adapt the Cluster constructor to your data and copy the coefficients.
  Trial(const arma::vec& beta, const decltype(data)& input,
        const arma::mat& T, const arma::mat& S)
    : inner(beta, input), model(T, inner, layout, S) {}
  Trial(const Trial&) = delete;
  operator const quadLik::integrand&() const { return model; }
};
auto make_problem = [&](const std::vector<double>& x) {
  arma::mat T = S;
  std::size_t k = p;
  for (std::size_t j = 0; j < T.n_cols; ++j)
    for (std::size_t i = j; i < T.n_rows; ++i)
      T(i,j) = T(j,i) = x.at(k++);
  return Trial(arma::vec(x.data(), p), data, T, S);
};
auto integrate_at = [&](const quadLik::integrand& problem) {
  adaptive_problem adapted(problem, workspace);
  return quadLik::integrate(hermite{order}, adapted, workspace);
};
auto model = make_problem(theta);
auto mode = check_adaptive_derivatives(model, points, workspace);
auto joint = check_extended_derivatives(make_problem, integrate_at, layout,
                                        theta, points, workspace);
```

Require both `mode.passed()` and `joint.passed()`. Inspect `.failures` for the
source, order, point, component and values. For fixed quadrature, integrate
`problem` directly. Always return raw integrals from `integrate_at`.
For a product, keep the individual factors alive as well as the product.

Check the final log likelihood derivatives independently with finite differences
in the original coordinates. Exercise both dimension choices and mixed blocks.
Compare values, gradients and Hessians as you refine the rule.

## Optional simulation check for a fitted model

Simulate many independent clusters from known parameters. Use enough
observations and design variation to identify all parameters. Start each
fit at the true values. Repeat with new samples. Report convergence counts,
mean estimates, bias and Monte Carlo standard errors. Check the fits with
a finer rule to distinguish quadrature error from sampling variation.
