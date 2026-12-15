# Approximate integrals with quadLik

Start with the quantity the user wants. Examples include moments, marginal
predictions, survival probabilities and likelihoods. For a Gaussian expectation,
the rule supplies the standard normal density. For other measures, see the
custom `integrate_rule` interface in `quadLik/quadrature.h`.

## Turn a mixed model into a likelihood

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

If you estimate both coefficients and a covariance matrix, the Hessian
also needs the mixed derivatives between them. For a full Hessian, include
the Gaussian density derivatives in your integrand as described under
“Differentiate a full covariance”. For a known covariance, use
`rescale_problem<>` and supply only the conditional model derivatives.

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
Return one row per node. For d local parameters, use `n_out() = 1 + d + d*d`.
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
**integration variables**. For a centered Gaussian with covariance S,
rescale first. Keep the wrapped objects alive. Give each worker a workspace.

```cpp
using namespace quadLik::gaussian;
quadLik::simple_mem_stack<double> workspace;
rescale_problem<> scaled(S, cluster);
adaptive_problem adapted(scaled, workspace);
auto result = quadLik::integrate(hermite{order}, adapted, workspace);
```

Pass `scaled` directly for fixed GHQ. Substitute `genz_keister_cached{5}`
for `hermite{order}` to try a level 5 sparse grid.

## Differentiate a full covariance

`rescale_problem<true>` supplies first covariance derivatives only.
For a joint Hessian, one option is to differentiate the Gaussian density.
Use a fixed reference covariance S0 equal to S at the evaluation point.
Rescale by S0. Add the Gaussian log density ratio to the conditional log
likelihood at v. For centered Gaussians, this term is

```text
log(phi(v; S) / phi(v; S0))
  = (log det S0 - log det S + v' (inverse(S0) - inverse(S)) v) / 2.
```

The ratio is one at S0.
Keep S0 fixed across parameter perturbations. Include the log ratio in
all callbacks. This makes covariance derivatives testable at fixed nodes.

Use one parameter per lower triangle entry in column order. For direction E,
put a one in that entry and its reflection (once on the diagonal).
Let `P = inverse(S)` and `a = P v`. For symmetric directions E and F,
the log density contributes

```text
s_E   = (a' E a - trace(P E)) / 2
H_EF  = trace(P F P E) / 2 - a' E P F a
```

The log ratio contributes `(inverse(S0) - P) v` to the node gradient
and `inverse(S0) - P` to the node Hessian. If the conditional model
does not depend on S, its mixed log curvature with S is zero.
The outer product above still contributes mixed likelihood derivatives.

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

For `S = B Sigma B'`, column E of the covariance Jacobian is
`vech(B E B')`. Here B is Z for the full row rank reduction.
Combine this Jacobian with X for eta in a block diagonal matrix J.
Use identity blocks for unchanged parameters. Return `J' g` and `J' H J`.
A nonlinear map such as a log Cholesky parameterization also needs
the second derivatives of the map.

## Run both derivative checks before fitting

1. Call `quadLik::gaussian::check_adaptive_derivatives(problem, points, workspace)`
   on the rescaled problem at zero and nonzero standardized points.
2. Call `quadLik::gaussian::check_extended_derivatives(make_problem, integrate_at,
   likelihood_outputs::value_gradient_hessian, theta, points, workspace)`
   in the Gaussian namespace. Include the covariance parameters in theta.
   Return a fresh integrand from `make_problem(theta)`. Use points in its
   own coordinates. Accept the base class in `integrate_at`, even when the
   factory returns a derived class. For example, if the factory returns
   the unscaled cluster with the log ratio, use

   ```cpp
   using namespace quadLik::gaussian;
   auto integrate_at = [&](const quadLik::integrand &cluster) {
     rescale_problem<> scaled(S0, cluster);
     return quadLik::integrate(hermite{order}, scaled, workspace);
   };
   ```

   For adaptive rules, rebuild the adaptation inside this lambda on each call.
3. Require both `.passed()` results. Inspect `.failures` for the source, order,
   point, component and values. Test several parameters with positive definite,
   correlated covariances. Keep perturbations inside the positive definite cone.
4. Check the final log likelihood derivatives independently with finite differences
   in the original coordinates. Exercise both dimension choices and mixed blocks.
   Compare values, gradients and Hessians as you refine the rule.

## Optional simulation check for a fitted model

Simulate many independent clusters from known parameters. Use enough
observations and design variation to identify all parameters. Start each
fit at the true values. Repeat with new samples. Report convergence counts,
mean estimates, bias and Monte Carlo standard errors. Check the fits with
a finer rule to distinguish quadrature error from sampling variation.
