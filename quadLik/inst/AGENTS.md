# Use quadLik for a Gaussian random effects model

Start with the Poisson example in `vignette(topic = "quadLik", package = "quadLik")`
if installed. Find the C++ interfaces under `system.file("include", package = "quadLik")`.
For `Rcpp::sourceCpp()`, use C++17 and these lines.

```cpp
// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
#include <quadLik.h>
```

## Plan each cluster before you integrate

1. Write the conditional log likelihood as a sum. Include each observation's
   support and normalization. Specify the link and the meaning of each parameter.
   Evaluate log probabilities directly. Omit terms that do not apply to an observation.
2. Combine all factors that share random effects **before** integration.
   Stack the rows of the fixed and random designs in the same predictor order.
   Write the predictors as `X beta + Z u`, where `u ~ N(0, Sigma)`.
3. Reduce the integration dimension when the number of predictor rows is
   smaller than `K = ncol(Z)`. For two predictors per observation, test
   `2 m < K`. Integrate over `v = Z u` with covariance `S = Z Sigma Z'`
   and identity random design. Check row rank first. If rows are dependent,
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
**integration variables**. The rule supplies the standard normal density.
Use `quadLik::gaussian::rescale_problem<> problem(S, cluster)` for covariance S.
Optionally wrap this in `adaptive_problem`. Keep the wrapped objects alive.
Pass the outer problem to `quadLik::integrate(rule, problem, workspace)` with
a `quadLik::simple_mem_stack<double>` per worker.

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

For integrated outputs L, D and Q, require a finite positive L.
Compute `log L`, `g = D / L`, and `H = Q / L - g g'`.
Map each cluster back to the original parameters before summing.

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
   Compare values, gradients and Hessians as you increase the rule order.
   Start with `quadLik::gaussian::hermite{order}` in small dimensions.
   A coarse signed sparse grid can give a nonpositive integral.
