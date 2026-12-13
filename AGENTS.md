# Work on quadLik

Read [the package instructions](quadLik/AGENTS.md) before changing quadLik.
The [installed guide](quadLik/inst/AGENTS.md) helps users write likelihoods.

## Test the installed guide with a fresh agent

Run this regression when requested or when a change can affect the result.
Examples include changes to the guide, installation, public headers, quadrature,
covariance transformations, derivative checks or the vignette.

1. From the repository root, run `R CMD build quadLik`. Install the resulting
   tarball into a clean library with the package dependencies available.
   Verify that `system.file("AGENTS.md", package = "quadLik", mustWork = TRUE)`
   returns the installed guide. Check that the tarball excludes the developer
   instructions and `tools/check-agent.R`.
2. Start a new subagent with cleared context (`fork_turns="none"` in Codex).
   Use an empty working directory outside the checkout. Pass **only** the
   question below, with the installed package path and Rscript path substituted.
   Do not send the guide, hints, this checklist, earlier code or test results.
3. Review the returned code. From its directory, run
   `Rscript /path/to/ghq-cpp/quadLik/tools/check-agent.R` with the same library.
   Keep the implementation and test output outside the checkout.
4. If a check fails, improve the general installed guidance. Rebuild and repeat
   with a new agent. Record the results and any limitations in the PR.

### Question

> Using only the installed quadLik package at PACKAGE_PATH (Rscript is RSCRIPT_PATH),
> implement and test the following in a fresh temporary directory outside any
> checkout. Do not consult source checkouts or other solutions. Leave runnable
> files there and report the path and test results.
>
> Implement model.R defining fit_terms(clusters, beta, Sigma). Return a list
> with logLik (scalar), gradient (vector) and hessian (matrix) of the marginal
> log likelihood. Use analytic derivatives in the order beta followed by
> Sigma[lower.tri(x = Sigma, diag = TRUE)]. Each independent cluster is a list
> of y, X1, X2, Z1, Z2 with one design row per observation. Given u ~ N(0, Sigma)
> in dimension K, observations are independent. The probability of being positive
> is sigmoid(X1 beta + Z1 u). Otherwise y is zero. Positive observations are
> exponential with rate exp(X2 beta + Z2 u). Both predictors use the same beta
> and u. Sigma is unrestricted positive definite. Make it efficient for small
> clusters even when K or the number of coefficients is large. Demonstrate
> correctness and explain your dimension choices.

### Acceptance criteria

- Verify that the agent used the installed package. Require successful calls to
  `check_adaptive_derivatives()` and `check_extended_derivatives()`. Check the
  full likelihood Hessian, including covariance parameters, before and after
  integration. Inspect the results for several parameter vectors.
- Inspect the executed branches. For `2 m < K` and full row rank, expect
  integration over `Z u` with covariance `Z Sigma Z'` for stacked Z.
  Check the handling of dependent rows. An equivalent smaller basis is valid.
  Check that the agent differentiates in predictor space when X has fewer
  rows than columns. Verify both Jacobians and their mixed Hessian block.
- Require the independent script to pass. It compares all entries with a direct
  three-dimensional tensor sum and finite differences of its log likelihood.
  It includes a mixed cluster, a positive singleton, dependent rows and a
  zero singleton. It also exercises each reduction separately. Confirm
  convergence under rule refinement.
- Optionally, simulate repeated samples with enough independent clusters and
  design variation to identify all parameters. Start each fit at the truth.
  Report convergence, bias and Monte Carlo standard errors.
