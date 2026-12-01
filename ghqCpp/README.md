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

## Use the C++ headers in an R package

Add the following fields to the `DESCRIPTION` file.

```dcf
Imports: Rcpp
LinkingTo: ghqCpp, psqn, Rcpp, RcppArmadillo
SystemRequirements: C++17
```

Add the following lines to `src/Makevars` and to `src/Makevars.win` if
you use that file.

```make
CXX_STD = CXX17
PKG_CPPFLAGS = -DUSE_FC_LEN_T
PKG_LIBS = $(LAPACK_LIBS) $(BLAS_LIBS) $(FLIBS)
```

Give `ghq_data` the nodes and weights for the weight function
$\exp(-x^2)$. Keep the arrays alive while you use the rule. The `ghq()`
function scales the rule for a standard normal distribution and uses the
same rule for each dimension.

To integrate $x^2$, put this code in `src/second-moment.cpp`. The
callback receives a column-major matrix with one row per point and one
column per variable. Write one column of outputs per quantity you want
to integrate.

``` cpp
#include <ghqCpp/ghq.h>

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

// [[Rcpp::export]]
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

Add these lines to `NAMESPACE`. Replace `yourPackage` with the package
name in `DESCRIPTION`.

``` r
useDynLib(yourPackage, .registration = TRUE)
importFrom(Rcpp, sourceCpp)
export(second_moment)
```

Generate the bindings for your package with `Rcpp::compileAttributes()`.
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
