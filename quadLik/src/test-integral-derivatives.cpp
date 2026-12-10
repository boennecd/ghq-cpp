#include <quadLik/integral-derivative-check.h>
#include <quadLik/gaussian/genz-keister.h>
#include <quadLik/gaussian/transform.h>
#include <testthat.h>

namespace {
using namespace quadLik;

// Two parameters and one random effect. Both the mode and scale depend on theta.
struct exponential_term final : quadrature_problem {
  double a, b;
  bool derivatives;
  exponential_term(std::vector<double> const &theta, bool derivatives)
    : a(theta.at(0)), b(theta.at(1)), derivatives(derivatives) {}

  size_t n_vars() const override { return 1; }
  size_t n_out() const override { return derivatives ? 7 : 1; }

  double log_integrand(double const *x, simple_mem_stack<double> &) const override {
    return a * x[0] + b * x[0] * x[0];
  }
  double log_integrand_grad(double const *x, double *g,
                            simple_mem_stack<double> &mem) const override {
    g[0] = a + 2 * b * x[0];
    return log_integrand(x, mem);
  }
  void log_integrand_hess(double const *, double *h, simple_mem_stack<double> &) const override {
    h[0] = 2 * b;
  }
  void eval(double const *x, size_t n, double *out, simple_mem_stack<double> &mem) const override {
    for(size_t i = 0; i < n; ++i){
      double const v = out[i] = std::exp(log_integrand(x + i, mem));
      if(derivatives){
        double const x2 = x[i] * x[i];
        out[n + i] = v * x[i];
        out[2*n + i] = out[3*n + i] = v * x2;
        out[4*n + i] = out[5*n + i] = v * x2 * x[i];
        out[6*n + i] = v * x2 * x2;
      }
    }
  }
};
}

context("Integrated likelihood derivatives") {
  using namespace quadLik;
  using layout = integral_outputs;

  test_that("the integrated parameter blocks agree with the scalar integral") {
    auto const grid = gaussian::genz_keister(1, 16);
    std::vector<double> const theta{.4, -.1};
    simple_mem_stack<double> mem;
    for(bool adaptive : {false, true}){
      auto evaluate = [&](std::vector<double> const &x, bool derivatives){
        exponential_term term(x, derivatives);
        if(adaptive){
          gaussian::adaptive_problem adapted(term, mem);
          return integrate(grid, adapted, mem);
        }
        return integrate(grid, term, mem);
      };
      auto value_at = [&](std::vector<double> const &x){ return evaluate(x, false)[0]; };
      auto full = evaluate(theta, true);
      double const precision = 1 - 2 * theta[1];
      double const exact = std::exp(theta[0]*theta[0] / (2 * precision)) / std::sqrt(precision);
      expect_true(std::abs(full[0] - exact) < 1e-10);
      expect_true(check_integral_derivatives(theta, value_at, full, layout::value_gradient_hessian).passed());
      expect_true(check_integral_derivatives(theta, value_at, {full[0]}, layout::value).passed());
      expect_true(check_integral_derivatives(theta, value_at, {full[0], full[1], full[2]},
                                             layout::value_gradient).passed());
      std::vector<double> hessian{full[0], full[3], full[4], full[5], full[6]};
      expect_true(check_integral_derivatives(theta, value_at, hessian, layout::value_hessian).passed());

      full[0] += .2;
      full[2] += .2;
      full[4] -= .2;
      auto const result = check_integral_derivatives(theta, value_at, full, layout::value_gradient_hessian);
      expect_true(result.failures.size() == 3);
      for(unsigned i = 0; i < 3; ++i){
        expect_true(result.failures.at(i).order == i);
        expect_true(result.failures.at(i).component == (i == 0 ? 0 : 1));
      }
    }
  }

  test_that("malformed layouts and nonfinite integrated outputs cannot pass") {
    auto scalar = [](std::vector<double> const &x){ return x[0] * x[0]; };
    CATCH_REQUIRE_THROWS_AS(
      check_integral_derivatives({1.}, scalar, {1., 2.}, layout::value_gradient_hessian),
      std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(
      check_integral_derivatives({1.}, scalar, {1.}, static_cast<layout>(99)),
      std::invalid_argument);
    auto const result = check_integral_derivatives({1.}, scalar,
      {1., std::numeric_limits<double>::quiet_NaN()}, layout::value_gradient);
    expect_true(result.failures.size() == 1);
    expect_true(result.failures.at(0).order == 1);
  }
}
