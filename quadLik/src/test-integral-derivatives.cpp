#include <RcppArmadillo.h>
#include <quadLik/likelihood.h>
#include <quadLik/gaussian/extended-derivative-check.h>
#include <quadLik/gaussian/genz-keister.h>
#include <quadLik/gaussian/transform.h>
#include <testthat.h>

namespace {
using namespace quadLik;

// One random effect. Use the first p terms of a*x + b*x^2 + c.
// The linear and quadratic terms change the adaptive mode and scale.
struct exponential_term final : integrand {
  std::vector<double> const &theta;
  size_t const p;
  bool corrupt_integral = false;
  bool hessian, corrupt;
  exponential_term(std::vector<double> const &theta, bool hessian, bool corrupt)
    : theta(theta), p(theta.size()), hessian(hessian), corrupt(corrupt) {
    if(p == 0 || p > 3)
      throw std::invalid_argument("the test model needs one to three parameters");
  }

  size_t n_vars() const override { return 1; }
  size_t n_out() const override { return 1 + p + (hessian ? p*p : 0); }

  double log_integrand(double const *x, simple_mem_stack<double> &) const override {
    return theta[0] * x[0] + (p > 1 ? theta[1] * x[0] * x[0] : 0.)
      + (p > 2 ? theta[2] : 0.);
  }
  double log_integrand_grad(double const *x, double *g,
                            simple_mem_stack<double> &mem) const override {
    g[0] = theta[0] + (p > 1 ? 2 * theta[1] * x[0] : 0.);
    return log_integrand(x, mem);
  }
  void log_integrand_hess(double const *, double *h, simple_mem_stack<double> &) const override {
    h[0] = (p > 1 ? 2 * theta[1] : 0.) + (corrupt ? .2 : 0);
  }
  void eval(double const *x, size_t n, double *out, simple_mem_stack<double> &mem) const override {
    for(size_t i = 0; i < n; ++i){
      double const v = out[i] = std::exp(log_integrand(x + i, mem));
      double const basis[]{x[i], x[i] * x[i], 1.};
      for(size_t j = 0; j < p; ++j){
        out[(1 + j)*n + i] = v * basis[j];
        if(hessian)
          for(size_t k = 0; k < p; ++k)
            out[(1 + p + k + j*p)*n + i] = v * basis[k] * basis[j];
      }
      if(corrupt){
        out[p*n + i] += .2;
        if(hessian)
          out[(p + p*p)*n + i] += .2;
      }
    }
  }

  void post_process(double *out, simple_mem_stack<double> &) const override {
    if(hessian && corrupt_integral)
      out[1 + p + (p - 1)*p] += .2; // First row, last Hessian column.
  }
};
}

context("Integrated likelihood derivatives") {
  using namespace quadLik;
  using layout = gaussian::likelihood_outputs;
  using source = gaussian::derivative_check_reference;

  test_that("the log of the integral includes variation across quadrature points") {
    // For X ~ N(0, 1), log E[exp(t X)] = t^2 / 2, whereas E[t X] = 0.
    simple_mem_stack<double> mem;
    auto const grid = gaussian::make_genz_keister_grid(1, 16);
    std::vector<double> const theta{.4};
    exponential_term term(theta, true, false);
    auto check = [&](integrand const &problem){
      auto const result = quadLik::log_likelihood(grid, problem, mem, 1);
      expect_true(std::abs(result[0] - .08) < 1e-12);
      expect_true(std::abs(result[1] - .4) < 1e-12);
      expect_true(std::abs(result[2] - 1.) < 1e-12);
    };
    check(term);
    gaussian::adaptive_problem adapted(term, mem);
    check(adapted);
  }

  test_that("the extended check covers each layout, parameter point and rule") {
    auto const grid = gaussian::make_genz_keister_grid(1, 16);
    std::vector<std::vector<double>> const points{{-.4}, {.7}};
    simple_mem_stack<double> mem;
    for(bool adaptive : {false, true}){
      auto integrate_at = [&](integrand const &term){
        if(adaptive){
          gaussian::adaptive_problem adapted(term, mem);
          return integrate(grid, adapted, mem);
        }
        return integrate(grid, term, mem);
      };
      for(bool hessian : {false, true}){
        auto outputs = hessian ? layout::value_gradient_hessian : layout::value_gradient;
        for(size_t p : {1, 2, 3}){
          std::vector<double> first{-.3, -.07, .12}, second{.4, -.1, -.08};
          first.resize(p);
          second.resize(p);
          bool corrupt = false;
          auto make_problem = [&](std::vector<double> const &x){
            return exponential_term(x, hessian, corrupt && x[0] > 0);
          };
          auto check = [&](std::vector<double> const &theta){
            return gaussian::check_extended_derivatives(
              make_problem, integrate_at, outputs, theta, points, mem);
          };
          expect_true(check(first).passed());
          expect_true(check(second).passed());
          corrupt = true;
          expect_true(check(first).passed());
          auto const failed = check(second).failures;
          auto detected = [&](source s, unsigned order, size_t point, size_t component){
            return std::any_of(failed.begin(), failed.end(), [&](auto const &f){
              return f.source == s && f.order == order && f.point_index == point && f.component == component;
            });
          };
          expect_true(detected(source::preceding_derivative, 2, 0, 0));
          expect_true(detected(source::parameter_integrand, 1, 1, p - 1));
          expect_true(detected(source::integral, 1, 0, p - 1));
          if(hessian){
            expect_true(detected(source::parameter_integrand, 2, 1, p*p - 1));
            expect_true(detected(source::integral, 2, 0, p*p - 1));
          }
        }
      }
    }
  }

  test_that("only the integrated check detects a mixed derivative corrupted after summation") {
    simple_mem_stack<double> mem;
    auto const grid = gaussian::make_genz_keister_grid(1, 16);
    auto make_problem = [](std::vector<double> const &theta){
      exponential_term term(theta, true, false);
      term.corrupt_integral = true;
      return term;
    };
    auto integrate_at = [&](integrand const &term){ return integrate(grid, term, mem); };
    auto const result = gaussian::check_extended_derivatives(
      make_problem, integrate_at, layout::value_gradient_hessian,
      {.4, -.1, -.08}, {{-.4}, {.7}}, mem);
    auto const &failures = result.failures;
    expect_true(failures.size() == 1);
    expect_true(failures.at(0).source == source::integral);
    expect_true(failures.at(0).order == 2);
    expect_true(failures.at(0).component == 6);
  }

  test_that("the checker rejects missing blocks and invalid parameters") {
    simple_mem_stack<double> mem;
    auto make_problem = [](std::vector<double> const &x){ return exponential_term(x, false, false); };
    auto grid = gaussian::make_genz_keister_grid(1, 16);
    auto integrate_at = [&](integrand const &term){ return integrate(grid, term, mem); };
    auto check = [&](layout outputs, std::vector<double> const &theta){
      return gaussian::check_extended_derivatives(make_problem, integrate_at, outputs, theta, {{0.}}, mem);
    };
    CATCH_REQUIRE_THROWS_AS(check(layout::value_gradient_hessian, {.1, -.2}), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(check(static_cast<layout>(99), {.1, -.2}), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(check(layout::value_gradient, {}), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(check(layout::value_gradient, {.1, std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
  }
}
