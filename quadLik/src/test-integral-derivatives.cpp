#include <quadLik/gaussian/extended-derivative-check.h>
#include <quadLik/gaussian/genz-keister.h>
#include <quadLik/gaussian/transform.h>
#include <testthat.h>

namespace {
using namespace quadLik;

// Two parameters and one random effect. Both the mode and scale depend on theta.
struct exponential_term final : quadrature_problem {
  double const &a, &b;
  bool hessian, corrupt;
  exponential_term(std::vector<double> const &theta, bool hessian, bool corrupt)
    : a(theta.at(0)), b(theta.at(1)), hessian(hessian), corrupt(corrupt) {}

  size_t n_vars() const override { return 1; }
  size_t n_out() const override { return hessian ? 7 : 3; }

  double log_integrand(double const *x, simple_mem_stack<double> &) const override {
    return a * x[0] + b * x[0] * x[0];
  }
  double log_integrand_grad(double const *x, double *g,
                            simple_mem_stack<double> &mem) const override {
    g[0] = a + 2 * b * x[0];
    return log_integrand(x, mem);
  }
  void log_integrand_hess(double const *, double *h, simple_mem_stack<double> &) const override {
    h[0] = 2 * b + (corrupt ? .2 : 0);
  }
  void eval(double const *x, size_t n, double *out, simple_mem_stack<double> &mem) const override {
    for(size_t i = 0; i < n; ++i){
      double const v = out[i] = std::exp(log_integrand(x + i, mem));
      double const x2 = x[i] * x[i];
      out[n + i] = v * x[i];
      out[2*n + i] = v * x2 + (corrupt ? .2 : 0);
      if(hessian){
        out[3*n + i] = v * x2;
        out[4*n + i] = out[5*n + i] = v * x2 * x[i];
        out[6*n + i] = v * x2 * x2 + (corrupt ? .2 : 0);
      }
    }
  }
};
}

context("Integrated likelihood derivatives") {
  using namespace quadLik;
  using layout = gaussian::likelihood_outputs;
  using source = gaussian::derivative_check_reference;

  test_that("the extended check covers each layout, parameter point and rule") {
    auto const grid = gaussian::genz_keister(1, 16);
    std::vector<std::vector<double>> const theta{{-.3, -.07}, {.4, -.1}}, points{{-.4}, {.7}};
    simple_mem_stack<double> mem;
    for(bool adaptive : {false, true}){
      auto integrate_at = [&](quadrature_problem const &term){
        if(adaptive){
          gaussian::adaptive_problem adapted(term, mem);
          return integrate(grid, adapted, mem);
        }
        return integrate(grid, term, mem);
      };
      for(bool hessian : {false, true}){
        auto outputs = hessian ? layout::value_gradient_hessian : layout::value_gradient;
        bool corrupt = false;
        auto make_problem = [&](std::vector<double> const &x){
          return exponential_term(x, hessian, corrupt && x[0] > 0);
        };
        auto check = [&]{ return gaussian::check_extended_derivatives(
          make_problem, integrate_at, outputs, theta, points, mem); };
        expect_true(check().passed());
        corrupt = true;
        auto result = check();
        expect_true(!result.passed());
        expect_true(result.by_parameter.at(0).passed());
        auto const &failed = result.by_parameter.at(1).failures;
        auto detected = [&](source s, unsigned order, size_t point, size_t component){
          return std::any_of(failed.begin(), failed.end(), [&](auto const &f){
            return f.source == s && f.order == order && f.point_index == point && f.component == component;
          });
        };
        expect_true(detected(source::preceding_derivative, 2, 0, 0));
        expect_true(detected(source::parameter_integrand, 1, 1, 1));
        expect_true(detected(source::integral, 1, 0, 1));
        if(hessian){
          expect_true(detected(source::parameter_integrand, 2, 1, 3));
          expect_true(detected(source::integral, 2, 0, 3));
        }
      }
    }
  }

  test_that("the checker rejects missing blocks and malformed parameter points") {
    simple_mem_stack<double> mem;
    auto make_problem = [](std::vector<double> const &x){ return exponential_term(x, false, false); };
    auto grid = gaussian::genz_keister(1, 16);
    auto integrate_at = [&](quadrature_problem const &term){ return integrate(grid, term, mem); };
    auto check = [&](layout outputs, std::vector<std::vector<double>> const &points){
      return gaussian::check_extended_derivatives(make_problem, integrate_at, outputs, points, {{0.}}, mem);
    };
    CATCH_REQUIRE_THROWS_AS(check(layout::value_gradient_hessian, {{.1, -.2}}), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(check(static_cast<layout>(99), {{.1, -.2}}), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(check(layout::value_gradient, {}), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(check(layout::value_gradient, {{.1, -.2}, {.1}}), std::invalid_argument);
  }
}
