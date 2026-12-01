#include <ghqCpp/derivative-check.h>
#include <testthat.h>

using namespace ghqCpp;

namespace {

struct check_problem : ghq_problem {
  bool wrong_value = false;
  bool wrong_slope = false;
  bool wrong_gradient = false;
  bool wrong_hessian = false;

  size_t n_vars() const override { return 2; }
  size_t n_out() const override { return 2; }

  double log_integrand(double const *x, simple_mem_stack<double> &) const override {
    return x[0] * x[0] * x[1] - x[1] * x[1];
  }

  void eval(double const *x, size_t n, double *out,
            simple_mem_stack<double> &mem) const override {
    for(size_t i = 0; i < n; ++i){
      double const point[]{x[i], x[i + n]};
      out[i] = 1;
      out[i + n] = std::exp(log_integrand(point, mem) + (wrong_slope ? point[0] : 0)) *
        (wrong_value ? 2 : 1);
    }
  }

  double log_integrand_grad(double const *x, double *out,
                            simple_mem_stack<double> &mem) const override {
    out[0] = 2 * x[0] * x[1] + (wrong_gradient ? 1 : 0);
    out[1] = x[0] * x[0] - 2 * x[1];
    return log_integrand(x, mem);
  }

  void log_integrand_hess(double const *x, double *out,
                          simple_mem_stack<double> &) const override {
    out[0] = 2 * x[1];
    out[1] = out[2] = 2 * x[0];
    out[3] = wrong_hessian ? -3 : -2;
  }
};

} // namespace

context("Numerical derivative checks") {
  test_that("Richardson extrapolation gives an accurate column-major Jacobian") {
    auto const jac = numerical_jacobian(
      {0.4, -0.7}, 3, [](double const *x, double *out){
        out[0] = std::sin(x[0]);
        out[1] = x[0] * x[1];
        out[2] = std::exp(x[1]);
      }, 0.1);
    double const expected[]{std::cos(.4), -.7, 0, 0, .4, std::exp(-.7)};
    for(size_t i = 0; i < jac.size(); ++i)
      expect_true(std::abs(jac[i] - expected[i]) < 1e-8);
  }

  test_that("a rounded perturbation preserves the last usable estimate") {
    auto const jac = numerical_jacobian(
      {1.}, 1, [](double const *x, double *out){ out[0] = x[0]; }, .001, 50);
    expect_true(std::abs(jac.at(0) - 1.) < 1e-8);
  }

  test_that("consistent adaptive callbacks pass through third order") {
    check_problem problem;
    simple_mem_stack<double> mem;
    derivative_evaluator const third = [](double const *, double *out){
      std::fill_n(out, 8, 0.);
      out[1] = out[2] = out[4] = -2;
    };
    expect_true(check_adaptive_ghq(problem, {{.4, -.7}, {-.8, .2}}, mem,
                                   1, {third}).passed());
  }

  test_that("the quadrature output is checked at perturbed points") {
    check_problem problem;
    problem.wrong_slope = true;
    simple_mem_stack<double> mem;
    auto const result = check_adaptive_ghq(problem, {{0., -.7}}, mem, 1);
    expect_true(result.failures.size() == 1);
    auto const &failure = result.failures.at(0);
    expect_true(failure.order == 1);
    expect_true(failure.component == 0);
    expect_true(failure.source == derivative_check_reference::quadrature_integrand);
  }

  test_that("non-finite evaluations cannot pass a derivative check") {
    auto const jac = numerical_jacobian(
      {0.}, 1, [](double const *x, double *out){ out[0] = std::log(x[0]); });
    expect_true(!std::isfinite(jac.at(0)));

    check_problem problem;
    simple_mem_stack<double> mem;
    auto const result = check_adaptive_ghq(problem, {{100., -.7}}, mem, 1);
    expect_true(!result.passed());
    expect_true(result.failures.at(0).order == 0);
  }

  test_that("inconsistent integrand and derivatives identify the failed check") {
    check_problem problem;
    simple_mem_stack<double> mem;
    std::vector<std::vector<double>> const points{{.4, -.7}};
    problem.wrong_value = true;
    auto result = check_adaptive_ghq(problem, points, mem, 1);
    expect_true(!result.passed());
    expect_true(result.failures.at(0).order == 0);

    problem.wrong_value = false;
    problem.wrong_gradient = true;
    result = check_adaptive_ghq(problem, points, mem, 1);
    expect_true(result.failures.at(0).order == 1);

    problem.wrong_gradient = false;
    problem.wrong_hessian = true;
    result = check_adaptive_ghq(problem, points, mem, 1);
    expect_true(result.failures.at(0).order == 2);
    expect_true(result.failures.at(0).component == 3);

    problem.wrong_hessian = false;
    auto wrong_third = [](double const *, double *out){ std::fill_n(out, 8, 0.); };
    result = check_adaptive_ghq(problem, points, mem, 1, {wrong_third});
    expect_true(result.failures.at(0).order == 3);
  }
}
