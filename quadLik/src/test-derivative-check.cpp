#include <RcppArmadillo.h>
#include <quadLik/gaussian/derivative-check.h>
#include <testthat.h>

using namespace quadLik;

namespace {

struct check_problem : integrand {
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

  test_that("the Jacobian uses PSQN's estimates and evaluation points") {
    std::vector<double> const point{1.5, -.8};
    double const step = .05, scale = 3., tol = 1e-10;
    unsigned const order = 10, n_out = 2;
    auto evaluate = [](double const *x, double *out){
      out[0] = x[0] - x[1];
      out[1] = std::exp(x[0] * x[1]);
    };

    std::vector<std::vector<double>> actual_points, expected_points;
    auto const jac = numerical_jacobian(
      point, n_out, [&](double const *x, double *out){
        actual_points.emplace_back(x, x + point.size());
        evaluate(x, out);
      }, step, order, scale, tol);

    std::vector<double> expected(n_out * point.size());
    for(size_t j = 0; j < point.size(); ++j){
      auto point_copy = point;
      auto evaluate_coordinate = [&](double x, double *out){
        point_copy[j] = x;
        expected_points.push_back(point_copy);
        evaluate(point_copy.data(), out);
      };
      using extrapolation = PSQN::richardson_extrapolation<decltype(evaluate_coordinate)>;
      std::vector<double> workspace(extrapolation::n_wk_mem(n_out, order));
      extrapolation differentiate(evaluate_coordinate, order, workspace.data(),
                                  step, scale, tol, n_out);
      differentiate(point[j], expected.data() + j * n_out);
    }

    expect_true(jac == expected);
    expect_true(actual_points == expected_points);
    expect_true(actual_points.size() < point.size() * (2 * (order + 1) + 1));
  }

  test_that("consistent adaptive callbacks pass through third order") {
    check_problem problem;
    simple_mem_stack<double> mem;
    gaussian::derivative_evaluator const third = [](double const *, double *out){
      std::fill_n(out, 8, 0.);
      out[1] = out[2] = out[4] = -2;
    };
    expect_true(gaussian::check_adaptive_derivatives(problem, {{.4, -.7}, {-.8, .2}}, mem,
                                   1, {third}).passed());
  }

  test_that("the quadrature output is checked at perturbed points") {
    check_problem problem;
    problem.wrong_slope = true;
    simple_mem_stack<double> mem;
    auto const result = gaussian::check_adaptive_derivatives(problem, {{0., -.7}}, mem, 1);
    expect_true(result.failures.size() == 1);
    auto const &failure = result.failures.at(0);
    expect_true(failure.order == 1);
    expect_true(failure.component == 0);
    expect_true(failure.source == gaussian::derivative_check_reference::quadrature_integrand);
  }

  test_that("non-finite evaluations cannot pass a derivative check") {
    auto const jac = numerical_jacobian(
      {0.}, 1, [](double const *x, double *out){ out[0] = std::log(x[0]); });
    expect_true(!std::isfinite(jac.at(0)));

    check_problem problem;
    simple_mem_stack<double> mem;
    auto const result = gaussian::check_adaptive_derivatives(problem, {{100., -.7}}, mem, 1);
    expect_true(!result.passed());
    expect_true(result.failures.at(0).order == 0);
  }

  test_that("inconsistent integrand and derivatives identify the failed check") {
    check_problem problem;
    simple_mem_stack<double> mem;
    std::vector<std::vector<double>> const points{{.4, -.7}};
    problem.wrong_value = true;
    auto result = gaussian::check_adaptive_derivatives(problem, points, mem, 1);
    expect_true(!result.passed());
    expect_true(result.failures.at(0).order == 0);

    problem.wrong_value = false;
    problem.wrong_gradient = true;
    result = gaussian::check_adaptive_derivatives(problem, points, mem, 1);
    expect_true(result.failures.at(0).order == 1);

    problem.wrong_gradient = false;
    problem.wrong_hessian = true;
    result = gaussian::check_adaptive_derivatives(problem, points, mem, 1);
    expect_true(result.failures.at(0).order == 2);
    expect_true(result.failures.at(0).component == 3);

    problem.wrong_hessian = false;
    auto wrong_third = [](double const *, double *out){ std::fill_n(out, 8, 0.); };
    result = gaussian::check_adaptive_derivatives(problem, points, mem, 1, {wrong_third});
    expect_true(result.failures.at(0).order == 3);
  }
}
