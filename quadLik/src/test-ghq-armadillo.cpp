#include <quadLik/gaussian/hermite-armadillo.h>
#include <quadLik/gaussian/transform.h>
#include <quadLik/gaussian/rcpp-rule.h>
#include <quadLik/gaussian/derivative-check.h>
#include <testthat.h>

using namespace quadLik;

namespace {
class gaussian_problem final : public arma_problem {
public:
  mutable bool borrowed_points = false;
  mutable size_t last_batch_size = 0;
  double const *expected_points = nullptr;
  mutable bool borrowed_point = false;
  double const *expected_point = nullptr;
  size_t output_count = 1;
  size_t variable_count = 2;
  bool wrong_shape = false;
  mutable arma::mat alias_buffer;
  bool return_alias = false;

  size_t n_vars() const override { return variable_count; }
  size_t n_out() const override { return output_count; }

protected:

  arma::mat eval(arma::mat const &points,
                 simple_mem_stack<double> &) const override {
    borrowed_points = points.memptr() == expected_points;
    last_batch_size = points.n_rows;
    if(wrong_shape)
      return arma::mat(1, points.n_rows);
    arma::mat values = arma::exp(-arma::sum(arma::square(points), 1));
    if(return_alias){
      alias_buffer = std::move(values);
      return arma::mat(alias_buffer.memptr(), points.n_rows, 1, false);
    }
    return values;
  }

  double log_integrand(arma::vec const &point,
                       simple_mem_stack<double> &) const override {
    borrowed_point = point.memptr() == expected_point;
    return -arma::dot(point, point);
  }

  log_integrand_gradient log_integrand_grad(
      arma::vec const &point, simple_mem_stack<double> &mem) const override {
    if(wrong_shape)
      return {0., arma::vec(1)};
    return {log_integrand(point, mem), -2 * point};
  }

  arma::mat log_integrand_hess(arma::vec const &,
                              simple_mem_stack<double> &) const override {
    if(wrong_shape)
      return arma::mat(1, 4);
    return -2 * arma::eye(2, 2);
  }

  arma::vec post_process(arma::vec const &result,
                         simple_mem_stack<double> &) const override {
    if(wrong_shape)
      return arma::vec(2);
    return result + 1;
  }
};
}

context("Armadillo quadrature interface") {
  test_that("rescaling isolates a legacy callback that rewinds and throws") {
    struct legacy_problem : quadrature_problem {
      bool fail = false;
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 1; }
      void eval(double const *x, size_t n, double *out,
                simple_mem_stack<double> &mem) const override {
        mem.reset_to_mark();
        std::fill_n(mem.get(n), n, -1.);
        if(fail) throw std::runtime_error("callback failed");
        std::copy_n(x, n, out);
      }
    } legacy;
    arma::mat covariance(1, 1, arma::fill::value(4.));
    gaussian::rescale_problem<> model(covariance, legacy);
    simple_mem_stack<double> mem;
    double *input = mem.get(1);
    *input = 3.;
    double out;
    double *next;
    {
      simple_mem_stack<double>::scope probe(mem);
      next = mem.get(1);
    }
    legacy.fail = true;
    CATCH_REQUIRE_THROWS_AS(model.eval(input, 1, &out, mem), std::runtime_error);
    legacy.fail = false;
    model.eval(input, 1, &out, mem);
    expect_true(*input == 3.);
    expect_true(out == 6.);
    expect_true(mem.get(1) == next);
  }

  test_that("the checked interface borrows points and returns results") {
    gaussian_problem problem;
    simple_mem_stack<double> mem;
    arma::mat const points{{1., 2.}, {3., 4.}, {0., 0.}};
    problem.expected_points = points.memptr();
    arma::mat const values = quadLik::eval(problem, points, mem);
    expect_true(problem.borrowed_points);
    expect_true(values.n_rows == 3);
    expect_true(values.n_cols == 1);
    expect_true(std::abs(values(0) - std::exp(-5.)) < 1e-14);
    expect_true(std::abs(values(1) - std::exp(-25.)) < 1e-20);
    expect_true(values(2) == 1);
    quadrature_problem const &base = problem;
    expect_true(arma::approx_equal(quadLik::eval(base, points, mem), values,
                                   "absdiff", 0));
    expect_true(problem.borrowed_points);

    arma::vec const point{1., 2.};
    problem.expected_point = point.memptr();
    expect_true(quadLik::log_integrand(problem, point, mem) == -5);
    expect_true(problem.borrowed_point);
    auto const gradient = quadLik::log_integrand_grad(problem, point, mem);
    expect_true(gradient.value == -5);
    expect_true(arma::approx_equal(gradient.gradient, -2 * point, "absdiff", 0));
    expect_true(arma::approx_equal(
      quadLik::log_integrand_hess(problem, point, mem), -2 * arma::eye(2, 2),
      "absdiff", 0));

    arma::vec const raw_result{2.};
    expect_true(quadLik::post_process(problem, raw_result, mem)(0) == 3);
    expect_true(raw_result(0) == 2);
    arma::vec const nodes{0.}, weights{std::sqrt(arma::datum::pi)};
    expect_true(std::abs(quadLik::gaussian::integrate_hermite(nodes, weights, problem, mem)(0) - 2) < 1e-12);
  }

  test_that("checked evaluation returns owning results") {
    gaussian_problem problem;
    simple_mem_stack<double> mem;
    problem.return_alias = true;
    arma::mat const values = quadLik::eval(problem, arma::mat(3, 2, arma::fill::zeros), mem);
    problem.alias_buffer.zeros();
    expect_true(values(0) == 1);
    expect_true(values(1) == 1);
    expect_true(values(2) == 1);
  }

  test_that("Armadillo callbacks work with the derivative checker") {
    gaussian_problem problem;
    simple_mem_stack<double> mem;
    auto const result = gaussian::check_adaptive_derivatives(problem, {{0.0, 0.0}, {0.5, -0.75}}, mem);
    expect_true(result.passed());
  }

  test_that("adaptive quadrature uses the Armadillo derivative callbacks") {
    gaussian_problem problem;
    simple_mem_stack<double> mem;
    gaussian::adaptive_problem const adaptive(problem, mem);
    arma::vec const nodes{0.}, weights{std::sqrt(arma::datum::pi)};
    // The expectation of exp(-x'x) under a two-dimensional standard normal
    // is 1/3. The adaptive rule is exact because its transformed integrand
    // is constant. The post-processing adds 1.
    expect_true(std::abs(quadLik::gaussian::integrate_hermite(nodes, weights, adaptive, mem)(0) - 4. / 3.) < 1e-12);
  }

  test_that("quadrature preserves the pointer kernel batch boundary") {
    gaussian_problem problem;
    simple_mem_stack<double> mem;
    double const node = 1 / std::sqrt(2.);
    double const weight = std::sqrt(arma::datum::pi) / 2;
    arma::vec const nodes{-node, node}, weights{weight, weight};
    double const expected = 1 + std::exp(-2.);
    expect_true(std::abs(quadLik::gaussian::integrate_hermite(nodes, weights, problem, mem, 4)(0) - expected) < 1e-12);
    expect_true(problem.last_batch_size == 2);
    expect_true(std::abs(quadLik::gaussian::integrate_hermite(nodes, weights, problem, mem, 5)(0) - expected) < 1e-12);
    expect_true(problem.last_batch_size == 4);
  }

  test_that("the checked interface rejects incompatible shapes") {
    gaussian_problem problem;
    simple_mem_stack<double> mem;
    CATCH_REQUIRE_THROWS_AS(quadLik::eval(problem, arma::mat(2, 1), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::log_integrand(problem, arma::vec(1), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::log_integrand_grad(problem, arma::vec(1), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::log_integrand_hess(problem, arma::vec(1), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::post_process(problem, arma::vec(2), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::integrate_hermite(arma::vec(2), arma::vec(1), problem, mem),
                            std::invalid_argument);

    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::integrate_hermite(arma::vec(), arma::vec(), problem, mem),
                            std::invalid_argument);

    problem.wrong_shape = true;
    CATCH_REQUIRE_THROWS_AS(quadLik::eval(problem, arma::mat(3, 2), mem),
                            std::invalid_argument);
    quadrature_problem const &base = problem;
    CATCH_REQUIRE_THROWS_AS(quadLik::eval(base, arma::mat(3, 2), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::log_integrand_grad(problem, arma::vec(2), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::log_integrand_hess(problem, arma::vec(2), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::post_process(problem, arma::vec(1), mem),
                            std::invalid_argument);
  }
}

context("Armadillo dimension limits") {
  test_that("R rules borrow list-owned buffers and check tensor dimensions") {
    gaussian_problem problem;
    simple_mem_stack<double> mem;
    Rcpp::List const rule = Rcpp::List::create(
      Rcpp::_["x"] = Rcpp::NumericVector::create(0.),
      Rcpp::_["w"] = Rcpp::NumericVector::create(std::sqrt(arma::datum::pi)));
    Rcpp::List const invalid = Rcpp::List::create(
      rule);
    CATCH_REQUIRE_THROWS_AS(gaussian::integrate_hermite_r_rule(invalid, problem, mem), std::invalid_argument);
    problem.variable_count = 513;
    CATCH_REQUIRE_THROWS_AS(gaussian::integrate_hermite_r_rule(rule, problem, mem), std::invalid_argument);
  }

  test_that("quadrature checks batch shapes before allocating") {
    if constexpr(sizeof(arma::uword) == 4 && sizeof(size_t) > 4)
      CATCH_REQUIRE_THROWS_AS(
        gaussian::detail::check_ghq_workspace(2, 17, 32768, 131073), std::invalid_argument);
  }

  test_that("the checked interface rejects dimensions before allocation") {
    gaussian_problem problem;
    simple_mem_stack<double> mem;
    problem.output_count = std::numeric_limits<arma::uword>::max();
    CATCH_REQUIRE_THROWS_AS(quadLik::eval(problem, arma::mat(2, 2), mem),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::integrate_hermite(arma::vec{0.}, arma::vec{1.}, problem, mem),
                            std::invalid_argument);

    problem.output_count = 1;
    problem.variable_count = std::numeric_limits<size_t>::max() - 2;
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::integrate_hermite(arma::vec{0.}, arma::vec{1.}, problem, mem, 1),
                            std::invalid_argument);

    // A one-node rule can exhaust the call stack even if its buffers fit.
    problem.variable_count = 1000000;
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::integrate_hermite(arma::vec{0.}, arma::vec{1.}, problem, mem, 1),
                            std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::integrate_hermite(arma::vec{0.}, arma::vec{1.}, problem, mem, 2),
                            std::invalid_argument);

    // Both dimensions fit in BLAS integers, but the batch does not fit
    // in the workspace.
    constexpr auto big_size = std::numeric_limits<std::int32_t>::max();
    problem.variable_count = 512;
    problem.output_count = big_size;
    CATCH_REQUIRE_THROWS_AS(quadLik::gaussian::integrate_hermite(arma::vec{-1., 1.}, arma::vec{1., 1.},
                                problem, mem, big_size),
                            std::invalid_argument);
  }
}
