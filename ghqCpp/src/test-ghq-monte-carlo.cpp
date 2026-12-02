#include <ghqCpp/integrand-expected-survival.h>
#include <ghqCpp/integrand-mixed-mult-logit-term.h>
#include <testthat.h>
#include <ghqCpp/prepared-smolyak.h>

#include <cmath>
#include <random>

namespace {

struct monte_carlo_result {
  double mean;
  double standard_error;
};

template<class Integrand>
monte_carlo_result normal_expectation(Integrand integrand) {
  constexpr std::size_t n_samples = 500000;
  std::mt19937 engine(7831);
  std::normal_distribution<double> normal(0, 1);
  double mean = 0, sum_squared_deviations = 0;

  for(std::size_t i = 1; i <= n_samples; ++i) {
    double const z0 = normal(engine), z1 = normal(engine);
    double const value = integrand(0.8 * z0, 0.3 * z0 + 0.9 * z1);
    double const delta = value - mean;
    mean += delta / i;
    sum_squared_deviations += delta * (value - mean);
  }

  return {mean, std::sqrt(sum_squared_deviations / (n_samples - 1) / n_samples)};
}

// Covariance of the two normal variates used in normal_expectation().
arma::mat const covariance{{0.64, 0.24}, {0.24, 0.90}};

struct hermite_rule {
  arma::vec nodes;
  arma::vec weights;

  explicit hermite_rule(arma::uword order) {
    if(order == 1) {
      nodes.zeros(1);
      weights = {std::sqrt(arma::datum::pi)};
      return;
    }
    // The Golub-Welsch construction for the weight function exp(-x^2).
    arma::vec off_diagonal(order - 1);
    for(arma::uword i = 0; i < order - 1; ++i)
      off_diagonal[i] = std::sqrt((i + 1) / 2.0);
    arma::mat const jacobi = arma::diagmat(off_diagonal, 1) +
                            arma::diagmat(off_diagonal, -1);
    arma::mat eigenvectors;
    if(!arma::eig_sym(nodes, eigenvectors, jacobi))
      throw std::runtime_error("Gauss-Hermite eigendecomposition failed");
    weights = std::sqrt(arma::datum::pi) * arma::square(eigenvectors.row(0).t());
  }

  ghqCpp::ghq_data data() const {
    return {nodes.memptr(), weights.memptr(), nodes.n_elem};
  }
};

void check_expectation(ghqCpp::ghq_problem const &problem,
                       monte_carlo_result const &reference,
                       ghqCpp::simple_mem_stack<double> &mem) {
  hermite_rule const rule(16), refined_rule(24);
  double const estimate = ghqCpp::ghq(rule.data(), problem, mem)[0];
  double const refined = ghqCpp::ghq(refined_rule.data(), problem, mem)[0];
  double const quadrature_error = std::abs(estimate - refined);
  double const monte_carlo_error = 6 * reference.standard_error;

  expect_true(quadrature_error < 1e-6);
  expect_true(std::abs(estimate - reference.mean) < quadrature_error + monte_carlo_error);

  std::vector<hermite_rule> levels;
  std::vector<ghqCpp::ghq_data> rules;
  levels.reserve(24);
  for(unsigned i = 1; i <= 24; ++i) {
    levels.emplace_back(i);
    rules.push_back(levels.back().data());
  }
  double const sparse_refined = ghqCpp::ghq(rules, problem, mem)[0];
  rules.resize(16);
  double const sparse = ghqCpp::ghq(rules, problem, mem)[0];
  ghqCpp::prepared_smolyak const prepared(rules, problem.n_vars(), 17);
  expect_true(std::abs(ghqCpp::ghq(prepared, problem, mem)[0] - sparse) < 1e-12);
  double const sparse_error = std::abs(sparse - sparse_refined);
  expect_true(sparse_error < 1e-6);
  expect_true(std::abs(sparse - reference.mean) < sparse_error + monte_carlo_error);
  expect_true(std::abs(sparse_refined - refined) < 1e-7);
}

} // namespace

context("Gauss-Hermite quadrature agrees with direct Monte Carlo") {
  test_that("expected survival with correlated normal effects") {
    arma::vec const eta{-0.5, 0.2};
    arma::vec const weights{0.4, 0.7};
    arma::mat const design{{1.0, -0.5}, {0.1, 0.7}};

    auto const reference = normal_expectation([](double u0, double u1) {
      double const first = 0.4 * std::exp(-0.5 + u0 - 0.5 * u1);
      double const second = 0.7 * std::exp(0.2 + 0.1 * u0 + 0.7 * u1);
      return std::exp(-first - second);
    });

    ghqCpp::expected_survival_term<false> const integrand(eta, weights, design);
    ghqCpp::rescale_problem<false> const problem(covariance, integrand);
    ghqCpp::simple_mem_stack<double> mem;
    ghqCpp::adaptive_problem const adaptive(problem, mem);
    check_expectation(problem, reference, mem);
    check_expectation(adaptive, reference, mem);

    // With two points per dimension, a fallback to the fixed rule would
    // lose the accuracy gain from adaptation for this integrand.
    hermite_rule const coarse(2), refined(24);
    double const expected = ghqCpp::ghq(refined.data(), problem, mem)[0];
    double const fixed_error =
      std::abs(ghqCpp::ghq(coarse.data(), problem, mem)[0] - expected);
    double const adaptive_error =
      std::abs(ghqCpp::ghq(coarse.data(), adaptive, mem)[0] - expected);
    expect_true(adaptive_error < fixed_error / 2);
  }

  test_that("mixed multinomial logit with correlated normal effects") {
    arma::mat const eta{{0.2, -0.4}, {-0.3, 0.5}};
    arma::uvec const categories{0, 2};

    auto const reference = normal_expectation([](double u0, double u1) {
      double const first = 1 / (1 + std::exp(0.2 + u0) + std::exp(-0.3 + u1));
      double const numerator = std::exp(0.5 + u1);
      double const second = numerator / (1 + std::exp(-0.4 + u0) + numerator);
      return first * second;
    });

    ghqCpp::mixed_mult_logit_term<false> const integrand(eta, categories);
    ghqCpp::rescale_problem<false> const problem(covariance, integrand);
    ghqCpp::simple_mem_stack<double> mem;
    ghqCpp::adaptive_problem const adaptive(problem, mem);
    check_expectation(problem, reference, mem);
    check_expectation(adaptive, reference, mem);
  }
}

namespace {
struct moments : ghqCpp::ghq_problem {
  size_t dim;
  std::vector<std::vector<unsigned>> powers;
  mutable size_t post_calls = 0;

  moments(size_t dim, unsigned degree) : dim(dim) {
    std::vector<unsigned> tuple(dim);
    auto enumerate = [&](auto &self, size_t axis, unsigned remaining) -> void {
      if(axis == dim) {
        powers.push_back(tuple);
        return;
      }
      for(unsigned p = 0; p <= remaining; ++p) {
        tuple[axis] = p;
        self(self, axis + 1, remaining - p);
      }
    };
    enumerate(enumerate, 0, degree);
  }

  size_t n_vars() const override { return dim; }
  size_t n_out() const override { return powers.size(); }
  void eval(double const *points, size_t rows, double *out,
            ghqCpp::simple_mem_stack<double> &) const override {
    for(auto const &tuple : powers)
      for(size_t row = 0; row < rows; ++row) {
        double product = 1;
        for(size_t axis = 0; axis < dim; ++axis)
          product *= std::pow(points[row + rows * axis], tuple[axis]);
        *out++ = product;
      }
  }
  void post_process(double *, ghqCpp::simple_mem_stack<double> &) const override {
    ++post_calls;
  }
};
}

context("Gaussian Smolyak rule") {
  test_that("prepared grids own merged points and can be reused across problems") {
    auto make_grid = []() {
      hermite_rule first(1), second(2), third(3);
      third.nodes[1] = 0.; // The odd Hermite rules share the origin.
      return ghqCpp::prepared_smolyak({first.data(), second.data(), third.data()}, 2, 4);
    };
    auto const grid = make_grid();
    expect_true(grid.n_points() == 13);
    ghqCpp::simple_mem_stack<double> mem;
    for(unsigned degree : {2u, 5u}) {
      moments problem(2, degree);
      std::vector<double> out(problem.n_out());
      ghqCpp::ghq(out.data(), grid, problem, mem);
      for(size_t i = 0; i < out.size(); ++i) {
        double expected = 1.;
        for(auto power : problem.powers[i]) {
          if(power % 2) expected = 0.;
          if(power == 4) expected *= 3.;
        }
        expect_true(std::abs(out[i] - expected) < 1e-12);
      }
      expect_true(problem.post_calls == 1);
    }
    moments wrong_dimension(3, 1);
    CATCH_REQUIRE_THROWS_AS(ghqCpp::ghq(grid, wrong_dimension, mem), std::invalid_argument);
  }

  test_that("signed weights can give a negative estimate for a positive function") {
    struct peaked : ghqCpp::ghq_problem {
      size_t n_vars() const override { return 2; }
      size_t n_out() const override { return 1; }
      void eval(double const *x, size_t n, double *out,
                ghqCpp::simple_mem_stack<double> &) const override {
        for(size_t i = 0; i < n; ++i)
          out[i] = std::exp(-2 * (x[i]*x[i] + x[n+i]*x[n+i]));
      }
    } problem;
    hermite_rule const first(1), second(2);
    std::vector<ghqCpp::ghq_data> const rules{first.data(), second.data()};
    ghqCpp::simple_mem_stack<double> mem;
    double const estimate = ghqCpp::ghq(rules, problem, mem, 3)[0];
    expect_true(std::abs(estimate - (2 * std::exp(-2.) - 1)) < 1e-14);
  }

  test_that("normal moments through total degree 2k-1, also across partial batches") {
    ghqCpp::simple_mem_stack<double> mem;
    std::vector<hermite_rule> owned;
    owned.reserve(4);
    std::vector<ghqCpp::ghq_data> rules;
    for(unsigned k = 1; k <= 4; ++k) {
      owned.emplace_back(k);
      rules.push_back(owned.back().data());
      for(unsigned dim = 1; dim <= 3; ++dim) {
        moments problem(dim, 2 * k - 1);
        for(unsigned batch : {1u, 7u, 128u}) {
          auto const result = ghqCpp::ghq(rules, problem, mem, batch);
          for(size_t i = 0; i < result.size(); ++i) {
            double expected = 1;
            for(unsigned p : problem.powers[i]) {
              if(p % 2)
                expected = 0;
              for(unsigned j = 1; j < p; j += 2)
                expected *= j;
            }
            expect_true(std::abs(result[i] - expected) < 1e-11);
          }
          if(dim == 1) {
            arma::vec const tensor(ghqCpp::ghq(rules.back(), problem, mem, batch));
            expect_true(arma::norm(arma::vec(result) - tensor, "inf") < 1e-11);
          }
        }
        expect_true(problem.post_calls == (dim == 1 ? 6 : 3));
      }
    }
    moments problem(2, 1);
    rules.erase(rules.begin());
    CATCH_REQUIRE_THROWS_AS(ghqCpp::ghq(rules, problem, mem), std::invalid_argument);
  }
}
