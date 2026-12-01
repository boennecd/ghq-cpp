#include <ghqCpp/integrand-expected-survival.h>
#include <ghqCpp/integrand-mixed-mult-logit-term.h>
#include <testthat.h>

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
