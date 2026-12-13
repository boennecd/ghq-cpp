#include <RcppArmadillo.h>
#include <quadLik/integrand-weibull-term.h>
#include <quadLik/gaussian/extended-derivative-check.h>
#include <quadLik/gaussian/hermite.h>
#include <testthat.h>

using namespace quadLik;

context("conditional Weibull likelihood") {
  test_that("Weibull derivatives agree before and after integration for every censoring pattern") {
    simple_mem_stack<double> mem;
    arma::vec const times{0.6, 1.2};
    // Two offsets, a common shape and the columns of Z.
    std::vector<double> const parameters{-0.2, 0.1, 1.3, 0.4, -0.5, 0.2, 0.3};
    auto const rule = gaussian::hermite_rule(16);
    auto integrate_at = [&](integrand const &term) {
      return integrate(rule, term, mem);
    };
    for(arma::vec const &event : std::vector<arma::vec>{{0, 0}, {0, 1}, {1, 0}, {1, 1}}) {
      auto model = [&](std::vector<double> const &p) {
        return mixed_weibull_term<true>(
          times, event, p[2], arma::vec(p.data(), 2), arma::mat(p.data() + 3, 2, 2));
      };
      auto const result = gaussian::check_extended_derivatives(
        model, integrate_at, gaussian::likelihood_outputs::value_gradient,
        parameters, {{0., 0.}, {0.3, -0.7}}, mem, 1e-8, 0.);
      expect_true(result.passed());
    }
  }
}
