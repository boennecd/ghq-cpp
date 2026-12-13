#include <quadLik/integrand-weibull-term.h>
#include <quadLik/gaussian/derivative-check.h>
#include <testthat.h>

using namespace quadLik;

namespace {
arma::vec const times{0.6, 1.2};
std::vector<double> const parameters{-0.2, 0.1, 1.3, 0.4, -0.5, 0.2, 0.3};
std::vector<arma::vec> const events{{0, 0}, {0, 1}, {1, 0}, {1, 1}};

mixed_weibull_term<true> model(double const *p, arma::vec const &event) {
  return {times, event, p[2], arma::vec(p, 2), arma::mat(p + 3, 2, 2)};
}
}

context("conditional Weibull likelihood") {
  test_that("the Weibull likelihood has the correct parameter gradient") {
    simple_mem_stack<double> mem;
    double const point[]{0.3, -0.7};
    for(auto const &event : events) {
      auto const term = model(parameters.data(), event);
      std::vector<double> out(term.n_out());
      term.eval(point, 1, out.data(), mem);
      auto const gradient = numerical_jacobian(parameters, 1, [&](double const *p, double *value) {
        *value = std::exp(model(p, event).log_integrand(point, mem));
      });
      CATCH_REQUIRE(out.size() == gradient.size() + 1);
      for(size_t j = 0; j < gradient.size(); ++j)
        expect_true(std::abs(gradient[j] - out[1+j]) < 1e-8);
    }
  }

  test_that("the Weibull log likelihood has the correct gradient and Hessian") {
    simple_mem_stack<double> mem;
    for(auto const &event : events)
      expect_true(gaussian::check_adaptive_derivatives(
        model(parameters.data(), event), {{0., 0.}, {0.3, -0.7}}, mem).passed());
  }
}
