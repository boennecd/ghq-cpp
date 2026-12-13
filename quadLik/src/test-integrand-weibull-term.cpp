#include <quadLik/integrand-weibull-term.h>
#include <testthat.h>

using namespace quadLik;

context("conditional Weibull likelihood") {
  test_that("parameter derivatives and adaptation derivatives match differences") {
    simple_mem_stack<double> mem;
    for(arma::uword pattern : {0u, 1u, 2u, 3u}) {
      arma::vec par{-0.2, 0.1, 1.3, 0.4, -0.5, 0.2, 0.3}, point{0.3, -0.7};
      auto model = [&](arma::vec const &p) {
        return mixed_weibull_term<true>(
          arma::vec{0.6, 1.2}, arma::uvec{pattern % 2, pattern / 2}, p[2], p.head(2),
          arma::reshape(p.tail(4), 2, 2));
      };
      auto const term = model(par);
      expect_true(term.n_out() == 8);
      double out[8], grad[2], hess[4];
      term.eval(point.memptr(), 1, out, mem);
      double const log_value = term.log_integrand_grad(point.memptr(), grad, mem);
      expect_true(std::abs(std::log(out[0]) - log_value) < 1e-14);
      term.log_integrand_hess(point.memptr(), hess, mem);
      constexpr double step = 1e-5;
      for(size_t j = 0; j < par.n_elem; ++j) {
        arma::vec plus = par, minus = par;
        plus[j] += step;
        minus[j] -= step;
        auto value = [&](arma::vec const &p) {
          return std::exp(model(p).log_integrand(point.memptr(), mem));
        };
        expect_true(std::abs((value(plus) - value(minus))/(2*step) - out[1+j]) < 1e-8);
      }
      for(size_t j = 0; j < 2; ++j) {
        arma::vec plus = point, minus = point;
        plus[j] += step;
        minus[j] -= step;
        double gp[2], gm[2];
        double const vp = term.log_integrand_grad(plus.memptr(), gp, mem);
        double const vm = term.log_integrand_grad(minus.memptr(), gm, mem);
        expect_true(std::abs((vp - vm)/(2*step) - grad[j]) < 1e-8);
        for(size_t i = 0; i < 2; ++i)
          expect_true(std::abs((gp[i] - gm[i])/(2*step) - hess[i+2*j]) < 1e-8);
      }
    }
  }

  test_that("inactive coordinates stay zero when the cumulative hazard overflows") {
    simple_mem_stack<double> mem;
    mixed_weibull_term<true> term(1, true, 2, -400, arma::vec{0., 1.});
    double const point[2] = {0, 0};
    double out[5], grad[2], hess[4];
    term.eval(point, 1, out, mem);
    for(double x : out)
      expect_true(x == 0);
    term.log_integrand_grad(point, grad, mem);
    term.log_integrand_hess(point, hess, mem);
    expect_true(grad[0] == 0);
    expect_true(hess[0] == 0);
    expect_true(hess[1] == 0);
    expect_true(hess[2] == 0);
  }
}
