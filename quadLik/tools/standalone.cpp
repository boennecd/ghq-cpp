// SPDX-License-Identifier: Apache-2.0
#include <quadLik/core.h>
#include <cmath>

int main() {
  using namespace quadLik;
  simple_mem_stack<double> mem;
  arma::mat const Z{{0.25, -0.125}, {-0.15, 0.075}};
  arma::mat const covariance{{1., 0.}, {0., 1.}};
  mixed_weibull_term<true> term(arma::vec{0.8, 1.1}, arma::vec{0, 1}, 1.2,
                            arma::vec{-0.2, 0.1}, Z);
  gaussian::rescale_problem<> model(covariance, term);
  gaussian::adaptive_problem adaptive(model, mem);
  auto const grid = gaussian::make_genz_keister_grid(2, 16);
  // The second column is -0.5 times the first. For v ~ N(0, 0.085),
  // integrate S(0.8 | log scale = -0.2 + v) * f(1.1 | log scale = 0.1 - v/2).
  for(integrand const *problem : {static_cast<integrand const *>(&model),
                                  static_cast<integrand const *>(&adaptive)}) {
    auto check = [&](auto const &rule) {
      auto const raw = integrate(rule, *problem, mem);
      double const value = raw[0];
      auto const result = log_likelihood(rule, *problem, mem, raw.size() - 1);
      return std::abs(value - 0.1493840364551639) < 1e-8 &&
        std::abs(result[0] - std::log(value)) < 1e-12 &&
        std::abs(result[1] - raw[1] / value) < 1e-12;
    };
    if(!check(grid) || !check(gaussian::hermite{24}) || !check(gaussian::hermite{65}))
      return 1;
  }
}
