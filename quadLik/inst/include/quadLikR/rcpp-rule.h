// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef QUADLIK_RCPP_RULE_H
#define QUADLIK_RCPP_RULE_H

#include <RcppArmadillo.h>
#include <quadLik/gaussian/hermite-armadillo.h>

namespace quadLik::gaussian {

inline int checked_order_from_r(SEXP order, int maximum = std::numeric_limits<int>::max(),
                                char const *message = "Supply one positive integer order") {
  if ((TYPEOF(order) != INTSXP && TYPEOF(order) != REALSXP) ||
      XLENGTH(order) != 1 || Rf_isObject(order) || Rf_isMatrix(order))
    throw std::invalid_argument(message);
  double const n = Rcpp::as<double>(order);
  if (!(n >= 1 && n <= maximum) || std::floor(n) != n)
    throw std::invalid_argument(message);
  return static_cast<int>(n);
}

inline prepared_hermite hermite_order_from_r(SEXP order) {
  return hermite_rule(checked_order_from_r(order));
}

/// Accept list(order = n) from an Rcpp wrapper.
inline std::vector<double> integrate_hermite_r_rule(Rcpp::List const &input,
                                            integrand const &problem,
                                            simple_mem_stack<double> &mem,
                                            size_t target_size = default_batch_size) {
  if (input.size() != 1 || !input.containsElementNamed("order"))
    throw std::invalid_argument("Supply a list with one Hermite order");
  auto rule = hermite_order_from_r(input["order"]);
  detail::check_tensor_dimensions(rule.n_nodes, problem.n_vars(), problem.n_out(), target_size);
  return integrate(rule, problem, mem, target_size);
}
} // namespace quadLik::gaussian
#endif
