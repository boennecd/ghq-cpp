// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef QUADLIK_EXAMPLE_INTEGRATION_H
#define QUADLIK_EXAMPLE_INTEGRATION_H

#include <quadLikR/rcpp-rule.h>
#include <quadLik/gaussian/genz-keister-cache.h>

namespace quadLik {

inline size_t sparse_level(SEXP order) {
  constexpr char message[] = "Supply one integer Genz-Keister level from 1 to 16";
  if ((TYPEOF(order) != INTSXP && TYPEOF(order) != REALSXP) ||
      XLENGTH(order) != 1 || Rf_isObject(order) || Rf_isMatrix(order))
    throw std::invalid_argument(message);
  double const level = Rcpp::as<double>(order);
  if (!(level >= 1 && level <= 16) || std::floor(level) != level)
    throw std::invalid_argument(message);
  return static_cast<size_t>(level);
}

inline arma::vec integrate_example(integrand const &problem, SEXP order,
                                   std::string const &method, simple_mem_stack<double> &mem,
                                   size_t target_size = default_batch_size) {
  if (method == "hermite")
    return gaussian::integrate_hermite(gaussian::hermite_order_from_r(order),
                                       problem, mem, target_size);
  if (method != "genz_keister")
    throw std::invalid_argument("Set method to 'hermite' or 'genz_keister'");

  gaussian::genz_keister_cached const rule{sparse_level(order)};
  arma::vec result(problem.n_out(), arma::fill::none);
  integrate(result.memptr(), rule, problem, mem, target_size);
  return result;
}

} // namespace quadLik
#endif
