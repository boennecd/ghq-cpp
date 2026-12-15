// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef QUADLIK_EXAMPLE_INTEGRATION_H
#define QUADLIK_EXAMPLE_INTEGRATION_H

#include <quadLikR/rcpp-rule.h>
#include <quadLik/gaussian/genz-keister-cache.h>

namespace quadLik {

inline int example_order_from_r(SEXP order, std::string const &method) {
  if (method == "genz_keister")
    return gaussian::checked_order_from_r(order, 16,
      "Supply one integer Genz-Keister level from 1 to 16");
  return gaussian::checked_order_from_r(order);
}

inline arma::vec integrate_example(integrand const &problem, int order,
                                   std::string const &method, simple_mem_stack<double> &mem,
                                   size_t target_size = default_batch_size) {
  if (method == "hermite")
    return gaussian::integrate_hermite(order, problem, mem, target_size);
  if (method != "genz_keister")
    throw std::invalid_argument("Set method to 'hermite' or 'genz_keister'");

  gaussian::genz_keister_cached const rule{static_cast<size_t>(order)};
  arma::vec result(problem.n_out(), arma::fill::none);
  integrate(result.memptr(), rule, problem, mem, target_size);
  return result;
}

} // namespace quadLik
#endif
