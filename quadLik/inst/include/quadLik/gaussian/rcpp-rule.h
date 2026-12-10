#ifndef QUADLIK_RCPP_RULE_H
#define QUADLIK_RCPP_RULE_H

#include "hermite-armadillo.h"

namespace quadLik::gaussian {

inline hermite_rule_view hermite_order_from_r(SEXP order) {
  if ((TYPEOF(order) != INTSXP && TYPEOF(order) != REALSXP) ||
      XLENGTH(order) != 1 || Rf_isObject(order) || Rf_isMatrix(order))
    throw std::invalid_argument("Supply one positive integer order");
  double n = Rcpp::as<double>(order);
  if (!(n >= 1 && n <= std::numeric_limits<int>::max()) || std::floor(n) != n)
    throw std::invalid_argument("Supply one positive integer order");
  return hermite_rule(static_cast<int>(n));
}

// The R list owns the numeric buffers for the duration of this call.
inline std::vector<double> integrate_hermite_r_rule(Rcpp::List const &input,
                                            quadrature_problem const &problem,
                                            simple_mem_stack<double> &mem,
                                            size_t target_size = default_batch_size) {
  if (input.containsElementNamed("order")) {
    if (input.containsElementNamed("x") || input.containsElementNamed("w"))
      throw std::invalid_argument("Supply either order or x and w");
    auto rule = hermite_order_from_r(input["order"]);
    detail::check_tensor_dimensions(rule.n_nodes, problem.n_vars(), problem.n_out(), target_size);
    return integrate(rule, problem, mem, target_size);
  }
  if(!input.containsElementNamed("x") || !input.containsElementNamed("w"))
    throw std::invalid_argument("Supply a tensor rule with x and w");
  SEXP nodes = input["x"], weights = input["w"];
  if(TYPEOF(nodes) != REALSXP || TYPEOF(weights) != REALSXP ||
     XLENGTH(nodes) == 0 || XLENGTH(nodes) != XLENGTH(weights))
    throw std::invalid_argument("Supply double vectors x and w of equal positive length");
  hermite_rule_view const tensor{REAL(nodes), REAL(weights), static_cast<size_t>(XLENGTH(nodes))};
  detail::check_tensor_dimensions(tensor.n_nodes, problem.n_vars(), problem.n_out(), target_size);
  return integrate(tensor, problem, mem, target_size);
}
} // namespace quadLik::gaussian
#endif
