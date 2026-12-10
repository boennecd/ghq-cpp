#ifndef QUADLIK_RCPP_RULE_H
#define QUADLIK_RCPP_RULE_H

#include "hermite-armadillo.h"

namespace quadLik::gaussian {

// Accept one fastGHQuad rule for tensor GHQ.
// The R list owns the numeric buffers for the duration of this call.
inline std::vector<double> integrate_hermite_r_rule(Rcpp::List const &input,
                                            quadrature_problem const &problem,
                                            simple_mem_stack<double> &mem,
                                            size_t target_size = default_batch_size) {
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
