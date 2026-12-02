#ifndef GHQCPP_RCPP_RULE_H
#define GHQCPP_RCPP_RULE_H

#include "ghq-armadillo.h"

namespace ghqCpp {

// Accept one fastGHQuad rule for tensor GHQ or a list of rules for Smolyak.
// The R list owns the numeric buffers for the duration of this call.
inline std::vector<double> integrate_r_rule(Rcpp::List const &input,
                                            ghq_problem const &problem,
                                            simple_mem_stack<double> &mem,
                                            size_t target_size = 128) {
  auto view = [](Rcpp::List const &rule) -> ghq_data {
    SEXP nodes = rule["x"], weights = rule["w"];
    if(TYPEOF(nodes) != REALSXP || TYPEOF(weights) != REALSXP ||
       XLENGTH(nodes) == 0 || XLENGTH(nodes) != XLENGTH(weights))
      throw std::invalid_argument("Supply double vectors x and w of equal positive length");
    return {REAL(nodes), REAL(weights), static_cast<size_t>(XLENGTH(nodes))};
  };
  if(input.containsElementNamed("x")) {
    auto const tensor = view(input);
    detail::check_tensor_dimensions(tensor.n_nodes, problem.n_vars(),
                                    problem.n_out(), target_size);
    return ghq(tensor, problem, mem, target_size);
  }
  std::vector<ghq_data> levels;
  levels.reserve(input.size());
  for(R_xlen_t i = 0; i < input.size(); ++i) {
    SEXP level = input[i];
    if(TYPEOF(level) != VECSXP)
      throw std::invalid_argument("Each Smolyak level must be a list with x and w");
    levels.push_back(view(Rcpp::List(level)));
  }
  return ghq(levels, problem, mem, target_size);
}
} // namespace ghqCpp
#endif
