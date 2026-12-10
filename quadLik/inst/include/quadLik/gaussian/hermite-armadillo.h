#ifndef QUADLIK_GAUSSIAN_HERMITE_ARMADILLO_H
#define QUADLIK_GAUSSIAN_HERMITE_ARMADILLO_H

#include "hermite.h"
#include "../quadrature-armadillo.h"

namespace quadLik::gaussian {

namespace detail {
inline void check_ghq_workspace(std::uintmax_t const n_nodes,
                                size_t const n_vars, size_t const n_out,
                                size_t const target_size) {
  // Both parts of the pointer kernel recurse by variable. Bound the depth
  // even when a rule with one node needs very little scratch space.
  constexpr size_t max_variables = 512;
  if(n_vars > max_variables)
    throw std::invalid_argument("Checked quadrature supports at most 512 variables");

  // Match the pointer kernel's batch size. The inputs fit in 32-bit BLAS
  // integers, so the products below fit in uintmax_t.
  std::uintmax_t n_points = n_nodes;
  for(size_t fixed = 1;
      n_nodes > 1 && fixed < n_vars && n_points * n_nodes < target_size;
      ++fixed)
    n_points *= n_nodes;

  // The pointer kernel also multiplies n_points by n_nodes in its loop
  // condition after it reaches the final batch size.
  auto const scratch = 2 * n_nodes + n_points * (1 + std::uintmax_t(n_vars) + n_out);
  if(n_points * n_nodes > std::numeric_limits<size_t>::max() ||
     scratch > std::vector<double>().max_size())
    throw std::invalid_argument("The quadrature workspace size exceeds supported limits");
  quadLik::detail::check_arma_shape(n_points, n_vars);
  quadLik::detail::check_arma_shape(n_points, n_out);
}

inline void check_tensor_dimensions(size_t n_nodes, size_t n_vars, size_t n_out,
                                    size_t target_size) {
  quadLik::detail::check_arma_shape(n_out, 1);
  constexpr auto max_blas_size = std::numeric_limits<std::int32_t>::max();
  if(n_nodes > max_blas_size || n_out > max_blas_size ||
     n_vars > max_blas_size || target_size > max_blas_size)
    throw std::invalid_argument("The quadrature dimensions exceed BLAS limits");
  if(n_out > 0)
    check_ghq_workspace(n_nodes, n_vars, n_out, target_size);
}
} // namespace detail

/// Supply raw Hermite nodes and weights for exp(-x*x).
/// The problem can have up to 512 variables.
inline arma::vec integrate_hermite(hermite_rule_view rule,
                     quadrature_problem const &problem, simple_mem_stack<double> &mem,
                     size_t const target_size = default_batch_size) {
  if(!rule.n_nodes || !rule.nodes || !rule.weights)
    throw std::invalid_argument("Supply a nonempty rule with one weight per node");
  auto const n_out = problem.n_out();
  auto const n_vars = problem.n_vars();
  detail::check_tensor_dimensions(rule.n_nodes, n_vars, n_out, target_size);
  arma::vec result(n_out, arma::fill::none);
  quadLik::integrate(result.memptr(), rule,
      problem, mem, target_size);
  return result;
}

/// Supply raw Hermite nodes and weights for exp(-x*x).
/// The problem can have up to 512 variables.
inline arma::vec integrate_hermite(arma::vec const &nodes, arma::vec const &weights,
                     quadrature_problem const &problem, simple_mem_stack<double> &mem,
                     size_t const target_size = default_batch_size) {
  if(nodes.is_empty() || nodes.n_elem != weights.n_elem)
    throw std::invalid_argument("Supply a nonempty rule with one weight per node");
  return integrate_hermite({nodes.memptr(), weights.memptr(), nodes.n_elem},
                           problem, mem, target_size);
}
} // namespace quadLik::gaussian

#endif
