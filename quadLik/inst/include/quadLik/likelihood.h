// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_LIKELIHOOD_H
#define QUADLIK_LIKELIHOOD_H

#include "quadrature.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace quadLik {
namespace likelihood_detail {

// When H/L and the score product overflow, evaluate (H*L - gi*gj)/L^2.
// Align the products by powers of two and recover the rounding error in gi*gj.
inline double scaled_hessian(double L, double H, double gi, double gj) {
  if(gi == 0 || gj == 0)
    return H / L;
  int el, eh, ei, ej;
  double const l = std::frexp(L, &el), h = std::frexp(H, &eh);
  double const a = std::frexp(gi, &ei), b = std::frexp(gj, &ej);
  int const scale = H == 0 ? ei + ej : std::max(el + eh, ei + ej);
  double const product = a * b;
  double const error = std::fma(-a, b, product);
  double const diff = std::fma(std::ldexp(h, el + eh - scale), l,
                               -std::ldexp(product, ei + ej - scale));
  return std::ldexp((diff + std::ldexp(error, ei + ej - scale)) / (l*l),
                    scale - 2*el);
}

template<class Write>
inline void transform_likelihood(double const *values, std::size_t n_out,
                                 std::size_t p, Write write) {
  if(!values || !n_out || !p)
    throw std::invalid_argument("supply a likelihood and a positive parameter count");

  // Check the Hessian size without overflowing p*p.
  std::size_t const derivatives = n_out - 1;
  bool const hessian = derivatives > p;
  if((derivatives && derivatives < p) ||
     (hessian && ((derivatives - p) / p != p || (derivatives - p) % p != 0)))
    throw std::invalid_argument("expected 1, 1 + p or 1 + p + p*p outputs");

  double const likelihood = values[0];
  if(!(likelihood > 0) || !std::isfinite(likelihood))
    throw std::domain_error("likelihood must be finite and positive");
  for(std::size_t i = 1; i < n_out; ++i)
    if(!std::isfinite(values[i]))
      throw std::domain_error("likelihood derivatives must be finite");

  write(0, std::log(likelihood));
  if(!derivatives)
    return;

  // Read the gradient before overwriting it. Dividing first avoids L*L underflow.
  if(hessian)
    for(std::size_t j = 0; j < p; ++j){
      double const score = values[1 + j] / likelihood;
      for(std::size_t i = 0; i < p; ++i){
        std::size_t const k = 1 + p + i + j*p;
        double const g = values[1 + i];
        double entry = values[k] / likelihood - (g / likelihood) * score;
        if(!std::isfinite(entry))
          entry = scaled_hessian(likelihood, values[k], g, values[1 + j]);
        write(k, entry);
      }
    }
  for(std::size_t i = 1; i <= p; ++i)
    write(i, values[i] / likelihood);
}

} // namespace likelihood_detail

/// Replace the integrated likelihood, optional gradient and optional full
/// column-major Hessian with log L, its score and its Hessian. Supply n_out
/// doubles and the number of model parameters p. A Hessian requires a gradient.
inline void log_likelihood(double *values, std::size_t n_out, std::size_t p) {
  likelihood_detail::transform_likelihood(values, n_out, p,
    [values](std::size_t i, double value){ values[i] = value; });
}

/// Integrate first, then transform the result after post_process(). The
/// pointwise log_integrand() callback serves a different purpose in adaptation.
template<class Rule, class... Options>
inline std::vector<double> log_likelihood(Rule const &rule, integrand const &problem,
                                          simple_mem_stack<double> &workspace,
                                          std::size_t p, Options&&... options) {
  auto values = quadLik::integrate(rule, problem, workspace, std::forward<Options>(options)...);
  log_likelihood(values.data(), values.size(), p);
  return values;
}

/// Add one independent cluster's log-likelihood and derivatives to total.
/// Supply disjoint buffers of n_out doubles with the same layout. Initialize
/// total to zero before the first cluster. The input values remain unchanged.
inline void add_log_likelihood(double *total, double const *values,
                               std::size_t n_out, std::size_t p) {
  if(!total || total == values)
    throw std::invalid_argument("supply a separate log-likelihood accumulator");
  likelihood_detail::transform_likelihood(values, n_out, p,
    [total](std::size_t i, double value){ total[i] += value; });
}

} // namespace quadLik
#endif
