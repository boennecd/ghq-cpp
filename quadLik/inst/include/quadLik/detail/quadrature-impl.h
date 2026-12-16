// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_QUADRATURE_IMPL_H
#define QUADLIK_DETAIL_QUADRATURE_IMPL_H


namespace quadLik::integrands {

inline likelihood_product::likelihood_product
  (std::vector<integrand const *> const &factors, likelihood_outputs layout):
  problems{factors}, hessian(layout == likelihood_outputs::value_gradient_hessian) {
  size_t parameters = 0;
  for(auto p : problems) {
    if(!p) throw std::invalid_argument("Null likelihood factor");
    if(n_outs.empty()) v_n_vars = p->n_vars();
    if(p->n_vars() != v_n_vars)
      throw std::invalid_argument("All factors must have the same dimension");
    auto const width = p->n_out();
    parameters += likelihood_detail::parameter_count(width, layout);
    v_n_out = likelihood_detail::output_count(parameters, layout);
    n_out_inner += width;
    n_outs.push_back(width);
  }
}

// Extend the product in place, keeping the final Hessian stride throughout.
// Form mixed blocks before scaling the previous gradients. No divisions by
// factor values are needed, even for zero contributions in the tails.
inline void likelihood_product::eval_hessian(
    double const *points, size_t n, double *out, simple_mem_stack<double> &mem) const {
  auto const layout = likelihood_outputs::value_gradient_hessian;
  size_t const d = likelihood_detail::parameter_count(v_n_out, layout);
  double *const gradient = out + n;
  auto block = [&](size_t i, size_t j) { return gradient + n*(d + i + j*d); };
  std::fill_n(out, n, 1.);
  size_t offset = 0;
  for(size_t f = 0; f < problems.size(); ++f) {
    simple_mem_stack<double>::scope scratch(mem);
    auto const p = likelihood_detail::parameter_count(n_outs[f], layout);
    auto const factor = mem.get(n * n_outs[f]);
    {
      simple_mem_stack<double>::scope callback(mem);
      problems[f]->eval(points, n, factor, mem);
    }
    for(size_t j = 0; j < offset; ++j)
      for(size_t i = 0; i < offset; ++i)
        for(size_t k = 0; k < n; ++k)
          block(i,j)[k] *= factor[k];

    for(size_t j = 0; j < p; ++j) {
      auto const gj = factor + n*(1+j);
      for(size_t i = 0; i < offset; ++i)
        for(size_t k = 0; k < n; ++k)
          block(i,offset+j)[k] = block(offset+j,i)[k] = gradient[n*i+k]*gj[k];
      for(size_t i = 0; i < p; ++i)
        for(size_t k = 0; k < n; ++k)
          block(offset+i,offset+j)[k] = out[k]*factor[n*(1+p+i+j*p)+k];
      for(size_t k = 0; k < n; ++k)
        gradient[n*(offset+j)+k] = out[k]*gj[k];
    }
    for(size_t j = 0; j < offset; ++j)
      for(size_t k = 0; k < n; ++k)
        gradient[n*j+k] *= factor[k];
    for(size_t k = 0; k < n; ++k)
      out[k] *= factor[k];
    offset += p;
  }
}

inline void likelihood_product::eval
  (double const *points, size_t const n_points, double * __restrict__ outs,
   simple_mem_stack<double> &mem) const {
  if(hessian) return eval_hessian(points, n_points, outs, mem);
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ scales{mem.get(n_points * (1 + n_out_inner))},
         * const __restrict__ outs_inner{scales + n_points};


  // call eval on each of the problems while setting the value of the integrand
  double * const integrands{outs};
  outs += n_points; // outs are now the derivatives
  std::fill(integrands, integrands + n_points, 1);
  {
    double * outs_inner_p{outs_inner};
    size_t pi{};
    for(auto p : problems){
      simple_mem_stack<double>::scope callback_memory(mem);
      p->eval(points, n_points, outs_inner_p, mem);

      for(size_t i = 0; i < n_points; ++i)
        integrands[i] *= outs_inner_p[i];
      outs_inner_p += n_outs[pi] * n_points;
      ++pi;
    }
  }

  // compute the derivatives
  double const * outs_inner_p{outs_inner};
  for(size_t const n_outs_p : n_outs){
    if(n_outs_p > 1){
      // compute the scales to use for the derivatives
      for(size_t i = 0; i < n_points; ++i, ++outs_inner_p)
        scales[i] = integrands[i] > 0 ? integrands[i] / *outs_inner_p : 0;

      // set the derivatives
      for(size_t j = 0; j < n_outs_p - 1; ++j)
        for(size_t i = 0; i < n_points; ++i, ++outs_inner_p, ++outs)
          *outs = *outs_inner_p * scales[i];

    } else
      outs_inner_p += n_points;
  }
}

inline double likelihood_product::log_integrand
  (double const *point, simple_mem_stack<double> &mem) const {
  double out{};
  for(auto p : problems) {
    simple_mem_stack<double>::scope callback_memory(mem);
    out += p->log_integrand(point, mem);
  }
  return out;
}

inline double likelihood_product::log_integrand_grad
  (double const *point, double * __restrict__ grad,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const grad_inner{mem.get(n_vars())};


  std::fill(grad, grad + n_vars(), 0);
  double out{};
  for(auto p : problems){
    simple_mem_stack<double>::scope callback_memory(mem);
    out += p->log_integrand_grad(point, grad_inner, mem);
    for(size_t i = 0; i < n_vars(); ++i)
      grad[i] += grad_inner[i];
  }
  return out;
}

inline void likelihood_product::log_integrand_hess
  (double const *point, double *hess,
   simple_mem_stack<double> &mem) const {
  size_t const n_vars_sq{n_vars() * n_vars()};
  simple_mem_stack<double>::scope scratch(mem);
  double * const hess_inner{mem.get(n_vars_sq)};


  std::fill(hess, hess + n_vars_sq, 0);
  for(auto p : problems){
    simple_mem_stack<double>::scope callback_memory(mem);
    p->log_integrand_hess(point, hess_inner, mem);
    for(size_t i = 0; i < n_vars_sq; ++i)
      hess[i] += hess_inner[i];
  }
}

inline void likelihood_product::post_process
(double *res, simple_mem_stack<double> &mem) const {
  if(hessian) return; // All Hessian blocks are complete at each point.
  double const integral{res[0]};
  res += 1;

  for(auto p : problems){
    size_t const p_n_out{p->n_out()};
    if(p_n_out < 2)
      continue;

    simple_mem_stack<double>::scope scratch(mem);
    double * const cp{mem.get(p_n_out)};

    cp[0] = integral;
    std::copy(res, res + p_n_out - 1, cp + 1);
    simple_mem_stack<double>::scope callback_memory(mem);
    p->post_process(cp, mem);

    if(cp[0] != integral)
      throw std::runtime_error("post_process changed the first element");
    std::copy(cp + 1, cp + p_n_out, res);
    res += p_n_out - 1;
  }
}

} // namespace quadLik::integrands

#endif
