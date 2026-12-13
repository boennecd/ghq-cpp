// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_INTEGRAND_EXPECTED_SURVIVAL_IMPL_H
#define QUADLIK_INTEGRAND_EXPECTED_SURVIVAL_IMPL_H

namespace quadLik {

template<bool comp_grad>
expected_survival_term<comp_grad>::expected_survival_term
  (arma::vec const &eta, arma::vec const &weights, arma::mat const &M):
  eta{eta}, weights{weights}, M{M} {
    if(eta.n_elem != weights.n_elem)
      throw std::invalid_argument("eta.n_elem != weights.n_elem");
    else if(eta.n_elem != M.n_rows)
      throw std::invalid_argument("eta.n_elem != M.n_rows");
  }

template<bool comp_grad>
void expected_survival_term<comp_grad>::eval
  (double const *points, size_t const n_points, double * __restrict__ outs,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  size_t const n_lps = M.n_rows;
  double * const __restrict__ lps{comp_grad ? outs + n_points
                                            : mem.get(n_lps * n_points)};

  // add the offset
  for(size_t i = 0; i < n_lps; ++i)
    std::fill(lps + i * n_points, lps + (i + 1) * n_points, eta[i]);

  // add the terms from the random effects
  {
    double const * m{M.begin()};
    for(size_t k = 0; k < n_vars(); ++k)
      for(size_t i = 0; i < n_lps; ++i)
        for(size_t j = 0; j < n_points; ++j)
          lps[j + i * n_points] += m[i + k * n_lps] * points[j + k * n_points];
  }

  // Sum each hazard as we evaluate it. Keep the weighted hazards only
  // when the gradient uses them below.
  std::fill(outs, outs + n_points, 0);
  for(size_t i = 0; i < n_lps; ++i){
    double const weight = -weights[i];
    for(size_t j = 0; j < n_points; ++j){
      size_t const idx = j + i * n_points;
      double const hazard = weight * std::exp(lps[idx]);
      if constexpr(comp_grad)
        lps[idx] = hazard;
      outs[j] += hazard;
    }
  }
  for(size_t j = 0; j < n_points; ++j)
    outs[j] = std::exp(outs[j]);

  if constexpr(comp_grad){
    double * const __restrict__ d_lps{outs + n_points};

    // finish the computation of the derivatives w.r.t. each linear predictor
    for(size_t i = 0; i < n_lps; ++i)
      for(size_t j = 0; j < n_points; ++j)
        d_lps[j + i * n_points] *= outs[j];

    // the derivatives w.r.t. eta are already set
    outs += n_points;

    // compute the derivatives w.r.t. M
    outs += n_points * n_lps;

    for(size_t k = 0; k < n_vars(); ++k)
      for(size_t i = 0; i < n_lps; ++i)
        for(size_t j = 0; j < n_points; ++j)
          outs[j + i * n_points + k * n_points * n_lps] =
            d_lps[j + i * n_points] * points[j + k * n_points];

  }
}

template<bool comp_grad>
double expected_survival_term<comp_grad>::log_integrand
  (double const *point, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  size_t const n_lps = M.n_rows;
  double * const __restrict__ lp{mem.get(n_lps)};
  std::copy(eta.begin(), eta.end(), lp);

  int const i_n_vars = n_vars(), i_n_lps = n_lps;
  constexpr double d_ONE{1};
  constexpr int i_ONE{1};
  constexpr char trans{'N'};

  arma::blas::gemv
    (&trans, &i_n_lps, &i_n_vars, &d_ONE, M.begin(), &i_n_lps,
     point, &i_ONE, &d_ONE, lp, &i_ONE);

  double out{};
  for(size_t i = 0; i < n_lps; ++i)
    out -= weights[i] * std::exp(lp[i]);

  return out;
}

template<bool comp_grad>
double expected_survival_term<comp_grad>::log_integrand_grad
  (double const *point, double * __restrict__ grad,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  size_t const n_lps = M.n_rows;
  double * const __restrict__ lp{mem.get(n_lps)};
  std::copy(eta.begin(), eta.end(), lp);

  int const i_n_vars = n_vars(), i_n_lps = n_lps;
  constexpr double d_ONE{1};
  constexpr int i_ONE{1};
  {
    constexpr char trans{'N'};
    arma::blas::gemv
      (&trans, &i_n_lps, &i_n_vars, &d_ONE, M.begin(), &i_n_lps,
       point, &i_ONE, &d_ONE, lp, &i_ONE);
  }

  double out{};
  for(size_t i = 0; i < n_lps; ++i){
    lp[i] = -weights[i] * std::exp(lp[i]); // the derivative w.r.t. lp
    out += lp[i];
  }

  std::fill(grad, grad + n_vars(), 0);
  {
    constexpr char trans{'T'};
    arma::blas::gemv
      (&trans, &i_n_lps, &i_n_vars, &d_ONE, M.begin(), &i_n_lps,
       lp, &i_ONE, &d_ONE, grad, &i_ONE);
  }

  return out;
}

template<bool comp_grad>
void expected_survival_term<comp_grad>::log_integrand_hess
  (double const *point, double *hess, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  size_t const n_lps = M.n_rows;
  double * const __restrict__ lp{mem.get(n_lps)};
  std::copy(eta.begin(), eta.end(), lp);

  int const i_n_vars = n_vars(), i_n_lps = n_lps;
  constexpr double d_ONE{1};
  constexpr int i_ONE{1};
  constexpr char trans{'N'};
    arma::blas::gemv
      (&trans, &i_n_lps, &i_n_vars, &d_ONE, M.begin(), &i_n_lps,
       point, &i_ONE, &d_ONE, lp, &i_ONE);

  for(size_t i = 0; i < n_lps; ++i)
    lp[i] = -weights[i] * std::exp(lp[i]);

  // TODO: do this smarter
  arma::mat H(hess, n_vars(), n_vars(), false, true);
  arma::mat dum(n_lps, n_lps, arma::fill::zeros);
  for(arma::uword i = 0; i < n_lps; ++i)
    dum(i, i) = lp[i];

  H = M.t() * dum * M;
}

} // namespace quadLik

#endif
