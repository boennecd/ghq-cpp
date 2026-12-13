// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_DETAIL_TRANSFORM_IMPL_H
#define QUADLIK_GAUSSIAN_DETAIL_TRANSFORM_IMPL_H


namespace quadLik::gaussian {

inline adaptive_problem::mode_problem::mode_problem
  (integrand const &problem, simple_mem_stack<double> &mem):
  problem{problem}, mem{mem} { }

inline double adaptive_problem::mode_problem::func(double const *val){
  double out{};
  for(PSQN::psqn_uint i = 0; i < size(); ++i)
    out += val[i] * val[i];
  out /= 2;
  simple_mem_stack<double>::scope callback_memory(mem);
  out -= problem.log_integrand(val, mem);
  return out;
}

inline double adaptive_problem::mode_problem::grad
  (double const * __restrict__ val, double * __restrict__ gr){
  simple_mem_stack<double>::scope callback_memory(mem);
  double const out{-problem.log_integrand_grad(val, gr, mem)};
  std::for_each(gr, gr + size(), [](double &res){ res *= -1; });

  double extra_term{};
  for(PSQN::psqn_uint i = 0; i < size(); ++i){
    extra_term += val[i] * val[i];
    gr[i] += val[i];
  }
  extra_term /= 2;

  return out + extra_term;
}

inline void adaptive_problem::mode_problem::hess(double const *val, double *out){
  simple_mem_stack<double>::scope callback_memory(mem);
  problem.log_integrand_hess(val, out, mem);
  size_t const n = size();
  std::transform(out, out + n * n, out, [](double x){ return -x; });
  for(size_t i = 0; i < n; ++i)
    out[i + i * n] += 1;
}

inline adaptive_problem::adaptive_problem
  (integrand const &problem, simple_mem_stack<double> &mem,
   double const rel_eps, PSQN::psqn_uint const max_it, double const c1,
   double const c2, double const gr_tol):
  problem{problem} {
    // attempt to find the mode
    mode_problem my_mode_problem(problem, mem);
    mu.zeros(n_vars());

    simple_mem_stack<double>::scope scratch(mem);
    double *bfgs_mem{mem.get(PSQN::bfgs_n_wmem(n_vars()))};

    auto res = PSQN::bfgs
      (my_mode_problem, mu.memptr(), bfgs_mem, rel_eps, max_it, c1, c2, 0L,
       gr_tol);

    bool succeeded = res.info == PSQN::info_code::converged;
    if(succeeded){
      // we compute the Hessian
      arma::mat hess(mem.get(2 * n_vars() * n_vars()), n_vars(), n_vars(),
                     false),
            hess_inv(hess.end(), n_vars(), n_vars(), false);
      my_mode_problem.hess(mu.memptr(), hess.memptr());

      if((succeeded = arma::inv_sympd(hess_inv, hess))){
        succeeded = arma::chol(C, hess_inv);

        sq_C_deter = 1;
        for(arma::uword i = 0; i < C.n_cols; ++i)
          sq_C_deter *= C(i, i);
      }
    }

    if(!succeeded){
      // perform the computation with a non-adaptive version
      mu.zeros(n_vars());
      C.zeros(n_vars(), n_vars());
      C.diag() += 1;
      sq_C_deter = 1;
    }
  }

inline void adaptive_problem::eval
  (double const *points, size_t const n_points, double * __restrict__ outs,
   simple_mem_stack<double> &mem) const {
  /// transform the points
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__
    points_trans{mem.get(n_vars() * n_points + n_points)};
  double * const __restrict__ fac{points_trans + n_vars() * n_points};

  // do the matrix product points.C
  std::copy(points, points + n_points * n_vars(), points_trans);
  {
    int const m = n_points, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, C.memptr(), &n,
       points_trans, &m);
  }

  // add the mode
  for(size_t j = 0; j < n_vars(); ++j)
    std::for_each
      (points_trans + j * n_points, points_trans + (j + 1) * n_points,
       [&](double &lhs){ lhs += mu[j]; });

  // evaluate the inner part

  simple_mem_stack<double>::scope callback_memory(mem);
  problem.eval(points_trans, n_points, outs, mem);

  // add the additional weight
  std::fill(fac, fac + n_points, 0);
  for(size_t j = 0; j < n_vars(); ++j){
    size_t const offset{j * n_points};
    for(size_t i = 0; i < n_points; ++i)
      fac[i] +=
        points[i + offset] * points[i + offset]
        - points_trans[i + offset] * points_trans[i + offset];
  }

  std::for_each
    (fac, fac + n_points,
     [&](double &res) { res = std::exp(res / 2) * sq_C_deter; });

  for(size_t j = 0; j < n_out(); ++j)
    for(size_t i = 0; i < n_points; ++i)
      outs[i + j * n_points] *= fac[i];
}

inline void adaptive_problem::post_process
  (double *res, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope callback_memory(mem);
  problem.post_process(res, mem);
}

template<bool comp_grad>
rescale_problem<comp_grad>::rescale_problem
  (arma::mat const &Sigma, integrand const &inner_problem):
  Sigma_chol{arma::chol(Sigma)}, inner_problem{inner_problem} {
    if(n_out_inner < 1)
      throw std::invalid_argument("n_out_inner < 1");
    if(inner_problem.n_vars() != n_vars())
      throw std::invalid_argument("inner_problem.n_vars() != n_vars()");
  }

template<bool comp_grad>
void rescale_problem<comp_grad>::eval
  (double const *points, size_t const n_points, double * __restrict__ outs,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ us{mem.get(n_points * n_vars())};


  // do the matrix product points.chol(Sigma)
  std::copy(points, points + n_points * n_vars(), us);
  {
    int const m = n_points, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, Sigma_chol.memptr(), &n,
       us, &m);
  }

  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.eval(us, n_points, outs, mem);

  if constexpr(comp_grad){
    // compute the weighted outer products
    double const * const integrands{outs};
    outs += n_points * n_out_inner;
    size_t out_offset{};
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t k = 0; k <= j; ++k, ++out_offset)
        for(size_t i = 0; i < n_points; ++i)
          outs[i + out_offset * n_points] =
            integrands[i] * points[i + k * n_points] * points[i + j * n_points];
  }
}

template<bool comp_grad>
double * rescale_problem<comp_grad>::rescale
  (double const *point, simple_mem_stack<double> &mem) const {
  double * const __restrict__ u{mem.get(n_vars())};

  std::copy(point, point + n_vars(), u);
  {
    int const m = 1, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, Sigma_chol.memptr(), &n,
       u, &m);
  }
  return u;
}

template<bool comp_grad>
double rescale_problem<comp_grad>::log_integrand
  (double const *point, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  return inner_problem.log_integrand(u, mem);
}

template<bool comp_grad>
double rescale_problem<comp_grad>::log_integrand_grad
  (double const *point, double * __restrict__ gr,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  double const out{inner_problem.log_integrand_grad(u, gr, mem)};

  // compute gr <- Sigma_chol.gr
  {
    int const m = 1, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_L{'L'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_L, &c_U, &c_N, &c_N, &n, &m, &alpha, Sigma_chol.memptr(), &n,
       gr, &n);
  }

  return out;
}

template<bool comp_grad>
void rescale_problem<comp_grad>::log_integrand_hess
  (double const *point, double * __restrict__ hess,
   simple_mem_stack<double>&mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.log_integrand_hess(u, hess, mem);

  // compute hess <- Sigma_chol.hess.Sigma_chol^T
  {
    int const m = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'}, c_T{'T'}, c_L{'L'};
    quadLik::detail::triangular_multiply
      (&c_L, &c_U, &c_N, &c_N, &m, &m, &alpha, Sigma_chol.memptr(), &m,
       hess, &m);
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_T, &c_N, &m, &m, &alpha, Sigma_chol.memptr(), &m,
       hess, &m);
  }
}

template<bool comp_grad>
void rescale_problem<comp_grad>::post_process
  (double *res, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.post_process(res, mem);
  if constexpr(!comp_grad)
    return;

  double const integral{res[0]};
  res += inner_problem.n_out();

  arma::mat outer_int(n_vars(), n_vars());
  {
    double * res_ij{res};
    for(arma::uword j = 0; j < outer_int.n_cols; ++j, ++res_ij){
      for(arma::uword i = 0; i < j; ++i, ++res_ij){
        outer_int(i, j) = *res_ij / 2;
        outer_int(j, i) = *res_ij / 2;
      }
      outer_int(j, j) = (*res_ij - integral) / 2;
    }
  }

  arma::mat lhs(res, n_vars(), n_vars(), false, true);
  lhs = arma::solve
    (arma::trimatu(Sigma_chol),
     arma::solve(arma::trimatu(Sigma_chol), outer_int).t());
}

template<bool comp_grad>
rescale_shift_problem<comp_grad>::rescale_shift_problem
  (arma::mat const &Sigma, arma::vec const &m, integrand const &inner_problem):
  m{m}, Sigma_chol{arma::chol(Sigma)}, inner_problem{inner_problem} {
    if(n_out_inner < 1)
      throw std::invalid_argument("n_out_inner < 1");
    if(inner_problem.n_vars() != n_vars())
      throw std::invalid_argument("inner_problem.n_vars() != n_vars()");
    if(m.n_elem != Sigma_chol.n_rows)
      throw std::invalid_argument("m.n_elem != Sigma_chol.n_rows");
  }

template<bool comp_grad>
void rescale_shift_problem<comp_grad>::eval
  (double const *points, size_t const n_points, double * __restrict__ outs,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ us{mem.get(n_points * n_vars())};


  // do the matrix product points.chol(Sigma)
  std::copy(points, points + n_points * n_vars(), us);
  {
    int const m = n_points, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, Sigma_chol.memptr(), &n,
       us, &m);
  }

  for(size_t j = 0; j < n_vars(); ++j)
    for(size_t i = 0; i < n_points; ++i)
      us[i + j * n_points] += m[j];

  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.eval(us, n_points, outs, mem);

  if constexpr(comp_grad){
    // compute the weighted points
    double const * const integrands{outs};
    outs += n_points * n_out_inner;
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t i = 0; i < n_points; ++i)
        outs[i + j * n_points] = integrands[i] *  points[i + j * n_points];

    // compute the weighted outer products
    outs += n_points * n_vars();
    size_t out_offset{};
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t k = 0; k <= j; ++k, ++out_offset)
        for(size_t i = 0; i < n_points; ++i)
          outs[i + out_offset * n_points] =
            integrands[i] * points[i + k * n_points] * points[i + j * n_points];
  }
}

template<bool comp_grad>
double * rescale_shift_problem<comp_grad>::rescale_center
  (double const *point, simple_mem_stack<double> &mem) const {
  double * const __restrict__ u{mem.get(n_vars())};

  std::copy(point, point + n_vars(), u);
  {
    int const m = 1, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, Sigma_chol.memptr(), &n,
       u, &m);
  }

  for(size_t i = 0; i < n_vars(); ++i)
    u[i] += m[i];

  return u;
}

template<bool comp_grad>
double rescale_shift_problem<comp_grad>::log_integrand
  (double const *point, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale_center(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  return inner_problem.log_integrand(u, mem);
}

template<bool comp_grad>
double rescale_shift_problem<comp_grad>::log_integrand_grad
  (double const *point, double * __restrict__ gr,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale_center(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  double const out{inner_problem.log_integrand_grad(u, gr, mem)};

  // compute gr <- Sigma_chol.gr
  {
    int const m = 1, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_L{'L'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_L, &c_U, &c_N, &c_N, &n, &m, &alpha, Sigma_chol.memptr(), &n,
       gr, &n);
  }

  return out;
}

template<bool comp_grad>
void rescale_shift_problem<comp_grad>::log_integrand_hess
  (double const *point, double * __restrict__ hess,
   simple_mem_stack<double>&mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale_center(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.log_integrand_hess(u, hess, mem);

  // compute hess <- Sigma_chol.hess.Sigma_chol^T
  {
    int const m = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'}, c_T{'T'}, c_L{'L'};
    quadLik::detail::triangular_multiply
      (&c_L, &c_U, &c_N, &c_N, &m, &m, &alpha, Sigma_chol.memptr(), &m,
       hess, &m);
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_T, &c_N, &m, &m, &alpha, Sigma_chol.memptr(), &m,
       hess, &m);
  }
}

template<bool comp_grad>
void rescale_shift_problem<comp_grad>::post_process
  (double *res, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.post_process(res, mem);
  if constexpr(!comp_grad)
    return;

  double const integral{res[0]};
  res += inner_problem.n_out();

  {
    arma::vec rhs(res, n_vars()), lhs(res, n_vars(), false);
    lhs = arma::solve(arma::trimatu(Sigma_chol), rhs);
  }

  res += n_vars();

  arma::mat outer_int(n_vars(), n_vars());
  {
    double * res_ij{res};
    for(arma::uword j = 0; j < outer_int.n_cols; ++j, ++res_ij){
      for(arma::uword i = 0; i < j; ++i, ++res_ij){
        outer_int(i, j) = *res_ij / 2;
        outer_int(j, i) = *res_ij / 2;
      }
      outer_int(j, j) = (*res_ij - integral) / 2;
    }
  }
  arma::mat lhs(res, n_vars(), n_vars(), false, true);

  lhs = arma::solve
    (arma::trimatu(Sigma_chol),
     arma::solve(arma::trimatu(Sigma_chol), outer_int).t());
}

} // namespace quadLik::gaussian

#endif
