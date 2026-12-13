// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_ACCUMULATE_BATCH_H
#define QUADLIK_DETAIL_ACCUMULATE_BATCH_H

#include "../quadrature.h"
#include <armadillo>

namespace quadLik::detail {

inline void accumulate_batch(double *res, size_t n_res, double *outs,
                             size_t n_points, double const *points, double const *weights,
                             integrand const &problem, simple_mem_stack<double> &mem) {
  {
    simple_mem_stack<double>::scope callback_memory(mem);
    problem.eval(points, n_points, outs, mem);
  }

  char const trans{'T'};
  int const i_n_points = n_points, i_n_res = n_res, incxy{1};
  double const alpha{1};

  arma::blas::gemv
    (&trans, &i_n_points, &i_n_res, &alpha, outs, &i_n_points, weights,
     &incxy, &alpha, res, &incxy);
}

} // namespace quadLik::detail

#endif
