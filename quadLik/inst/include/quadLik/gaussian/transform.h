#ifndef QUADLIK_GAUSSIAN_TRANSFORM_H
#define QUADLIK_GAUSSIAN_TRANSFORM_H

#include "../quadrature.h"
#include <RcppArmadillo.h>
#include "../detail/blas.h"
#include <psqn-bfgs.h>

namespace quadLik::gaussian {

/**
 * Takes the integral
 *
 *   int phi(x)g(x)dx
 *
 * and makes is adaptive by working with
 *
 *   int phi(x, mu, Psi)phi(x, mu, Psi)^(-1)phi(x)g(x)dx
 *
 * where mu is the mode of the log of the integrand and Psi is the inverse of
 * the negative Hessian of the log of the integrand. This is then transformed to
 *
 *   |Psi|^(1/2)int phi(x)[phi(x)^(-1)phi(mu + C.x)g(mu + C.x)]dx
 *                        |-----------------------------------|
 *                                        h(x)
 *
 * where C.C^T = Psi is the Cholesky decomposition of Psi.
 */
class adaptive_problem final : public quadrature_problem  {
  quadrature_problem const &problem;
  size_t const v_n_vars{problem.n_vars()},
               v_n_out{problem.n_out()};

  /**
   * the Cholesky decomposition of the -H^(-1) where H is the Hessian at the
   * mode
   */
  arma::mat C;
  /// the mode
  arma::vec mu;
  /// the square root of the determinant of C^T.C
  double sq_C_deter;

public:
  /// class used to find the mode
  class mode_problem final : public PSQN::problem {
    quadrature_problem const &problem;
    simple_mem_stack<double> &mem;
    PSQN::psqn_uint const v_n_vars = problem.n_vars();

  public:
    mode_problem(quadrature_problem const &problem, simple_mem_stack<double> &mem);

    PSQN::psqn_uint size() const { return v_n_vars; }
    double func(double const *val);

    double grad(double const * __restrict__ val,
                double       * __restrict__ gr);
    void hess(double const *val, double *out);
  };

  adaptive_problem
    (quadrature_problem const &problem, simple_mem_stack<double> &mem,
     double const rel_eps = 1e-6, PSQN::psqn_uint const max_it = 1000L,
     double const c1 = .0001, double const c2 = .9, double const gr_tol = -1);

  size_t n_vars() const { return v_n_vars; }
  size_t n_out() const { return v_n_out; }

  void eval
  (double const *points, size_t const n_points, double * __restrict__ outs,
   simple_mem_stack<double> &mem) const;

  void post_process(double *res, simple_mem_stack<double> &mem) const;
};

/**
 * Rescales a problem from and to
 *
 *   A = int phi(x; 0, Sigma)g(x) dx = int phi(x)g(C.x) dx
 *
 * where C.C^T = Sigma is the Cholesky decomposition. If the passed problem
 * is multivariate, then it is assumed that the first element of the output
 * is the integrand of A of interest.
 *
 * The derivatives w.r.t. Sigma can be computed and are appended after those of
 * g. These are given by
 *
 *   1/2 Sigma^(-1)
 *     [int (x.x^T - Sigma) phi(x; 0, Sigma)g(x)dx]Sigma^(-1)
 *    = 1/2 C^(-T)[int (x.x^T - I) phi(x)g(C.x)dx]C^(-1)
 *
 * so we need to compute
 *
 *   int x.x^T phi(x)g(C.x)dx
 *
 * Thus, this is stored as the last elements and the final derivatives can be
 * computed with the post_process member function. Only the upper triangle is
 * stored during the quadrature.
 */
template<bool comp_grad = false>
class rescale_problem final : public quadrature_problem  {
  arma::mat const Sigma_chol;
  quadrature_problem const &inner_problem;

  size_t const v_n_vars = Sigma_chol.n_cols,
            n_out_inner{inner_problem.n_out()},
                v_n_out{comp_grad ? n_out_inner + v_n_vars * v_n_vars
                                  : n_out_inner};

  double * rescale(double const *point, simple_mem_stack<double> &mem) const;

public:
  rescale_problem(arma::mat const &Sigma, quadrature_problem const &inner_problem);

  size_t n_vars() const { return v_n_vars; }
  size_t n_out() const { return v_n_out; }

  void eval
    (double const *points, size_t const n_points, double * __restrict__ outs,
     simple_mem_stack<double> &mem) const;

  double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const;

  double log_integrand_grad
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const;

  void log_integrand_hess
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const;

  /**
   * computes the derivatives w.r.t. Sigma given the final output and assuming
   * that the first element is the integral value.
   */
  void post_process(double *res, simple_mem_stack<double> &mem) const;
};

/**
 * Like rescale_problem but for
 *
 *   A = int phi(x; m, Sigma)g(x) dx = int phi(x)g(C.x + m) dx
 *
 * The derivatives are w.r.t. Sigma and m. The derivatives for m are first.
 * This requires that we compute
 *
 *   int x phi(x)g(C.x + m)dx
 */
template<bool comp_grad = false>
class rescale_shift_problem final : public quadrature_problem  {
  arma::vec const &m;
  arma::mat const Sigma_chol;
  quadrature_problem const &inner_problem;

  size_t const v_n_vars = Sigma_chol.n_cols,
    n_out_inner{inner_problem.n_out()},
    v_n_out{comp_grad ? n_out_inner + v_n_vars * (v_n_vars + 1)
                      : n_out_inner};

  double * rescale_center
    (double const *point, simple_mem_stack<double> &mem) const;

public:
  rescale_shift_problem
    (arma::mat const &Sigma, arma::vec const &m,
     quadrature_problem const &inner_problem);

  size_t n_vars() const { return v_n_vars; }
  size_t n_out() const { return v_n_out; }

  void eval
    (double const *points, size_t const n_points, double * __restrict__ outs,
     simple_mem_stack<double> &mem) const;

  double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const;

  double log_integrand_grad
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const;

  void log_integrand_hess
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const;

  void post_process(double *res, simple_mem_stack<double> &mem) const;
};

} // namespace quadLik::gaussian

#include "detail/transform-impl.h"

#endif
