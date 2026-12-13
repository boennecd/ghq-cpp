// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_QUADRATURE_H
#define QUADLIK_QUADRATURE_H

#include "simple-mem-stack.h"
#include <utility>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace quadLik {

inline constexpr size_t default_batch_size = 128;

/// Supply g(x) at the points requested by the rule. The rule defines the
/// domain and integration measure. Fixed rules only require eval() and the
/// dimensions. Adaptation can also use derivatives of log g(x).
struct integrand {
  /// the number of variables
  virtual size_t n_vars() const = 0;
  /// the number of output
  virtual size_t n_out() const = 0;

  /**
   * n_points x n_vars() points at which to evaluate g is passed in points. The
   * output of evaluating g at each point is then written to n_points x n_out()
   * matrix outs. During quadrature, the caller reclaims batch scratch after eval returns.
   * Callbacks must
   * preserve enclosing workspace marks and leave their own marks balanced.
   */
  virtual void eval
    (double const *points, size_t const n_points, double * __restrict__ outs,
     simple_mem_stack<double> &mem) const = 0;

  /// evaluates log g_i for the element chosen for the adaptive method
  virtual double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const {
    throw std::runtime_error("not implemented");
    return 0;
  }

  /**
   * evaluates log g_i and the gradient for the element chosen for the adaptive
   * method
   */
  virtual double log_integrand_grad
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const {
    throw std::runtime_error("not implemented");
    return 0;
  }

  /// evaluates the Hessian of log g_i
  virtual void log_integrand_hess
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const {
    throw std::runtime_error("not implemented");
  }

  /// Optionally post-process the n_out() results. Preserve enclosing workspace
  /// marks, as in eval().
  virtual void post_process
    (double *res, simple_mem_stack<double> &mem) const { }

  virtual ~integrand() = default;
};

/// A rule defines integrate_rule(out, rule, problem, workspace, ...) in its
/// own namespace. It writes one value per output and calls post_process().
/// The output buffer must be disjoint from the integration inputs. Dispatch
/// restores the caller's workspace on return or exception. A rule that keeps
/// live scratch across a callback must give that callback its own scope.
template<class Rule, class... Options>
inline void integrate(double *out, Rule const &rule, integrand const &problem,
                      simple_mem_stack<double> &workspace, Options&&... options) {
  simple_mem_stack<double>::scope rule_memory(workspace);
  integrate_rule(out, rule, problem, workspace, std::forward<Options>(options)...);
}

template<class Rule, class... Options>
inline std::vector<double> integrate(Rule const &rule, integrand const &problem,
                                     simple_mem_stack<double> &workspace, Options&&... options) {
  std::vector<double> result(problem.n_out());
  quadLik::integrate(result.data(), rule, problem, workspace, std::forward<Options>(options)...);
  return result;
}

namespace integrands {

/**
 * The class takes multiple problems g_1(x), g_2(x), ..., g_l(x) and requires
 * strictly positive factor values when computing product derivatives. It assumes
 *
 *  1. the first entries, g_(11)(x), g_(21)(x), ..., g_(l1)(x), are for the
 *     integral
 *
 *       A = int prod_(i = 1)^l g_(i1)(x) dmu(x)
 *
 *  2. the remaining entries are derivatives in the form of
 *
 *       g_i' = d/dz_i g_i(x; z_i).
 *
 * for some fixed vector z_i. The function then returns the estimator of A in
 * the first element and the derivatives of A for each z_i. The latter
 * derivatives are stored in the order the problems are passed and can be
 * computed with
 *
 *   int g_j'(x) / g_(j1)(x)prod_(i = 1)^l g_(i1)(x) dmu(x)
 */
class likelihood_product final : public integrand  {
  std::vector<integrand const *> problems;

  // to avoid the virtual dispatch
  std::vector<size_t> const n_outs
  {
    ([&]{
      std::vector<size_t> out;
      out.reserve(problems.size());
      for(auto p : problems)
        out.emplace_back(p->n_out());
      return out;
    })()
  };

  size_t const v_n_vars{ problems.size() == 0 ? 0 : problems[0]->n_vars() };
  size_t const n_out_inner
    {std::accumulate(
        n_outs.begin(), n_outs.end(), static_cast<size_t>(0))};
  size_t const v_n_out{n_out_inner - problems.size() + 1};

public:
  likelihood_product(std::vector<integrand const *> const &problems);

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

} // namespace integrands
} // namespace quadLik

#include "detail/quadrature-impl.h"

#endif
