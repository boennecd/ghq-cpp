// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_QUADRATURE_H
#define QUADLIK_QUADRATURE_H

#include "simple-mem-stack.h"
#include <utility>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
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

/// Raw conditional likelihood, gradient and optional full column-major Hessian.
enum class likelihood_outputs { value_gradient, value_gradient_hessian };

namespace likelihood_detail {
inline size_t output_count(size_t p, likelihood_outputs layout) {
  constexpr size_t limit = std::numeric_limits<int>::max();
  if(p >= limit)
    throw std::length_error("Too many likelihood parameters");
  if(layout == likelihood_outputs::value_gradient)
    return 1 + p;
  if(layout != likelihood_outputs::value_gradient_hessian)
    throw std::invalid_argument("Unknown likelihood output layout");
  if(p && p > (limit - 1 - p) / p)
    throw std::length_error("Too many likelihood Hessian entries");
  return 1 + p + p*p;
}

inline size_t parameter_count(size_t outputs, likelihood_outputs layout) {
  if(!outputs || outputs > std::numeric_limits<int>::max())
    throw std::invalid_argument("Invalid likelihood output size");
  size_t const p = layout == likelihood_outputs::value_gradient ?
    outputs - 1 : static_cast<size_t>(std::sqrt(static_cast<double>(outputs - 1)));
  if(output_count(p, layout) != outputs)
    throw std::invalid_argument("Expected a value, gradient and full Hessian");
  return p;
}
} // namespace likelihood_detail

namespace integrands {

/**
 * The full Hessian layout uses the product rule without division and accepts
 * zero factors. The default gradient layout requires strictly positive
 * factor values g_1(x), g_2(x), ..., g_l(x). It assumes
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

  std::vector<size_t> n_outs;
  size_t v_n_vars = 0, v_n_out = 1, n_out_inner = 0;
  bool hessian;

  void eval_hessian(double const *points, size_t n, double *out,
                    simple_mem_stack<double> &mem) const;

public:
  /// The default preserves the original concatenated gradient layout.
  /// For value_gradient_hessian, each factor must supply raw derivatives
  /// directly in eval(), without post-processing. The result uses one
  /// parameter block per factor in input order, including all mixed blocks.
  /// The caller owns the factors and maps shared parameters after integration.
  likelihood_product(std::vector<integrand const *> const &problems,
                     likelihood_outputs layout = likelihood_outputs::value_gradient);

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
