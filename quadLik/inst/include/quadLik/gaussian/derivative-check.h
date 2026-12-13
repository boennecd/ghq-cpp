// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DERIVATIVE_CHECK_H
#define QUADLIK_DERIVATIVE_CHECK_H

#include "transform.h"
#include "../numerical-differentiation.h"
#include <functional>
#include <numeric>
#include <utility>

namespace quadLik::gaussian {

using derivative_evaluator = std::function<void(double const *, double *)>;

enum class derivative_check_reference {
  quadrature_integrand,
  mode_objective,
  preceding_derivative,
  parameter_integrand,
  integral
};

struct derivative_check_failure {
  derivative_check_reference source;
  unsigned order;
  std::size_t point_index;
  std::size_t component;
  double reported;
  double reference;
};

struct derivative_check_result {
  std::vector<derivative_check_failure> failures;

  void compare(derivative_check_reference source,
               unsigned order, std::size_t p, std::size_t component,
               double reported, double reference, double abs_tol, double rel_tol){
    if(std::isfinite(reported) && std::isfinite(reference)){
      double const scale = std::max(std::abs(reported), std::abs(reference));
      double const error = std::abs(reported - reference);
      if(std::isfinite(error)){
        if(error <= abs_tol + rel_tol * scale)
          return;
      } else if(std::abs(reported / scale - reference / scale) <=
                abs_tol / scale + rel_tol)
        return;
    }
    failures.push_back({source, order, p, component, reported, reference});
  }

  bool passed() const { return failures.empty(); }
};

/**
 * Check eval and the adaptive mode objective at the given points. Use
 * integrand_index to select the zero-based output of eval whose logarithm is
 * log_integrand. Choose points where that output is positive and finite.
 * The check compares the objective values, the gradient against central
 * differences of both eval and the objective, and the Hessian against
 * differences of the gradient.
 * The mode objective is ||x||^2 / 2 - log_integrand(x).
 *
 * Optional callbacks supply successive derivatives of the mode objective
 * starting at order three. Each writes n_vars()^order entries, with the
 * first derivative index varying fastest. Failures use zero-based point and
 * component indices. Order zero covers the objective value comparisons.
 * A component passes when its error is at most abs_tol plus rel_tol times
 * the larger absolute value of the two estimates. Non-finite values fail the
 * check. Exceptions from the callbacks propagate.
 * Agreement at the supplied points checks derivative consistency. Quadrature
 * accuracy and mode convergence require separate tests.
 *
 * Example for a two-variable problem
 *   quadLik::simple_mem_stack<double> mem;
 *   auto result = quadLik::gaussian::check_adaptive_derivatives(
 *     problem, {{0., 0.}, {0.5, -0.5}}, mem);
 *   bool ok = result.passed();
 */
inline derivative_check_result check_adaptive_derivatives(
  integrand const &problem, std::vector<std::vector<double>> const &points,
  simple_mem_stack<double> &mem, std::size_t integrand_index = 0,
  std::vector<derivative_evaluator> const &higher_derivatives = {},
  double abs_tol = 1e-7, double rel_tol = 1e-6, double step = 1e-4)
{
  std::size_t const n = problem.n_vars();
  if(n == 0 || points.empty() || integrand_index >= problem.n_out())
    throw std::invalid_argument("provide points and a valid integrand output");
  if(!std::isfinite(abs_tol) || !std::isfinite(rel_tol) ||
     abs_tol < 0 || rel_tol < 0 || (abs_tol == 0 && rel_tol == 0))
    throw std::invalid_argument("provide finite, nonnegative tolerances with at least one positive");

  adaptive_problem::mode_problem mode(problem, mem);
  std::vector<derivative_evaluator> evaluate{
    [&](double const *x, double *out){
      out[0] = mode.func(x);
    },
    [&](double const *x, double *out){
      mode.grad(x, out);
    },
    [&](double const *x, double *out){
      mode.hess(x, out);
    }
  };
  evaluate.insert(evaluate.end(), higher_derivatives.begin(), higher_derivatives.end());

  double const nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> values(problem.n_out());
  auto eval_objective = [&](double const *x, double *out){
    simple_mem_stack<double>::scope scratch(mem);
    std::fill(values.begin(), values.end(), nan);
    problem.eval(x, 1, values.data(), mem);
    out[0] = std::inner_product(x, x + n, x, 0.) / 2 -
      std::log(values[integrand_index]);
  };

  derivative_check_result result;
  for(std::size_t p = 0; p < points.size(); ++p){
    auto const &point = points[p];
    if(point.size() != n ||
       !std::all_of(point.begin(), point.end(), [](double x){ return std::isfinite(x); }))
      throw std::invalid_argument("each point must contain n_vars() finite coordinates");

    auto compare = [&](derivative_check_reference source, unsigned order,
                       std::size_t component, double reported, double reference){
      result.compare(source, order, p, component, reported, reference, abs_tol, rel_tol);
    };
    double objective;
    evaluate[0](point.data(), &objective);
    double quadrature_objective;
    eval_objective(point.data(), &quadrature_objective);
    compare(derivative_check_reference::quadrature_integrand,
            0, 0, objective, quadrature_objective);
    std::vector<double> gradient(n, nan);
    compare(derivative_check_reference::mode_objective,
            0, 0, mode.grad(point.data(), gradient.data()), objective);
    auto const quadrature_gradient = numerical_jacobian(point, 1, eval_objective, step);
    for(std::size_t i = 0; i < n; ++i)
      compare(derivative_check_reference::quadrature_integrand,
              1, i, gradient[i], quadrature_gradient[i]);

    std::size_t size = 1;
    for(unsigned order = 1; order < evaluate.size(); ++order){
      if(size > std::vector<double>().max_size() / n)
        throw std::length_error("the derivative tensor is too large");
      auto const reference = numerical_jacobian(point, size, evaluate[order - 1], step);
      size *= n;
      auto reported = order == 1 ? std::move(gradient) : std::vector<double>(size, nan);
      if(order > 1)
        evaluate[order](point.data(), reported.data());
      for(std::size_t i = 0; i < size; ++i)
        compare(derivative_check_reference::preceding_derivative,
                order, i, reported[i], reference[i]);
    }
  }
  return result;
}

} // namespace quadLik::gaussian

#endif
