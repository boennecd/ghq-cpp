// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_EXTENDED_DERIVATIVE_CHECK_H
#define QUADLIK_EXTENDED_DERIVATIVE_CHECK_H

#include "derivative-check.h"

namespace quadLik::gaussian {

using quadLik::likelihood_outputs;

/**
 * Run check_adaptive_derivatives on output zero at the random-effect points.
 * Supply eval columns [value, gradient, optional full Hessian] with the
 * Hessian in column-major order.
 *
 * Numerically differentiate the first output with respect to the model
 * parameters to check both the gradient and Hessian. Repeat the check
 * after integration. For adaptive quadrature, increase the number of
 * nodes until the quadrature error is small relative to the tolerance.
 *
 * make_problem(theta) returns a problem with its parameters set to theta.
 * The result can own the model and convert to integrand const &.
 * integrate_at(problem) returns all integrated outputs. Apply the same rule
 * on each call and rebuild any parameter-dependent transformations there.
 * For integral failures point_index is zero. For other failures it indexes
 * random_effect_points. All indices are zero-based.
 */
template<class MakeProblem, class Integrate>
derivative_check_result check_extended_derivatives(
  MakeProblem &&make_problem, Integrate &&integrate_at, likelihood_outputs layout,
  std::vector<double> const &theta,
  std::vector<std::vector<double>> const &random_effect_points,
  simple_mem_stack<double> &mem, double abs_tol = 1e-7, double rel_tol = 1e-6,
  double step = 1e-3)
{
  if(theta.empty() || !std::all_of(theta.begin(), theta.end(),
                                  [](double x){ return std::isfinite(x); }))
    throw std::invalid_argument("provide a nonempty vector of finite parameters");
  if(layout != likelihood_outputs::value_gradient && layout != likelihood_outputs::value_gradient_hessian)
    throw std::invalid_argument("unknown likelihood output layout");
  auto const n = theta.size();
  bool const hessian = layout == likelihood_outputs::value_gradient_hessian;
  if(hessian && n > (std::vector<double>().max_size() - 1 - n) / n)
    throw std::length_error("the likelihood Hessian is too large");
  auto const size = 1 + n + (hessian ? n * n : 0);

  // A factory may return a holder that owns the model and its factors.
  auto storage = make_problem(theta);
  integrand const &problem = storage;
  auto check_size = [&](integrand const &p){
    if(p.n_out() != size || p.n_vars() != problem.n_vars())
      throw std::invalid_argument("problem dimensions differ from the likelihood layout or random-effect dimension");
  };
  check_size(problem);
  auto checks = check_adaptive_derivatives(
    problem, random_effect_points, mem, 0, {}, abs_tol, rel_tol, step);

  auto check_outputs = [&](auto evaluate, derivative_check_reference source, std::size_t point_index){
    auto values = [&](integrand const &p){
      auto out = evaluate(p);
      if(out.size() != size)
        throw std::invalid_argument("integration returned the wrong number of likelihood outputs");
      return out;
    };
    auto const reported = values(problem);
    auto scalar = [&](double const *x, double *out){
      std::vector<double> const parameters(x, x + n);
      auto perturbed = make_problem(parameters);
      check_size(perturbed);
      out[0] = values(perturbed)[0];
    };
    auto compare = [&](unsigned order, std::size_t offset, std::vector<double> const &reference){
      for(std::size_t i = 0; i < reference.size(); ++i)
        checks.compare(source, order, point_index, i, reported[offset + i], reference[i], abs_tol, rel_tol);
    };
    // The value supplies the numerical reference at the perturbed parameters.
    if(!std::isfinite(reported[0]))
      checks.compare(source, 0, point_index, 0, reported[0], reported[0], abs_tol, rel_tol);
    compare(1, 1, numerical_jacobian(theta, 1, scalar, step));
    if(hessian){
      auto numerical_gradient = [&](double const *x, double *out){
        auto g = numerical_jacobian(std::vector<double>(x, x + n), 1, scalar, step);
        std::copy(g.begin(), g.end(), out);
      };
      compare(2, 1 + n, numerical_jacobian(theta, n, numerical_gradient, step));
    }
  };
  for(std::size_t j = 0; j < random_effect_points.size(); ++j){
    check_outputs([&](integrand const &p){
      simple_mem_stack<double>::scope scratch(mem);
      std::vector<double> out(size, std::numeric_limits<double>::quiet_NaN());
      p.eval(random_effect_points[j].data(), 1, out.data(), mem);
      return out;
    }, derivative_check_reference::parameter_integrand, j);
  }
  check_outputs(std::ref(integrate_at), derivative_check_reference::integral, 0);
  return checks;
}

} // namespace quadLik::gaussian
#endif
