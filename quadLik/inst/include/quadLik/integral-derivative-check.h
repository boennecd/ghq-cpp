#ifndef QUADLIK_INTEGRAL_DERIVATIVE_CHECK_H
#define QUADLIK_INTEGRAL_DERIVATIVE_CHECK_H

#include "numerical-differentiation.h"

namespace quadLik {

enum class derivative_check_reference {
  quadrature_integrand,
  mode_objective,
  preceding_derivative,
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

enum class integral_outputs { value, value_gradient, value_hessian, value_gradient_hessian };

/**
 * Check one integrated output vector against a scalar integral at parameters.
 * Supply the value followed by the requested blocks in parameter order.
 * Store the full Hessian column-major. Rebuild parameter-dependent transforms
 * in value_at, including the adaptive mode and scale, on every call.
 * The reference for both derivatives uses only the scalar integral.
 * Failures use point_index zero and a zero-based index within the block.
 */
template<class ScalarIntegral>
derivative_check_result check_integral_derivatives(
  std::vector<double> const &parameters, ScalarIntegral &&value_at,
  std::vector<double> const &reported, integral_outputs layout,
  double abs_tol = 1e-7, double rel_tol = 1e-6, double step = 1e-3)
{
  auto const n = parameters.size();
  if(n == 0 || !std::all_of(parameters.begin(), parameters.end(),
                            [](double x){ return std::isfinite(x); }))
    throw std::invalid_argument("provide a nonempty vector of finite parameters");
  if(!std::isfinite(step) || step <= 0 || !std::isfinite(abs_tol) ||
     !std::isfinite(rel_tol) || abs_tol < 0 || rel_tol < 0 ||
     (abs_tol == 0 && rel_tol == 0))
    throw std::invalid_argument("provide a positive step and valid tolerances");

  bool const gradient = layout == integral_outputs::value_gradient ||
    layout == integral_outputs::value_gradient_hessian;
  bool const hessian = layout == integral_outputs::value_hessian ||
    layout == integral_outputs::value_gradient_hessian;
  if(!gradient && !hessian && layout != integral_outputs::value)
    throw std::invalid_argument("unknown integral output layout");
  auto const offset = 1 + (gradient ? n : 0);
  if((hessian && n > (reported.max_size() - offset) / n) ||
     reported.size() != offset + (hessian ? n * n : 0))
    throw std::invalid_argument("integrated output length differs from the requested layout");

  derivative_check_result result;
  auto compare = [&](unsigned order, std::size_t component, double actual, double reference){
    result.compare(derivative_check_reference::integral, order, 0, component,
                   actual, reference, abs_tol, rel_tol);
  };
  compare(0, 0, reported[0], value_at(parameters));
  auto scalar = [&](double const *x, double *out){
    out[0] = value_at(std::vector<double>(x, x + n));
  };
  if(gradient){
    auto const reference = numerical_jacobian(parameters, 1, scalar, step);
    for(std::size_t i = 0; i < n; ++i)
      compare(1, i, reported[1 + i], reference[i]);
  }
  if(hessian){
    auto numerical_gradient = [&](double const *x, double *out){
      auto const g = numerical_jacobian(std::vector<double>(x, x + n), 1, scalar, step);
      std::copy(g.begin(), g.end(), out);
    };
    auto const reference = numerical_jacobian(parameters, n, numerical_gradient, step);
    for(std::size_t i = 0; i < reference.size(); ++i)
      compare(2, i, reported[offset + i], reference[i]);
  }
  return result;
}

} // namespace quadLik

#endif
