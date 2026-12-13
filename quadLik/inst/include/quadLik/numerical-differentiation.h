// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_NUMERICAL_DIFFERENTIATION_H
#define QUADLIK_NUMERICAL_DIFFERENTIATION_H

#include <psqn.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace quadLik {

/**
 * Approximate the Jacobian of a vector function with PSQN's central
 * differences and Richardson extrapolation. The callable writes n_out
 * values to its second argument. The output is column-major, with one
 * column per input coordinate.
 *
 * The step starts at max(step, abs(x) * step) for each coordinate x.
 * PSQN divides the step by scale at each refinement, up to order times.
 * PSQN stops refining each output component when its error estimate is
 * below max(tol, abs(f(x)) * tol).
 */
template<class Function>
std::vector<double> numerical_jacobian(
  std::vector<double> point, std::size_t n_out, Function &&evaluate,
  double step = 1e-4, unsigned order = 6, double scale = 2., double tol = 1e-8)
{
  if(!std::isfinite(step) || step <= 0 ||
     !std::all_of(point.begin(), point.end(), [](double x){
       return std::isfinite(x);
     }))
    throw std::invalid_argument("the point and positive step must be finite");
  if(!std::isfinite(scale) || scale <= 1 || !std::isfinite(tol) || tol <= 0)
    throw std::invalid_argument("provide a finite scale above one and a finite positive tolerance");

  if(n_out == 0 || point.empty())
    return {};
  constexpr auto max_unsigned = std::numeric_limits<unsigned>::max();
  if(order > max_unsigned - 3 || n_out > max_unsigned / (3 + order) ||
     point.size() > std::vector<double>().max_size() / n_out)
    throw std::length_error("the Jacobian or PSQN working memory is too large");

  double const nan = std::numeric_limits<double>::quiet_NaN();
  std::size_t coordinate = 0;
  auto evaluate_coordinate = [&](double value, double *out){
    point[coordinate] = value;
    std::fill_n(out, n_out, nan);
    evaluate(point.data(), out);
  };
  using extrapolation = PSQN::richardson_extrapolation<decltype(evaluate_coordinate)>;
  auto const n_components = static_cast<unsigned>(n_out);
  std::vector<double> workspace(extrapolation::n_wk_mem(n_components, order));
  extrapolation differentiate(evaluate_coordinate, order, workspace.data(),
                              step, scale, tol, n_components);

  std::vector<double> result(n_out * point.size());
  for(; coordinate < point.size(); ++coordinate){
    double const value = point[coordinate];
    differentiate(value, result.data() + coordinate * n_out);
    point[coordinate] = value;
  }
  return result;
}

} // namespace quadLik

#endif
