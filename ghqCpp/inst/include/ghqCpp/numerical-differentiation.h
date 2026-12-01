#ifndef GHQCPP_NUMERICAL_DIFFERENTIATION_H
#define GHQCPP_NUMERICAL_DIFFERENTIATION_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ghqCpp {

/**
 * Approximate the Jacobian of a vector function with central differences and
 * Richardson extrapolation. The callable writes n_out values to its second
 * argument. The output is column-major, with one column per input coordinate.
 * A non-finite evaluation produces a non-finite derivative.
 */
template<class Function>
std::vector<double> numerical_jacobian(
  std::vector<double> point, std::size_t n_out, Function &&evaluate,
  double step = 1e-3, unsigned refinements = 3)
{
  if(!std::isfinite(step) || step <= 0 ||
     !std::all_of(point.begin(), point.end(), [](double x){
       return std::isfinite(x);
     }))
    throw std::invalid_argument("the point and positive step must be finite");

  if(n_out == 0 || point.empty())
    return {};
  auto const max_columns = std::vector<double>().max_size() / n_out;
  if(point.size() > max_columns || refinements >= max_columns)
    throw std::length_error("the Jacobian or extrapolation table is too large");

  double const nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> result(n_out * point.size());
  std::vector<double> table(n_out * (std::size_t(refinements) + 1));
  std::vector<double> upper(n_out), lower(n_out);

  for(std::size_t j = 0; j < point.size(); ++j){
    double const x = point[j];
    double h = step * std::max(1., std::abs(x));
    for(std::size_t level = 0; level <= refinements; ++level, h /= 2){
      double const hi = x + h, lo = x - h;
      double *column = table.data() + level * n_out;
      if(!std::isfinite(hi - lo) || hi <= x || lo >= x){
        if(level == 0)
          std::fill_n(table.data(), n_out, nan);
        break;
      }
      std::fill(upper.begin(), upper.end(), nan);
      std::fill(lower.begin(), lower.end(), nan);
      point[j] = hi;
      evaluate(point.data(), upper.data());
      point[j] = lo;
      evaluate(point.data(), lower.data());
      for(std::size_t i = 0; i < n_out; ++i)
        column[i] = (upper[i] - lower[i]) / (hi - lo);

      double factor = 4;
      for(std::size_t k = level; k > 0; --k, factor *= 4){
        double *coarse = table.data() + (k - 1) * n_out;
        double const *fine = coarse + n_out;
        for(std::size_t i = 0; i < n_out; ++i)
          coarse[i] = fine[i] + (fine[i] - coarse[i]) / (factor - 1);
      }
    }
    point[j] = x;
    std::copy_n(table.data(), n_out, result.data() + j * n_out);
  }

  return result;
}

} // namespace ghqCpp

#endif
