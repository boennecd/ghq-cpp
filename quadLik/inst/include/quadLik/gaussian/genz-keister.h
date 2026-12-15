// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GENZ_KEISTER_H
#define QUADLIK_GENZ_KEISTER_H

#include "../detail/accumulate-batch.h"
#include <limits>
#include "detail/genz-keister-data.h"
#include <array>

namespace quadLik::gaussian {
namespace detail {
inline void check_sparse_batch(size_t dim, size_t outputs, size_t target_size) {
  if(dim == 0 || dim > 512 || target_size == 0)
    throw std::invalid_argument("Supply 1 to 512 variables and a positive batch size");
  constexpr auto blas_max = std::numeric_limits<int>::max();
  if(target_size > blas_max || outputs > blas_max ||
     target_size > std::vector<double>().max_size() / (dim + 1 + outputs))
    throw std::invalid_argument("Smolyak batch exceeds supported dimensions");
}

} // namespace detail

class genz_keister_grid;
/// Write n_out() values to a result buffer disjoint from the integration inputs.
inline void integrate_rule(double * __restrict__ res, genz_keister_grid const &grid, integrand const &problem,
                simple_mem_stack<double> &mem);

/// Owns the standardized nodes and signed weights for repeated integrations.
class genz_keister_grid {
  size_t dimension, batch_size;
  std::vector<double> points, weights;

  genz_keister_grid(size_t dim, size_t size) : dimension(dim), batch_size(size) { }
  friend genz_keister_grid make_genz_keister_grid(size_t, size_t, size_t);

public:
  size_t n_points() const { return weights.size(); }
  size_t storage_bytes() const {
    return sizeof(*this) + (points.capacity() + weights.capacity()) * sizeof(double);
  }

  friend void integrate_rule(double * __restrict__ res, genz_keister_grid const &grid,
                  integrand const &problem, simple_mem_stack<double> &mem) {
    if(problem.n_vars() != grid.dimension)
      throw std::invalid_argument("Genz-Keister grid dimension differs from the problem");
    size_t const outputs = problem.n_out();
    if(outputs == 0)
      return;
    size_t const capacity = std::min(grid.batch_size, grid.n_points());
    detail::check_sparse_batch(grid.dimension, outputs, capacity);
    double *outs = mem.get(capacity * outputs);
    std::fill_n(res, outputs, 0.);
    for(size_t start = 0; start < grid.n_points();) {
      size_t const n = std::min(capacity, grid.n_points() - start);
      // Each batch directly views the next contiguous block of stored coordinates.
      quadLik::detail::accumulate_batch(res, outputs, outs, n, grid.points.data() + start * grid.dimension,
                               grid.weights.data() + start, problem, mem);
      start += n;
    }
    problem.post_process(res, mem);
  }
};

/// Construct the nested normal-weight Smolyak rule of level 1..16.
/// The returned grid owns its standard-normal nodes and signed weights.
/// Pass it to integrate() to integrate another problem of the same dimension.
inline genz_keister_grid make_genz_keister_grid(size_t dim, size_t level, size_t target_size = default_batch_size) {
  detail::check_sparse_batch(dim, 1, target_size);
  if(level == 0 || level > 16)
    throw std::invalid_argument("Genz-Keister levels must be in 1 through 16");
  size_t const budget = level - 1;
  genz_keister_grid grid(dim, target_size);
  using namespace detail;

  // Count each point at its birth level. Bound the allocation before traversal.
  std::array<size_t, 16> count{};
  count.fill(1);
  size_t const limit = grid.points.max_size() / dim;
  for(size_t axis = 0; axis < dim; ++axis) {
    auto const previous = count;
    for(size_t q = 0; q <= budget; ++q) {
      for(size_t i = 1; i < 7 && gk_cost[i] <= q; ++i) {
        size_t const added = 2 * (gk_half_size[i] - gk_half_size[i - 1]);
        size_t const copies = previous[q - gk_cost[i]];
        if(copies > (limit - count[q]) / added)
          throw std::length_error("Genz-Keister grid exceeds supported dimensions");
        count[q] += added * copies;
      }
    }
  }
  grid.weights.resize(count[budget]);
  grid.points.resize(dim * grid.weights.size());

  // Smolyak sums products of one-dimensional differences whose costs fit
  // the budget. Convolve the weights along each prefix of a point. Both
  // signs have the same weight. Each distinct point is written once.
  using polynomial = std::array<long double, 16>;
  // These one-dimensional constants are shared by all dimensions and levels.
  static const auto weight_differences = [] {
    std::array<polynomial, 16> result{};
    for(size_t t = 0; t < 16; ++t) {
      long double previous = 0;
      for(size_t i = 0; i < 7; ++i) {
        long double const weight = gk_weights[i][t] / std::sqrt(std::acos(-1.L));
        result[t][i] = weight - previous;
        previous = weight;
      }
    }
    return result;
  }();

  std::vector<double> point(dim);
  size_t row = 0;
  std::vector<size_t> nonzero;
  nonzero.reserve(std::min(dim, budget));
  auto emit_signs = [&](double weight) {
    // All sign variants are consecutive. Write columns of the current
    // batch contiguously, leaving the value-initialized zero axes alone.
    size_t const variants = size_t{1} << nonzero.size();
    for(size_t offset = 0; offset < variants;) {
      size_t const col_row = row % target_size;
      size_t const start = row - col_row;
      size_t const stride = std::min(target_size, grid.weights.size() - start);
      size_t const n = std::min(variants - offset, stride - col_row);
      std::fill_n(grid.weights.data() + row, n, weight);
      for(size_t j = 0; j < nonzero.size(); ++j) {
        auto axis = nonzero[j];
        auto dest = grid.points.data() + start * dim + axis * stride + col_row;
        size_t const bit = size_t{1} << (nonzero.size() - 1 - j);
        double const x = point[axis];
        for(size_t i = 0; i < n; ++i)
          dest[i] = (offset + i) & bit ? -x : x;
      }
      offset += n;
      row += n;
    }
  };
  // GCC 14 misses uses of a local static inside a generic lambda.
  auto visit = [&, &differences = weight_differences](
      auto &self, size_t axis, size_t remaining, polynomial const &prefix) -> void {
    if(remaining == 0) {
      // Only the origin is admissible on the remaining axes.
      long double weight = prefix[0];
      for(size_t j = axis; j < dim; ++j) weight *= differences[0][0];
      emit_signs(static_cast<double>(weight));
      return;
    }
    for(size_t birth = 0; birth < 7 && gk_cost[birth] <= remaining; ++birth) {
      size_t const rest = remaining - gk_cost[birth];
      for(size_t t = birth ? gk_half_size[birth - 1] : 0; t < gk_half_size[birth]; ++t) {
        point[axis] = gk_abscissae[t] * std::sqrt(2.);
        if(t > 0) nonzero.push_back(axis);
        if(axis + 1 == dim) {
          // Only the coefficient for this budget is consumed at a leaf.
          long double weight = 0;
          for(size_t i = birth; i < 7 && gk_cost[i] <= remaining; ++i)
            weight += differences[t][i] * prefix[remaining - gk_cost[i]];
          emit_signs(static_cast<double>(weight));
        } else {
          polynomial next{};
          for(size_t i = birth; i < 7 && gk_cost[i] <= remaining; ++i) {
            size_t const shift = gk_cost[i] - gk_cost[birth];
            for(size_t q = shift; q <= rest; ++q)
              next[q] += differences[t][i] * prefix[q - shift];
          }
          self(self, axis + 1, rest, next);
        }
        if(t > 0) nonzero.pop_back();
      }
    }
  };
  polynomial unit;
  unit.fill(1);
  visit(visit, 0, budget, unit);
  return grid;
}

/// Build a temporary grid for this level and the integrand dimension.
struct genz_keister {
  std::size_t level;
};

inline void integrate_rule(double *out, genz_keister rule,
                           integrand const &problem, simple_mem_stack<double> &mem,
                           std::size_t target_size = default_batch_size) {
  auto const grid = make_genz_keister_grid(problem.n_vars(), rule.level, target_size);
  integrate_rule(out, grid, problem, mem);
}

} // namespace quadLik::gaussian

#endif
