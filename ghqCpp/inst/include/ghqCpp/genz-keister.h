#ifndef GHQCPP_GENZ_KEISTER_H
#define GHQCPP_GENZ_KEISTER_H

#include "ghq.h"
#include <limits>
#include "detail/genz-keister-data.h"
#include <array>

namespace ghqCpp {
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
inline void ghq(double *res, genz_keister_grid const &grid, ghq_problem const &problem,
                simple_mem_stack<double> &mem);

/// Owns the standardized nodes and signed weights for repeated integrations.
class genz_keister_grid {
  size_t dimension, batch_size;
  std::vector<double> points, weights;

  genz_keister_grid(size_t dim, size_t size) : dimension(dim), batch_size(size) { }
  friend genz_keister_grid genz_keister(size_t, size_t, size_t);

public:
  size_t n_points() const { return weights.size(); }
  size_t storage_bytes() const {
    return sizeof(*this) + (points.capacity() + weights.capacity()) * sizeof(double);
  }

  friend void ghq(double *res, genz_keister_grid const &grid,
                  ghq_problem const &problem, simple_mem_stack<double> &mem) {
    if(problem.n_vars() != grid.dimension)
      throw std::invalid_argument("Genz-Keister grid dimension differs from the problem");
    size_t const outputs = problem.n_out();
    if(outputs == 0)
      return;
    size_t const capacity = std::min(grid.batch_size, grid.n_points());
    detail::check_sparse_batch(grid.dimension, outputs, capacity);
    double *outs = mem.get(capacity * outputs);
    auto marker = mem.set_mark_raii();
    std::fill_n(res, outputs, 0.);
    for(size_t start = 0; start < grid.n_points();) {
      size_t const n = std::min(capacity, grid.n_points() - start);
      detail::accumulate_batch(res, outputs, outs, n, grid.points.data() + start * grid.dimension,
                               grid.weights.data() + start, problem, mem);
      start += n;
    }
    problem.post_process(res, mem);
  }
};

inline std::vector<double> ghq(genz_keister_grid const &grid, ghq_problem const &problem,
                               simple_mem_stack<double> &mem) {
  std::vector<double> result(problem.n_out());
  ghq(result.data(), grid, problem, mem);
  return result;
}


/// Construct the nested normal-weight Smolyak rule of level 1..16.
/// The result owns its grid and integrates through the usual ghq() overload.
inline genz_keister_grid genz_keister(size_t dim, size_t level, size_t target_size = 128) {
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
  std::array<polynomial, 16> differences{};
  std::array<double, 16> nodes{};
  for(size_t t = 0; t < 16; ++t) {
    nodes[t] = gk_abscissae[t] * std::sqrt(2.);
    long double previous = 0;
    for(size_t i = 0; i < 7; ++i) {
      long double const weight = gk_weights[i][t] / std::sqrt(std::acos(-1.L));
      differences[t][i] = weight - previous;
      previous = weight;
    }
  }

  std::vector<double> point(dim);
  size_t row = 0;
  std::vector<size_t> nonzero;
  nonzero.reserve(std::min(dim, budget));
  auto emit_signs = [&](auto &self, size_t index, double weight) -> void {
    if(index == nonzero.size()) {
      size_t const start = row - row % target_size;
      size_t const stride = std::min(target_size, grid.weights.size() - start);
      for(size_t j = 0; j < dim; ++j)
        grid.points[start * dim + j * stride + (row - start)] = point[j];
      grid.weights[row++] = weight;
      return;
    }
    auto &coordinate = point[nonzero[index]];
    self(self, index + 1, weight);
    coordinate = -coordinate;
    self(self, index + 1, weight);
    coordinate = -coordinate;
  };
  auto visit = [&](auto &self, size_t axis, size_t remaining, polynomial const &prefix) -> void {
    if(axis == dim) {
      emit_signs(emit_signs, 0, static_cast<double>(prefix[remaining]));
      return;
    }
    for(size_t birth = 0; birth < 7 && gk_cost[birth] <= remaining; ++birth) {
      size_t const rest = remaining - gk_cost[birth];
      for(size_t t = birth ? gk_half_size[birth - 1] : 0; t < gk_half_size[birth]; ++t) {
        polynomial next{};
        for(size_t i = birth; i < 7 && gk_cost[i] <= remaining; ++i) {
          size_t const shift = gk_cost[i] - gk_cost[birth];
          for(size_t q = shift; q <= rest; ++q)
            next[q] += differences[t][i] * prefix[q - shift];
        }
        point[axis] = nodes[t];
        if(t > 0) nonzero.push_back(axis);
        self(self, axis + 1, rest, next);
        if(t > 0) nonzero.pop_back();
      }
    }
  };
  polynomial unit;
  unit.fill(1);
  visit(visit, 0, budget, unit);
  return grid;
}

} // namespace ghqCpp
#endif
