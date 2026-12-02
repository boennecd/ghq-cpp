#ifndef GHQCPP_PREPARED_SMOLYAK_H
#define GHQCPP_PREPARED_SMOLYAK_H

#include "ghq.h"
#include <map>

namespace ghqCpp {

class prepared_smolyak;
inline void ghq(double *res, prepared_smolyak const &grid, ghq_problem const &problem,
                simple_mem_stack<double> &mem);

/// Owns the standardized nodes and signed weights for repeated integrations.
class prepared_smolyak {
  size_t dimension, batch_size;
  std::vector<double> points, weights;

  prepared_smolyak(size_t dim, size_t size) : dimension(dim), batch_size(size) { }
  friend prepared_smolyak genz_keister(size_t, size_t, size_t);

public:
  prepared_smolyak(std::vector<ghq_data> const &rules, size_t dim,
                   size_t target_size = 128) : dimension(dim), batch_size(target_size) {
    detail::check_sparse_batch(dim, 1, target_size);
    std::map<std::vector<double>, long double> sums;
    std::vector<double> storage(detail::smolyak_storage_size(rules));
    detail::visit_smolyak_points<true>(rules, dim, storage.data(), [&](std::vector<double> const &point, double weight) {
      if(!std::isfinite(weight))
        throw std::invalid_argument("Supply finite Smolyak nodes and weights");
      sums[point] += weight;
    });

    if(sums.size() > points.max_size() / dim)
      throw std::length_error("Prepared Smolyak grid exceeds supported dimensions");
    points.resize(sums.size() * dim);
    weights.resize(sums.size());
    auto it = sums.begin();
    for(size_t start = 0; start < weights.size();) {
      size_t const n = std::min(batch_size, weights.size() - start);
      for(size_t i = 0; i < n; ++i, ++it) {
        weights[start + i] = static_cast<double>(it->second);
        for(size_t j = 0; j < dim; ++j)
          points[start * dim + j * n + i] = it->first[j];
      }
      start += n;
    }
  }

  size_t n_points() const { return weights.size(); }

  friend void ghq(double *res, prepared_smolyak const &grid,
                  ghq_problem const &problem, simple_mem_stack<double> &mem) {
    if(problem.n_vars() != grid.dimension)
      throw std::invalid_argument("Prepared Smolyak dimension differs from the problem");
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

inline std::vector<double> ghq(prepared_smolyak const &grid, ghq_problem const &problem,
                               simple_mem_stack<double> &mem) {
  std::vector<double> result(problem.n_out());
  ghq(result.data(), grid, problem, mem);
  return result;
}
} // namespace ghqCpp
#endif
