#ifndef GHQCPP_DETAIL_SMOLYAK_H
#define GHQCPP_DETAIL_SMOLYAK_H

#include <cstring>
#include <limits>

namespace ghqCpp {

inline void ghq(double *res, std::vector<ghq_data> const &rules,
                ghq_problem const &problem, simple_mem_stack<double> &mem,
                size_t target_size) {
  size_t const dim = problem.n_vars(), outputs = problem.n_out();
  if(outputs == 0)
    return;
  if(rules.empty() || dim == 0 || dim > 512 || target_size == 0)
    throw std::invalid_argument("Supply levels 1 through k, 1 to 512 variables and a positive batch size");
  constexpr auto blas_max = std::numeric_limits<int>::max();
  if(target_size > blas_max || outputs > blas_max ||
     target_size > std::vector<double>().max_size() / (dim + 1 + outputs))
    throw std::invalid_argument("Smolyak batch exceeds supported dimensions");
  for(size_t i = 0; i < rules.size(); ++i)
    if(rules[i].n_nodes != i + 1 || !rules[i].nodes || !rules[i].weights)
      throw std::invalid_argument("Supply a Hermite rule of order i at each level i");

  // Standardize each one-dimensional rule once per call.
  std::vector<ghq_data> normal;
  for(auto const &rule : rules) {
    double *nodes = mem.get(rule.n_nodes), *weights = mem.get(rule.n_nodes);
    for(size_t j = 0; j < rule.n_nodes; ++j) {
      nodes[j] = rule.nodes[j] * std::sqrt(2.);
      weights[j] = rule.weights[j] / std::sqrt(arma::datum::pi);
    }
    normal.push_back({nodes, weights, rule.n_nodes});
  }

  double *points = mem.get(target_size * dim), *weights = mem.get(target_size);
  double *outs = mem.get(target_size * outputs);
  auto marker = mem.set_mark_raii();
  std::fill_n(res, outputs, 0.);
  size_t used = 0;
  auto flush = [&]() {
    // eval() expects packed columns, including for the final partial batch.
    if(used < target_size)
      for(size_t j = 1; j < dim; ++j)
        std::memmove(points + used * j, points + target_size * j, used * sizeof(double));
    detail::accumulate_batch(res, outputs, outs, used, points, weights, problem, mem);
    used = 0;
  };

  std::vector<size_t> orders(dim);
  std::vector<double> point(dim);
  auto product = [&](auto &self, size_t axis, double weight) -> void {
    if(axis == dim) {
      for(size_t j = 0; j < dim; ++j)
        points[used + target_size * j] = point[j];
      weights[used++] = weight;
      if(used == target_size)
        flush();
      return;
    }
    auto const &rule = normal[orders[axis]];
    for(size_t j = 0; j < rule.n_nodes; ++j) {
      point[axis] = rule.nodes[j];
      self(self, axis + 1, weight * rule.weights[j]);
    }
  };

  // Enumerate zero-based level tuples of a given total degree.
  auto components = [&](auto &self, size_t axis, size_t degree, double coefficient) -> void {
    if(axis + 1 == dim) {
      orders[axis] = degree;
      product(product, 0, coefficient);
      return;
    }
    for(size_t i = 0; i <= degree; ++i) {
      orders[axis] = i;
      self(self, axis + 1, degree - i, coefficient);
    }
  };

  // Heiss and Winschel, Eq. (10): signed binomial coefficient for each shell.
  size_t const degree = rules.size() - 1;
  double coefficient = 1;
  for(size_t r = 0; r <= std::min(dim - 1, degree); ++r) {
    components(components, 0, degree - r, coefficient);
    coefficient *= -static_cast<double>(dim - 1 - r) / (r + 1);
  }
  if(used)
    flush();
  problem.post_process(res, mem);
}

} // namespace ghqCpp
#endif
