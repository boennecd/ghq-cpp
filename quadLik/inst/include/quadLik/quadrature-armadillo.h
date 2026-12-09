#ifndef QUADLIK_QUADRATURE_ARMADILLO_H
#define QUADLIK_QUADRATURE_ARMADILLO_H

#include "quadrature.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace quadLik {

struct log_integrand_gradient {
  double value;
  arma::vec gradient;
};

namespace detail {
inline void check_arma_shape(size_t const rows, size_t const cols) {
  constexpr auto max_index = std::numeric_limits<arma::uword>::max();
  constexpr auto max_elements = std::min<std::uintmax_t>(
    max_index, std::numeric_limits<size_t>::max() / sizeof(double));
  if(rows > max_index || cols > max_index ||
     (cols > 0 && rows > max_elements / cols))
    throw std::invalid_argument("The requested dimensions exceed Armadillo limits");
}

inline void check_eval_dimensions(quadrature_problem const &problem,
                                  arma::mat const &points, size_t const n_out) {
  if(points.n_cols != problem.n_vars())
    throw std::invalid_argument("The number of point columns must equal n_vars()");
  check_arma_shape(points.n_rows, n_out);
}

inline void check_eval_result(arma::mat const &result, size_t const n_points,
                              size_t const n_out) {
  if(result.n_rows != n_points || result.n_cols != n_out)
    throw std::invalid_argument(
      "The evaluation result must have n_points rows and n_out() columns");
}

inline void check_ghq_workspace(std::uintmax_t const n_nodes,
                                size_t const n_vars, size_t const n_out,
                                size_t const target_size) {
  // Both parts of the pointer kernel recurse by variable. Bound the depth
  // even when a rule with one node needs very little scratch space.
  constexpr size_t max_variables = 512;
  if(n_vars > max_variables)
    throw std::invalid_argument("Checked quadrature supports at most 512 variables");

  // Match the pointer kernel's batch size. The inputs fit in 32-bit BLAS
  // integers, so the products below fit in uintmax_t.
  std::uintmax_t n_points = n_nodes;
  for(size_t fixed = 1;
      n_nodes > 1 && fixed < n_vars && n_points * n_nodes < target_size;
      ++fixed)
    n_points *= n_nodes;

  // The pointer kernel also multiplies n_points by n_nodes in its loop
  // condition after it reaches the final batch size.
  auto const scratch = 2 * n_nodes + n_points * (1 + std::uintmax_t(n_vars) + n_out);
  if(n_points * n_nodes > std::numeric_limits<size_t>::max() ||
     scratch > std::vector<double>().max_size())
    throw std::invalid_argument("The quadrature workspace size exceeds supported limits");
  check_arma_shape(n_points, n_vars);
  check_arma_shape(n_points, n_out);
}

inline void check_tensor_dimensions(size_t n_nodes, size_t n_vars, size_t n_out,
                                    size_t target_size) {
  check_arma_shape(n_out, 1);
  constexpr auto max_blas_size = std::numeric_limits<std::int32_t>::max();
  if(n_nodes > max_blas_size || n_out > max_blas_size ||
     n_vars > max_blas_size || target_size > max_blas_size)
    throw std::invalid_argument("The quadrature dimensions exceed BLAS limits");
  if(n_out > 0)
    check_ghq_workspace(n_nodes, n_vars, n_out, target_size);
}

inline void check_point(quadrature_problem const &problem, arma::vec const &point) {
  if(point.n_elem != problem.n_vars())
    throw std::invalid_argument("The point length must equal n_vars()");
}
} // namespace detail

/// Evaluate one point per row. The result has one column per output.
/// The checked functions pass input buffers directly and allocate results.
inline arma::mat eval(quadrature_problem const &problem, arma::mat const &points,
                      simple_mem_stack<double> &mem) {
  auto const n_out = problem.n_out();
  detail::check_eval_dimensions(problem, points, n_out);
  arma::mat result(points.n_rows, n_out, arma::fill::none);
  simple_mem_stack<double>::scope scratch(mem);
  if(points.n_rows > 0)
    problem.eval(points.memptr(), points.n_rows, result.memptr(), mem);
  return result;
}

inline double log_integrand(quadrature_problem const &problem, arma::vec const &point,
                            simple_mem_stack<double> &mem) {
  detail::check_point(problem, point);
  simple_mem_stack<double>::scope scratch(mem);
  return problem.log_integrand(point.memptr(), mem);
}

inline log_integrand_gradient log_integrand_grad(
    quadrature_problem const &problem, arma::vec const &point,
    simple_mem_stack<double> &mem) {
  detail::check_point(problem, point);
  arma::vec gradient(point.n_elem, arma::fill::none);
  simple_mem_stack<double>::scope scratch(mem);
  double const value = problem.log_integrand_grad(
    point.memptr(), gradient.memptr(), mem);
  return {value, std::move(gradient)};
}

inline arma::mat log_integrand_hess(quadrature_problem const &problem,
                                   arma::vec const &point,
                                   simple_mem_stack<double> &mem) {
  detail::check_point(problem, point);
  detail::check_arma_shape(point.n_elem, point.n_elem);
  arma::mat hessian(point.n_elem, point.n_elem, arma::fill::none);
  simple_mem_stack<double>::scope scratch(mem);
  problem.log_integrand_hess(point.memptr(), hessian.memptr(), mem);
  return hessian;
}

/// Return a processed copy of a raw result.
inline arma::vec post_process(quadrature_problem const &problem,
                              arma::vec const &result,
                              simple_mem_stack<double> &mem) {
  if(result.n_elem != problem.n_out())
    throw std::invalid_argument("The result length must equal n_out()");
  arma::vec output(result);
  simple_mem_stack<double>::scope scratch(mem);
  problem.post_process(output.memptr(), mem);
  return output;
}

/// Integrate with a nonempty rule that has one weight per node.
/// The problem can have up to 512 variables.
inline arma::vec integrate(arma::vec const &nodes, arma::vec const &weights,
                     quadrature_problem const &problem, simple_mem_stack<double> &mem,
                     size_t const target_size = default_batch_size) {
  if(nodes.is_empty() || nodes.n_elem != weights.n_elem)
    throw std::invalid_argument("Supply a nonempty rule with one weight per node");
  auto const n_out = problem.n_out();
  auto const n_vars = problem.n_vars();
  detail::check_tensor_dimensions(nodes.n_elem, n_vars, n_out, target_size);
  arma::vec result(n_out, arma::fill::none);
  integrate(result.memptr(), {nodes.memptr(), weights.memptr(), nodes.n_elem},
      problem, mem, target_size);
  return result;
}

/**
 * Base class for problems with Armadillo callbacks. Use the checked free
 * functions in this header to call these callbacks with user-supplied points.
 *
 * The callback inputs alias the quadrature buffers. Use the views and any
 * aliases only during the call. Treat all aliases as read-only.
 * Return owning results. The bridge checks their dimensions before copying
 * them into the quadrature output buffers. Use the pointer interface to
 * avoid this allocation and copy when performance is important.
 */
class arma_problem : public quadrature_problem {
protected:
  /// Return an n_points by n_out() matrix.
  virtual arma::mat eval(arma::mat const &points,
                         simple_mem_stack<double> &mem) const = 0;

  virtual double log_integrand(arma::vec const &,
                               simple_mem_stack<double> &) const {
    throw std::runtime_error("Log integrand is unavailable");
  }

  /// Return the log integrand value and a gradient of length n_vars().
  virtual log_integrand_gradient log_integrand_grad(
      arma::vec const &, simple_mem_stack<double> &) const {
    throw std::runtime_error("Log integrand gradient is unavailable");
  }

  /// Return an n_vars() by n_vars() Hessian.
  virtual arma::mat log_integrand_hess(arma::vec const &,
                                      simple_mem_stack<double> &) const {
    throw std::runtime_error("Log integrand Hessian is unavailable");
  }

  /// Return a vector of length n_out().
  virtual arma::vec post_process(arma::vec const &result,
                                 simple_mem_stack<double> &) const {
    return result;
  }

private:
  friend arma::mat eval(arma_problem const &, arma::mat const &,
                        simple_mem_stack<double> &);

  // Armadillo requires a mutable pointer to construct an external-memory
  // view. Keep the view const because the source buffer can be read-only.
  void eval(double const *points, size_t const n_points, double *outs,
            simple_mem_stack<double> &mem) const final {
    simple_mem_stack<double>::scope callback_memory(mem);
    auto const n_columns = n_vars();
    auto const n_outputs = n_out();
    detail::check_arma_shape(n_points, n_columns);
    detail::check_arma_shape(n_points, n_outputs);
    arma::mat const view(const_cast<double *>(points), n_points, n_columns,
                         false, true);
    arma::mat const result = eval(view, mem);
    detail::check_eval_result(result, n_points, n_outputs);
    if(!result.is_empty())
      std::copy(result.begin(), result.end(), outs);
  }

  double log_integrand(double const *point,
                       simple_mem_stack<double> &mem) const final {
    simple_mem_stack<double>::scope callback_memory(mem);
    auto const n = n_vars();
    detail::check_arma_shape(n, 1);
    arma::vec const view(const_cast<double *>(point), n, false, true);
    return log_integrand(view, mem);
  }

  double log_integrand_grad(double const *point, double *gradient,
                            simple_mem_stack<double> &mem) const final {
    simple_mem_stack<double>::scope callback_memory(mem);
    auto const n = n_vars();
    detail::check_arma_shape(n, 1);
    arma::vec const view(const_cast<double *>(point), n, false, true);
    auto const result = log_integrand_grad(view, mem);
    if(result.gradient.n_elem != view.n_elem)
      throw std::invalid_argument("The gradient length must equal n_vars()");
    if(!result.gradient.is_empty())
      std::copy(result.gradient.begin(), result.gradient.end(), gradient);
    return result.value;
  }

  void log_integrand_hess(double const *point, double *hessian,
                         simple_mem_stack<double> &mem) const final {
    simple_mem_stack<double>::scope callback_memory(mem);
    auto const n = n_vars();
    detail::check_arma_shape(n, n);
    arma::vec const view(const_cast<double *>(point), n, false, true);
    arma::mat const result = log_integrand_hess(view, mem);
    if(result.n_rows != view.n_elem || result.n_cols != view.n_elem)
      throw std::invalid_argument("The Hessian must have n_vars() rows and columns");
    if(!result.is_empty())
      std::copy(result.begin(), result.end(), hessian);
  }

  void post_process(double *result, simple_mem_stack<double> &mem) const final {
    simple_mem_stack<double>::scope callback_memory(mem);
    auto const n = n_out();
    detail::check_arma_shape(n, 1);
    arma::vec const view(result, n, false, true);
    arma::vec const output = post_process(view, mem);
    if(output.n_elem != view.n_elem)
      throw std::invalid_argument("The processed result length must equal n_out()");
    if(!output.is_empty())
      std::copy(output.begin(), output.end(), result);
  }
};

/// Evaluate an Armadillo callback and return its result after shape checks.
inline arma::mat eval(arma_problem const &problem, arma::mat const &points,
                      simple_mem_stack<double> &mem) {
  auto const n_out = problem.n_out();
  detail::check_eval_dimensions(problem, points, n_out);
  if(points.n_rows == 0)
    return arma::mat(0, n_out);

  arma::mat const view(const_cast<double *>(points.memptr()),
                       points.n_rows, points.n_cols, false, true);
  simple_mem_stack<double>::scope scratch(mem);
  arma::mat result = problem.eval(view, mem);
  detail::check_eval_result(result, points.n_rows, n_out);
  // mem_state == 0 means the matrix manages its own memory.
  if(result.mem_state != 0)
    return arma::mat(result);
  return result;
}

} // namespace quadLik

#endif
