# Run from the package root with quadLik installed.
# Compare revisions in separate R libraries with the same compiler and BLAS.
# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript --vanilla benchmark/bench-armadillo.R
Rcpp::sourceCpp(code = '
#include <quadLik/gaussian/hermite-armadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/quadrature-armadillo.h>
#include <chrono>

// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

namespace {
using workspace = quadLik::simple_mem_stack<double>;

class pointer_problem final : public quadLik::quadrature_problem {
public:
  size_t n_vars() const override { return 1; }
  size_t n_out() const override { return 1; }

  void eval(double const *points, size_t count, double *out,
            workspace &) const override {
    for(size_t i = 0; i < count; ++i)
      out[i] = 1 + points[i] * points[i];
  }
};

class armadillo_problem final : public quadLik::arma_problem {
public:
  size_t n_vars() const override { return 1; }
  size_t n_out() const override { return 1; }

protected:
  arma::mat eval(arma::mat const &points, workspace &) const override {
    return 1 + arma::square(points);
  }
};

// Let the output buffer escape so every case computes the full batch.
double (*volatile first_value)(double const *) =
  [](double const *values) { return values[0]; };

template<class Run>
double time_calls(Run run, int repetitions, double expected) {
  using clock = std::chrono::steady_clock;
  double total = 0;
  auto const start = clock::now();
  for(int i = 0; i < repetitions; ++i)
    total += run(i);
  double const elapsed =
    std::chrono::duration<double, std::nano>(clock::now() - start).count();

  if(!std::isfinite(total) || std::abs(total - expected) > 1e-10 * std::abs(expected))
    Rcpp::stop("Benchmark result differs from the reference");
  return elapsed / repetitions;
}
}

// [[Rcpp::export]]
double bench_calls(std::string method, int n_points, int repetitions) {
  workspace mem;
  pointer_problem const pointer;
  armadillo_problem const armadillo;
  arma::mat points = arma::linspace<arma::vec>(-1, 1, n_points);
  arma::mat out(n_points, 1);
  arma::vec const nodes{-1 / std::sqrt(2.), 1 / std::sqrt(2.)};
  arma::vec const weights(2, arma::fill::value(std::sqrt(arma::datum::pi) / 2));
  quadLik::gaussian::hermite_rule_view const rule{nodes.memptr(), weights.memptr(), nodes.n_elem};

  if(method == "ghq_pointer")
    return time_calls([&](int) {
      double result;
      quadLik::integrate(&result, rule, pointer, mem);
      return result;
    }, repetitions, 2. * repetitions);

  if(method == "ghq_armadillo")
    return time_calls([&](int) {
      return quadLik::gaussian::integrate_hermite(nodes, weights, armadillo, mem)(0);
    }, repetitions, 2. * repetitions);

  // Change one input each time so the compiler cannot hoist the evaluation.
  auto set_point = [&](int i) { points(0) = i % 2; };
  double const expected = repetitions + repetitions / 2;
  if(method == "eval_pointer")
    return time_calls([&](int i) {
      set_point(i);
      pointer.eval(points.memptr(), points.n_rows, out.memptr(), mem);
      return first_value(out.memptr());
    }, repetitions, expected);

  if(method == "eval_checked_pointer")
    return time_calls([&](int i) {
      set_point(i);
      auto const result = quadLik::eval(pointer, points, mem);
      return first_value(result.memptr());
    }, repetitions, expected);

  if(method == "eval_armadillo")
    return time_calls([&](int i) {
      set_point(i);
      auto const result = quadLik::eval(armadillo, points, mem);
      return first_value(result.memptr());
    }, repetitions, expected);

  Rcpp::stop("Unknown benchmark method");
}
')

cases <- rbind(
  expand.grid(
    method = c("eval_pointer", "eval_checked_pointer", "eval_armadillo"),
    n_points = c(1L, 32L, 4096L),
    stringsAsFactors = FALSE
  ),
  data.frame(method = c("ghq_pointer", "ghq_armadillo"), n_points = 2L)
)
cases$repetitions <- as.integer(pmax(50000L, 10000000L / cases$n_points))
cases$repetitions <- pmin(cases$repetitions, 500000L)
run <- function(i) {
  bench_calls(method = cases$method[[i]], n_points = cases$n_points[[i]],
              repetitions = cases$repetitions[[i]])
}

indices <- seq_len(length.out = nrow(x = cases))
invisible(lapply(X = indices, FUN = run))
samples <- replicate(n = 7L, expr = vapply(X = indices, FUN = run, FUN.VALUE = 0.))
cases$q25_ns <- apply(X = samples, MARGIN = 1L, FUN = quantile, probs = .25)
cases$median_ns <- apply(X = samples, MARGIN = 1L, FUN = median)
cases$q75_ns <- apply(X = samples, MARGIN = 1L, FUN = quantile, probs = .75)
print(x = cases, row.names = FALSE, digits = 4L)
print(x = sessionInfo())
