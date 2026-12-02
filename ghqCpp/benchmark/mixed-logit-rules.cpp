#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <ghqCpp/rcpp-rule.h>
#include <ghqCpp/integrand-mixed-mult-logit-term.h>
// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

template<bool gradients>
std::vector<double> integrate_logit(arma::mat const &eta, arma::mat const &Sigma,
                                    arma::uvec const &categories, Rcpp::List const &rule,
                                    bool adaptive) {
  static thread_local ghqCpp::simple_mem_stack<double> mem;
  mem.reset();
  ghqCpp::mixed_mult_logit_term<gradients> term(eta, categories);
  ghqCpp::rescale_problem<false> problem(Sigma, term);
  if(adaptive) {
    ghqCpp::adaptive_problem adapted(problem, mem);
    return ghqCpp::integrate_r_rule(rule, adapted, mem);
  }
  return ghqCpp::integrate_r_rule(rule, problem, mem);
}

// [[Rcpp::export(rng = false)]]
std::vector<double> benchmark_logit(arma::mat const &eta, arma::mat const &Sigma,
                                    arma::uvec const &categories, Rcpp::List const &rule,
                                    bool adaptive, bool gradient) {
  if(gradient)
    return integrate_logit<true>(eta, Sigma, categories, rule, adaptive);
  return integrate_logit<false>(eta, Sigma, categories, rule, adaptive);
}

#include <set>

// Counts are collected separately so duplicate detection is outside the timings.
struct grid_counter : ghqCpp::ghq_problem {
  explicit grid_counter(size_t dimension) : dimension(dimension) { }
  size_t dimension;
  mutable size_t evaluations = 0;
  mutable std::set<std::vector<double>> distinct;
  size_t n_vars() const override { return dimension; }
  size_t n_out() const override { return 1; }
  void eval(double const *points, size_t rows, double *out,
            ghqCpp::simple_mem_stack<double> &) const override {
    evaluations += rows;
    std::vector<double> point(dimension);
    for(size_t row = 0; row < rows; ++row) {
      for(size_t j = 0; j < dimension; ++j)
        point[j] = points[row + rows * j];
      distinct.insert(point);
      out[row] = 1;
    }
  }
};

// [[Rcpp::export(rng = false)]]
Rcpp::NumericVector count_grid(Rcpp::List const &rule, size_t dimension) {
  grid_counter counter(dimension);
  ghqCpp::simple_mem_stack<double> mem;
  ghqCpp::integrate_r_rule(rule, counter, mem);
  return Rcpp::NumericVector::create(Rcpp::_["evaluations"] = counter.evaluations,
                                     Rcpp::_["distinct"] = counter.distinct.size());
}

#include <chrono>
#include <ghqCpp/prepared-smolyak.h>

// Compare C++ calls after the caller has generated the one-dimensional rules.
// Rebuild the model and adaptive transformation for every integration.
template<class Rule>
std::vector<double> adaptive_gradient(Rule const &rule, arma::mat const &eta,
                                      arma::mat const &Sigma, arma::uvec const &categories,
                                      ghqCpp::simple_mem_stack<double> &mem) {
  mem.reset();
  ghqCpp::mixed_mult_logit_term<true> term(eta, categories);
  ghqCpp::rescale_problem<false> problem(Sigma, term);
  ghqCpp::adaptive_problem adapted(problem, mem);
  return ghqCpp::ghq(rule, adapted, mem);
}

// [[Rcpp::export(rng = false)]]
Rcpp::NumericMatrix benchmark_prepared(arma::mat const &eta, arma::mat const &Sigma,
                                       arma::uvec const &categories, Rcpp::List levels,
                                       int repeats) {
  std::vector<ghqCpp::ghq_data> rules;
  for(SEXP entry : levels) {
    if(TYPEOF(entry) != VECSXP) Rcpp::stop("Expected a list for each level");
    Rcpp::List r(entry);
    SEXP x = r["x"], w = r["w"];
    if(TYPEOF(x) != REALSXP || TYPEOF(w) != REALSXP || XLENGTH(x) != XLENGTH(w))
      Rcpp::stop("Expected double vectors of equal length");
    rules.push_back({REAL(x), REAL(w), static_cast<size_t>(XLENGTH(x))});
  }
  ghqCpp::prepared_smolyak const grid(rules, eta.n_rows);
  ghqCpp::simple_mem_stack<double> mem;
  Rcpp::NumericMatrix time(repeats, 4);
  Rcpp::colnames(time) = Rcpp::CharacterVector::create("build_us", "direct_us", "prepared_us", "max_diff");
  using clock = std::chrono::steady_clock;
  for(int i = 0; i < repeats; ++i) {
    std::vector<double> direct, prepared;
    for(int j = 0; j < 3; ++j) {
      int const stage = (i + j) % 3;
      auto start = clock::now();
      if(stage == 0) {
        ghqCpp::prepared_smolyak copy(rules, eta.n_rows);
        if(copy.n_points() != grid.n_points()) Rcpp::stop("Grid size changed");
      } else if(stage == 1) {
        direct = adaptive_gradient(rules, eta, Sigma, categories, mem);
      } else {
        prepared = adaptive_gradient(grid, eta, Sigma, categories, mem);
      }
      time(i, stage) = std::chrono::duration<double, std::micro>(clock::now() - start).count();
    }
    if(direct.size() != prepared.size()) Rcpp::stop("Output sizes differ");
    for(size_t j = 0; j < direct.size(); ++j) {
      if(!std::isfinite(direct[j]) || !std::isfinite(prepared[j]))
        Rcpp::stop("Nonfinite benchmark output");
      time(i, 3) = std::max(time(i, 3), std::abs(direct[j] - prepared[j]));
    }
  }
  return time;
}
