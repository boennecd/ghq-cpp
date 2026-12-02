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
