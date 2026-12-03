#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include "chen-benchmark.h"
#include "benchmark-model.h"
// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

using namespace ghqCpp;

// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame chen_benchmark(std::string name, arma::mat eta, arma::mat Sigma,
                               arma::uvec categories, arma::vec coarse_x, arma::vec coarse_w,
                               arma::vec fine_x, arma::vec fine_w, Rcpp::IntegerVector budgets,
                               int repeats) {
  return with_model(name, eta, Sigma, categories, [&](auto const &model) {
    return chen::benchmark(model, coarse_x, coarse_w, fine_x, fine_w, budgets, repeats);
  });
}

// [[Rcpp::export(rng = false)]]
bool check_chen() {
  struct polynomial final : ghq_problem {
    size_t d;
    mutable size_t evaluations = 0;
    explicit polynomial(size_t d) : d(d) {}
    size_t n_vars() const override { return d; }
    size_t n_out() const override { return 2; }
    void eval(double const *x, size_t n, double *out, simple_mem_stack<double> &) const override {
      evaluations += n;
      for(size_t i = 0; i < n; ++i) {
        out[i] = 1;
        double v = x[(d-1)*n+i];
        out[n+i] = v*v*v*v;
        if(d>1) out[n+i] *= x[i]*x[i];
      }
    }
  };
  simple_mem_stack<double> mem;
  for(size_t d : {1u,2u}) {
    polynomial p(d);
    for(size_t budget : {1u,2u,5u,1000u}) {
      p.evaluations = 0;
      auto r = chen::integrate(p, mem, budget, {1,1});
      if(r.points != p.evaluations || r.points > budget || std::abs(r.value[0]-1.)>1e-12)
        return false;
      if(budget==1000 && std::abs(r.value[1]-3.)>1e-11) return false;
      if(d==2 && budget==5 && (r.points!=5 || r.accepted!=2 || r.frontier!=1)) return false;
    }
  }
  struct competing_axes final : ghq_problem {
    size_t n_vars() const override { return 2; }
    size_t n_out() const override { return 2; }
    void eval(double const *x, size_t n, double *out, simple_mem_stack<double> &) const override {
      for(size_t i = 0; i < n; ++i) {
        out[i] = 1 + x[i]*x[i];
        out[n+i] = 10*x[n+i]*x[n+i];
      }
    }
  } axes;
  for(bool joint : {false,true}) {
    auto r = chen::integrate(axes, mem, 5, {1., joint ? 1. : 0.});
    if(r.points != 5 || r.accepted != 2 || r.frontier != 1 ||
       std::abs(r.value[0] - (joint ? 1. : 2.)) > 1e-12 ||
       std::abs(r.value[1] - (joint ? 10. : 0.)) > 1e-12) return false;
  }
  // Fix the index set independently of its indicator. The differences must
  // reconstruct the production isotropic rule, also for a mixed moment.
  polynomial p(2);
  for(unsigned k = 1; k <= 10; ++k) {
    chen::evaluator eval(p, mem);
    std::vector<double> sum(2);
    for(unsigned a = 0; a < 7; ++a) for(unsigned b = 0; b < 7; ++b) {
      if(ghqCpp::detail::gk_cost[a] + ghqCpp::detail::gk_cost[b] >= k) continue;
      auto delta = eval.difference({a,b});
      for(size_t j = 0; j < sum.size(); ++j) sum[j] += delta[j];
    }
    auto grid = genz_keister(2, k);
    auto oracle = ghq(grid, p, mem);
    if(eval.size() != grid.n_points()) return false;
    for(size_t j = 0; j < sum.size(); ++j)
      if(std::abs(sum[j] - oracle[j]) > 1e-12) return false;
  }
  return true;
}
