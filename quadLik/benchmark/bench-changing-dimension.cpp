#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <RcppArmadillo.h>
#include <quadLik/gaussian/transform.h>
#include <quadLik/gaussian/genz-keister-cache.h>
#include "benchmark-model.h"
#include <chrono>
// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

namespace {
using namespace quadLik;
using clock_type = std::chrono::steady_clock;

Rcpp::DataFrame time_stream(const integrand &a, const integrand &b, int level,
                            Rcpp::IntegerVector sequence, int repeats) {
  simple_mem_stack<double> mem;
  std::array<integrand const *,2> models{&a, &b};
  std::array<gaussian::genz_keister_grid,2> grids{gaussian::make_genz_keister_grid(a.n_vars(),level), gaussian::make_genz_keister_grid(b.n_vars(),level)};
  std::array<std::vector<double>,2> expected;
  for(size_t j = 0; j < models.size(); ++j) {
    gaussian::adaptive_problem fit(*models[j], mem);
    expected[j] = integrate(grids[j], fit, mem);
  }
  std::vector<std::string> path;
  std::vector<double> us;
  std::vector<size_t> selection;
  for(int j : sequence) {
    if(j != 1 && j != 2) Rcpp::stop("Select fixture 1 or 2");
    selection.push_back(j - 1);
  }
  if(selection.empty() || repeats < 1) Rcpp::stop("Supply a sequence and positive repeats");
  const char *names[] = {"prepared", "uncached", "cache_empty_start", "cache_warm_start"};
  for(int r = -1; r < repeats; ++r) for(int j = 0; j < 4; ++j) {
    int const method = (j + r + 1) % 4;
    if(method == 2 || method == 3) gaussian::clear_genz_keister_cache();
    if(method == 3) for(auto model : models) gaussian::cached_genz_keister(model->n_vars(),level);
    double total = 0;
    for(size_t index : selection) {
      auto const &model = *models[index];
      simple_mem_stack<double>::scope scratch(mem);
      auto start = clock_type::now();
      gaussian::adaptive_problem fit(model, mem);
      std::vector<double> value;
      if(method == 0) value = integrate(grids[index], fit, mem);
      else if(method == 1) value = integrate(gaussian::make_genz_keister_grid(model.n_vars(),level), fit, mem);
      else value = integrate(*gaussian::cached_genz_keister(model.n_vars(),level), fit, mem);
      total += std::chrono::duration<double,std::micro>(clock_type::now()-start).count();
      if(value != expected[index]) Rcpp::stop("Dimension switch changed output");
    }
    if(r >= 0) { path.emplace_back(names[method]); us.push_back(total/selection.size()); }
  }
  return Rcpp::DataFrame::create(Rcpp::_["path"]=path, Rcpp::_["us"]=us);
}
}

// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame changing_dimension(std::string name, Rcpp::List a, Rcpp::List b, int level,
                                   Rcpp::IntegerVector sequence, int repeats) {
  return with_model(name, a["eta"], a["Sigma"], a["categories"], [&](auto const &first) {
    return with_model(name, b["eta"], b["Sigma"], b["categories"], [&](auto const &second) {
      return time_stream(first, second, level, sequence, repeats);
    });
  });
}
