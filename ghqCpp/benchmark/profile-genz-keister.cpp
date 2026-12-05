#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <ghqCpp/genz-keister.h>
#include <ghqCpp/integrand-expected-survival.h>
#include <ghqCpp/integrand-mixed-mult-logit-term.h>
#include <ghqCpp/integrand-probit-term.h>
#include <chrono>
// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

#include "profile-engine.h"
using namespace quadrature_benchmark;
#include "benchmark-model.h"

// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame profile_integrand(std::string name, arma::mat const &eta, arma::mat const &Sigma,
                                  arma::uvec const &categories, Rcpp::List levels,
                                  Rcpp::List coarse, Rcpp::List fine,
                                  Rcpp::IntegerVector orders, int repeats) {
  std::vector<ghqCpp::ghq_data> rules;
  for(SEXP entry : levels) {
    if(TYPEOF(entry) != VECSXP) Rcpp::stop("Expected a list for each level");
    rules.push_back(view(Rcpp::List(entry)));
  }
  return with_model(name, eta, Sigma, categories, [&](auto const &model) {
    return profile(model, rules, view(coarse), view(fine), orders, repeats);
  });
}
