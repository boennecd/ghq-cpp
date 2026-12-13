#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <RcppArmadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/genz-keister.h>
#include <quadLik/integrand-expected-survival.h>
#include <quadLik/integrand-mixed-mult-logit-term.h>
#include <quadLik/integrand-weibull-term.h>
#include <chrono>
// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

#include "profile-engine.h"
using namespace quadrature_benchmark;
#include "benchmark-model.h"

// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame profile_integrand(std::string name, arma::mat const &eta, arma::mat const &Sigma,
                                  arma::uvec const &categories, int coarse, int fine,
                                  Rcpp::IntegerVector orders, int repeats) {
  return with_model(name, eta, Sigma, categories, [&](auto const &model) {
    return profile(model, coarse, fine, orders, repeats);
  });
}
