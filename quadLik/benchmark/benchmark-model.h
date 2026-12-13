#pragma once
#include <quadLik/gaussian/transform.h>
#include <quadLik/integrand-expected-survival.h>
#include <quadLik/integrand-mixed-mult-logit-term.h>
#include <quadLik/integrand-weibull-term.h>

template<class Run>
auto with_model(std::string const &name, arma::mat const &eta, arma::mat const &Sigma,
                arma::uvec const &categories, Run run) {
  arma::vec const z = eta.col(0) / 2, offsets = eta.row(0).t() / 2;
  arma::vec const weights(eta.n_cols, arma::fill::value(0.25));
  arma::mat const design = eta.t() / 2;
  quadLik::mixed_weibull_term<true> weibull(0.8, true, 1.2, -0.2, z);
  quadLik::mixed_mult_logit_term<true> logit(eta, categories);
  quadLik::expected_survival_term<true> survival(offsets, weights, design);
  quadLik::integrands::likelihood_product combined({&logit, &weibull});
  quadLik::integrand const *term = &combined;
  if(name == "weibull") term = &weibull;
  else if(name == "logit") term = &logit;
  else if(name == "survival") term = &survival;
  else if(name != "logit_weibull") Rcpp::stop("Unknown integrand");
  quadLik::gaussian::rescale_problem<false> model(Sigma, *term);
  return run(model);
}
