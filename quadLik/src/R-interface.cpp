// SPDX-License-Identifier: GPL-3.0-or-later
#include <RcppArmadillo.h>
#include "integration.h"
#include <quadLik/gaussian/transform.h>
#include <quadLik/integrand-expected-survival.h>
#include <quadLik/integrand-mixed-mult-logit-term.h>
#include <quadLik/integrand-weibull-term.h>

using namespace quadLik;

static simple_mem_stack<double> R_mem;

static arma::vec integrate_scaled(integrand const &problem, SEXP r_order,
                                  std::string const &method, size_t target_size,
                                  bool use_adaptive) {
  int const order = example_order_from_r(r_order, method);
  if (use_adaptive) {
    gaussian::adaptive_problem adapted(problem, R_mem);
    return integrate_example(adapted, order, method, R_mem, target_size);
  }
  return integrate_example(problem, order, method, R_mem, target_size);
}

//' Get a Standard Normal Gauss-Hermite Rule
//'
//' For a standard normal variable \eqn{Z}, approximate \eqn{E[f(Z)]} with
//' \code{sum(rule$w * f(rule$x))}. The weights sum to one.
//'
//' @details
//' The R and C++ functions use the same standard normal convention.
//' For a classical rule with weight function \eqn{\exp(-t^2)}, the
//' equivalent normal rule multiplies the nodes by \eqn{\sqrt{2}} and
//' divides the weights by \eqn{\sqrt{\pi}}. The returned rule already
//' includes this normalization. Use its nodes and weights directly.
//'
//' Orders 1 through 64 use precomputed rules. Larger orders use a cached
//' Golub-Welsch rule. Very small tail weights can round to zero in double
//' precision. Each R call returns its own copy of the nodes and weights.
//'
//' @param order Positive integer number of nodes.
//' @return A list with ascending standard normal nodes \code{x} and
//'   probability weights \code{w}.
//' @examples
//' rule <- hermite_rule(order = 3L)
//' sum(rule$w)             # 1
//' sum(rule$w * rule$x^2)  # 1
//' sum(rule$w * rule$x^4)  # 3
//' @export
// [[Rcpp::export(name = "hermite_rule", rng = false)]]
Rcpp::List hermite_rule_to_R(SEXP order) {
  auto r = gaussian::hermite_order_from_r(order);
  return Rcpp::List::create(
    Rcpp::_["x"] = Rcpp::NumericVector(r.nodes, r.nodes + r.n_nodes),
    Rcpp::_["w"] = Rcpp::NumericVector(r.weights, r.weights + r.n_nodes));
}

//' Integrate a Survival Term
//'
//' quadLik exports this R function only as an example of how to use the C++
//' library. It approximates the expectation of the survival term
//' \eqn{\exp(-\sum_i w_i \exp(\eta_i + (Mu)_i))}
//' for a centered normal vector \eqn{u} with covariance \code{Sigma}.
//'
//' @param eta Numeric vector of linear predictor offsets.
//' @param ws Numeric vector of nonnegative weights in the survival term.
//' @param M Numeric matrix with one row per offset and one column per
//'   component of the normal vector.
//' @param Sigma Positive-definite covariance matrix of the normal vector.
//' @param order For Gauss-Hermite quadrature, supply the number of nodes per
//'   dimension as a positive integer. For Genz-Keister quadrature, supply an
//'   integer sparse-grid level from 1 to 16.
//' @param method Use \code{"hermite"} for a tensor Gauss-Hermite rule or
//'   \code{"genz_keister"} for a cached Genz-Keister sparse grid. Sparse grids
//'   use signed weights. Check the result at a finer level before taking logs.
//' @param target_size Target batch size for integrand evaluations. A tensor
//'   batch contains at least one full set of nodes.
//' @param use_adaptive Use adaptive quadrature if \code{TRUE}.
//' @return A scalar approximation to the expectation.
//' @examples
//' expected_survival_term(
//'   eta = 0, ws = 1, M = matrix(data = 0), Sigma = matrix(data = 1),
//'   order = 2L
//' )
//' expected_survival_term(
//'   eta = 0, ws = 1, M = matrix(data = c(0.3, 0.2), nrow = 1L),
//'   Sigma = diag(x = 2L), order = 6L, method = "genz_keister"
//' )
//' @export
// [[Rcpp::export("expected_survival_term", rng = false)]]
double expected_survival_term_to_R
  (arma::vec const &eta, arma::vec const &ws,
   arma::mat const &M, arma::mat const &Sigma, SEXP order,
   size_t const target_size = 128, bool const use_adaptive = true,
   std::string method = "hermite"){
  simple_mem_stack<double>::scope scratch(R_mem);
  expected_survival_term<false> surv_term(eta, ws, M);
  gaussian::rescale_problem<false> prob(Sigma, surv_term);

  auto const res = integrate_scaled(prob, order, method, target_size, use_adaptive);

  return res[0];
}

//' Integrate Mixed Multinomial Logit Terms
//'
//' quadLik exports these R functions only as examples of how to use the C++
//' library. They approximate the expectation of a product of multinomial
//' logit probabilities for a centered normal vector with covariance
//' \code{Sigma}.
//' The normal vector adds one component to each nonreference category in
//' every observation. The reference category has a linear predictor of zero.
//'
//' @param eta Numeric matrix of linear predictor offsets, with one row per
//'   nonreference category and one column per observation.
//' @param which_category Integer vector of observed categories. Use zero
//'   for the reference category and the row index of \code{eta} for each
//'   other category.
//' @param Sigma Positive-definite covariance matrix of the normal vector.
//' @inheritParams expected_survival_term
//' @param time Vector of positive finite observation times.
//' @param event Numeric vector with one indicator per time. Use 1 for an event and
//'   0 for right censoring.
//' @param shape Positive finite Weibull shape shared by all observations.
//' @param eta_weibull Vector of Weibull log-scale offsets, one per time.
//' @param Z Numeric matrix with one row per random effect and one column
//'   per observation. Use a one-column matrix for one observation.
//' @return A scalar approximation to the expectation.
//'   \code{mixed_mult_logit_term_grad()} returns the gradient with respect
//'   to \code{eta} in column order. Its \code{"Value"} attribute gives the
//'   expectation.
//' @export
// [[Rcpp::export("mixed_mult_logit_term", rng = false)]]
double mixed_mult_logit_term_to_R
  (arma::mat const &eta, arma::mat const &Sigma,
   arma::uvec const &which_category, SEXP order,
   size_t const target_size = 128, bool const use_adaptive = true,
   std::string method = "hermite"){
  simple_mem_stack<double>::scope scratch(R_mem);

  mixed_mult_logit_term<false> logit_term(eta, which_category);
  gaussian::rescale_problem<false> prob(Sigma, logit_term);

  auto const res = integrate_scaled(prob, order, method, target_size, use_adaptive);

  return res[0];
}


//' @rdname mixed_mult_logit_term
//' @export
// [[Rcpp::export(rng = false)]]
Rcpp::NumericVector mixed_mult_logit_term_grad
  (arma::mat const &eta, arma::mat const &Sigma,
   arma::uvec const &which_category, SEXP order,
   size_t const target_size = 128, bool const use_adaptive = true,
   std::string method = "hermite"){
  simple_mem_stack<double>::scope scratch(R_mem);

  mixed_mult_logit_term<true> logit_term(eta, which_category);
  gaussian::rescale_problem<false> prob(Sigma, logit_term);

  auto const res = integrate_scaled(prob, order, method, target_size, use_adaptive);

  Rcpp::NumericVector out(res.size() - 1);
  std::copy(res.begin() + 1, res.end(), &out[0]);
  out.attr("Value") = res[0];

  return out;
}

//' @details \code{mixed_mult_logit_n_weibull_term()} multiplies the
//'   logit integrand by the product of the conditional Weibull contributions.
//'   Observation \eqn{i} has scale \eqn{\exp(\eta_{\mathrm{weibull},i} + Z_i^T u)},
//'   where \eqn{Z_i} is column \eqn{i} of \code{Z}. Both models share
//'   the same normal vector \eqn{u}.
//' @rdname mixed_mult_logit_term
//' @export
// [[Rcpp::export(rng = false)]]
double mixed_mult_logit_n_weibull_term
  (arma::mat const &eta,
   arma::uvec const &which_category, arma::vec const &time, SEXP event,
   double const shape, arma::vec const &eta_weibull,
   arma::mat const &Sigma, arma::mat const &Z, SEXP order,
   size_t const target_size = 128, bool const use_adaptive = true,
   std::string method = "hermite"){
  simple_mem_stack<double>::scope scratch(R_mem);

  mixed_mult_logit_term<false> logit(eta, which_category);
  if(!Rf_isNumeric(event) && TYPEOF(event) != LGLSXP)
    Rcpp::stop("Supply numeric or logical event indicators");
  mixed_weibull_term<false> weibull(time, Rcpp::as<arma::vec>(event), shape, eta_weibull, Z);
  integrands::likelihood_product prob_comb({&logit, &weibull});
  gaussian::rescale_problem<false> prob_scaled(Sigma, prob_comb);

  auto const res = integrate_scaled(prob_scaled, order, method, target_size, use_adaptive);

  return res[0];
}
