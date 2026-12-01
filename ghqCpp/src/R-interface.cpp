#include <ghqCpp/integrand-expected-survival.h>
#include <ghqCpp/integrand-mixed-mult-logit-term.h>
#include <ghqCpp/integrand-probit-term.h>
#include "integrand-cond-pbvn.h"
#include "pbvn.h"

using namespace ghqCpp;

static simple_mem_stack<double> R_mem;

ghq_data vecs_to_ghq_data(arma::vec const &weights, arma::vec const &nodes){
  if(nodes.size() != weights.size())
    throw std::invalid_argument("nodes.size() != weights.size()");
  return { nodes.memptr(), weights.memptr(), nodes.size() };
}

//' Integrate a Survival Term
//'
//' ghqCpp exports this R function only as an example of how to use the C++
//' library. It approximates the expectation of the survival term
//' \eqn{\exp(-\sum_i w_i \exp(\eta_i + (Mu)_i))}
//' for a centered normal vector \eqn{u} with covariance \code{Sigma}.
//'
//' @param eta Numeric vector of linear predictor offsets.
//' @param ws Numeric vector of nonnegative weights in the survival term.
//' @param M Numeric matrix with one row per offset and one column per
//'   component of the normal vector.
//' @param Sigma Positive-definite covariance matrix of the normal vector.
//' @param weights,nodes Numeric weights and nodes of a Gauss-Hermite rule
//'   for the weight function \eqn{\exp(-x^2)}.
//' @param target_size Target batch size for integrand evaluations. Each
//'   batch contains at least one full set of nodes.
//' @param use_adaptive Use adaptive quadrature if \code{TRUE}.
//' @return A scalar approximation to the expectation.
//' @examples
//' expected_survival_term(
//'   eta = 0, ws = 1, M = matrix(data = 0), Sigma = matrix(data = 1),
//'   weights = rep(x = sqrt(x = pi) / 2, times = 2L),
//'   nodes = c(-1, 1) / sqrt(x = 2)
//' )
//' @export
// [[Rcpp::export("expected_survival_term", rng = false)]]
double expected_survival_term_to_R
  (arma::vec const &eta, arma::vec const &ws,
   arma::mat const &M, arma::mat const &Sigma, arma::vec const &weights,
   arma::vec const &nodes, size_t const target_size = 128,
   bool const use_adaptive = true){
  R_mem.reset();
  expected_survival_term<false> surv_term(eta, ws, M);
  rescale_problem<false> prob(Sigma, surv_term);

  auto ghq_data_pass = vecs_to_ghq_data(weights, nodes);

  std::vector<double> res;
  if(use_adaptive){
    adaptive_problem prob_adap(prob, R_mem);
    res = ghq(ghq_data_pass, prob_adap, R_mem, target_size);

  } else
    res = ghq(ghq_data_pass, prob, R_mem, target_size);

  return res[0];
}

//' Integrate Mixed Multinomial Logit Terms
//'
//' ghqCpp exports these R functions only as examples of how to use the C++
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
//' @param weights,nodes Numeric weights and nodes of a Gauss-Hermite rule
//'   for the weight function \eqn{\exp(-x^2)}.
//' @param target_size Target batch size for integrand evaluations. Each
//'   batch contains at least one full set of nodes.
//' @param use_adaptive Use adaptive quadrature if \code{TRUE}.
//' @param s Positive scale of the probit term.
//' @param eta_probit Scalar offset of the probit term.
//' @param z Numeric vector of probit coefficients for the normal vector.
//' @param eta_pbvn Numeric vector of two conditional mean offsets.
//' @param Psi Positive-definite conditional covariance matrix of size two.
//' @param V Numeric matrix with two rows. It maps the normal vector to the
//'   conditional mean.
//' @return A scalar approximation to the expectation.
//'   \code{mixed_mult_logit_term_grad()} returns the gradient with respect
//'   to \code{eta} in column order. Its \code{"Value"} attribute gives the
//'   expectation.
//' @export
// [[Rcpp::export("mixed_mult_logit_term", rng = false)]]
double mixed_mult_logit_term_to_R
  (arma::mat const &eta, arma::mat const &Sigma,
   arma::uvec const &which_category, arma::vec const &weights,
   arma::vec const &nodes, size_t const target_size = 128,
   bool const use_adaptive = true){
  R_mem.reset();

  mixed_mult_logit_term<false> logit_term(eta, which_category);
  rescale_problem<false> prob(Sigma, logit_term);

  auto ghq_data_pass = vecs_to_ghq_data(weights, nodes);

  std::vector<double> res;
  if(use_adaptive){
    adaptive_problem prob_adap(prob, R_mem);
    res = ghq(ghq_data_pass, prob_adap, R_mem, target_size);

  } else
    res = ghq(ghq_data_pass, prob, R_mem, target_size);

  return res[0];
}


//' @rdname mixed_mult_logit_term
//' @export
// [[Rcpp::export(rng = false)]]
Rcpp::NumericVector mixed_mult_logit_term_grad
  (arma::mat const &eta, arma::mat const &Sigma,
   arma::uvec const &which_category, arma::vec const &weights,
   arma::vec const &nodes, size_t const target_size = 128,
   bool const use_adaptive = true){
  R_mem.reset();

  mixed_mult_logit_term<true> logit_term(eta, which_category);
  rescale_problem<false> prob(Sigma, logit_term);

  auto ghq_data_pass = vecs_to_ghq_data(weights, nodes);

  std::vector<double> res;
  if(use_adaptive){
    adaptive_problem prob_adap(prob, R_mem);
    res = ghq(ghq_data_pass, prob_adap, R_mem, target_size);

  } else
    res = ghq(ghq_data_pass, prob, R_mem, target_size);

  Rcpp::NumericVector out(res.size() - 1);
  std::copy(res.begin() + 1, res.end(), &out[0]);
  out.attr("Value") = res[0];

  return out;
}

//' @details \code{mixed_mult_logit_n_probit_term()} multiplies the
//'   integrand by the standard normal distribution function at
//'   \eqn{(\eta_{\mathrm{probit}} + z^T u)/s}, where \eqn{u} is the
//'   normal vector.
//' @rdname mixed_mult_logit_term
//' @export
// [[Rcpp::export(rng = false)]]
double mixed_mult_logit_n_probit_term
  (arma::mat const &eta,
   arma::uvec const &which_category, double const s, double const eta_probit,
   arma::mat const &Sigma, arma::vec const &z, arma::vec const &weights,
   arma::vec const &nodes, size_t const target_size = 128,
   bool const use_adaptive = true){
  R_mem.reset();

  mixed_mult_logit_term<false> logit(eta, which_category);
  mixed_probit_term<false> probit(s, eta_probit, z);
  combined_problem prob_comb({&logit, &probit});
  rescale_problem<false> prob_scaled(Sigma, prob_comb);

  auto ghq_data_pass = vecs_to_ghq_data(weights, nodes);

  std::vector<double> res;
  if(use_adaptive){
    adaptive_problem prob_adap(prob_scaled, R_mem);
    res = ghq(ghq_data_pass, prob_adap, R_mem, target_size);

  } else
    res = ghq(ghq_data_pass, prob_scaled, R_mem, target_size);

  return res[0];
}

//' @details \code{mixed_mult_logit_n_cond_pbvn()} multiplies the
//'   integrand by the probability that a bivariate normal vector
//'   with mean \eqn{\eta_{\mathrm{pbvn}} + Vu} and covariance \code{Psi}
//'   has two nonpositive components.
//' @rdname mixed_mult_logit_term
//' @export
// [[Rcpp::export(rng = false)]]
double mixed_mult_logit_n_cond_pbvn
  (arma::mat const &eta,
   arma::uvec const &which_category,  arma::vec const &eta_pbvn,
   arma::mat const &Psi, arma::mat const &V, arma::mat const &Sigma,
   arma::vec const &weights, arma::vec const &nodes,
   size_t const target_size = 128, bool const use_adaptive = true){
  R_mem.reset();

  mixed_mult_logit_term<false> logit(eta, which_category);
  cond_pbvn<false> prob_pbvn(eta_pbvn, Psi, V);
  combined_problem prob_comb({&logit, &prob_pbvn});
  rescale_problem<false> prob_scaled(Sigma, prob_comb);

  auto ghq_data_pass = vecs_to_ghq_data(weights, nodes);

  std::vector<double> res;
  if(use_adaptive){
    adaptive_problem prob_adap(prob_scaled, R_mem);
    res = ghq(ghq_data_pass, prob_adap, R_mem, target_size);

  } else
    res = ghq(ghq_data_pass, prob_scaled, R_mem, target_size);

  return res[0];
}

//' Compute a Bivariate Normal Probability
//'
//' ghqCpp exports these R functions only as examples of how to use the C++
//' library. They compute the probability that both components of a bivariate
//' normal vector are nonpositive.
//'
//' @param mu Numeric vector of two means.
//' @param Sigma Positive-definite covariance matrix of size two.
//' @param method Use \code{1L} for the method of Drezner and Wesolowsky
//'   extended by Genz. Use \code{0L} for Gauss-Legendre quadrature.
//' @return \code{pbvn()} returns the probability as a scalar.
//'   \code{pbvn_grad()} returns the two derivatives for \code{mu} followed
//'   by the four derivatives for \code{Sigma} in column order. Its
//'   \code{"prob"} attribute gives the probability.
//' @examples
//' pbvn(mu = c(0, 0), Sigma = diag(x = 2), method = 1L)
//' @references
//' Genz, A. (2004). Numerical computation of rectangular bivariate and
//' trivariate normal and t probabilities. <doi:10.1023/B:STCO.0000035304.20635.31>.
//' @export
// [[Rcpp::export(rng = false)]]
double pbvn
  (Rcpp::NumericVector const mu, Rcpp::NumericMatrix const Sigma,
   int const method){
  if(mu.size() != 2)
    throw std::invalid_argument("invalid mu");
  else if(Sigma.nrow() != 2 || Sigma.ncol() != 2)
    throw std::invalid_argument("invalid Sigma");
  else if(method < 0 || method > 1)
    throw std::invalid_argument("invalid method");

  return method == 0 ? pbvn<0>(&mu[0], &Sigma[0]) : pbvn<1>(&mu[0], &Sigma[0]);
}

//' @rdname pbvn
//' @export
// [[Rcpp::export(rng = false)]]
Rcpp::NumericVector pbvn_grad
  (Rcpp::NumericVector const mu, Rcpp::NumericMatrix const Sigma,
   int const method = 1){
  if(mu.size() != 2)
    throw std::invalid_argument("invalid mu");
  else if(Sigma.nrow() != 2 || Sigma.ncol() != 2)
    throw std::invalid_argument("invalid Sigma");
  else if(method < 0 || method > 1)
    throw std::invalid_argument("invalid method");

  Rcpp::NumericVector gr(6);
  double const prob
    {method == 1 ? pbvn_grad<1>(&mu[0], &Sigma[0], &gr[0])
                 : pbvn_grad<0>(&mu[0], &Sigma[0], &gr[0])};
  gr.attr("prob") = prob;

  return gr;
}
