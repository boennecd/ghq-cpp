// SPDX-License-Identifier: GPL-3.0-or-later
#include <RcppArmadillo.h>
#include "integration.h"
#include <quadLik/quadrature-armadillo.h>
#include <quadLik/integrand-weibull-term.h>

namespace {
// Both interfaces call the same Weibull kernel. The Armadillo callback returns
// an owning matrix, which arma_integrand checks and copies to the output batch.
class arma_weibull final : public quadLik::arma_integrand {
  quadLik::integrand const &term;

public:
  explicit arma_weibull(quadLik::integrand const &term) : term(term) {}
  size_t n_vars() const override { return term.n_vars(); }
  size_t n_out() const override { return term.n_out(); }

protected:
  arma::mat eval(arma::mat const &points, quadLik::simple_mem_stack<double> &mem) const override {
    return quadLik::eval(term, points, mem);
  }
};

arma::vec integrate_cluster(quadLik::integrand const &term, SEXP r_order,
                            bool use_armadillo, std::string const &method) {
  int const order = quadLik::example_order_from_r(r_order, method);
  quadLik::simple_mem_stack<double> mem;
  if (use_armadillo)
    return quadLik::integrate_example(arma_weibull(term), order, method, mem);
  return quadLik::integrate_example(term, order, method, mem);
}
}

//' Integrate a Weibull Cluster Likelihood
//'
//' Compare the pointer and Armadillo interfaces on the same Weibull kernel.
//' Observation \eqn{i} has scale \eqn{\exp(\eta_i + Z_i^T U)}, where
//' \eqn{Z_i} is column \eqn{i} of \code{Z}. Multiply the conditional
//' contributions before integrating over the shared standard normal vector
//' \eqn{U}.
//' @param time Vector of positive finite observation times.
//' @param event Numeric vector with one indicator per time. Use 1 for an event and
//'   0 for right censoring.
//' @param shape Positive finite Weibull shape shared by all observations.
//' @param eta Vector of finite log-scale offsets, one per time.
//' @param Z Numeric matrix with one row per random effect and one column
//'   per observation. Use a one-column matrix for one observation.
//' @inheritParams expected_survival_term
//' @param use_armadillo Use the checked Armadillo callback if TRUE. Use the
//'   pointer callback if FALSE.
//' @return \code{mixed_weibull_example()} returns the marginal cluster likelihood.
//'   \code{mixed_weibull_example_grad()} returns a list with the likelihood
//'   in \code{value} and its derivatives in the vector \code{eta}, scalar
//'   \code{shape} and matrix \code{Z}. Each derivative has the dimensions
//'   of the corresponding input.
//' @examples
//' # Three observations share one random effect. The second is right censored.
//' time <- c(0.7, 1.1, 0.9)
//' event <- c(1, 0, 1)
//' eta <- c(-0.2, 0.1, 0.3)
//' Z <- matrix(data = c(0.35, -0.2, 0.15), nrow = 1L)
//' tensor <- mixed_weibull_example(
//'   time = time, event = event, shape = 1.3, eta = eta, Z = Z, order = 32L
//' )
//' sparse <- mixed_weibull_example_grad(
//'   time = time, event = event, shape = 1.3, eta = eta, Z = Z,
//'   order = 10L, method = "genz_keister"
//' )
//' # Both rules give a likelihood of about 0.111.
//' c(hermite = tensor, genz_keister = sparse$value)
//' # Each entry is the likelihood derivative for one log-scale offset.
//' sparse$eta
//' @export
// [[Rcpp::export(rng = false)]]
double mixed_weibull_example(
    arma::vec const &time, SEXP event, double shape,
    arma::vec const &eta, arma::mat const &Z, SEXP order, bool use_armadillo = true,
    std::string method = "hermite") {
  if(!Rf_isNumeric(event) && TYPEOF(event) != LGLSXP)
    Rcpp::stop("Supply numeric or logical event indicators");
  quadLik::mixed_weibull_term<> term(time, Rcpp::as<arma::vec>(event), shape, eta, Z);
  return integrate_cluster(term, order, use_armadillo, method)[0];
}

//' @rdname mixed_weibull_example
//' @export
// [[Rcpp::export(rng = false)]]
Rcpp::List mixed_weibull_example_grad(
    arma::vec const &time, SEXP event, double shape,
    arma::vec const &eta, arma::mat const &Z, SEXP order, bool use_armadillo = true,
    std::string method = "hermite") {
  if(!Rf_isNumeric(event) && TYPEOF(event) != LGLSXP)
    Rcpp::stop("Supply numeric or logical event indicators");
  quadLik::mixed_weibull_term<true> term(time, Rcpp::as<arma::vec>(event), shape, eta, Z);
  auto const result = integrate_cluster(term, order, use_armadillo, method);
  auto const shape_index = eta.n_elem + 1;
  return Rcpp::List::create(
    Rcpp::Named("value") = result[0],
    Rcpp::Named("eta") = Rcpp::NumericVector(result.begin() + 1, result.begin() + shape_index),
    Rcpp::Named("shape") = result[shape_index],
    Rcpp::Named("Z") = Rcpp::NumericMatrix(Z.n_rows, Z.n_cols, result.begin() + shape_index + 1));
}
