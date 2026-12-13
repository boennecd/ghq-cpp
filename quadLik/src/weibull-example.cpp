#include "weibull-event.h"
#include <quadLik/gaussian/rcpp-rule.h>
#include <quadLik/gaussian/hermite-armadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/quadrature-armadillo.h>
#include <quadLik/integrand-weibull-term.h>

namespace {
// Both interfaces call the same Weibull kernel. The Armadillo callback returns
// an owning matrix, which arma_integrand checks and copies to the output batch.
class arma_weibull final : public quadLik::arma_integrand {
  quadLik::mixed_weibull_term<> const &term;

public:
  explicit arma_weibull(quadLik::mixed_weibull_term<> const &term) : term(term) {}
  size_t n_vars() const override { return term.n_vars(); }
  size_t n_out() const override { return term.n_out(); }

protected:
  arma::mat eval(arma::mat const &points, quadLik::simple_mem_stack<double> &mem) const override {
    return quadLik::eval(term, points, mem);
  }
};
}

//' Integrate a Weibull Cluster Likelihood
//'
//' Compare the pointer and Armadillo interfaces on the same Weibull kernel.
//' Observation \eqn{i} has scale \eqn{\exp(\eta_i + Z_i^T U)}, where
//' \eqn{Z_i} is column \eqn{i} of \code{Z}. Multiply the conditional
//' contributions before integrating over the shared standard normal vector
//' \eqn{U}.
//' @param time Vector of positive finite observation times.
//' @param event One indicator per time. Use TRUE or 1 for an event and
//'   FALSE or 0 for right censoring.
//' @param shape Positive finite Weibull shape shared by all observations.
//' @param eta Vector of finite log-scale offsets, one per time.
//' @param Z Numeric matrix with one row per random effect and one column
//'   per observation. For one observation, you can supply a vector.
//' @param order Number of Gauss-Hermite nodes per dimension. Supply a positive integer.
//' @param use_armadillo Use the checked Armadillo quadrature and callback
//'   interfaces if TRUE. Use the pointer interfaces if FALSE.
//' @return The marginal likelihood of the cluster.
//' @export
// [[Rcpp::export(rng = false)]]
double mixed_weibull_example(arma::vec const &time, SEXP event, double shape,
                            arma::vec const &eta, SEXP Z,
                            SEXP order, bool use_armadillo = true) {
  auto const rule = quadLik::gaussian::hermite_order_from_r(order);

  quadLik::mixed_weibull_term<> term(time, observed_events(event), shape, eta, weibull_design(Z));
  quadLik::simple_mem_stack<double> mem;
  if(use_armadillo)
    return quadLik::gaussian::integrate_hermite(rule, arma_weibull(term), mem)[0];

  quadLik::gaussian::detail::check_tensor_dimensions(rule.n_nodes, term.n_vars(), term.n_out(), quadLik::default_batch_size);
  double likelihood;
  quadLik::integrate(&likelihood, rule, term, mem);
  return likelihood;
}
