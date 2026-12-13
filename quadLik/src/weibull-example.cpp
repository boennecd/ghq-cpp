#include "weibull-event.h"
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

//' Integrate a Conditional Weibull Likelihood
//'
//' Compare the pointer and Armadillo interfaces on the same Weibull kernel.
//' The scale is \eqn{\exp(\eta + z^T U)} for a standard normal vector \eqn{U}.
//' @param time Positive finite observation time.
//' @param event TRUE for an event, FALSE for right censoring.
//' @param shape Positive finite Weibull shape.
//' @param eta Finite scalar offset.
//' @param z Finite vector of random-effect coefficients.
//' @param nodes,weights Hermite nodes and weights for \eqn{\exp(-x^2)}.
//' @param use_armadillo Use the checked Armadillo quadrature and callback
//'   interfaces if TRUE. Use the pointer interfaces if FALSE.
//' @return The marginal event density or survival probability.
//' @export
// [[Rcpp::export(rng = false)]]
double mixed_weibull_example(double time, Rcpp::LogicalVector const &event, double shape,
                            double eta, arma::vec const &z,
                           arma::vec const &nodes, arma::vec const &weights,
                           bool use_armadillo) {
  if(nodes.is_empty() || nodes.n_elem != weights.n_elem)
    throw std::invalid_argument("Supply a nonempty rule with one weight per node");

  quadLik::mixed_weibull_term<> term(time, observed_event(event), shape, eta, z);
  quadLik::simple_mem_stack<double> mem;
  if(use_armadillo)
    return quadLik::gaussian::integrate_hermite(nodes, weights, arma_weibull(term), mem)[0];

  quadLik::gaussian::detail::check_tensor_dimensions(nodes.n_elem, term.n_vars(), term.n_out(), quadLik::default_batch_size);
  quadLik::gaussian::hermite_rule_view const rule{nodes.memptr(), weights.memptr(), nodes.n_elem};
  double likelihood;
  quadLik::integrate(&likelihood, rule, term, mem);
  return likelihood;
}
