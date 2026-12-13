#include <quadLik/gaussian/rcpp-rule.h>
#include <quadLik/gaussian/hermite-armadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/quadrature-armadillo.h>
#include <quadLik/integrand-probit-term.h>

namespace {
// Both interfaces call the same probit kernel. The Armadillo callback returns
// an owning matrix, which arma_integrand checks and copies to the output batch.
class arma_probit final : public quadLik::arma_integrand {
  quadLik::mixed_probit_term<> const &term;

public:
  explicit arma_probit(quadLik::mixed_probit_term<> const &term) : term(term) {}
  size_t n_vars() const override { return term.n_vars(); }
  size_t n_out() const override { return term.n_out(); }

protected:
  arma::mat eval(arma::mat const &points, quadLik::simple_mem_stack<double> &mem) const override {
    return quadLik::eval(term, points, mem);
  }
};
}

//' Integrate a Mixed Probit Probability
//'
//' Compare the pointer and Armadillo interfaces on the same probit kernel.
//' Fixed tensor quadrature approximates the expectation of
//' \eqn{\Phi((\eta + z^T U)/s)} for a standard normal vector \eqn{U}.
//' @param s Positive finite scale.
//' @param eta Finite scalar offset.
//' @param z Finite vector of random-effect coefficients.
//' @param order Number of Gauss-Hermite nodes per dimension. Supply a positive integer.
//' @param use_armadillo Use the checked Armadillo quadrature and callback
//'   interfaces if TRUE. Use the pointer interfaces if FALSE.
//' @return A scalar probability.
//' @export
// [[Rcpp::export(rng = false)]]
double mixed_probit_example(double s, double eta, arma::vec const &z,
                           SEXP order, bool use_armadillo = true) {
  if(!(s > 0) || !std::isfinite(s) || !std::isfinite(eta) || z.is_empty() || !z.is_finite())
    throw std::invalid_argument("Supply a positive scale, a finite offset and finite coefficients");
  auto const rule = quadLik::gaussian::hermite_order_from_r(order);

  quadLik::mixed_probit_term<> term(s, eta, z);
  quadLik::simple_mem_stack<double> mem;
  if(use_armadillo)
    return quadLik::gaussian::integrate_hermite(rule, arma_probit(term), mem)[0];

  quadLik::gaussian::detail::check_tensor_dimensions(rule.n_nodes, term.n_vars(), term.n_out(), quadLik::default_batch_size);
  double probability;
  quadLik::integrate(&probability, rule, term, mem);
  return probability;
}
