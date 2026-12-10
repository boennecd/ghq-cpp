#ifndef QUADLIK_R_HERMITE_H
#define QUADLIK_R_HERMITE_H
#include <quadLik/gaussian/rcpp-rule.h>

// Keep any coerced R buffers alive as long as the view is in use.
struct r_hermite_input {
  Rcpp::NumericVector nodes, weights;
  quadLik::gaussian::hermite_rule_view rule;
  r_hermite_input(SEXP x, SEXP w, SEXP order) {
    if (!Rf_isNull(order)) {
      if (!Rf_isNull(x) || !Rf_isNull(w))
        throw std::invalid_argument("Supply either order or nodes and weights");
      rule = quadLik::gaussian::hermite_order_from_r(order);
    } else {
      if (Rf_isNull(x) || Rf_isNull(w))
        throw std::invalid_argument("Supply an order or both nodes and weights");
      nodes = Rcpp::as<Rcpp::NumericVector>(x);
      weights = Rcpp::as<Rcpp::NumericVector>(w);
      if (!nodes.size() || nodes.size() != weights.size())
        throw std::invalid_argument("Supply a nonempty rule with one weight per node");
      rule = {nodes.begin(), weights.begin(), static_cast<std::size_t>(nodes.size())};
    }
  }
};
#endif
