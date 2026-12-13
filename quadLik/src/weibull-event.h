#ifndef QUADLIK_WEIBULL_EVENT_H
#define QUADLIK_WEIBULL_EVENT_H

#include <RcppArmadillo.h>

inline arma::uvec observed_events(SEXP event) {
  if(Rf_isFactor(event) ||
     (TYPEOF(event) != LGLSXP && TYPEOF(event) != INTSXP && TYPEOF(event) != REALSXP))
    throw std::invalid_argument("Supply logical or binary event indicators");
  auto const values = Rcpp::as<Rcpp::NumericVector>(event);
  arma::uvec out(values.size());
  for(R_xlen_t i = 0; i < values.size(); ++i) {
    if(values[i] != 0 && values[i] != 1)
      throw std::invalid_argument("Supply nonmissing event indicators equal to zero or one");
    out[i] = values[i] == 1;
  }
  return out;
}

// A vector represents a single observation with one or more coefficients.
inline arma::mat weibull_design(SEXP Z) {
  if(Rf_isMatrix(Z))
    return Rcpp::as<arma::mat>(Z);
  if(Rf_isArray(Z))
    throw std::invalid_argument("Supply a matrix or a vector for Z");
  return Rcpp::as<arma::vec>(Z);
}

#endif
