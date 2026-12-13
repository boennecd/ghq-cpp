#ifndef QUADLIK_WEIBULL_EVENT_H
#define QUADLIK_WEIBULL_EVENT_H

#include <RcppArmadillo.h>

inline bool observed_event(Rcpp::LogicalVector const &event) {
  if(event.size() != 1 || event[0] == NA_LOGICAL)
    throw std::invalid_argument("Supply one nonmissing event indicator");
  return event[0] == TRUE;
}

#endif
