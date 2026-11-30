#ifndef GHQCPP_PNORM_H
#define GHQCPP_PNORM_H

#include <Rmath.h>

#ifdef __cplusplus
#include <cmath>

namespace ghqCpp {
using std::isinf;
using std::isnan;
#else
#ifdef beta
#undef beta
#endif
#include <math.h>
#endif

/** Evaluate the standard normal distribution function. */
#ifdef __cplusplus
inline
#else
static inline
#endif
double pnorm_std(double const x, int lower, int is_log) {
  if(isnan(x))
    return x;
  if(isinf(x))
    return (lower ? x > 0 : x < 0) ? (is_log ? 0 : 1)
                                    : (is_log ? -INFINITY : 0);

  double p = x, cp;
  Rf_pnorm_both(x, &p, &cp, lower ? 0 : 1, is_log);
  return lower ? p : cp;
}

#ifdef __cplusplus
} // namespace ghqCpp
#endif

#endif
