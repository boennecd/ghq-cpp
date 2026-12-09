#ifndef QUADLIK_PNORM_H
#define QUADLIK_PNORM_H

#include <Rmath.h>
#include <cmath>

namespace quadLik {

/** Evaluate the standard normal distribution function. */
inline double pnorm_std(double const x, int lower, int is_log) {
  if(std::isnan(x))
    return x;
  if(std::isinf(x))
    return (lower ? x > 0 : x < 0) ? (is_log ? 0 : 1)
                                    : (is_log ? -INFINITY : 0);

  double p = x, cp;
  Rf_pnorm_both(x, &p, &cp, lower ? 0 : 1, is_log);
  return lower ? p : cp;
}

} // namespace quadLik

#endif
