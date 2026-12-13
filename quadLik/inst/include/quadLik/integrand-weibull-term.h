#ifndef QUADLIK_INTEGRAND_WEIBULL_TERM_H
#define QUADLIK_INTEGRAND_WEIBULL_TERM_H

#include "quadrature.h"
#include <RcppArmadillo.h>
#include <cmath>
#include <stdexcept>

namespace quadLik {

/**
 * One conditional Weibull observation with log scale eta + z^T u.
 * An event contributes a density and right censoring contributes survival.
 * With comp_grad, the likelihood is followed by its derivatives with
 * respect to eta, shape and the entries of z, in that order.
 */
template<bool comp_grad = false>
class mixed_weibull_term final : public integrand {
  double const log_time, shape, eta, log_factor;
  bool const event;
  arma::vec const z;

  struct observation {
    double log_ratio, hazard, log_value;
  };

  observation evaluate(double const *point, size_t stride = 1) const {
    double log_ratio = log_time - eta;
    for(size_t j = 0; j < n_vars(); ++j)
      log_ratio -= z[j] * point[j * stride];
    double const log_hazard = shape * log_ratio;
    double const hazard = std::exp(log_hazard);
    // In the far tail the cumulative hazard dominates the log density.
    double const value = event && !std::isinf(hazard)
      ? log_factor + log_hazard - hazard : -hazard;
    return {log_ratio, hazard, value};
  }

public:
  mixed_weibull_term(double time, bool event, double shape, double eta,
                     arma::vec const &z):
    log_time(std::log(time)), shape(shape), eta(eta),
    log_factor(std::log(shape) - log_time), event(event), z(z) {
    if(!(time > 0) || !std::isfinite(time) || !(shape > 0) || !std::isfinite(shape))
      throw std::invalid_argument("Supply a positive finite time and shape");
    if(!std::isfinite(eta) || z.is_empty() || !z.is_finite())
      throw std::invalid_argument("Supply a finite offset and finite coefficients");
  }

  size_t n_vars() const override { return z.n_elem; }
  size_t n_out() const override { return comp_grad ? 3 + n_vars() : 1; }

  void eval(double const *points, size_t n, double *out,
            simple_mem_stack<double> &) const override {
    for(size_t i = 0; i < n; ++i) {
      auto const obs = evaluate(points + i, n);
      double const value = out[i] = std::exp(obs.log_value);
      if constexpr(comp_grad) {
        double const diff = value == 0 ? 0 : value * (obs.hazard - event);
        out[i + n] = shape * diff;
        out[i + 2*n] = (event ? value / shape : 0) - diff * obs.log_ratio;
        for(size_t j = 0; j < n_vars(); ++j)
          out[i + (3+j)*n] = out[i + n] * points[i + j*n];
      }
    }
  }

  double log_integrand(double const *point, simple_mem_stack<double> &) const override {
    return evaluate(point).log_value;
  }

  double log_integrand_grad(double const *point, double *grad,
                            simple_mem_stack<double> &) const override {
    auto const obs = evaluate(point);
    for(size_t j = 0; j < n_vars(); ++j)
      grad[j] = z[j] == 0 ? 0 : shape * (obs.hazard - event) * z[j];
    return obs.log_value;
  }

  void log_integrand_hess(double const *point, double *hess,
                          simple_mem_stack<double> &) const override {
    double const curvature = -shape * shape * evaluate(point).hazard;
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t i = 0; i < n_vars(); ++i)
        hess[i + j*n_vars()] = z[i] == 0 || z[j] == 0 ? 0 : curvature * z[i] * z[j];
  }
};

} // namespace quadLik

#endif
