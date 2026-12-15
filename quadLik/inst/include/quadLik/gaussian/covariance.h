// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_COVARIANCE_H
#define QUADLIK_GAUSSIAN_COVARIANCE_H

#include "transform.h"
#include <memory>

namespace quadLik::gaussian {

/**
 * Integrate a conditional likelihood over N(0, S). The conditional eval()
 * supplies raw derivatives in its own parameters, without post-processing.
 * Append S(i,j), i >= j, in column order to the parameters and return the
 * joint gradient and, if requested, full Hessian. Supply standardized nodes
 * directly. Do not wrap this problem in another rescale_problem.
 *
 * The three-argument constructor borrows the conditional integrand.
 * For derivative checks keep reference fixed at the unperturbed covariance.
 * The four-argument overload evaluates under N(0, reference) and includes
 * the Gaussian density ratio in all callbacks. A shared_ptr can own a fresh
 * conditional integrand when returning the problem from a factory.
 */
class covariance_problem final : public integrand {
  struct entry { size_t i, j; double weight; };
  std::shared_ptr<integrand const> owner;
  rescale_problem<> scaled;
  size_t p, d, width;
  bool second;
  std::vector<entry> entries;
  arma::mat precision, score_map, correction;
  double offset = 0;

  static arma::mat const &checked(arma::mat const &S, size_t k) {
    if(!k || S.n_rows != k || S.n_cols != k || !S.is_finite() || !S.is_symmetric(1e-12))
      throw std::invalid_argument("Supply a finite symmetric covariance matching the random effects");
    return S;
  }

  double log_ratio(double const *x, size_t stride, double *gradient = nullptr) const {
    if(correction.is_empty()) return 0.;
    double result = offset;
    for(size_t j = 0; j < n_vars(); ++j) {
      double value = 0.;
      for(size_t i = 0; i < n_vars(); ++i)
        value += correction(i,j)*x[i*stride];
      if(gradient) gradient[j] += value;
      result += .5*x[j*stride]*value;
    }
    return result;
  }

public:
  covariance_problem(arma::mat const &S, integrand const &inner, likelihood_outputs layout):
    covariance_problem(S, inner, layout, S) {}

  covariance_problem(arma::mat const &S, integrand const &inner,
                     likelihood_outputs layout, arma::mat const &reference):
    scaled(checked(reference, inner.n_vars()), inner),
    p(likelihood_detail::parameter_count(inner.n_out(), layout)),
    d(p + n_vars()*(n_vars()+1)/2), width(likelihood_detail::output_count(d, layout)),
    second(layout == likelihood_outputs::value_gradient_hessian) {
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t i = j; i < n_vars(); ++i)
        entries.push_back({i, j, i == j ? .5 : 1.});

    // For z ~ N(0,I), v = R' z and a = inverse(S) v = score_map z.
    auto const &R = scaled.Sigma_chol;
    if(&reference == &S || arma::approx_equal(checked(S, n_vars()), reference, "absdiff", 0.)) {
      score_map = arma::inv(arma::trimatu(R));
      precision = score_map * score_map.t();
    } else {
      arma::mat const U = arma::chol(S);
      arma::mat const inverse = arma::inv(arma::trimatu(U));
      precision = inverse * inverse.t();
      score_map = precision * R.t();
      correction = arma::eye<arma::mat>(n_vars(), n_vars()) - R * score_map;
      offset = arma::accu(arma::log(R.diag()) - arma::log(U.diag()));
    }
  }

  covariance_problem(arma::mat const &S, std::shared_ptr<integrand const> inner,
                     likelihood_outputs layout, arma::mat const &reference):
    covariance_problem(S, inner ? *inner : throw std::invalid_argument("Null conditional model"),
                       layout, reference) {
    owner = std::move(inner);
  }

  covariance_problem(arma::mat const &, integrand const &&, likelihood_outputs) = delete;
  covariance_problem(arma::mat const &, integrand const &&, likelihood_outputs,
                     arma::mat const &) = delete;

  size_t n_vars() const override { return scaled.n_vars(); }
  size_t n_out() const override { return width; }
  size_t n_parameters() const { return d; }

  double log_integrand(double const *x, simple_mem_stack<double> &mem) const override {
    return scaled.log_integrand(x, mem) + log_ratio(x, 1);
  }
  double log_integrand_grad(double const *x, double *g,
                            simple_mem_stack<double> &mem) const override {
    double const value = scaled.log_integrand_grad(x, g, mem);
    return value + log_ratio(x, 1, g);
  }
  void log_integrand_hess(double const *x, double *H,
                          simple_mem_stack<double> &mem) const override {
    scaled.log_integrand_hess(x, H, mem);
    for(size_t i = 0; i < correction.n_elem; ++i) H[i] += correction[i];
  }

  void eval(double const *points, size_t n, double *out,
            simple_mem_stack<double> &mem) const override {
    simple_mem_stack<double>::scope scratch(mem);
    auto raw = mem.get(n * scaled.n_out());
    {
      simple_mem_stack<double>::scope callback(mem);
      scaled.eval(points, n, raw, mem);
    }
    double *a = mem.get(n_vars()), *score = mem.get(entries.size());
    auto const &P = precision;
    for(size_t row = 0; row < n; ++row) {
      double const ratio = std::exp(log_ratio(points + row, n));
      auto value = [&](size_t col) { return raw[row + n*col]*ratio; };
      auto gradient = [&](size_t j) -> double& { return out[row + n*(1+j)]; };
      auto H = [&](size_t i, size_t j) -> double& { return out[row + n*(1+d+i+j*d)]; };
      out[row] = value(0);
      for(size_t j = 0; j < p; ++j) {
        gradient(j) = value(1+j);
        if(second)
          for(size_t i = 0; i < p; ++i)
            H(i,j) = value(1+p+i+j*p);
      }
      for(size_t i = 0; i < n_vars(); ++i) {
        a[i] = 0.;
        for(size_t j = 0; j < n_vars(); ++j)
          a[i] += score_map(i,j)*points[row+n*j];
      }
      for(size_t e = 0; e < entries.size(); ++e) {
        auto const [i,j,w] = entries[e];
        score[e] = w*(a[i]*a[j] - P(i,j));
        gradient(p+e) = out[row]*score[e];
        if(!second) continue;
        for(size_t b = 0; b < p; ++b)
          H(b,p+e) = H(p+e,b) = gradient(b)*score[e];
        // Differentiate the Gaussian score using dP = -P (dS) P.
        // Each off-diagonal parameter perturbs both symmetric entries.
        for(size_t f = 0; f <= e; ++f) {
          auto const [k,l,v] = entries[f];
          double const curvature = w*v*(
            P(i,k)*P(j,l) + P(i,l)*P(j,k)
            - (P(i,k)*a[l] + P(i,l)*a[k])*a[j]
            - (P(j,k)*a[l] + P(j,l)*a[k])*a[i]);
          H(p+e,p+f) = H(p+f,p+e) = out[row]*(curvature + score[e]*score[f]);
        }
      }
    }
  }
};
} // namespace quadLik::gaussian
#endif
