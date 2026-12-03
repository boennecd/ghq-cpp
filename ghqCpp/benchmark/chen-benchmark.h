#pragma once
#include "chen-refinement.h"
#include <chrono>

namespace chen {
inline Rcpp::DataFrame benchmark(ghq_problem const &model, arma::vec const &coarse_x,
                                 arma::vec const &coarse_w, arma::vec const &fine_x,
                                 arma::vec const &fine_w, Rcpp::IntegerVector budgets, int repeats) {
  using timer = std::chrono::steady_clock;
  auto valid_rule = [](arma::vec const &x, arma::vec const &w) {
    return x.n_elem && x.n_elem == w.n_elem && x.is_finite() && w.is_finite();
  };
  if(!valid_rule(coarse_x, coarse_w) || !valid_rule(fine_x, fine_w) ||
     repeats < 1 || budgets.size() == 0)
    Rcpp::stop("Supply finite matching reference nodes and weights, budgets and positive repeats");
  for(int n : budgets) if(n < 1) Rcpp::stop("Node budgets must be positive");
  simple_mem_stack<double> mem;
  adaptive_problem adapted(model, mem);
  auto coarse = ghq({coarse_x.memptr(), coarse_w.memptr(), coarse_x.n_elem}, adapted, mem);
  auto reference = ghq({fine_x.memptr(), fine_w.memptr(), fine_x.n_elem}, adapted, mem);
  std::vector<double> time, value_error, gradient_error, ref_error;
  std::vector<int> cap, points, terms, frontier, mode, joint;
  for(int budget : budgets) for(int r = -1; r < repeats; ++r) for(int j = 0; j < 4; ++j) {
    auto config = (j + r + 1) % 4;
    bool fit = config & 1, all = config & 2;
    if(all && model.n_out() == 1) continue;
    std::vector<double> scales(model.n_out(), all ? 1. : 0.);
    scales[0] = 1.; // Equal absolute tolerances for every monitored component.
    mem.reset();
    auto start = timer::now();
    auto run = [&] {
      if(fit) {
        adaptive_problem fresh(model, mem);
        return chen::integrate(fresh, mem, budget, scales);
      }
      return chen::integrate(model, mem, budget, scales);
    };
    auto result = run();
    double us = std::chrono::duration<double, std::micro>(timer::now()-start).count();
    if(r < 0) continue;
    double grad = 0, gap = 0;
    for(size_t h = 0; h < reference.size(); ++h) {
      if(!std::isfinite(result.value[h]) || !std::isfinite(reference[h]) || !std::isfinite(coarse[h]))
        Rcpp::stop("Non-finite quadrature result");
      if(h) grad = std::max(grad, std::abs(result.value[h]-reference[h]));
      gap = std::max(gap, std::abs(coarse[h]-reference[h]));
    }
    time.push_back(us); cap.push_back(budget); points.push_back(result.points);
    terms.push_back(result.accepted); frontier.push_back(result.frontier);
    mode.push_back(fit); joint.push_back(all);
    value_error.push_back(std::abs(result.value[0]-reference[0]));
    gradient_error.push_back(model.n_out() == 1 ? NA_REAL : grad); ref_error.push_back(gap);
  }
  return Rcpp::DataFrame::create(Rcpp::_["budget"]=cap, Rcpp::_["adaptive"]=mode,
    Rcpp::_["joint"]=joint, Rcpp::_["us"]=time, Rcpp::_["points"]=points,
    Rcpp::_["accepted"]=terms, Rcpp::_["frontier"]=frontier,
    Rcpp::_["value_error"]=value_error, Rcpp::_["gradient_error"]=gradient_error,
    Rcpp::_["ref_gap"]=ref_error);
}
} // namespace chen
