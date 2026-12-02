#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <ghqCpp/genz-keister.h>
#include <ghqCpp/integrand-expected-survival.h>
#include <ghqCpp/integrand-mixed-mult-logit-term.h>
#include <ghqCpp/integrand-probit-term.h>
#include <chrono>
// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

namespace {
using namespace ghqCpp;
using clock_type = std::chrono::steady_clock;
double elapsed(clock_type::time_point start) {
  return std::chrono::duration<double, std::micro>(clock_type::now() - start).count();
}

// Keep the actual tensor coordinate/weight writes observable without paying
// for a second pass over the arrays. This diagnostic uses GCC/Clang.
void observe(void const *x, void const *w) {
  asm volatile("" : : "g"(x), "g"(w) : "memory");
}

ghq_data view(Rcpp::List rule) {
  SEXP x = rule["x"], w = rule["w"];
  if(TYPEOF(x) != REALSXP || TYPEOF(w) != REALSXP || XLENGTH(x) != XLENGTH(w))
    Rcpp::stop("Expected equal-length double vectors");
  return {REAL(x), REAL(w), static_cast<size_t>(XLENGTH(x))};
}

Rcpp::DataFrame profile(ghq_problem const &model, std::vector<ghq_data> const &levels,
                        ghq_data coarse, ghq_data fine, Rcpp::IntegerVector orders, int repeats) {
  simple_mem_stack<double> mem;
  adaptive_problem adapted(model, mem);
  auto const reference = ghq(fine, adapted, mem), check = ghq(coarse, adapted, mem);
  auto error = [&](std::vector<double> const &value, size_t begin, size_t end) {
    double largest = 0;
    for(size_t j = begin; j < end; ++j) {
      if(!std::isfinite(value[j]) || !std::isfinite(reference[j])) Rcpp::stop("Nonfinite integral");
      largest = std::max(largest, std::abs(value[j] - reference[j]));
    }
    return largest;
  };
  std::vector<int> order, rep;
  std::vector<std::string> stage;
  std::vector<double> us, points, valerr, graderr;
  for(int k : orders) {
    if(k < 1 || static_cast<size_t>(k) > levels.size()) Rcpp::stop("Invalid benchmark level");
    auto tensor = levels[k - 1];
    std::vector<ghq_data> seq(levels.begin(), levels.begin() + k);
    prepared_smolyak ordinary(seq, model.n_vars());
    auto nested = genz_keister(model.n_vars(), k);
    char const *names[] = {"mode_curvature", "tensor_grid", "ordinary_build", "nested_build",
                           "tensor_fixed", "tensor_adaptive", "ordinary_fixed", "ordinary_adaptive",
                           "nested_fixed", "nested_adaptive", "tensor_full", "ordinary_full",
                           "nested_full", "nested_cold"};
    for(int r = -1; r < repeats; ++r) {
      for(int j = 0; j < 14; ++j) {
        int stage_id = (j + r + 1) % 14;
        std::vector<double> result;
        mem.reset();
        auto start = clock_type::now();
        switch(stage_id) {
          case 0: { adaptive_problem fit(model, mem); observe(&fit, &fit); break; }
          case 1:
            detail::visit_tensor_batches(tensor, model.n_vars(), model.n_out(), mem, 128,
              [](double const *x, double const *w, size_t, double *) { observe(x, w); });
            break;
          case 2: { prepared_smolyak g(seq, model.n_vars()); observe(&g, &g); break; }
          case 3: { auto g = genz_keister(model.n_vars(), k); observe(&g, &g); break; }
          case 4: result = ghq(tensor, model, mem); break;
          case 5: result = ghq(tensor, adapted, mem); break;
          case 6: result = ghq(ordinary, model, mem); break;
          case 7: result = ghq(ordinary, adapted, mem); break;
          case 8: result = ghq(nested, model, mem); break;
          case 9: result = ghq(nested, adapted, mem); break;
          case 10: { adaptive_problem fit(model, mem); result = ghq(tensor, fit, mem); break; }
          case 11: { adaptive_problem fit(model, mem); result = ghq(ordinary, fit, mem); break; }
          case 12: { adaptive_problem fit(model, mem); result = ghq(nested, fit, mem); break; }
          case 13: {
            adaptive_problem fit(model, mem);
            result = ghq(genz_keister(model.n_vars(), k), fit, mem);
            break;
          }
        }
        double const time = elapsed(start);
        if(r < 0) continue;
        order.push_back(k); rep.push_back(r); stage.emplace_back(names[stage_id]); us.push_back(time);
        size_t const d = model.n_vars();
        double n = NA_REAL;
        if(stage_id == 4 || stage_id == 5 || stage_id == 10) n = std::pow(double(k), d);
        if(stage_id == 6 || stage_id == 7 || stage_id == 11) n = ordinary.n_points();
        if(stage_id == 8 || stage_id == 9 || stage_id >= 12) n = nested.n_points();
        points.push_back(n);
        valerr.push_back(result.empty() ? NA_REAL : error(result, 0, 1));
        graderr.push_back(result.empty() ? NA_REAL : error(result, 1, result.size()));
      }
    }
  }
  return Rcpp::DataFrame::create(Rcpp::_["level"]=order, Rcpp::_["rep"]=rep,
    Rcpp::_["stage"]=stage, Rcpp::_["us"]=us, Rcpp::_["points"]=points,
    Rcpp::_["value_error"]=valerr, Rcpp::_["gradient_error"]=graderr,
    Rcpp::_["value_ref_gap"]=error(check, 0, 1),
    Rcpp::_["gradient_ref_gap"]=error(check, 1, reference.size()));
}
}

// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame profile_integrand(std::string name, arma::mat const &eta, arma::mat const &Sigma,
                                  arma::uvec const &categories, Rcpp::List levels,
                                  Rcpp::List coarse, Rcpp::List fine,
                                  Rcpp::IntegerVector orders, int repeats) {
  std::vector<ghqCpp::ghq_data> rules;
  for(SEXP entry : levels) {
    if(TYPEOF(entry) != VECSXP) Rcpp::stop("Expected a list for each level");
    rules.push_back(view(Rcpp::List(entry)));
  }
  arma::vec const z = eta.col(0) / 2, offsets = eta.row(0).t() / 2;
  arma::vec const weights(eta.n_cols, arma::fill::value(0.25));
  arma::mat const design = eta.t() / 2;
  ghqCpp::mixed_probit_term<true> probit(1.2, -0.2, z);
  ghqCpp::mixed_mult_logit_term<true> logit(eta, categories);
  ghqCpp::expected_survival_term<true> survival(offsets, weights, design);
  ghqCpp::combined_problem combined({&logit, &probit});
  ghqCpp::ghq_problem const *term = &combined;
  if(name == "probit") term = &probit;
  else if(name == "logit") term = &logit;
  else if(name == "survival") term = &survival;
  else if(name != "logit_probit") Rcpp::stop("Unknown integrand");
  ghqCpp::rescale_problem<false> model(Sigma, *term);
  return profile(model, rules, view(coarse), view(fine), orders, repeats);
}
