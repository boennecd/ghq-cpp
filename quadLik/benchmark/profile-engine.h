#pragma once
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/transform.h>
#include <quadLik/gaussian/genz-keister-cache.h>
#include <chrono>

namespace quadrature_benchmark {
using namespace quadLik;
using clock_type = std::chrono::steady_clock;
double elapsed(clock_type::time_point start) {
  return std::chrono::duration<double, std::micro>(clock_type::now() - start).count();
}

// Keep the actual tensor coordinate/weight writes observable without paying
// for a second pass over the arrays. This diagnostic uses GCC/Clang.
void observe(void const *x, void const *w) {
  asm volatile("" : : "g"(x), "g"(w) : "memory");
}

gaussian::hermite_rule_view view(Rcpp::List rule) {
  SEXP x = rule["x"], w = rule["w"];
  if(TYPEOF(x) != REALSXP || TYPEOF(w) != REALSXP || XLENGTH(x) != XLENGTH(w))
    Rcpp::stop("Expected equal-length double vectors");
  return {REAL(x), REAL(w), static_cast<size_t>(XLENGTH(x))};
}

Rcpp::DataFrame profile(quadrature_problem const &model, std::vector<gaussian::hermite_rule_view> const &levels,
                        gaussian::hermite_rule_view coarse, gaussian::hermite_rule_view fine, Rcpp::IntegerVector orders, int repeats) {
  simple_mem_stack<double> mem;
  gaussian::adaptive_problem adapted(model, mem);
  auto const reference = integrate(fine, adapted, mem), check = integrate(coarse, adapted, mem);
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
    auto nested = gaussian::genz_keister(model.n_vars(), k);
    auto const fixed_check = integrate(nested, model, mem);
    auto const adapted_check = integrate(nested, adapted, mem);
    gaussian::cached_genz_keister(model.n_vars(), k);
    char const *names[] = {"mode_curvature", "tensor_grid", "nested_build",
                           "tensor_fixed", "tensor_adaptive",
                           "nested_fixed", "nested_adaptive", "tensor_full",
                           "nested_full", "nested_cold", "cached_full", "cached_full_miss",
                           "cached_fixed", "cached_fixed_miss", "nested_fixed_cold"};
    int const stages = sizeof(names) / sizeof(*names);
    for(int r = -1; r < repeats; ++r) {
      for(int j = 0; j < stages; ++j) {
        int stage_id = (j + r + 1) % stages;
        std::vector<double> result;
        simple_mem_stack<double>::scope scratch(mem);
        // Miss trials clear outside timing. The completed lookup leaves this
        // key warm for subsequent hit trials, including the first rotation.
        if(stage_id == 11 || stage_id == 13) gaussian::clear_genz_keister_cache();
        auto start = clock_type::now();
        switch(stage_id) {
          case 0: { gaussian::adaptive_problem fit(model, mem); observe(&fit, &fit); break; }
          case 1:
            gaussian::detail::visit_tensor_batches(tensor, model.n_vars(), model.n_out(), mem, default_batch_size,
              [](double const *x, double const *w, size_t, double *) { observe(x, w); });
            break;
          case 2: { auto g = gaussian::genz_keister(model.n_vars(), k); observe(&g, &g); break; }
          case 3: result = integrate(tensor, model, mem); break;
          case 4: result = integrate(tensor, adapted, mem); break;
          case 5: result = integrate(nested, model, mem); break;
          case 6: result = integrate(nested, adapted, mem); break;
          case 7: { gaussian::adaptive_problem fit(model, mem); result = integrate(tensor, fit, mem); break; }
          case 8: { gaussian::adaptive_problem fit(model, mem); result = integrate(nested, fit, mem); break; }
          case 9: {
            gaussian::adaptive_problem fit(model, mem);
            result = integrate(gaussian::genz_keister(model.n_vars(), k), fit, mem);
            break;
          }
          case 10: case 11: {
            gaussian::adaptive_problem fit(model, mem);
            result = integrate(*gaussian::cached_genz_keister(model.n_vars(), k), fit, mem);
            break;
          }
          case 12: case 13:
            result = integrate(*gaussian::cached_genz_keister(model.n_vars(), k), model, mem);
            break;
          case 14:
            result = integrate(gaussian::genz_keister(model.n_vars(), k), model, mem);
            break;
        }
        double const time = elapsed(start);
        if(stage_id >= 10 && result != (stage_id <= 11 ? adapted_check : fixed_check))
          Rcpp::stop("Cached or rebuilt grid changed an integration output");
        if(r < 0) continue;
        order.push_back(k); rep.push_back(r); stage.emplace_back(names[stage_id]); us.push_back(time);
        size_t const d = model.n_vars();
        double n = NA_REAL;
        if(stage_id == 3 || stage_id == 4 || stage_id == 7) n = std::pow(double(k), d);
        if(stage_id == 5 || stage_id == 6 || stage_id >= 8) n = nested.n_points();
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
