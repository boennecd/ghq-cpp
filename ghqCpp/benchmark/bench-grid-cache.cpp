#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <ghqCpp/genz-keister-cache.h>
#include <chrono>
#include <omp.h>
// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17, openmp)]]

using namespace ghqCpp;
using clock_type = std::chrono::steady_clock;
inline void observe(genz_keister_grid const *grid) {
  asm volatile("" : : "g"(grid) : "memory");
}

// Wall time per acquisition across all workers. Time a warm static loop.
// [[Rcpp::export(rng = false)]]
double bench_cache(int threads, int iterations, std::string method, bool alternate) {
  if(threads < 1 || iterations < 1) Rcpp::stop("Positive workers and iterations required");
  int mode = method == "hoisted" ? 0 : method == "private" ? 1 :
    method == "mutex" ? 2 : method == "hybrid" ? 3 : -1;
  if(mode < 0) Rcpp::stop("Unknown method");
  auto a = cached_genz_keister(3,8), b = cached_genz_keister(3,9);
  clock_type::time_point start, stop;
  int actual = 0;
#pragma omp parallel num_threads(threads)
  {
    // A worker-private two-entry cache, prefilled before timing.
    std::map<detail::grid_key, detail::grid_handle> local;
    if(mode == 1) {
      local[{3,8,128}] = std::make_shared<const genz_keister_grid>(genz_keister(3,8));
      local[{3,9,128}] = std::make_shared<const genz_keister_grid>(genz_keister(3,9));
    }
    cached_genz_keister(3,8);
#pragma omp barrier
#pragma omp master
    {
      actual = omp_get_num_threads();
      start = clock_type::now();
    }
#pragma omp barrier
    for(int i = 0; i < iterations; ++i) {
      size_t j = alternate ? i % 2 : 0;
      if(mode == 0) observe(j ? b.get() : a.get());
      else if(mode == 1) {
        auto handle = local.at({3,8+j,128});
        observe(handle.get());
      } else if(mode == 2) {
        auto handle = detail::shared_gk_cache().get({3,8+j,128}, nullptr);
        observe(handle.get());
      } else {
        auto handle = cached_genz_keister(3,8+j);
        observe(handle.get());
      }
    }
#pragma omp barrier
#pragma omp master
    stop = clock_type::now();
  }
  if(actual != threads) Rcpp::stop("OpenMP worker count differs from request");
  return std::chrono::duration<double,std::nano>(stop-start).count() / (iterations*double(actual));
}
