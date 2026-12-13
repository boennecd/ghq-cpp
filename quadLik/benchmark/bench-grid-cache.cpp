#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <RcppArmadillo.h>
#include <quadLik/gaussian/genz-keister-cache.h>
#include <chrono>
#include <omp.h>
// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17, openmp)]]

using namespace quadLik;
using clock_type = std::chrono::steady_clock;
inline void observe(gaussian::genz_keister_grid const *grid) {
  asm volatile("" : : "g"(grid) : "memory");
}

// Wall time per acquisition across all workers. Time a warm static loop.
// [[Rcpp::export(rng = false)]]
double bench_cache(int threads, int iterations, std::string method, bool alternate) {
  if(threads < 1 || iterations < 1) Rcpp::stop("Positive workers and iterations required");
  bool const prepared = method == "prepared";
  if(!prepared && method != "cached") Rcpp::stop("Unknown method");
  auto a = gaussian::cached_genz_keister(3,8), b = gaussian::cached_genz_keister(3,9);
  clock_type::time_point start, stop;
  int actual = 0;
#pragma omp parallel num_threads(threads)
  {
    gaussian::cached_genz_keister(3,8);
    gaussian::cached_genz_keister(3,9);
#pragma omp barrier
#pragma omp master
    {
      actual = omp_get_num_threads();
      start = clock_type::now();
    }
#pragma omp barrier
    for(int i = 0; i < iterations; ++i) {
      size_t j = alternate ? i % 2 : 0;
      if(prepared) observe(j ? b.get() : a.get());
      else {
        auto handle = gaussian::cached_genz_keister(3,8+j);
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
