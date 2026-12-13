# Run separately against each installed package and pass an output CSV path.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) == 1L)
dir.create(dirname(args[[1L]]), recursive = TRUE, showWarnings = FALSE)
Rcpp::sourceCpp(code = '
#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <RcppArmadillo.h>
#include <quadLik/gaussian/genz-keister.h>
#include <chrono>
// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]
// [[Rcpp::export(rng = false)]]
double time_build(int dimension, int level, int repetitions) {
  auto start = std::chrono::steady_clock::now();
  for(int i = 0; i < repetitions; ++i) {
    auto grid = quadLik::gaussian::make_genz_keister_grid(dimension, level);
    asm volatile("" : : "g"(&grid) : "memory");
  }
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/repetitions;
}')
cases <- expand.grid(dimension = c(2L, 3L, 5L, 8L), level = c(3L, 7L, 8L, 12L))
duration <- function(i, repetitions) {
  time_build(dimension = cases$dimension[i], level = cases$level[i], repetitions = repetitions)
}
pilot <- vapply(X = seq_len(length.out = nrow(x = cases)), FUN = duration,
                FUN.VALUE = 0., repetitions = 3L)
reps <- pmax(1L, as.integer(x = 1200 / pmax(1, pilot)))
set.seed(seed = 101)
times <- replicate(n = 31L, expr = {
  us <- numeric(length = nrow(x = cases))
  for (i in sample.int(n = length(x = us))) us[i] <- duration(i = i, repetitions = reps[i])
  us
})
cases$us <- apply(X = times, MARGIN = 1L, FUN = median)
write.csv(x = cases, file = args[[1L]], row.names = FALSE)
