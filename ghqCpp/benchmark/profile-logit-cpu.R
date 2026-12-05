# Optional gperftools CPU profile. Supply its include/library flags in
# PKG_CPPFLAGS and PKG_LIBS, then pass the output profile path.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) == 1L)
Rcpp::sourceCpp(code = '
#include <Rcpp.h>
#include <gperftools/profiler.h>
// [[Rcpp::export]]
void profile_start(std::string path) {
  if (!ProfilerStart(path.c_str())) Rcpp::stop("Cannot start CPU profiling");
}
// [[Rcpp::export]]
void profile_stop() { ProfilerStop(); }
')
source(file = "benchmark/mixed-logit-fixtures.R", local = TRUE)
rule <- fastGHQuad::gaussHermiteData(n = 7L)
profile_start(path = args[[1L]])
tryCatch(expr = {
  for (i in seq_len(length.out = 3500L))
    value <- ghqCpp::mixed_mult_logit_term_grad(
      eta = wide$eta, Sigma = wide$Sigma, which_category = wide$categories,
      weights = rule$w, nodes = rule$x, use_adaptive = TRUE)
}, finally = profile_stop())
