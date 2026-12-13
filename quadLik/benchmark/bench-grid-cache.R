# Run from the package root with an OpenMP-enabled GCC or Clang toolchain.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[[1L]] else "benchmark/results"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
Rcpp::sourceCpp(file = "benchmark/bench-grid-cache.cpp")
cases <- expand.grid(threads = 1:2, method = c("prepared", "cached"),
                     alternate = c(FALSE, TRUE), stringsAsFactors = FALSE)
set.seed(seed = 2026L)
runs <- replicate(n = 11L, expr = {
  ns <- numeric(length = nrow(x = cases))
  for (i in sample.int(n = length(x = ns))) {
    ns[i] <- bench_cache(threads = cases$threads[i], iterations = 100000L,
                         method = cases$method[i], alternate = cases$alternate[i])
  }
  ns
})
cases$ns <- apply(X = runs, MARGIN = 1L, FUN = median)
write.csv(x = cases, file = file.path(out, "cache.csv"), row.names = FALSE)
