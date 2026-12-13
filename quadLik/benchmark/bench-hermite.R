# Run from the package root in a fresh R process.
Rcpp::sourceCpp(file = "benchmark/bench-hermite.cpp")
for (n in c(32L, 65L, 128L, 256L)) {
  cold <- first_lookup_ns(order = n)
  for (workers in 1:2) {
    ns <- replicate(n = 11L, expr = warm_lookup_ns(order = n, other_order = n, workers = workers,
                                                   repeats = 1000000L))
    print(x = data.frame(order = n, workers = workers, first_us = cold / 1000,
                         median_ns_per_lookup = median(x = ns)))
  }
}

# Alternate between two warmed orders during a refinement check.
for (workers in 1:2) {
  ns <- replicate(n = 11L, expr = warm_lookup_ns(order = 128L, other_order = 256L,
                                                 workers = workers, repeats = 1000000L))
  print(x = data.frame(orders = "128/256", workers = workers, median_ns_per_lookup = median(x = ns)))
}

# Time the full R call for a table and a cached rule near the cutoff.
probit <- function(order) quadLik::mixed_probit_example(
  s = 1, eta = 0.5, z = 2, order = order, use_armadillo = FALSE)
for (n in 64:65) {
  stopifnot(abs(x = probit(order = n) - pnorm(q = 0.5 / sqrt(x = 5))) < 1e-12)
}
print(x = microbenchmark::microbenchmark(order64 = probit(order = 64L),
                                         order65 = probit(order = 65L),
                                         times = 1001L, unit = "us"))
