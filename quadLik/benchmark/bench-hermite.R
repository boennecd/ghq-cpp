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

# Compare end-to-end fixed quadrature with the existing explicit-vector API.
r <- quadLik::hermite_rule(order = 65L)
by_order <- function() quadLik::mixed_probit_example(
  s = 1, eta = 0.5, z = 2, order = 65L, use_armadillo = FALSE)
by_vectors <- function() quadLik::mixed_probit_example(
  s = 1, eta = 0.5, z = 2, nodes = r$x, weights = r$w, use_armadillo = FALSE)
stopifnot(identical(x = by_order(), y = by_vectors()))
print(x = microbenchmark::microbenchmark(order = by_order(), vectors = by_vectors(),
                                         times = 1001L, unit = "us"))
