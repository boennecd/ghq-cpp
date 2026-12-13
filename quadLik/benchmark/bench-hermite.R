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
weibull <- function(order) quadLik::mixed_weibull_example(
  time = 0.8, event = FALSE, shape = 1.2, eta = -0.2, Z = matrix(data = 0.25), order = order, use_armadillo = FALSE)
reference <- integrate(
  f = function(u) pweibull(q = 0.8, shape = 1.2, scale = exp(x = -0.2 + 0.25 * u),
                            lower.tail = FALSE) * dnorm(x = u),
  lower = -10, upper = 10, rel.tol = 1e-13
)$value
for (n in 64:65) {
  stopifnot(abs(x = weibull(order = n) - reference) < 1e-12)
}
print(x = microbenchmark::microbenchmark(order64 = weibull(order = 64L),
                                         order65 = weibull(order = 65L),
                                         times = 1001L, unit = "us"))
