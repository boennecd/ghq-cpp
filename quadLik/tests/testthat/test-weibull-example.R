time <- c(0.7, 1.1, 0.9)
event <- c(1, 0, 1)
eta <- c(-0.2, 0.1, 0.3)
Z <- matrix(data = c(0.35, -0.2, 0.15), nrow = 1L)

# Conditional contributions share u. Include its density once per cluster.
reference <- function(u) {
  dweibull(x = time[1], shape = 1.3, scale = exp(x = eta[1] + Z[1] * u)) *
    pweibull(q = time[2], shape = 1.3, scale = exp(x = eta[2] + Z[2] * u),
             lower.tail = FALSE) *
    dweibull(x = time[3], shape = 1.3, scale = exp(x = eta[3] + Z[3] * u)) *
    dnorm(x = u)
}

test_that("both Weibull interfaces integrate the cluster likelihood", {
  expected <- integrate(f = reference, lower = -10, upper = 10, rel.tol = 1e-12)$value
  for (armadillo in c(FALSE, TRUE)) {
    value <- mixed_weibull_example(time = time, event = event, shape = 1.3,
                                   eta = eta, Z = Z, order = 32L,
                                   use_armadillo = armadillo)
    expect_equal(object = value, expected = expected, tolerance = 1e-10)
    result <- mixed_weibull_example_grad(time = time, event = event, shape = 1.3,
                                         eta = eta, Z = Z, order = 32L,
                                         use_armadillo = armadillo)
    expect_named(object = result, expected = c("value", "eta", "shape", "Z"))
    expect_equal(object = result$value, expected = value)
    expect_identical(object = dim(x = result$Z), expected = dim(x = Z))
  }
})

test_that("a single event keeps the gradient dimensions and parameter order", {
  # The one-node rule evaluates at u = 0. The cumulative hazard is 2.
  result <- mixed_weibull_example_grad(time = 2, event = 1, shape = 1, eta = 0,
                                       Z = matrix(data = c(0.2, 0.3)), order = 1L)
  expect_equal(object = result, expected = list(
    value = exp(x = -2), eta = exp(x = -2), shape = (1 - log(x = 2)) * exp(x = -2),
    Z = matrix(data = 0, nrow = 2L, ncol = 1L)
  ))
})

test_that("the logit and Weibull outcomes share a random effect", {
  joint <- integrate(f = function(u) reference(u) * plogis(q = 0.3 + u),
                     lower = -10, upper = 10, rel.tol = 1e-12)$value
  for (adaptive in c(FALSE, TRUE)) {
    value <- mixed_mult_logit_n_weibull_term(
      eta = matrix(data = 0.3), which_category = 1L, time = time, event = event,
      shape = 1.3, eta_weibull = eta, Sigma = matrix(data = 1), Z = Z,
      order = 48L, use_adaptive = adaptive
    )
    expect_equal(object = value, expected = joint, tolerance = 1e-9)
  }
})

test_that("Weibull inputs must match and indicators must be binary", {
  expect_error(object = mixed_weibull_example(
    time = time, event = event, shape = 1.3, eta = eta, Z = t(x = Z), order = 8L
  ), regexp = "per observation")
  expect_error(object = mixed_weibull_example(
    time = time, event = factor(x = c(0, 0, 0)), shape = 1.3, eta = eta, Z = Z, order = 8L
  ), regexp = "event indicators")
  expect_error(object = mixed_weibull_example(
    time = time, event = c(1, 0.5, 1), shape = 1.3, eta = eta, Z = Z, order = 8L
  ), regexp = "zero or one")
})
