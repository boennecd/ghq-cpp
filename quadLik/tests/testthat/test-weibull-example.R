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

test_that("both Weibull interfaces integrate the cluster likelihood with a cached rule", {
  expected <- integrate(f = reference, lower = -10, upper = 10, rel.tol = 1e-12)$value
  # Integrate reference(u) times each conditional log-likelihood derivative.
  # The distinct entries check how the R wrapper splits the output buffer.
  gradient <- list(
    value = expected,
    eta = c(0.002312528985305, 0.135555723837623, -0.052366256287645),
    shape = 0.143444904226301,
    Z = matrix(data = c(-0.051476670422993, -0.014454738661050, 0.002438693154605),
               nrow = 1L)
  )
  for (armadillo in c(FALSE, TRUE)) {
    value <- mixed_weibull_example(time = time, event = event, shape = 1.3,
                                   eta = eta, Z = Z, order = 65L,
                                   use_armadillo = armadillo)
    expect_equal(object = value, expected = expected, tolerance = 1e-10)
    result <- mixed_weibull_example_grad(time = time, event = event, shape = 1.3,
                                         eta = eta, Z = Z, order = 65L,
                                         use_armadillo = armadillo)
    expect_equal(object = result, expected = gradient, tolerance = 1e-9)
  }
  single <- mixed_weibull_example_grad(
    time = 2, event = 1, shape = 1, eta = 0, Z = matrix(data = c(0.2, 0.3)), order = 8L
  )
  expect_identical(object = dim(x = single$Z), expected = c(2L, 1L))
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

test_that("both Weibull interfaces reject zero shape and fractional order", {
  for (armadillo in c(FALSE, TRUE)) {
    likelihood <- function(shape, order) {
      mixed_weibull_example(time = time, event = event, shape = shape, eta = eta,
                             Z = Z, order = order, use_armadillo = armadillo)
    }
    expect_error(object = likelihood(shape = 0, order = 8L), regexp = "positive.*shape")
    expect_error(object = likelihood(shape = 1, order = 1.5), regexp = "positive integer")
  }
})

test_that(desc = "sparse grids preserve Weibull gradients and the joint likelihood", code = {
  args <- list(time = time, event = event, shape = 1.3, eta = eta, Z = Z)
  tensor <- do.call(what = mixed_weibull_example_grad,
                    args = c(args, list(order = 65L, method = "hermite")))
  # The tensor reference above is checked against independent integrals.
  # At levels 10 and 16 the largest absolute gradient error is below 2e-10.
  for (armadillo in c(FALSE, TRUE)) {
    sparse <- c(args, list(order = 10L, method = "genz_keister",
                           use_armadillo = armadillo))
    result <- do.call(what = mixed_weibull_example_grad, args = sparse)
    expect_identical(object = dim(x = result$Z), expected = dim(x = Z))
    error <- unlist(x = result) - unlist(x = tensor)
    expect_lt(object = max(abs(x = error)), expected = 1e-9)
    expect_equal(object = do.call(what = mixed_weibull_example, args = sparse),
                 expected = result$value, tolerance = 1e-14)
  }

  joint <- integrate(f = function(u) reference(u = u) * plogis(q = 0.3 + u),
                     lower = -10, upper = 10, rel.tol = 1e-12)$value
  for (adaptive in c(FALSE, TRUE)) {
    value <- mixed_mult_logit_n_weibull_term(
      eta = matrix(data = 0.3), which_category = 1L, time = time, event = event,
      shape = 1.3, eta_weibull = eta, Sigma = matrix(data = 1), Z = Z,
      order = 10L, use_adaptive = adaptive, method = "genz_keister"
    )
    expect_lt(object = abs(x = value - joint), expected = 1e-9)
  }
})
