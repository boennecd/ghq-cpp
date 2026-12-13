test_that(desc = "the parameter count distinguishes two seven-entry layouts", code = {
  z <- c(2, 4, -2, 6, 8, 8, 10)
  fit <- negative_log_likelihood(likelihood = z, npar = 2L)
  expect_equal(object = fit$value, expected = -log(x = 2))
  expect_equal(object = fit$gradient, expected = c(-2, 1))
  expect_equal(object = fit$hessian, expected = matrix(data = c(1, -6, -6, -4), nrow = 2L))

  grad <- negative_log_likelihood(likelihood = z, npar = 6L)
  expect_equal(object = grad$gradient, expected = -z[-1L] / 2)
  expect_null(object = grad$hessian)
  value <- negative_log_likelihood(likelihood = 2, npar = 2L)
  expect_equal(object = value, expected = list(value = -log(x = 2), gradient = NULL, hessian = NULL))
})

test_that(desc = "derivatives agree with differences of the scalar objective", code = {
  for (p in 1:3) {
    beta <- seq_len(length.out = p) / 4
    # L(beta) = 1 + sum(beta^2) has gradient 2 beta and Hessian 2 I.
    objective <- function(b) -log1p(x = sum(b^2))
    z <- c(1 + sum(beta^2), 2 * beta, 2 * diag(x = p))
    result <- negative_log_likelihood(likelihood = z, npar = p)
    expect_equal(object = result$value, expected = objective(b = beta))
    expect_equal(object = dim(x = result$hessian), expected = c(p, p))

    # Central second differences balance rounding and truncation at eps^(1/4).
    h <- .Machine$double.eps^0.25
    steps <- h * diag(x = p)
    for (i in seq_len(length.out = p)) {
      u <- steps[, i]
      g <- (objective(b = beta + u) - objective(b = beta - u)) / (2 * h)
      expect_equal(object = result$gradient[i], expected = g, tolerance = 1e-7)
      for (j in seq_len(length.out = p)) {
        v <- steps[, j]
        H <- (objective(b = beta + u + v) - objective(b = beta + u - v) -
              objective(b = beta - u + v) + objective(b = beta - u - v)) / (4 * h^2)
        expect_equal(object = result$hessian[i, j], expected = H, tolerance = 1e-7)
      }
    }
  }
})

test_that(desc = "invalid likelihoods and incomplete derivatives fail early", code = {
  for (p in list(0, -1, 1.5, NA, Inf, "2", 1:2)) {
    expect_error(object = negative_log_likelihood(likelihood = 1, npar = p),
                 regexp = "positive integer")
  }
  for (z in list(0, -1, Inf, c(1, NA, 2), "1", matrix(data = 1))) {
    expect_error(object = negative_log_likelihood(likelihood = z, npar = 2L),
                 regexp = "likelihood must")
  }
  for (z in list(numeric(length = 0L), 1:2, 1:6, 1:8)) {
    expect_error(object = negative_log_likelihood(likelihood = z, npar = 2L),
                 regexp = "entries")
  }
})

test_that(desc = "a small likelihood does not underflow in the Hessian ratio", code = {
  # Squaring L before division would give 0 / 0.
  fit <- negative_log_likelihood(likelihood = c(1e-200, 2e-200, 3e-200), npar = 1L)
  expect_equal(object = fit$gradient, expected = -2)
  expect_equal(object = fit$hessian, expected = matrix(data = 1))
})
