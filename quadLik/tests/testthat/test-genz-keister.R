test_that(desc = "level two uses the five-point sparse grid in two dimensions", code = {
  survival <- function(order, method) {
    expected_survival_term(
      eta = 0, ws = 1, M = matrix(data = c(1, 0.5), nrow = 1L),
      Sigma = diag(x = 2L), order = order, target_size = 2L,
      use_adaptive = FALSE, method = method
    )
  }
  # The origin has weight 1/3. Each axis has two points of weight 1/6.
  offsets <- sqrt(x = 3) * c(-1, 1, -0.5, 0.5)
  exact <- exp(x = -1) / 3 + sum(exp(x = -exp(x = offsets))) / 6
  expect_equal(object = survival(order = 2L, method = "genz_keister"),
               expected = exact, tolerance = 1e-14)
  # Validate the R scalar before converting to the C++ integer order.
  for (bad in list(0, -1, 1.5, 2^31, NA_integer_, Inf, TRUE, "2", c(1, 2),
                   matrix(data = 2), array(data = 2, dim = c(1L, 1L, 1L)), factor(x = 1))) {
    expect_error(object = survival(order = bad, method = "hermite"),
                 regexp = "positive integer")
    expect_error(object = survival(order = bad, method = "genz_keister"),
                 regexp = "level")
  }
  expect_error(object = survival(order = 17, method = "genz_keister"), regexp = "level")
  expect_equal(object = survival(order = 17, method = "hermite"),
               expected = survival(order = 17L, method = "hermite"))
  expect_error(object = survival(order = 2, method = "other"), regexp = "method")
})

test_that(desc = "fixed and adaptive sparse grids give the Gaussian expectations", code = {
  # Compare with independent one-dimensional integration. The logit derivative
  # with respect to the offset is p * (1 - p) at each point.
  normal_mean <- function(f) {
    integrate(f = function(u) f(u = u) * dnorm(x = u),
              lower = -10, upper = 10, rel.tol = 1e-12)$value
  }
  probability <- function(u) plogis(q = 0.3 + 0.5 * u)
  value <- normal_mean(f = probability)
  gradient <- normal_mean(f = function(u) {
    p <- probability(u = u)
    p * (1 - p)
  })
  survival <- normal_mean(f = function(u) exp(x = -exp(x = 0.25 * u)))
  for (adaptive in c(FALSE, TRUE)) {
    args <- list(eta = matrix(data = 0.3), Sigma = matrix(data = 0.25),
                 which_category = 1L, order = 10L, use_adaptive = adaptive,
                 method = "genz_keister")
    result <- do.call(what = mixed_mult_logit_term_grad, args = args)
    expect_equal(object = as.numeric(x = result), expected = gradient, tolerance = 1e-10)
    expect_equal(object = attr(x = result, which = "Value"), expected = value,
                 tolerance = 1e-10)
    expect_equal(object = do.call(what = mixed_mult_logit_term, args = args),
                 expected = value, tolerance = 1e-10)
    expect_equal(object = expected_survival_term(
      eta = 0, ws = 1, M = matrix(data = 0.5), Sigma = matrix(data = 0.25),
      order = 16L, use_adaptive = adaptive, method = "genz_keister"
    ), expected = survival, tolerance = 1e-10)
  }
})
