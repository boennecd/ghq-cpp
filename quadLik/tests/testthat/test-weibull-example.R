test_that("both interfaces integrate Weibull densities and survival probabilities", {
  z <- c(0.25, -0.15)
  for (event in c(FALSE, TRUE)) {
    reference <- function(u) {
      scale <- exp(x = -0.4 + sqrt(x = sum(z^2)) * u)
      likelihood <- if (event) {
        dweibull(x = 0.8, shape = 1.2, scale = scale)
      } else {
        pweibull(q = 0.8, shape = 1.2, scale = scale, lower.tail = FALSE)
      }
      likelihood * dnorm(x = u)
    }
    expected <- integrate(f = reference, lower = -10, upper = 10,
                          rel.tol = 1e-12)$value
    for (order in c(24L, 65L)) for (armadillo in c(FALSE, TRUE)) {
      value <- mixed_weibull_example(time = 0.8, event = event, shape = 1.2,
                                     eta = -0.4, Z = z, order = order,
                                     use_armadillo = armadillo)
      expect_equal(object = value, expected = expected, tolerance = 1e-10)
    }
  }
})

test_that("invalid observations and tensor rules fail before integration", {
  for (armadillo in c(FALSE, TRUE)) {
    check <- function(time, event, shape, order) {
      mixed_weibull_example(time = time, event = event, shape = shape, eta = 0,
                            Z = 1, order = order,
                            use_armadillo = armadillo)
    }
    expect_error(object = check(time = 0, event = TRUE, shape = 1, order = 1L),
                 regexp = "positive finite")
    expect_error(object = check(time = 1, event = TRUE, shape = Inf, order = 1L),
                 regexp = "positive finite")
    expect_error(object = check(time = 1, event = NA, shape = 1, order = 1L),
                 regexp = "nonmissing")
    expect_error(object = check(time = 1, event = TRUE, shape = 1, order = 0L),
                 regexp = "positive integer")
  }
})

test_that("a constant Weibull term factors out of the joint likelihood", {
  for (adaptive in c(FALSE, TRUE)) {
    value <- mixed_mult_logit_n_weibull_term(
      eta = matrix(data = 0), which_category = 0L, time = 0.8, event = FALSE,
      shape = 1.2, eta_weibull = 0, Sigma = matrix(data = 1), Z = 0,
      order = 20L, use_adaptive = adaptive
    )
    # Symmetry gives a marginal logit probability of one half.
    expect_equal(object = value, expected = 0.5 * exp(x = -0.8^1.2),
                 tolerance = 1e-9)
  }
})

test_that("a cluster and the logit outcome share one random effect", {
  time <- c(0.7, 1.1, 0.9)
  event <- c(TRUE, FALSE, TRUE)
  eta <- c(-0.2, 0.1, 0.3)
  Z <- matrix(data = c(0.35, -0.2, 0.15), nrow = 1L)
  reference <- function(u) {
    dweibull(x = time[1], shape = 1.3, scale = exp(x = eta[1] + Z[1] * u)) *
      pweibull(q = time[2], shape = 1.3, scale = exp(x = eta[2] + Z[2] * u),
               lower.tail = FALSE) *
      dweibull(x = time[3], shape = 1.3, scale = exp(x = eta[3] + Z[3] * u)) *
      dnorm(x = u)
  }
  marginal <- integrate(f = reference, lower = -10, upper = 10, rel.tol = 1e-12)$value
  joint <- integrate(f = function(u) reference(u) * plogis(q = 0.3 + u),
                     lower = -10, upper = 10, rel.tol = 1e-12)$value
  for (armadillo in c(FALSE, TRUE)) {
    value <- mixed_weibull_example(time = time, event = event, shape = 1.3,
                                   eta = eta, Z = Z, order = 32L,
                                   use_armadillo = armadillo)
    expect_equal(object = value, expected = marginal, tolerance = 1e-10)
  }
  for (adaptive in c(FALSE, TRUE)) {
    value <- mixed_mult_logit_n_weibull_term(
      eta = matrix(data = 0.3), which_category = 1L, time = time, event = event,
      shape = 1.3, eta_weibull = eta, Sigma = matrix(data = 1), Z = Z,
      order = 48L, use_adaptive = adaptive
    )
    expect_equal(object = value, expected = joint, tolerance = 1e-9)
  }
})

test_that("cluster inputs must agree without recycling", {
  check <- function(event, eta, Z) {
    mixed_weibull_example(time = c(1, 2), event = event, shape = 1.3,
                           eta = eta, Z = Z, order = 8L)
  }
  design <- matrix(data = c(0.1, 0.3), nrow = 1L)
  expect_error(object = check(event = TRUE, eta = c(0, 0), Z = design),
               regexp = "per observation")
  expect_error(object = check(event = c(0, 1), eta = 0, Z = design),
               regexp = "per observation")
  expect_error(object = check(event = c(0, 1), eta = c(0, 0), Z = t(x = design)),
               regexp = "per observation")
  expect_error(object = check(event = factor(x = c("0", "0")), eta = c(0, 0), Z = design),
               regexp = "logical or binary")
  expect_error(object = check(event = c(0, 2), eta = c(0, 0), Z = design),
               regexp = "zero or one")
  expect_error(object = check(event = c(NA, TRUE), eta = c(0, 0), Z = design),
               regexp = "nonmissing")
})
