test_that("both interfaces integrate Weibull densities and survival probabilities", {
  rule <- fastGHQuad::gaussHermiteData(n = 24L)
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
    for (armadillo in c(FALSE, TRUE)) {
      value <- mixed_weibull_example(time = 0.8, event = event, shape = 1.2,
                                     eta = -0.4, z = z, nodes = rule$x,
                                     weights = rule$w, use_armadillo = armadillo)
      expect_equal(object = value, expected = expected, tolerance = 1e-10)
    }
  }
})

test_that("invalid observations and tensor rules fail before integration", {
  for (armadillo in c(FALSE, TRUE)) {
    check <- function(time, event, shape, weights) {
      mixed_weibull_example(time = time, event = event, shape = shape, eta = 0,
                            z = 1, nodes = 0, weights = weights,
                            use_armadillo = armadillo)
    }
    expect_error(object = check(time = 0, event = TRUE, shape = 1, weights = 1),
                 regexp = "positive finite")
    expect_error(object = check(time = 1, event = TRUE, shape = Inf, weights = 1),
                 regexp = "positive finite")
    expect_error(object = check(time = 1, event = NA, shape = 1, weights = 1),
                 regexp = "nonmissing")
    expect_error(object = check(time = 1, event = TRUE, shape = 1, weights = numeric()),
                 regexp = "one weight per node")
  }
})

test_that("a constant Weibull term factors out of the joint likelihood", {
  rule <- fastGHQuad::gaussHermiteData(n = 20L)
  for (adaptive in c(FALSE, TRUE)) {
    value <- mixed_mult_logit_n_weibull_term(
      eta = matrix(data = 0), which_category = 0L, time = 0.8, event = FALSE,
      shape = 1.2, eta_weibull = 0, Sigma = matrix(data = 1), z = 0,
      weights = rule$w, nodes = rule$x, use_adaptive = adaptive
    )
    # Symmetry gives a marginal logit probability of one half.
    expect_equal(object = value, expected = 0.5 * exp(x = -0.8^1.2),
                 tolerance = 1e-9)
  }
})
