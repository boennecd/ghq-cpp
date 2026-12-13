test_that(desc = "both probit interfaces integrate the analytic normal probability", code = {
  z <- c(0.35, -0.5)
  expected <- pnorm(q = -0.4 / sqrt(x = 1.2^2 + sum(z^2)))
  for (armadillo in c(FALSE, TRUE)) {
    value <- mixed_probit_example(s = 1.2, eta = -0.4, z = z, order = 12L,
                                  use_armadillo = armadillo)
    expect_equal(object = value, expected = expected, tolerance = 1e-11)
  }
})

test_that(desc = "both probit interfaces reject an invalid scale or order", code = {
  for (armadillo in c(FALSE, TRUE)) {
    integrate <- function(s, order) {
      mixed_probit_example(s = s, eta = 0, z = 1, order = order,
                           use_armadillo = armadillo)
    }
    expect_error(object = integrate(s = 0, order = 1L), regexp = "positive scale")
    expect_error(object = integrate(s = 1, order = 1.5), regexp = "positive integer")
  }
})
