test_that("both probit interfaces integrate the analytic normal probability", {
  rule <- fastGHQuad::gaussHermiteData(n = 12L)
  z <- c(0.35, -0.5)
  expected <- pnorm(q = -0.4 / sqrt(x = 1.2^2 + sum(z^2)))
  for (armadillo in c(FALSE, TRUE)) {
    value <- mixed_probit_example(s = 1.2, eta = -0.4, z = z, nodes = rule$x,
                                  weights = rule$w, use_armadillo = armadillo)
    expect_equal(object = value, expected = expected, tolerance = 1e-11)
  }
})

test_that("both probit interfaces reject an invalid scale or tensor rule", {
  for (armadillo in c(FALSE, TRUE)) {
    integrate <- function(s, weights) {
      mixed_probit_example(s = s, eta = 0, z = 1, nodes = 0, weights = weights,
                           use_armadillo = armadillo)
    }
    expect_error(integrate(s = 0, weights = 1), "positive scale")
    expect_error(integrate(s = 1, weights = numeric()), "one weight per node")
  }
})
