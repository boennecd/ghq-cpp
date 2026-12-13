test_that(desc = "Hermite rules integrate even moments across the table boundary", code = {
  for (n in c(1:65, 80L, 128L, 256L)) {
    r <- hermite_rule(order = n)
    expect_identical(object = r$x, expected = -rev(x = r$x))
    expect_identical(object = r$w, expected = rev(x = r$w))
    expect_true(object = all(diff(x = r$x) > 0) && all(r$w > 0))
    # Integral of x^(2k) exp(-x^2) is Gamma(k + 1/2).
    # Log scaling also tests tail weights for large k without overflow.
    for (k in unique(x = c(0L, n %/% 2L, n - 1L))) {
      ratio <- if (k == 0L) sum(r$w) / sqrt(x = pi) else
        sum(exp(x = log(x = r$w) + 2 * k * log(x = abs(x = r$x)) -
                  lgamma(x = k + 0.5)))
      expect_equal(object = ratio, expected = 1, tolerance = 2e-12)
    }
  }
})

test_that(desc = "one-dimensional Gaussian integral converges with order", code = {
  orders <- c(1L, 2L, 4L, 8L, 16L, 32L, 64L, 65L, 96L)
  errors <- vapply(X = orders, FUN.VALUE = 0., FUN = function(n) {
    r <- hermite_rule(order = n)
    abs(x = sum(r$w * exp(x = -r$x^2)) - sqrt(x = pi / 2))
  })
  expect_true(object = all(diff(x = errors) <= 8 * .Machine$double.eps))
  expect_lt(object = tail(x = errors, n = 1L), expected = 1e-14)
  for (armadillo in c(FALSE, TRUE)) {
    p <- mixed_probit_example(s = 1, eta = 0.5, z = 2, order = 65L,
                              use_armadillo = armadillo)
    expect_equal(object = p, expected = pnorm(q = 0.5 / sqrt(x = 5)), tolerance = 1e-12)
  }
})

test_that(desc = "orders are positive integer scalars", code = {
  for (invalid in list(0, -1, 1.5, NA_integer_, Inf, TRUE, "2", c(1, 2))) {
    expect_error(object = hermite_rule(order = invalid), regexp = "positive integer")
  }
})

test_that(desc = "R integration functions require order as the rule input", code = {
  for (fn in list(expected_survival_term, mixed_mult_logit_term,
                  mixed_mult_logit_term_grad, mixed_mult_logit_n_probit_term,
                  mixed_probit_example)) {
    args <- formals(fun = fn)
    expect_identical(object = args["order"], expected = alist(order = ))
    expect_false(object = any(c("nodes", "weights") %in% names(x = args)))
  }
})
