test_that(desc = "hermite_rule returns named node and weight vectors", code = {
  rule <- hermite_rule(order = 2L)
  expect_named(object = rule, expected = c("x", "w"))
  expect_equal(object = rule$x, expected = c(-1, 1) / sqrt(x = 2))
  expect_equal(object = rule$w, expected = rep(x = sqrt(x = pi) / 2, times = 2L))
})

test_that(desc = "both probit interfaces accept a cached order", code = {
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
