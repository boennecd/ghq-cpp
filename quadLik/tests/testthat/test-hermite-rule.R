test_that(desc = "hermite_rule returns named node and weight vectors", code = {
  rule <- hermite_rule(order = 2L)
  expect_named(object = rule, expected = c("x", "w"))
  expect_equal(object = rule$x, expected = c(-1, 1))
  expect_equal(object = rule$w, expected = c(0.5, 0.5))
})

test_that(desc = "orders are positive integer scalars", code = {
  for (invalid in list(0, -1, 1.5, NA_integer_, Inf, TRUE, "2", c(1, 2),
                       array(data = 2, dim = c(1L, 1L, 1L)))) {
    expect_error(object = hermite_rule(order = invalid), regexp = "positive integer")
  }
})

test_that(desc = "R integration functions require order as the rule input", code = {
  for (fn in list(expected_survival_term, mixed_mult_logit_term,
                  mixed_mult_logit_term_grad, mixed_mult_logit_n_weibull_term,
                  mixed_weibull_example, mixed_weibull_example_grad)) {
    args <- formals(fun = fn)
    expect_identical(object = args["order"], expected = alist(order = ))
    expect_false(object = any(c("nodes", "weights") %in% names(x = args)))
  }
})
