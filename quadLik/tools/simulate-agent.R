# Optional study. Run beside the agent's model.R. See the repository AGENTS.md.
source(file = "model.R")

truth <- c(log_odds = 0.35, log_rate = -0.2, variance_1 = 0.5,
           covariance = 0.16, variance_2 = 0.35)

covariance_matrix <- function(theta) {
  matrix(data = theta[c(3L, 4L, 4L, 5L)], nrow = 2L)
}

simulate_clusters <- function(seed) {
  set.seed(seed = seed)
  n <- 600L
  m <- 6L
  u <- matrix(data = rnorm(n = 2L * n), nrow = n) %*%
    chol(x = covariance_matrix(theta = truth))
  x1 <- cbind(rep(x = 1, times = m), rep(x = 0, times = m))
  x2 <- x1[, 2:1]
  lapply(X = seq_len(length.out = n), FUN = function(i) {
    positive <- rbinom(n = m, size = 1, prob = plogis(q = truth[1] + u[i, 1]))
    y <- positive * rexp(n = m, rate = exp(x = truth[2] + u[i, 2]))
    list(y = y, X1 = x1, X2 = x2, Z1 = x1, Z2 = x2)
  })
}

fit_sample <- function(seed) {
  clusters <- simulate_clusters(seed = seed)
  evaluate <- function(theta, order) {
    fit_terms(clusters = clusters, beta = unname(obj = theta[1:2]),
              Sigma = covariance_matrix(theta = theta), order = order)
  }
  newton_step <- function(fit) solve(a = -fit$hessian, b = fit$gradient)

  theta <- truth
  order <- 15L
  fit <- evaluate(theta = theta, order = order)
  for (iteration in 1:15) {
    step <- newton_step(fit = fit)
    size <- max(abs(x = step))
    # Refine before testing convergence. The coarse rule can change the score
    # enough to mask small Newton steps.
    if (size < 1e-3 && order == 15L) {
      order <- 29L
      fit <- evaluate(theta = theta, order = order)
      next
    }
    if (size < 1e-6) {
      chol(x = -fit$hessian)
      finer <- evaluate(theta = theta, order = 35L)
      return(c(theta, refinement = max(abs(x = newton_step(fit = finer)))))
    }

    # Keep the covariance positive definite. Near the optimum the likelihood
    # increase can be smaller than the quadrature error.
    accepted <- FALSE
    for (halvings in 0:14) {
      candidate <- theta + step / 2^halvings
      S <- covariance_matrix(theta = candidate)
      if (S[1, 1] <= 0 || det(x = S) <= 0) next
      trial <- evaluate(theta = candidate, order = order)
      if (size < 1e-3 || trial$logLik > fit$logLik) {
        theta <- candidate
        fit <- trial
        accepted <- TRUE
        break
      }
    }
    if (!accepted) stop("Line search failed")
  }
  stop("Newton iterations did not converge")
}

seeds <- 101:140
results <- vapply(X = seeds, FUN = function(seed) {
  tryCatch(expr = fit_sample(seed = seed), error = function(e) {
    message("Seed ", seed, " failed with ", conditionMessage(c = e))
    rep(x = NA_real_, times = 6L)
  })
}, FUN.VALUE = c(truth, refinement = 0))

ok <- colSums(x = !is.finite(x = results)) == 0
message(sum(ok), " of ", length(x = seeds), " fits converged")
if (!all(ok)) stop("Investigate failed fits before interpreting bias")

estimates <- results[names(x = truth), ]
average <- rowMeans(x = estimates)
print(x = data.frame(truth, average, bias = average - truth,
                     mcse = apply(X = estimates, MARGIN = 1L, FUN = sd) /
                       sqrt(x = length(x = seeds))))
message("Largest absolute Newton step at order 35 was ",
        max(results["refinement", ]))
