# Run from the directory with the agent's model.R. See the repository's AGENTS.md.
source(file = "model.R")

check_agent <- function() {
  beta <- c(0.15, -0.3, 0.25)
  Sigma <- matrix(data = c(0.32, 0.08, -0.05,
                           0.08, 0.27,  0.04,
                          -0.05, 0.04,  0.21), nrow = 3L)
  lower <- lower.tri(x = Sigma, diag = TRUE)

  # One cluster needs three random effects. The next needs only two.
  full <- list(
    y = c(0, 1.4),
    X1 = rbind(c(1, -0.7, 0), c(1, 0.2, 0.3)),
    X2 = rbind(c(0, 1, 0.4), c(-0.2, 1, 0.7)),
    Z1 = rbind(c(0.4, 0, 0.2), c(0, 0.6, -0.3)),
    Z2 = rbind(c(0.2, 0.4, 0), c(0.3, -0.1, 0.5))
  )
  small <- list(
    y = 0.7, X1 = rbind(c(1, 0.3, -0.1)), X2 = rbind(c(0.2, 1, 0.6)),
    Z1 = rbind(c(0.5, 0.2, -0.1)), Z2 = rbind(c(-0.1, 0.4, 0.5))
  )
  dependent <- small
  dependent$Z2 <- -dependent$Z1
  zero <- small
  zero$y <- 0

  # Direct tensor sum in the original coordinates. Use only the 1D rule
  # from quadLik. Perturb each unique covariance entry symmetrically.
  reference <- function(order, clusters) {
    fixed <- seq_len(length.out = ncol(x = clusters[[1L]]$X1))
    rule <- quadLik::hermite_rule(order = order)
    grid <- function(z) as.matrix(x = expand.grid(z, z, z))
    points <- grid(z = rule$x)
    weights <- apply(X = grid(z = rule$w), MARGIN = 1L, FUN = prod)
    function(par) {
      S <- Sigma
      S[lower] <- par[-fixed]
      S[!lower] <- t(x = S)[!lower]
      u <- points %*% chol(x = S)
      total <- 0
      for (cl in clusters) {
        likelihood <- 1
        for (i in seq_along(along.with = cl$y)) {
          prob <- plogis(q = sum(cl$X1[i, ] * par[fixed]) + u %*% cl$Z1[i, ])
          if (cl$y[i] == 0) {
            likelihood <- likelihood * (1 - prob)
          } else {
            rate <- exp(x = sum(cl$X2[i, ] * par[fixed]) + u %*% cl$Z2[i, ])
            likelihood <- likelihood * prob * dexp(x = cl$y[i], rate = rate)
          }
        }
        total <- total + log(x = sum(weights * likelihood))
      }
      total
    }
  }

  # Differentiate only the scalar reference. The central differences
  # balance O(h^2) truncation against O(machine epsilon / h^2) roundoff.
  derivatives <- function(f, theta) {
    h <- 2e-4
    step <- diag(x = length(x = theta)) * h
    gradient <- function(par) {
      apply(X = step, MARGIN = 2L, FUN = function(d) {
        (f(par = par + d) - f(par = par - d)) / (2 * h)
      })
    }
    H <- apply(X = step, MARGIN = 2L, FUN = function(d) {
      (gradient(par = theta + d) - gradient(par = theta - d)) / (2 * h)
    })
    c(f(par = theta), gradient(par = theta), H)
  }

  check_case <- function(name, clusters, beta) {
    theta <- c(beta, Sigma[lower])
    d <- length(x = theta)
    result <- fit_terms(clusters = clusters, beta = beta, Sigma = Sigma)
    stopifnot(is.numeric(x = result$logLik), length(x = result$logLik) == 1L,
              is.numeric(x = result$gradient), is.null(x = dim(x = result$gradient)),
              length(x = result$gradient) == d, is.numeric(x = result$hessian),
              identical(x = dim(x = result$hessian), y = c(d, d)))
    actual <- c(result$logLik, result$gradient, result$hessian)
    coarse <- derivatives(f = reference(order = 10L, clusters = clusters), theta = theta)
    fine <- derivatives(f = reference(order = 14L, clusters = clusters), theta = theta)
    # These fixtures give order-one values. Require the reference to
    # stabilize well inside the acceptance tolerance for every entry.
    error <- abs(x = actual - fine)
    refinement <- max(abs(x = fine - coarse))
    message(name, " maximum absolute errors")
    print(x = c(logLik = error[1L], gradient = max(error[2L:(1L + d)]),
                hessian = max(error[-seq_len(length.out = 1L + d)]), refinement = refinement))
    stopifnot(refinement < 1e-7, max(error) < 1e-5)
  }

  check_case(name = "full", clusters = list(full), beta = beta)
  check_case(name = "reduced", clusters = list(small), beta = beta)
  check_case(name = "dependent", clusters = list(dependent), beta = beta)
  check_case(name = "combined", clusters = list(full, small, zero), beta = beta)

  # Force the two dimension decisions to differ.
  small$X1 <- small$X1[, 1:2, drop = FALSE]
  small$X2 <- small$X2[, 1:2, drop = FALSE]
  check_case(name = "random only", clusters = list(small), beta = beta[1:2])
  full$X1 <- cbind(full$X1, c(0.5, 0), c(0, -0.3))
  full$X2 <- cbind(full$X2, c(0.1, 0.4), c(-0.2, 0.1))
  check_case(name = "fixed only", clusters = list(full), beta = c(beta, 0.2, -0.1))
}

check_agent()
