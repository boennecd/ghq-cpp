#' Compute the negative log-likelihood and its derivatives
#'
#' Transform the result of one integration for use with \code{stats::nlminb()}.
#' For independent clusters, transform each result first. Then sum the values,
#' gradients and Hessians separately.
#'
#' @param likelihood A finite numeric vector. The first entry must be a
#'   positive likelihood. Optionally append its gradient, then its full
#'   Hessian in column-major order. Use derivatives of the likelihood
#'   before taking the logarithm.
#' @param npar The number of model parameters. Use \code{length(x = beta)}.
#'   The same vector length can represent different derivative orders.
#' @return A list with the negative log-likelihood \code{value}, its
#'   \code{gradient} vector and its \code{hessian} matrix. A derivative
#'   is \code{NULL} if the input omits it.
#' @examples
#' # For L(beta) = exp(-beta^2 / 2), evaluate at beta = 1.
#' L <- exp(x = -0.5)
#' negative_log_likelihood(likelihood = c(L, -L, 0), npar = 1L)
#' @export
negative_log_likelihood <- function(likelihood, npar) {
  if (!is.numeric(x = npar) || length(x = npar) != 1L || !is.finite(x = npar) ||
      npar < 1 || npar != floor(x = npar)) {
    stop("npar must be a positive integer")
  }
  n <- length(x = likelihood)
  if (!is.numeric(x = likelihood) || !is.null(x = dim(x = likelihood)) ||
      !all(is.finite(x = likelihood))) {
    stop("likelihood must be a finite numeric vector")
  }
  if (n != 1 && n != 1 + npar && n != 1 + npar + npar^2) {
    stop("Expected 1, 1 + npar or 1 + npar + npar^2 likelihood entries")
  }
  L <- likelihood[[1L]]
  if (L <= 0) {
    stop("The likelihood must be positive")
  }

  gradient <- hessian <- NULL
  if (n > 1) {
    gradient <- -likelihood[1 + seq_len(length.out = npar)] / L
    if (n > 1 + npar) {
      H <- matrix(data = likelihood[(2 + npar):n], nrow = npar)
      hessian <- tcrossprod(x = gradient) - H / L
    }
  }
  list(value = -log(x = L), gradient = gradient, hessian = hessian)
}
