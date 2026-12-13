#' quadLik
#'
#' Use the C++ headers to approximate expectations under multivariate normal
#' distributions. Choose a tensor Gauss-Hermite rule or a Genz-Keister sparse
#' grid for fixed or adaptive integration.
#'
#' For help with a custom likelihood, give your coding agent the file at
#' \code{system.file("AGENTS.md", package = "quadLik")}. It explains how to
#' reduce the integration dimension and check the gradient and Hessian.
#'
#' @seealso \code{vignette(topic = "quadLik", package = "quadLik")}
#' @useDynLib quadLik, .registration = TRUE
#' @importFrom Rcpp sourceCpp
"_PACKAGE"
