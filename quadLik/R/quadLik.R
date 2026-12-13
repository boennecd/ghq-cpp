#' quadLik
#'
#' Use the C++ headers to approximate expectations under multivariate normal
#' distributions. Choose a tensor Gauss-Hermite rule or a Genz-Keister sparse
#' grid for fixed or adaptive integration.
#'
#' @seealso \code{vignette(topic = "quadLik", package = "quadLik")}
#' @useDynLib quadLik, .registration = TRUE
#' @importFrom Rcpp sourceCpp
"_PACKAGE"
