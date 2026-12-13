source(file = "benchmark/poisson-fixture.R", local = TRUE)

profile_poisson_case <- function() {
  fixture <- poisson_fixture()
  wrapper <- '
// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame profile_poisson(arma::vec beta, arma::vec y, arma::mat X,
                                arma::mat Z, arma::mat Sigma,
                                int coarse, int fine,
                                Rcpp::IntegerVector orders, int repeats) {
  poisson_cluster cluster(beta, y, X, Z, false);
  quadLik::gaussian::rescale_problem<> problem(Sigma, cluster);
  return quadrature_benchmark::profile(problem, coarse, fine, orders, repeats);
}'
  header <- normalizePath(path = "benchmark/profile-engine.h")
  Rcpp::sourceCpp(code = paste(fixture$model, sprintf('#include "%s"', header), wrapper, sep = "\n"), env = environment())
  data <- profile_poisson(beta = fixture$beta, y = fixture$y, X = fixture$X,
    Z = fixture$Z, Sigma = fixture$Sigma,
    coarse = 64L, fine = 80L,
    orders = seq_len(length.out = 16L), repeats = 101L)
  stats <- aggregate(x = data[c("us", "points", "value_error", "value_ref_gap")],
                     by = data[c("level", "stage")], FUN = median)
  stats$ns_per_point <- 1000 * stats$us / stats$points
  stats
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  out <- if (length(x = args)) args[[1L]] else "benchmark/results"
  dir.create(path = out, recursive = TRUE, showWarnings = FALSE)
  write.csv(x = profile_poisson_case(), file = file.path(out, "poisson.csv"), row.names = FALSE)
}
