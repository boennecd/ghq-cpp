source(file = "benchmark/poisson-fixture.R", local = TRUE)

profile_poisson_case <- function() {
  fixture <- poisson_fixture()
  wrapper <- '
// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame profile_poisson(arma::vec y, arma::vec eta, arma::mat Z, arma::mat Sigma,
                                Rcpp::List levels, Rcpp::List coarse, Rcpp::List fine,
                                Rcpp::IntegerVector orders, int repeats) {
  poisson_cluster cluster(y, eta, Z);
  quadLik::gaussian::rescale_problem<> problem(Sigma, cluster);
  std::vector<quadLik::gaussian::hermite_rule_view> rules;
  for(SEXP entry : levels) rules.push_back(quadrature_benchmark::view(Rcpp::List(entry)));
  return quadrature_benchmark::profile(problem, rules, quadrature_benchmark::view(coarse), quadrature_benchmark::view(fine), orders, repeats);
}'
  header <- normalizePath(path = "benchmark/profile-engine.h")
  Rcpp::sourceCpp(code = paste(fixture$model, sprintf('#include "%s"', header), wrapper, sep = "\n"), env = environment())
  rules <- lapply(X = seq_len(length.out = 16L), FUN = fastGHQuad::gaussHermiteData)
  data <- profile_poisson(y = fixture$y, eta = fixture$eta, Z = fixture$Z, Sigma = fixture$Sigma, levels = rules,
    coarse = fastGHQuad::gaussHermiteData(n = 64L), fine = fastGHQuad::gaussHermiteData(n = 80L),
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
