# From the package root, pass the output directory as the first argument.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(x = args)) args[[1L]] else tempdir()
dir.create(path = out, recursive = TRUE, showWarnings = FALSE)
source(file = "benchmark/mixed-logit-fixtures.R", local = TRUE)
Rcpp::sourceCpp(file = "benchmark/chen.cpp")
stopifnot(check_chen())
budgets <- c(1L, 16L, 64L, 256L, 1024L, 4096L, 16384L, 32768L)
rows <- list()
for (case in cases) {
  d <- nrow(x = case$Sigma)
  coarse <- fastGHQuad::gaussHermiteData(n = if (d == 3L) 40L else 20L)
  fine <- fastGHQuad::gaussHermiteData(n = if (d == 3L) 56L else 26L)
  for (model in c("survival", "probit", "logit", "logit_probit")) {
    caps <- if (d == 5L && model == "survival") c(budgets, 65536L, 131072L) else budgets
    results <- chen_benchmark(name = model, eta = case$eta, Sigma = case$Sigma,
      categories = case$categories, coarse_x = coarse$x, coarse_w = coarse$w,
      fine_x = fine$x, fine_w = fine$w, budgets = caps,
      repeats = 7L)
    summary <- aggregate(x = results[4:10], by = results[1:3], FUN = median)
    rows[[length(x = rows) + 1L]] <- data.frame(dimension = d, integrand = model, summary)
  }
}
source(file = "benchmark/poisson-fixture.R", local = TRUE)
fixture <- poisson_fixture()
wrapper <- '
// [[Rcpp::export(rng = false)]]
Rcpp::DataFrame chen_poisson(arma::vec y, arma::vec eta, arma::mat Z, arma::mat Sigma,
                             arma::vec coarse_x, arma::vec coarse_w, arma::vec fine_x,
                             arma::vec fine_w, Rcpp::IntegerVector budgets, int repeats) {
  poisson_cluster cluster(y, eta, Z);
  ghqCpp::rescale_problem<> model(Sigma, cluster);
  return chen::benchmark(model, coarse_x, coarse_w, fine_x, fine_w, budgets, repeats);
}'
header <- normalizePath(path = "benchmark/chen-benchmark.h")
Rcpp::sourceCpp(code = paste(fixture$model, sprintf('#include "%s"', header), wrapper, sep = "\n"))
coarse <- fastGHQuad::gaussHermiteData(n = 64L)
fine <- fastGHQuad::gaussHermiteData(n = 80L)
data <- chen_poisson(y = fixture$y, eta = fixture$eta, Z = fixture$Z, Sigma = fixture$Sigma,
  coarse_x = coarse$x, coarse_w = coarse$w, fine_x = fine$x, fine_w = fine$w,
  budgets = budgets, repeats = 7L)
rows[[length(x = rows) + 1L]] <- data.frame(dimension = 3L, integrand = "poisson",
  aggregate(x = data[4:10], by = data[1:3], FUN = median))
write.csv(x = do.call(what = rbind, args = rows), file = file.path(out, "chen.csv"), row.names = FALSE)
source(file = "benchmark/chen-survival-baseline.R", local = TRUE)
extra <- survival_baseline(case = wide)
write.csv(x = extra, file = file.path(out, "survival-baseline.csv"), row.names = FALSE)
source(file = "benchmark/plot-chen.R", local = TRUE)
plot_chen(results = do.call(what = rbind, args = rows),
          baseline = rbind(read.csv(file = "benchmark/genz-keister-results/profile.csv"), extra), out = out)
