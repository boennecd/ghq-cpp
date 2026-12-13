# Run from the package root. Pass an output directory as the first argument.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(x = args)) args[[1L]] else "benchmark/results"
dir.create(path = out, recursive = TRUE, showWarnings = FALSE)
source(file = "benchmark/mixed-logit-fixtures.R", local = TRUE)
Rcpp::sourceCpp(file = "benchmark/profile-genz-keister.cpp")
rows <- list()
for (case in cases) {
  d <- nrow(x = case$Sigma)
  reference <- if (d == 3L) c(40L, 56L) else c(20L, 26L)
  for (name in c("logit", "weibull", "survival", "logit_weibull")) {
    data <- profile_integrand(name = name, eta = case$eta, Sigma = case$Sigma,
      categories = case$categories, coarse = reference[1L],
      fine = reference[2L], orders = seq_len(length.out = 12L), repeats = 31L)
    summary <- aggregate(x = data[c("us", "points", "value_error", "gradient_error",
                                     "value_ref_gap", "gradient_ref_gap")],
                         by = data[c("level", "stage")], FUN = median)
    rows[[length(x = rows) + 1L]] <- data.frame(dimension = d, integrand = name, summary)
  }
}
source(file = "benchmark/profile-poisson.R", local = TRUE)
poisson <- profile_poisson_case()
write.csv(x = poisson, file = file.path(out, "poisson.csv"), row.names = FALSE)
poisson$ns_per_point <- NULL
poisson$gradient_error <- poisson$gradient_ref_gap <- NA_real_
rows[[length(x = rows) + 1L]] <- data.frame(dimension = 3L, integrand = "poisson", poisson)
result <- do.call(what = rbind, args = rows)
write.csv(x = result, file = file.path(out, "profile.csv"), row.names = FALSE)
source(file = "benchmark/plot-quadrature.R", local = TRUE)
plot_quadrature(result = result, out = out)
