# Extend the parent survival baseline through the last supported sparse level.
survival_baseline <- function(case) {
  Rcpp::sourceCpp(file = "benchmark/profile-genz-keister.cpp", env = environment())
  rules <- lapply(X = seq_len(length.out = 26L), FUN = fastGHQuad::gaussHermiteData)
  raw <- profile_integrand(name = "survival", eta = case$eta, Sigma = case$Sigma,
    categories = case$categories, levels = rules[1:16], coarse = rules[[20L]],
    fine = rules[[26L]], orders = 13:16, repeats = 7L)
  summary <- aggregate(x = raw[c("us", "points", "value_error", "gradient_error",
                                 "value_ref_gap", "gradient_ref_gap")],
                       by = raw[c("level", "stage")], FUN = median)
  data.frame(dimension = 5L, integrand = "survival", summary)
}
