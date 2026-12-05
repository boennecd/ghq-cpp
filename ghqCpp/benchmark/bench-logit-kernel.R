# Run separately against each installed revision, supplying an output directory.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(x = args)) args[[1L]] else tempdir()
dir.create(path = out, recursive = TRUE, showWarnings = FALSE)
source(file = "benchmark/mixed-logit-fixtures.R", local = TRUE)
rows <- list()
values <- list()
for (case in cases) {
  d <- nrow(x = case$Sigma)
  for (k in c(3L, 7L, 10L)) for (adaptive in c(FALSE, TRUE)) for (gradient in c(FALSE, TRUE)) {
    rule <- fastGHQuad::gaussHermiteData(n = k)
    fn <- if (gradient) ghqCpp::mixed_mult_logit_term_grad else ghqCpp::mixed_mult_logit_term
    run <- function() fn(eta = case$eta, Sigma = case$Sigma, which_category = case$categories,
                         weights = rule$w, nodes = rule$x, use_adaptive = adaptive)
    value <- run()
    values[[length(x = values) + 1L]] <- c(attr(x = value, which = "Value"), as.numeric(x = value))
    t <- microbenchmark::microbenchmark(run(), times = 51L)$time / 1e3
    rows[[length(x = rows) + 1L]] <- data.frame(d, k, adaptive, gradient, us = median(x = t))
  }
}
write.csv(x = do.call(what = rbind, args = rows), file = file.path(out, "logit-times.csv"), row.names = FALSE)
saveRDS(object = values, file = file.path(out, "logit-values.rds"))
