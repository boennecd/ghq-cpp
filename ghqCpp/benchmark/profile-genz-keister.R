# Run from the package root. Pass an output directory as the first argument.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(x = args)) args[[1L]] else tempdir()
dir.create(path = out, recursive = TRUE, showWarnings = FALSE)
source(file = "benchmark/mixed-logit-fixtures.R", local = TRUE)
Rcpp::sourceCpp(file = "benchmark/profile-genz-keister.cpp")
levels <- lapply(X = 1:56, FUN = function(k) {
  rule <- fastGHQuad::gaussHermiteData(n = k)
  if (k %% 2L) rule$x[(k + 1L) %/% 2L] <- 0
  rule
})
rows <- list()
for (case in cases) {
  d <- nrow(x = case$Sigma)
  reference <- if (d == 3L) c(40L, 56L) else c(20L, 26L)
  for (name in c("logit", "probit", "survival", "logit_probit")) {
    data <- profile_integrand(name = name, eta = case$eta, Sigma = case$Sigma,
      categories = case$categories, levels = levels[1:12], coarse = levels[[reference[1L]]],
      fine = levels[[reference[2L]]], orders = c(3L, 5L, 7L, 9L, 12L), repeats = 31L)
    summary <- aggregate(x = data[c("us", "points", "value_error", "gradient_error",
                                     "value_ref_gap", "gradient_ref_gap")],
                         by = data[c("level", "stage")], FUN = median)
    rows[[length(x = rows) + 1L]] <- data.frame(dimension = d, integrand = name, summary)
  }
}
write.csv(x = do.call(what = rbind, args = rows), file = file.path(out, "profile.csv"), row.names = FALSE)

# Compare end-to-end fixed-grid adaptive calls after each sparse grid is prepared.
result <- do.call(what = rbind, args = rows)
png(filename = file.path(out, "accuracy.png"), width = 1450, height = 1450, res = 150)
layout(mat = matrix(data = c(1:8, 9L, 9L), ncol = 2L, byrow = TRUE),
       heights = c(1, 1, 1, 1, 0.18))
par(mar = c(3.6, 4.5, 2, 0.7), mgp = c(2.3, .7, 0))
methods <- c("tensor_full", "ordinary_full", "nested_full")
colors <- c("#176A89", "#A84718", "#53692C")
for (name in c("logit", "probit", "survival", "logit_probit")) {
  for (metric in c("value_error", "gradient_error")) {
    s <- result[result$dimension == 5L & result$integrand == name & result$stage %in% methods, ]
    floor <- max(if (metric == "value_error") s$value_ref_gap else s$gradient_ref_gap,
                 .Machine$double.xmin)
    plot(x = s$us, y = pmax(s[[metric]], floor), type = "n", log = "xy", las = 1,
         main = paste(gsub(pattern = "_", replacement = " × ", x = name),
                      if (metric == "value_error") "· value" else "· gradient"),
         xlab = "Median time (µs)", ylab = "Absolute error")
    for (i in seq_along(along.with = methods)) {
      d <- s[s$stage == methods[i], ]
      lines(x = d$us, y = pmax(d[[metric]], floor), type = "b", pch = 14L + i, col = colors[i])
    }
  }
}
par(mar = rep(x = 0, times = 4L))
plot.new()
legend(x = "center", legend = c("Tensor", "Ordinary Hermite Smolyak", "Genz–Keister Smolyak"),
       pch = 15:17, col = colors, lty = 1, horiz = TRUE, bty = "n")
invisible(dev.off())
