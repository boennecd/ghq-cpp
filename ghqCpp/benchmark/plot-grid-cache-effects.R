# Plot adaptive integrated-call timings. Pass the study's comparison CSV and a PNG path.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) == 2L)
data <- read.csv(file = args[[1L]])
png(filename = args[[2L]], width = 1650, height = 1150, res = 150)
par(mfrow = c(3, 2), mar = c(3.5, 6, 2, 1.8), mgp = c(2.2, .7, 0), las = 1)
methods <- c("tensor_full", "nested_full", "cached_full", "nested_cold", "cached_full_miss")
colors <- c("#176A89", "#53692C", "#684481", "#AE6A25", "#AF3D43")
for (name in c("logit", "probit", "survival", "logit_probit", "poisson")) {
  poisson <- name == "poisson"
  d <- if (poisson) 3L else 5L
  group <- data[data$dimension == d & data$integrand == name & data$stage %in% methods, ]
  error <- if (poisson) group$value_error else group$gradient_error
  gap <- if (poisson) group$value_ref_gap else group$gradient_ref_gap
  error <- pmax(error, gap, .Machine$double.xmin)
  plot(x = group$after_median_us, y = error, type = "n", log = "xy",
       xlab = "Median time (µs)", ylab = "",
       main = paste(gsub(pattern = "_", replacement = " × ", x = name), paste0("(", d, "D)")))
  mtext(text = if (poisson) "Likelihood error" else "Max gradient error", side = 2L, line = 4.5, las = 0L)
  for (i in seq_along(along.with = methods)) {
    ix <- which(group$stage == methods[i])
    ix <- ix[order(group$level[ix])]
    lines(x = group$after_median_us[ix], y = error[ix], type = "b", pch = 14L + i, col = colors[i])
  }
}
plot.new()
legend(x = "center", legend = c("Tensor", "Explicit GK reuse", "Cache hit", "Uncached build", "Cache miss"),
       lty = 1, col = colors, pch = 15:19, bty = "n")
invisible(dev.off())
