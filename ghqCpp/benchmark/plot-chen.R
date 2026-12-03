plot_chen <- function(results, baseline, out) {
  png(filename = file.path(out, "accuracy.png"), width = 1450, height = 1750, res = 150)
  on.exit(dev.off())
  layout(mat = matrix(data = c(1:10, 11L, 11L), ncol = 2L, byrow = TRUE),
         heights = c(1, 1, 1, 1, 1, 0.26))
  par(mar = c(3.6, 4.5, 2, 0.7), mgp = c(2.3, .7, 0))
  methods <- c("Tensor", "Prepared GK", "Cold GK", "Chen (value)", "Chen (joint)")
  colors <- c("#176A89", "#53692C", "#86753B", "#A84718", "#684481")
  for (name in c("logit", "probit", "survival", "logit_probit", "poisson")) {
    d <- if (name == "poisson") 3L else 5L
    modes <- if (name == "poisson") c(1L, 0L) else c(1L, 1L)
    for (panel in 1:2) {
      adaptive <- modes[panel] == 1L
      metric <- if (panel == 2L && name != "poisson") "gradient_error" else "value_error"
      stages <- if (adaptive) c("tensor_full", "nested_full", "nested_cold") else c("tensor_fixed", "nested_fixed")
      b <- subset(x = baseline, subset = dimension == d & integrand == name & stage %in% stages)
      a <- results[results$dimension == d & results$integrand == name & results$adaptive == modes[panel], ]
      b$method <- methods[match(x = b$stage, table = stages)]
      a$method <- methods[4L + a$joint]
      columns <- c("method", "us", metric)
      both <- rbind(b[columns], a[columns])
      floor <- max(if (metric == "gradient_error") b$gradient_ref_gap else b$value_ref_gap, .Machine$double.xmin)
      error <- pmax(both[[metric]], floor)
      plot(x = both$us, y = error, type = "n", log = "xy", las = 1,
           xlab = "Median time (µs)", ylab = "Absolute error",
           main = paste(gsub(pattern = "_", replacement = " × ", x = name),
                        if (adaptive) "adaptive" else "fixed", sub("_error", "", metric)))
      for (i in seq_along(along.with = methods)) {
        ix <- which(both$method == methods[i])
        if (length(x = ix)) lines(x = both$us[ix], y = error[ix], type = "b", pch = 14L+i, col = colors[i])
      }
    }
  }
  par(mar = rep(x = 0, times = 4L))
  plot.new()
  legend(x = "center", legend = methods, pch = 15:19, col = colors, lty = 1, horiz = TRUE, bty = "n")
}
