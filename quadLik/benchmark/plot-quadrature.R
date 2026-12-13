plot_quadrature <- function(result, out) {
  png(filename = file.path(out, "accuracy.png"), width = 1450, height = 1750, res = 150)
  layout(mat = matrix(data = c(1:10, 11L, 11L), ncol = 2L, byrow = TRUE),
         heights = c(1, 1, 1, 1, 1, 0.18))
  par(mar = c(3.6, 4.5, 2, 0.7), mgp = c(2.3, .7, 0))
  colors <- c("#176A89", "#53692C")
  for (name in c("logit", "weibull", "survival", "logit_weibull", "poisson")) {
    poisson <- name == "poisson"
    panels <- if (poisson) c("value", "value including grid build") else c("value", "gradient")
    for (panel in panels) {
      metric <- if (panel == "gradient") "gradient_error" else "value_error"
      methods <- c("tensor_full", if (panel == "value including grid build") "nested_cold" else "nested_full")
      dimension <- if (poisson) 3L else 5L
      s <- result[result$dimension == dimension & result$integrand == name & result$stage %in% methods, ]
      floor <- max(if (metric == "value_error") s$value_ref_gap else s$gradient_ref_gap,
                   .Machine$double.xmin)
      plot(x = s$us, y = pmax(s[[metric]], floor), type = "n", log = "xy", las = 1,
           main = paste(gsub(pattern = "_", replacement = " × ", x = name),
                        paste("·", panel)),
           xlab = "Median time (µs)", ylab = "Absolute error")
      for (i in seq_along(along.with = methods)) {
        d <- s[s$stage == methods[i], ]
        lines(x = d$us, y = pmax(d[[metric]], floor), type = "b", pch = 14L + i, col = colors[i])
      }
    }
  }
  par(mar = rep(x = 0, times = 4L))
  plot.new()
  legend(x = "center", legend = c("Tensor", "Genz–Keister Smolyak"),
         pch = 15:16, col = colors, lty = 1, horiz = TRUE, bty = "n")
  invisible(dev.off())
}
