# Run from the package root after installation. Set BLAS and OMP threads to 1.
# Optional argument: output directory for the data, plot and session details.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(x = args)) args[[1L]] else tempdir()
dir.create(path = out, recursive = TRUE, showWarnings = FALSE)
Rcpp::sourceCpp(file = "benchmark/mixed-logit-rules.cpp")
set.seed(seed = 876L)
levels <- lapply(X = seq_len(length.out = 64L), FUN = function(i) {
  rule <- fastGHQuad::gaussHermiteData(n = i)
  # Enforce the known center of odd Hermite rules for distinct-point counts.
  if (i %% 2L) rule$x[(i + 1L) %/% 2L] <- 0
  rule
})
eta <- matrix(data = c(-0.231792563572526, 0.539682839997113, -0.00460151582956314, 0.435237016528845, 0.983812189660966, -0.239929641131312, 0.554890442639589, 0.869410462211818, -0.575714957434684, 0.303347532171756, -0.748889808077365, -0.465558662544936), nrow = 3)
Sigma <- matrix(data = c(1.07173376588632, 0.760530258851724, -0.920427236518008, 0.760530258851724, 3.4214999078618, -1.56325086522103, -0.920427236518008, -1.56325086522103, 2.44510218991128), nrow = 3)
which_cat <- 1:4 - 1L
fixture <- list(eta = eta, Sigma = Sigma, categories = which_cat)
# Add two weak random effects to the same four observed outcomes.
wide <- list(eta = rbind(eta, -1.5, -2), Sigma = diag(x = c(1, 1, 1, .2, .15)),
             categories = which_cat)
wide$Sigma[1:3, 1:3] <- Sigma
cases <- list(original = fixture, five_dimensional = wide)
integrate <- function(case, rule, adaptive, gradient) {
  benchmark_logit(eta = case$eta, Sigma = case$Sigma, categories = case$categories,
                  rule = rule, adaptive = adaptive, gradient = gradient)
}
run_case <- function(name) {
  case <- cases[[name]]
  d <- nrow(x = case$Sigma)
  ref_orders <- if (d == 3L) c(40L, 56L) else c(20L, 26L)
  reference <- integrate(case = case, rule = levels[[ref_orders[2L]]],
                         adaptive = TRUE, gradient = TRUE)
  coarse <- integrate(case = case, rule = levels[[ref_orders[1L]]],
                      adaptive = TRUE, gradient = TRUE)
  tensor <- if (d == 3L) c(2:12, 14L, 18L, 24L) else 2:12
  sparse <- if (d == 3L) c(2:12, 14L, 16L) else 2:12
  settings <- rbind(data.frame(grid = "tensor", order = tensor),
                    data.frame(grid = "Smolyak", order = sparse))
  settings <- merge(x = settings, y = expand.grid(adaptive = c(FALSE, TRUE),
                                                   gradient = c(FALSE, TRUE)))
  counts <- lapply(X = sparse, FUN = function(k) {
    count_grid(rule = levels[seq_len(length.out = k)], dimension = d)
  })
  rows <- lapply(X = sample.int(n = nrow(x = settings)), FUN = function(i) {
    p <- settings[i, ]
    k <- p$order
    rule <- if (p$grid == "tensor") levels[[k]] else levels[seq_len(length.out = k)]
    count <- if (p$grid == "tensor") rep(x = k^d, times = 2L) else counts[[match(x = k, table = sparse)]]
    calc <- function() integrate(case = case, rule = rule, adaptive = p$adaptive,
                                 gradient = p$gradient)
    value <- calc()
    idx <- if (p$gradient) seq_along(along.with = reference)[-1L] else 1L
    error <- max(abs(x = value[idx] - reference[idx]))
    resolution <- max(abs(x = reference[idx] - coarse[idx]),
                      .Machine$double.eps * max(abs(x = reference[idx])))
    timing <- microbenchmark::microbenchmark(calc(), times = 51L)$time / 1e3
    data.frame(case = name, p, evaluations = unname(obj = count[1L]),
               distinct = unname(obj = count[2L]), us = median(x = timing),
               p25 = quantile(x = timing, probs = .25, names = FALSE),
               p75 = quantile(x = timing, probs = .75, names = FALSE),
               error = error, resolution = resolution, positive = value[1L] > 0)
  })
  do.call(what = rbind, args = rows)
}
results <- do.call(what = rbind, args = lapply(X = names(x = cases), FUN = run_case))
write.csv(x = results, file = file.path(out, "mixed-logit.csv"), row.names = FALSE)
capture.output(sessionInfo(), file = file.path(out, "session.txt"))
pdf(file = file.path(out, "mixed-logit.pdf"), width = 10, height = 7)
layout(mat = matrix(data = c(1L, 2L, 3L, 4L, 5L, 5L), ncol = 2L, byrow = TRUE),
       heights = c(1, 1, .14))
par(mar = c(4, 4.5, 2.5, 1))
for (name in names(x = cases)) for (grad in c(FALSE, TRUE)) {
  sel <- results[results$case == name & results$gradient == grad, ]
  plot(x = sel$us, y = pmax(sel$error, sel$resolution), type = "n", log = "xy",
       xlab = "Median runtime (microseconds)", ylab = "Absolute error",
       main = paste(if (name == "original") "Three effects," else "Five effects,",
                    if (grad) "gradient (max norm)" else "likelihood"))
  abline(h = sel$resolution[1L], lty = 3L, col = "grey50")
  for (grid in c("tensor", "Smolyak")) for (adapt in c(FALSE, TRUE)) {
    s <- sel[sel$grid == grid & sel$adaptive == adapt, ]
    s <- s[order(s$order), ]
    lines(x = s$us, y = pmax(s$error, s$resolution), type = "b", pch = if (adapt) 17L else 1L,
          lty = if (adapt) 1L else 2L, col = if (grid == "tensor") "#176A89" else "#B95D29")
  }
}
par(mar = rep(x = 0, times = 4L))
plot.new()
legend(x = "center", bty = "n", horiz = TRUE,
       legend = c("Fixed tensor", "Adaptive tensor", "Fixed Smolyak", "Adaptive Smolyak"),
       col = rep(x = c("#176A89", "#B95D29"), each = 2L),
       lty = c(2, 1), pch = c(1, 17))
invisible(dev.off())

# Measure preparation separately from repeated adaptive gradient calls.
prepared <- lapply(X = names(x = cases), FUN = function(name) {
  case <- cases[[name]]
  orders <- if (name == "original") c(6L, 10L) else c(3L, 6L, 8L)
  do.call(what = rbind, args = lapply(X = orders, FUN = function(k) {
    times <- benchmark_prepared(eta = case$eta, Sigma = case$Sigma, categories = case$categories,
                                levels = levels[seq_len(length.out = k)], repeats = 101L)
    summary <- apply(X = times[, 1:3], MARGIN = 2L, FUN = median)
    data.frame(case = name, level = k, as.list(x = summary), max_diff = max(times[, 4L]))
  }))
})
write.csv(x = do.call(what = rbind, args = prepared), file = file.path(out, "prepared.csv"),
          row.names = FALSE)
