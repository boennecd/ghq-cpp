# Summarize a completed sweep. Run from the package root.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[[1L]] else "benchmark/results"
target <- if (length(args) >= 2L) as.numeric(args[[2L]]) else 1e-7
stopifnot(is.finite(target), target > 0)
data <- read.csv(file.path(out, "profile.csv"))
stages <- c("tensor_full", "nested_full", "nested_cold", "cached_full", "cached_full_miss")
data <- subset(data, stage %in% stages)
poisson <- data$integrand == "poisson"
data$error <- ifelse(poisson, data$value_error, data$gradient_error)
data$ref_gap <- ifelse(poisson, data$value_ref_gap, data$gradient_ref_gap)
groups <- split(data, data[c("dimension", "integrand", "stage")], drop = TRUE)
best <- lapply(groups, function(group) {
  eligible <- which(group$error <= target & group$ref_gap < target)
  row <- group[1L, c("dimension", "integrand", "stage", "level", "points", "us", "error", "ref_gap")]
  if (length(eligible)) {
    row <- group[eligible[which.min(group$us[eligible])], names(row)]
  } else {
    row[c("level", "points", "us", "error")] <- NA
  }
  row
})
best <- do.call(rbind, best)
best$target <- target
write.csv(best, file.path(out, "matched-accuracy.csv"), row.names = FALSE)
