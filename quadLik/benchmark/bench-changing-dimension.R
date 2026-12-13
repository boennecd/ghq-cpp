# A fixed level and a request stream that revisits both fixture dimensions.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(x = args)) args[[1L]] else "benchmark/results"
dir.create(path = out, recursive = TRUE, showWarnings = FALSE)
source(file = "benchmark/mixed-logit-fixtures.R", local = TRUE)
Rcpp::sourceCpp(file = "benchmark/bench-changing-dimension.cpp")
sequence <- rep(x = c(1L, 2L, 1L, 1L, 2L, 2L), times = 4L)
rows <- list()
for (level in c(7L, 12L)) for (name in c("logit", "weibull", "survival", "logit_weibull")) {
  x <- changing_dimension(name = name, a = cases[[1L]], b = cases[[2L]], level = level,
                          sequence = sequence, repeats = 31L)
  rows[[length(x = rows) + 1L]] <- data.frame(integrand = name, level = level,
    aggregate(x = x["us"], by = x["path"], FUN = median))
}
write.csv(x = do.call(what = rbind, args = rows), file = file.path(out, "dimension-stream.csv"),
          row.names = FALSE)
