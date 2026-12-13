poisson_fixture <- function() {
  doc <- readLines(con = "vignettes/quadLik.Rmd")
  chunk <- function(header) {
    start <- match(x = header, table = doc)
    stopifnot(!is.na(start))
    end <- which(doc == "```" & seq_along(along.with = doc) > start)[1L]
    paste(doc[seq.int(from = start + 1L, to = end - 1L)], collapse = "\n")
  }
  model <- chunk(header = "```{Rcpp poisson-example, purl = FALSE}")
  eval(expr = parse(text = chunk(header = "```{r cluster-data, purl = FALSE}")))
  list(model = model, beta = beta0, y = y, X = X, Z = Z, Sigma = Sigma)
}
