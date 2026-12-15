# Keep thread scheduling overhead out of the small quadrature benchmarks.
RcppArmadillo::armadillo_set_number_of_omp_threads(n = 1L)

source_file <- normalizePath(path = "quadLik/vignettes/quadLik.Rmd", mustWork = TRUE)
rmarkdown::render(
  input = source_file,
  output_dir = "quadLik/inst/doc",
  envir = new.env(parent = globalenv())
)

rmarkdown::render(
  input = source_file,
  output_format = rmarkdown::github_document(
    math_method = "default",
    html_preview = FALSE
  ),
  output_file = "README.md",
  output_dir = ".",
  envir = new.env(parent = globalenv())
)

# Remove padding from printed R output.
for (output in c("README.md", "quadLik/inst/doc/quadLik.html")) {
  lines <- readLines(con = output, encoding = "UTF-8")
  writeLines(text = sub(pattern = "[[:blank:]]+$", replacement = "", x = lines),
             con = output, useBytes = TRUE)
}
