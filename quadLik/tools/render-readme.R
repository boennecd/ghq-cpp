# Keep thread scheduling overhead out of the small quadrature benchmarks.
RcppArmadillo::armadillo_set_number_of_omp_threads(n = 1L)

rmarkdown::render(
  input = "vignettes/quadLik.Rmd",
  output_format = rmarkdown::github_document(
    math_method = "default",
    html_preview = FALSE
  ),
  output_file = "README.md",
  output_dir = ".",
  envir = new.env(parent = globalenv())
)
