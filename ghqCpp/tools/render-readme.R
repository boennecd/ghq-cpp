rmarkdown::render(
  input = "vignettes/ghqCpp.Rmd",
  output_format = rmarkdown::github_document(
    math_method = "default",
    html_preview = FALSE
  ),
  output_file = "README.md",
  output_dir = ".",
  envir = new.env(parent = globalenv())
)
