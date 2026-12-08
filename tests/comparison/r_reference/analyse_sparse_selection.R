# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Record the variables that the sparse models select in every fold.
#'
#' The script reads the folds of the fixtures of the tuning, fits the sparse
#' model of mixOmics on the training rows of every fold, records the
#' variables that it selects and the magnitudes of the loadings of the dense
#' model, which is the criterion of the selection.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/analyse_sparse_selection.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}

data(liver.toxicity, package = "mixOmics")

fixture <- jsonlite::fromJSON(
  file.path(output_dir, "perf_tune_liver.json"),
  simplifyVector = FALSE
)
genes <- as.integer(unlist(fixture$genes)) + 1L
X <- as.matrix(liver.toxicity$gene[, genes])
Y <- as.matrix(
  liver.toxicity$clinic[, c("BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L.")]
)

## The candidates of the tuning, in the order of the grid.
keep_x_grid <- as.integer(unlist(fixture$tune_spls$keep_x_grid))
keep_y_grid <- as.integer(unlist(fixture$tune_spls$keep_y_grid))

## The folds of every component, candidate and repetition.
folds <- fixture$tune_spls$folds

analyse <- function(component, keep_x, keep_y) {
  candidate <- (match(keep_x, keep_x_grid) - 1) * length(keep_y_grid) +
    match(keep_y, keep_y_grid)
  entries <- list()
  for (repetition in seq_along(folds[[component]][[candidate]])) {
    fold_set <- folds[[component]][[candidate]][[repetition]]
    for (index in seq_along(fold_set)) {
      omit <- as.integer(unlist(fold_set[[index]])) + 1L
      keep <- setdiff(seq_len(nrow(X)), omit)
      sparse <- spls(
        X[keep, ], Y[keep, ], ncomp = component,
        keepX = c(rep(keep_x, component - 1), keep_x),
        keepY = c(rep(keep_y, component - 1), keep_y),
        mode = "regression", near.zero.var = FALSE, scale = TRUE
      )
      dense <- spls(
        X[keep, ], Y[keep, ], ncomp = component,
        keepX = ncol(X), keepY = ncol(Y),
        mode = "regression", near.zero.var = FALSE, scale = TRUE
      )
      entries[[length(entries) + 1]] <- list(
        repetition = repetition,
        fold = index,
        selected = as.character(selectVar(sparse, comp = component)$X$name),
        loadings = as.numeric(dense$loadings$X[, component]),
        names = colnames(X)
      )
    }
  }
  entries
}

results <- list()
for (component in 1:2) {
  for (keep_x in keep_x_grid) {
    for (keep_y in keep_y_grid) {
      key <- paste0("comp", component, "_keepX", keep_x, "_keepY", keep_y)
      results[[key]] <- analyse(component, keep_x, keep_y)
    }
  }
}

writeLines(
  jsonlite::toJSON(results, auto_unbox = TRUE, digits = 16, na = "null"),
  con = file.path(output_dir, "sparse_selection_analysis.json")
)
cat(sprintf(
  "written: %s\n",
  file.path(output_dir, "sparse_selection_analysis.json")
))
