# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Show where the performance assessment of mixOmics and the one of pythomics
#' diverge.
#'
#' The script fits the block model of every fold of the cross-validation of
#' `perf.diablo`, captures the initialisation of its loadings and stores the
#' variates, the loadings, the weights, the predicted classes and the error
#' rates of every distance.  The Python script `analyse_block_cv.py` fits the
#' same models with the same initialisation and compares the values.
#'
#' The comparison shows that the models, their predictions, their weights and
#' their error rates agree exactly.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/analyse_block_cv.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

options(device = function(...) grDevices::pdf(NULL))
pdf(NULL)

data(nutrimouse, package = "mixOmics")

X_nutri <- list(
  gene = as.matrix(nutrimouse$gene[, 1:40]),
  lipid = as.matrix(nutrimouse$lipid[, 1:20])
)
diet <- nutrimouse$diet
keepX <- list(gene = c(10, 5), lipid = c(5, 3))

capture_env <- new.env()
capture_env$init <- list()
trace(
  "initialisation_by_svd",
  where = asNamespace("mixOmics"),
  exit = quote({
    capture_env$init[[length(capture_env$init) + 1]] <- lapply(
      loadings.A, function(values) as.numeric(values)
    )
  }),
  print = FALSE
)

folds <- list(c(1:10, 21:30), c(11:20, 31:40))

matrix_to_json <- function(values) {
  lapply(seq_len(nrow(values)), function(row) as.numeric(values[row, ]))
}

initialisations <- list()
variates <- list()
loadings <- list()
weights <- list()
classes <- list()
for (fold_index in seq_along(folds)) {
  test_rows <- folds[[fold_index]]
  train_rows <- setdiff(1:40, test_rows)
  capture_env$init <- list()
  set.seed(42)
  model <- block.splsda(
    lapply(X_nutri, function(x) x[train_rows, , drop = FALSE]),
    Y = diet[train_rows],
    ncomp = 2, design = 1, keepX = keepX
  )
  initialisations[[fold_index]] <- capture_env$init
  variates[[fold_index]] <- lapply(model$variates, matrix_to_json)
  loadings[[fold_index]] <- lapply(model$loadings, matrix_to_json)
  weights[[fold_index]] <- matrix_to_json(as.matrix(model$weights))
  prediction <- predict(
    model,
    newdata = lapply(X_nutri, function(x) x[test_rows, , drop = FALSE]),
    dist = "all"
  )
  classes[[fold_index]] <- lapply(prediction$class, function(distance) {
    lapply(distance, function(values) {
      lapply(seq_len(ncol(values)), function(component) {
        as.character(values[, component])
      })
    })
  })
}

## The assessment that mixOmics returns for the same folds.
fit <- block.splsda(X_nutri, Y = diet, ncomp = 2, design = 1, keepX = keepX)
capture_env$init <- list()
set.seed(42)
assessment <- perf(
  fit, validation = "Mfold", folds = folds, nrepeat = 1, dist = "all", seed = 42
)

payload <- list(
  folds = list(lapply(folds, function(fold) as.integer(fold) - 1L)),
  initialisation = initialisations,
  variates = variates,
  loadings = loadings,
  weights = weights,
  classes = classes,
  error_rate_of_perf = lapply(assessment$error.rate, matrix_to_json),
  error_rate_per_class_of_perf = lapply(assessment$error.rate.per.class, function(block) {
    lapply(block, matrix_to_json)
  }),
  majority_vote_error_rate_of_perf = lapply(
    assessment$MajorityVote.error.rate, matrix_to_json
  ),
  weighted_vote_error_rate_of_perf = lapply(
    assessment$WeightedVote.error.rate, matrix_to_json
  ),
  averaged_predict_error_rate_of_perf = matrix_to_json(
    assessment$AveragedPredict.error.rate
  ),
  weighted_predict_error_rate_of_perf = matrix_to_json(
    assessment$WeightedPredict.error.rate
  )
)
writeLines(
  toJSON(payload, auto_unbox = TRUE, digits = 16, na = "null"),
  con = file.path(output_dir, "block_cv_reference.json")
)
cat("written", file.path(output_dir, "block_cv_reference.json"), "\n")
untrace("initialisation_by_svd", where = asNamespace("mixOmics"))
