# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Record the internals of one fold of the discriminant models with missing
#' values.
#'
#' The script fits the model on the training rows of the first fold of the
#' fixture `perf_tune_nutrimouse.json`, predicts the test rows and records the
#' variates of the training data, the centroids of the classes, the predicted
#' variates, the covariance matrix of the Mahalanobis distance and the class
#' that every distance predicts.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/analyse_nan_prediction.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}

data(nutrimouse, package = "mixOmics")

fixture <- jsonlite::fromJSON(
  file.path(output_dir, "perf_tune_nutrimouse.json"),
  simplifyVector = FALSE
)

X <- as.matrix(nutrimouse$lipid)
y <- nutrimouse$diet
for (index in seq_along(fixture$perf_plsda_nan$missing$row)) {
  X[
    fixture$perf_plsda_nan$missing$row[[index]],
    fixture$perf_plsda_nan$missing$column[[index]]
  ] <- NA
}

omit <- as.integer(unlist(fixture$perf_plsda_nan$folds[[1]][[1]][[1]]))
keep <- setdiff(seq_len(nrow(X)), omit)

model <- plsda(X[keep, , drop = FALSE], y[keep], ncomp = 2)
predict.sw <- predict(model, X[omit, , drop = FALSE], dist = "all")

## The centroids of the classes, as in `internal_predict.DA`.
Y.prim <- unmap(model$Y)
variatesX <- model$variates$X
G <- t(sapply(1:ncol(Y.prim), function(index) {
  apply(
    as.matrix(variatesX[Y.prim[, index] == 1, , drop = FALSE]), 2, mean
  )
}))

## The covariance matrix of the Mahalanobis distance, as in the internal
## routine.
Sr <- lapply(seq_len(ncol(Y.prim)), function(index) {
  rows <- which(Y.prim[, index] == 1)
  xe <- Y.prim[rows, , drop = FALSE] %*% G
  xr <- variatesX[rows, , drop = FALSE] - xe
  t(xr) %*% xr / nrow(Y.prim)
})

## The sparse model of the second component of the tuning.
sparse.model <- splsda(
  X[keep, , drop = FALSE], y[keep], ncomp = 2, keepX = c(3, 8)
)
sparse.predict <- predict(sparse.model, X[omit, , drop = FALSE], dist = "all")

payload <- list(
  omit = omit,
  keep = keep,
  variates = variatesX,
  sparse_variates = sparse.model$variates$X,
  sparse_loadings = sparse.model$loadings$X,
  sparse_centroids = t(sapply(1:ncol(unmap(sparse.model$Y)), function(index) {
    apply(
      as.matrix(sparse.model$variates$X[unmap(sparse.model$Y)[, index] == 1, , drop = FALSE]),
      2, mean
    )
  })),
  sparse_t_pred = sparse.predict$variates,
  sparse_classes = sparse.predict$class,
  centroids = G,
  t_pred = predict.sw$variates,
  predict = predict.sw$predict,
  classes = predict.sw$class,
  covariance = Sr,
  loadings = model$loadings$X,
  scaled_center = attr(model$X, "scaled:center"),
  scaled_scale = attr(model$X, "scaled:scale")
)

writeLines(
  jsonlite::toJSON(payload, auto_unbox = TRUE, digits = 16, na = "null"),
  con = file.path(output_dir, "nan_prediction_analysis.json")
)
cat(sprintf(
  "written: %s\n",
  file.path(output_dir, "nan_prediction_analysis.json")
))
