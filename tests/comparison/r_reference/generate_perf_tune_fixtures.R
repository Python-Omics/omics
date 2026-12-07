# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Generate the performance and tuning reference fixtures from mixOmics.
#'
#' The regression cases use `perf()` with an explicit list of folds, so that
#' both implementations split the samples in exactly the same way. The
#' discriminant cases cannot receive explicit folds in mixOmics, so the
#' expected values are computed here with the same per-fold protocol used by
#' the internal `MCVfold.spls` routine: every fold trains a model on the
#' training rows, classifies the test rows and the confusion matrices are
#' aggregated.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/generate_perf_tune_fixtures.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) args[[1]] else dirname(
  sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
)

SEED <- 42L

m2list <- function(x) {
  x <- as.matrix(x)
  unname(split(x, row(x)))
}

measures_long <- function(measures) {
  rows <- list()
  for (name in names(measures)) {
    values <- measures[[name]]$values
    rows[[name]] <- data.frame(
      measure = name,
      feature = as.character(values$feature),
      comp = as.character(values$comp),
      value = as.numeric(values$value),
      nrep = as.numeric(values$nrep),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

data(linnerud, package = "mixOmics")
data(nutrimouse, package = "mixOmics")
data(multidrug, package = "mixOmics")

## ------------------------------------------------------------------ ##
## Regression: perf with explicit folds.
## ------------------------------------------------------------------ ##

X_lin <- as.matrix(linnerud$exercise)
Y_lin <- as.matrix(linnerud$physiological)

folds_4 <- list(1:5, 6:10, 11:15, 16:20)
folds_5 <- list(1:4, 5:8, 9:12, 13:16, 17:20)

fit_lin <- pls(X_lin, Y_lin, ncomp = 2)
perf_lin <- perf(fit_lin, validation = "Mfold", folds = folds_4)

fit_lin_3 <- pls(X_lin, Y_lin, ncomp = 3)
perf_lin_3 <- perf(fit_lin_3, validation = "Mfold", folds = folds_5)

## The same data with a missing value: perf stops with the mixOmics message.
X_missing <- X_lin
X_missing[1, 1] <- NA
missing_message <- tryCatch(
  {
    perf(pls(X_missing, Y_lin, ncomp = 2), validation = "Mfold", folds = folds_4)
    NA_character_
  },
  error = function(e) conditionMessage(e)
)

## ------------------------------------------------------------------ ##
## Discrimination: per-fold protocol with the exported folds.
## ------------------------------------------------------------------ ##

y_nutri <- nutrimouse$diet
X_nutri <- as.matrix(nutrimouse$lipid)
folds_nutri <- list(1:10, 11:20, 21:30, 31:40)
classes_nutri <- levels(y_nutri)
distances <- c("max.dist", "centroids.dist", "mahalanobis.dist")

da_case <- function(X, y, folds, dist, ncomp) {
  n <- nrow(X)
  classes <- levels(y)
  predictions <- list()
  for (distance in dist) predictions[[distance]] <- matrix("", n, ncomp)
  for (fold in folds) {
    omit <- fold
    keep <- setdiff(seq_len(n), omit)
    model <- plsda(X[keep, ], y[keep], ncomp = ncomp)
    for (distance in dist) {
      predicted <- predict(model, X[omit, ], dist = distance)
      for (component in seq_len(ncomp)) {
        predictions[[distance]][omit, component] <-
          predicted$class[[distance]][, component]
      }
    }
  }
  overall <- matrix(0, nrow = ncomp, ncol = length(dist))
  ber <- matrix(0, nrow = ncomp, ncol = length(dist))
  per_class <- list()
  for (index in seq_along(dist)) {
    distance <- dist[index]
    per_class[[distance]] <- matrix(0, nrow = length(classes), ncol = ncomp)
    for (component in seq_len(ncomp)) {
      confusion <- get.confusion_matrix(
        truth = factor(y, levels = classes),
        predicted = predictions[[distance]][, component]
      )
      values <- as.matrix(confusion)
      overall[component, index] <- 1 - sum(diag(values)) / sum(values)
      ber[component, index] <- get.BER(confusion)
      per_class[[distance]][, component] <-
        (apply(values, 1, sum) - diag(values)) / nrow(X)
    }
  }
  list(
    overall = overall,
    ber = ber,
    per_class = per_class,
    predictions = predictions,
    classes = classes
  )
}

da_nutri <- da_case(X_nutri, y_nutri, folds_nutri, distances, 2)

## A case with missing values in the predictors of a DA model.
X_nutri_missing <- X_nutri
X_nutri_missing[1, 1] <- NA

## ------------------------------------------------------------------ ##
## Tuning: the grid search of the sparse models.
## ------------------------------------------------------------------ ##

set.seed(SEED)
keep_x_grid <- c(3, 5, 8, 10)

tuning_case <- function(X, y, folds, dist, keep_x_grid, ncomp) {
  n <- nrow(X)
  classes <- levels(y)
  chosen <- list()
  for (distance in dist) chosen[[distance]] <- integer(0)
  error_rate <- matrix(0, nrow = ncomp, ncol = length(dist))
  for (component in seq_len(ncomp)) {
    for (index in seq_along(dist)) {
      distance <- dist[index]
      rates <- numeric(length(keep_x_grid))
      for (candidate in seq_along(keep_x_grid)) {
        predictions <- matrix("", n, 1)
        for (fold in folds) {
          omit <- fold
          keep <- setdiff(seq_len(n), omit)
          model <- splsda(
            X[keep, ], y[keep], ncomp = component,
            keepX = c(chosen[[distance]], keep_x_grid[candidate])
          )
          predicted <- predict(model, X[omit, ], dist = distance)
          predictions[omit, 1] <- predicted$class[[distance]][, component]
        }
        confusion <- get.confusion_matrix(
          truth = factor(y, levels = classes),
          predicted = predictions[, 1]
        )
        values <- as.matrix(confusion)
        rates[candidate] <- 1 - sum(diag(values)) / sum(values)
      }
      best <- which.min(rates)
      chosen[[distance]] <- c(chosen[[distance]], keep_x_grid[best])
      error_rate[component, index] <- min(rates)
    }
  }
  list(choice_keepX = chosen, error_rate = error_rate)
}

tuning_nutri <- tuning_case(
  X_nutri, y_nutri, folds_nutri, distances, keep_x_grid, 2
)

session <- sessionInfo()
fixtures <- list(
  meta = list(
    generator = "tests/comparison/r_reference/generate_perf_tune_fixtures.R",
    r_version = session$R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
    r_platform = session$platform,
    seed = SEED
  ),
  regression = list(
    folds = list(
      lapply(folds_4, as.integer),
      lapply(folds_5, as.integer)
    ),
    perf_linnerud = list(
      measures = measures_long(perf_lin$measures),
      features = NULL
    ),
    perf_linnerud_3 = list(
      measures = measures_long(perf_lin_3$measures)
    ),
    missing_value_error = missing_message
  ),
  discrimination = list(
    folds = list(lapply(folds_nutri, as.integer)),
    classes = as.character(classes_nutri),
    distances = distances,
    overall = da_nutri$overall,
    ber = da_nutri$ber,
    per_class = lapply(da_nutri$per_class, function(x) lapply(x, as.numeric)),
    predictions = lapply(da_nutri$predictions, function(x) lapply(seq_len(ncol(x)), function(j) as.character(x[, j])))
  ),
  tuning = list(
    folds = list(lapply(folds_nutri, as.integer)),
    keep_x_grid = keep_x_grid,
    choice_keep_x = tuning_nutri$choice_keepX,
    error_rate = tuning_nutri$error_rate
  )
)

path <- file.path(output_dir, "perf_tune_fixtures.json")
writeLines(
  jsonlite::toJSON(fixtures, auto_unbox = TRUE, digits = 16, na = "null"),
  con = path
)
cat(sprintf("written: %s (%.1f KB)\n", path, file.info(path)$size / 1024))
