# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Generate the performance and tuning reference fixtures from mixOmics.
#'
#' The script calls the real functions of mixOmics and stores their output
#' together with the cross-validation folds that they used:
#'
#' * `perf()` on `pls` and `spls` objects, for the regression models;
#' * `perf()` on `plsda` and `splsda` objects, for the discriminant models,
#'   with the three distances and with the AUC;
#' * `perf()` on a `plsda` object whose predictors hold missing values;
#' * `tune.splsda()`, which selects the number of variables of an sPLS-DA
#'   model;
#' * `tune.spls()`, which selects the number of variables of an sPLS model
#'   with a joint grid of `keepX` and `keepY`.
#'
#' The folds are captured with `trace()`:
#'
#' * the discriminant models call the internal `stratified.subsampling`
#'   routine, which is traced to record the folds of every repetition;
#' * the regression models call the internal `.perf.mixo_pls_cv` routine,
#'   which is traced to record the folds of every cross-validation pass.
#'
#' The folds are stored with 0-based indices, the convention of `pythomics`.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/generate_perf_tune_fixtures.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}

SEED <- 42L
NSPACE <- asNamespace("mixOmics")

capture_env <- new.env()
capture_env$stratified <- list()
capture_env$pls_cv <- list()

## ------------------------------------------------------------------ ##
## Fold capture.
## ------------------------------------------------------------------ ##

install_traces <- function() {
  unlockBinding("stratified.subsampling", NSPACE)
  trace(
    "stratified.subsampling",
    where = NSPACE,
    exit = quote({
      capture_env$stratified[[length(capture_env$stratified) + 1]] <-
        returnValue()$SAMPLE
    }),
    print = FALSE
  )
  unlockBinding(".perf.mixo_pls_cv", NSPACE)
  trace(
    ".perf.mixo_pls_cv",
    where = NSPACE,
    exit = quote({
      capture_env$pls_cv[[length(capture_env$pls_cv) + 1]] <- folds
    }),
    print = FALSE
  )
}

remove_traces <- function() {
  untrace("stratified.subsampling", where = NSPACE)
  untrace(".perf.mixo_pls_cv", where = NSPACE)
}

reset_capture <- function() {
  capture_env$stratified <- list()
  capture_env$pls_cv <- list()
}

## ------------------------------------------------------------------ ##
## Serialisation helpers.
## ------------------------------------------------------------------ ##

fold_sets_to_json <- function(sets) {
  lapply(sets, folds_to_json)
}

folds_to_json <- function(folds) {
  ## The folds are written as lists so that a fold with a single sample is
  ## not unwrapped by 'auto_unbox'.
  unname(lapply(folds, function(fold) as.list(as.integer(fold) - 1L)))
}

matrix_to_json <- function(values) {
  as.matrix(values)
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

error_rate_all_json <- function(mat.error.rate) {
  lapply(mat.error.rate, function(values) {
    lapply(values, function(matrix) matrix_to_json(matrix))
  })
}

class_mean_json <- function(values) {
  lapply(values, function(matrix) {
    list(
      classes = rownames(matrix),
      components = colnames(matrix),
      values = matrix_to_json(matrix)
    )
  })
}

class_all_json <- function(values) {
  lapply(values, function(array) {
    list(
      classes = dimnames(array)[[1]],
      repetitions = dimnames(array)[[2]],
      components = dimnames(array)[[3]],
      values = array_to_list(array)
    )
  })
}

array_to_list <- function(values) {
  apply(values, seq_len(length(dim(values))), function(cell) as.numeric(cell))
}

features_json <- function(features) {
  lapply(features, function(block) {
    lapply(block, function(values) {
      list(names = names(values), values = as.numeric(values))
    })
  })
}

stable_json <- function(features) {
  lapply(features, function(values) {
    list(names = names(values), values = as.numeric(values))
  })
}

## ------------------------------------------------------------------ ##
## Cases.
## ------------------------------------------------------------------ ##

data(linnerud, package = "mixOmics")
data(nutrimouse, package = "mixOmics")
data(srbct, package = "mixOmics")
data(liver.toxicity, package = "mixOmics")

X_lin <- as.matrix(linnerud$exercise)
Y_lin <- as.matrix(linnerud$physiological)

liver_genes <- sort(unique(c(1:120, 500:560, 1200:1260)))
X_liver <- as.matrix(liver.toxicity$gene[, liver_genes])
Y_liver <- as.matrix(liver.toxicity$clinic[, c("BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L.")])

X_nutri <- as.matrix(nutrimouse$lipid)
y_nutri <- nutrimouse$diet

## A deterministic subset of the genes of the srbct and liver.toxicity data.
srbct_genes <- sort(unique(c(1:120, 400:460, 900:960)))
X_srbct <- as.matrix(srbct$gene[, srbct_genes])
y_srbct <- srbct$class

install_traces()

## ------------------------------------------------------------------ ##
## linnerud: regression performance and sparse tuning.
## ------------------------------------------------------------------ ##

reset_capture()
set.seed(SEED)
perf_lin <- perf(
  pls(X_lin, Y_lin, ncomp = 2),
  validation = "Mfold", folds = 4, nrepeat = 3, seed = SEED
)
lin_folds <- fold_sets_to_json(capture_env$pls_cv)

reset_capture()
set.seed(SEED)
perf_spl <- perf(
  spls(X_lin, Y_lin, ncomp = 2, keepX = c(2, 1), keepY = c(2, 1)),
  validation = "Mfold", folds = 4, nrepeat = 3, seed = SEED
)
spl_folds <- fold_sets_to_json(capture_env$pls_cv)

reset_capture()
set.seed(SEED)
perf_liver_spl <- perf(
  spls(X_liver, Y_liver, ncomp = 2, keepX = c(10, 10), keepY = c(1, 1)),
  validation = "Mfold", folds = 4, nrepeat = 3, seed = SEED
)
liver_spl_folds <- fold_sets_to_json(capture_env$pls_cv)

reset_capture()
set.seed(SEED)
tune_spl <- tune.spls(
  X_liver, Y_liver,
  test.keepX = c(10, 20, 30), test.keepY = c(1, 2, 3),
  ncomp = 2, validation = "Mfold", folds = 4, nrepeat = 3, seed = SEED
)
## One cross-validation pass per component, candidate and repetition.
tune_spl_sets <- fold_sets_to_json(capture_env$pls_cv)
tune_spl_folds <- lapply(seq_len(2), function(component) {
  lapply(seq_len(9), function(candidate) {
    start <- (component - 1) * 9 * 3 + (candidate - 1) * 3 + 1
    tune_spl_sets[start:(start + 2)]
  })
})

linnerud_fixture <- list(
  meta = list(
    r_version = R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
    seed = SEED
  ),
  perf_pls = list(
    folds = lin_folds,
    measures = measures_long(perf_lin$measures)
  ),
  perf_spls = list(
    folds = spl_folds,
    measures = measures_long(perf_spl$measures),
    features = features_json(perf_spl$features)
  )
)

## ------------------------------------------------------------------ ##
## nutrimouse: discriminant performance and sparse tuning.
## ------------------------------------------------------------------ ##

reset_capture()
set.seed(SEED)
perf_nutri <- perf(
  plsda(X_nutri, y_nutri, ncomp = 2),
  validation = "Mfold", folds = 4, nrepeat = 3, dist = "all",
  auc = TRUE, seed = SEED
)
## One call per component and repetition; the folds of the first repetition
## are the same for every component because the seed is reset before them.
nutri_folds_all <- fold_sets_to_json(capture_env$stratified)
nutri_folds <- lapply(nutri_folds_all[1:3], identity)

reset_capture()
set.seed(SEED)
perf_nutri_spl <- perf(
  splsda(X_nutri, y_nutri, ncomp = 2, keepX = c(10, 5)),
  validation = "Mfold", folds = 4, nrepeat = 3, dist = "all", seed = SEED
)
nutri_spl_folds_all <- fold_sets_to_json(capture_env$stratified)
nutri_spl_folds <- lapply(nutri_spl_folds_all[1:3], identity)

reset_capture()
set.seed(SEED)
tune_nutri <- tune.splsda(
  X_nutri, y_nutri,
  ncomp = 2, test.keepX = c(3, 5, 8, 10),
  measure = "BER", dist = "max.dist",
  validation = "Mfold", folds = 4, nrepeat = 3, seed = SEED
)
## One call per component, with one fold set per repetition.
tune_nutri_sets <- fold_sets_to_json(capture_env$stratified)
tune_nutri_folds <- lapply(
  seq_len(2),
  function(component) tune_nutri_sets[
    ((component - 1) * 3 + 1):(component * 3)
  ]
)

## The discriminant models with missing values, which mixOmics supports.
X_nutri_missing <- X_nutri
X_nutri_missing[1, 1] <- NA
X_nutri_missing[6, 4] <- NA

reset_capture()
set.seed(SEED)
perf_nutri_nan <- perf(
  plsda(X_nutri_missing, y_nutri, ncomp = 2),
  validation = "Mfold", folds = 4, nrepeat = 3, dist = "all", seed = SEED
)
nutri_nan_folds_all <- fold_sets_to_json(capture_env$stratified)
nutri_nan_folds <- lapply(nutri_nan_folds_all[1:3], identity)

reset_capture()
set.seed(SEED)
perf_nutri_nan_spl <- perf(
  splsda(X_nutri_missing, y_nutri, ncomp = 2, keepX = c(10, 5)),
  validation = "Mfold", folds = 4, nrepeat = 3, dist = "all", seed = SEED
)
nutri_nan_spl_folds_all <- fold_sets_to_json(capture_env$stratified)
nutri_nan_spl_folds <- lapply(nutri_nan_spl_folds_all[1:3], identity)

reset_capture()
set.seed(SEED)
tune_nutri_nan <- tune.splsda(
  X_nutri_missing, y_nutri, ncomp = 2,
  test.keepX = c(3, 5, 8, 10), measure = "BER", dist = "max.dist",
  validation = "Mfold", folds = 4, nrepeat = 3, seed = SEED
)
tune_nutri_nan_folds_all <- fold_sets_to_json(capture_env$stratified)
tune_nutri_nan_folds <- lapply(
  seq_len(2),
  function(component) tune_nutri_nan_folds_all[
    ((component - 1) * 3 + 1):(component * 3)
  ]
)

nutrimouse_fixture <- list(
  meta = list(
    r_version = R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
    seed = SEED
  ),
  perf_plsda = list(
    folds = nutri_folds,
    error_rate = list(
      overall = matrix_to_json(perf_nutri$error.rate$overall),
      BER = matrix_to_json(perf_nutri$error.rate$BER)
    ),
    error_rate_all = error_rate_all_json(perf_nutri$error.rate.all),
    error_rate_class = class_mean_json(perf_nutri$error.rate.class),
    error_rate_class_all = class_all_json(perf_nutri$error.rate.class.all),
    choice_ncomp = matrix_to_json(perf_nutri$choice.ncomp),
    auc = lapply(perf_nutri$auc, function(values) matrix_to_json(values)),
    auc_all = lapply(perf_nutri$auc.all, function(values) {
      lapply(values, function(array) array_to_list(array))
    })
  ),
  perf_splsda = list(
    folds = nutri_spl_folds,
    error_rate = list(
      overall = matrix_to_json(perf_nutri_spl$error.rate$overall),
      BER = matrix_to_json(perf_nutri_spl$error.rate$BER)
    ),
    error_rate_all = error_rate_all_json(perf_nutri_spl$error.rate.all),
    error_rate_class = class_mean_json(perf_nutri_spl$error.rate.class),
    error_rate_class_all = class_all_json(perf_nutri_spl$error.rate.class.all),
    choice_ncomp = matrix_to_json(perf_nutri_spl$choice.ncomp),
    features = stable_json(perf_nutri_spl$features$stable)
  ),
  perf_plsda_nan = list(
    folds = nutri_nan_folds,
    missing = list(row = c(1, 6), column = c(1, 4)),
    error_rate = list(
      overall = matrix_to_json(perf_nutri_nan$error.rate$overall),
      BER = matrix_to_json(perf_nutri_nan$error.rate$BER)
    ),
    error_rate_all = error_rate_all_json(perf_nutri_nan$error.rate.all),
    error_rate_class = class_mean_json(perf_nutri_nan$error.rate.class),
    choice_ncomp = matrix_to_json(perf_nutri_nan$choice.ncomp)
  ),
  perf_splsda_nan = list(
    folds = nutri_nan_spl_folds,
    missing = list(row = c(1, 6), column = c(1, 4)),
    error_rate = list(
      overall = matrix_to_json(perf_nutri_nan_spl$error.rate$overall),
      BER = matrix_to_json(perf_nutri_nan_spl$error.rate$BER)
    ),
    error_rate_all = error_rate_all_json(perf_nutri_nan_spl$error.rate.all),
    error_rate_class = class_mean_json(perf_nutri_nan_spl$error.rate.class),
    choice_ncomp = matrix_to_json(perf_nutri_nan_spl$choice.ncomp)
  ),
  tune_splsda_nan = list(
    folds = tune_nutri_nan_folds,
    missing = list(row = c(1, 6), column = c(1, 4)),
    keep_x_grid = c(3, 5, 8, 10),
    choice_keep_x = as.integer(tune_nutri_nan$choice.keepX),
    error_rate = matrix_to_json(tune_nutri_nan$error.rate),
    error_rate_all = lapply(tune_nutri_nan$error.rate.all, function(values) {
      matrix_to_json(values)
    }),
    error_rate_class = matrix_to_json(tune_nutri_nan$error.rate.class)
  ),
  tune_splsda = list(
    folds = tune_nutri_folds,
    keep_x_grid = c(3, 5, 8, 10),
    choice_keep_x = as.integer(tune_nutri$choice.keepX),
    error_rate = matrix_to_json(tune_nutri$error.rate),
    error_rate_all = lapply(tune_nutri$error.rate.all, function(values) {
      matrix_to_json(values)
    }),
    error_rate_class = matrix_to_json(tune_nutri$error.rate.class),
    choice_ncomp = tune_nutri$choice.ncomp
  )
)

## ------------------------------------------------------------------ ##
## srbct: discriminant performance with many features.
## ------------------------------------------------------------------ ##

reset_capture()
set.seed(SEED)
perf_srbct <- perf(
  plsda(X_srbct, y_srbct, ncomp = 2),
  validation = "Mfold", folds = 4, nrepeat = 3, dist = "all", seed = SEED
)
srbct_folds_all <- fold_sets_to_json(capture_env$stratified)
srbct_folds <- lapply(srbct_folds_all[1:3], identity)

srbct_fixture <- list(
  meta = list(
    r_version = R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
    seed = SEED
  ),
  genes = srbct_genes - 1L,
  classes = levels(y_srbct),
  perf_plsda = list(
    folds = srbct_folds,
    error_rate = list(
      overall = matrix_to_json(perf_srbct$error.rate$overall),
      BER = matrix_to_json(perf_srbct$error.rate$BER)
    ),
    error_rate_all = error_rate_all_json(perf_srbct$error.rate.all),
    error_rate_class = class_mean_json(perf_srbct$error.rate.class),
    error_rate_class_all = class_all_json(perf_srbct$error.rate.class.all),
    choice_ncomp = matrix_to_json(perf_srbct$choice.ncomp)
  )
)

## ------------------------------------------------------------------ ##
## liver.toxicity: regression performance with many features.
## ------------------------------------------------------------------ ##

reset_capture()
set.seed(SEED)
perf_liver <- perf(
  pls(X_liver, Y_liver, ncomp = 2),
  validation = "Mfold", folds = 4, nrepeat = 3, seed = SEED
)
liver_folds <- fold_sets_to_json(capture_env$pls_cv)

liver_fixture <- list(
  meta = list(
    r_version = R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
    seed = SEED
  ),
  genes = liver_genes - 1L,
  perf_pls = list(
    folds = liver_folds,
    measures = measures_long(perf_liver$measures)
  ),
  perf_spls = list(
    folds = liver_spl_folds,
    measures = measures_long(perf_liver_spl$measures),
    features = features_json(perf_liver_spl$features)
  ),
  tune_spls = list(
    folds = tune_spl_folds,
    dataset = "liver.toxicity",
    keep_x_grid = c(10, 20, 30),
    keep_y_grid = c(1, 2, 3),
    choice_keep_x = as.integer(tune_spl$choice.keepX),
    choice_keep_y = as.integer(tune_spl$choice.keepY),
    choice_ncomp = as.integer(tune_spl$choice.ncomp),
    measure_pred = tune_spl$measure.pred[, c(
      "comp", "keepX", "keepY", "V", "measure", "optimum.keepA"
    )],
    measure_pred_values = lapply(
      seq_len(nrow(tune_spl$measure.pred)),
      function(index) {
        row <- tune_spl$measure.pred[index, ]
        list(
          comp = as.integer(row$comp),
          keepX = as.integer(row$keepX),
          keepY = as.integer(row$keepY),
          V = as.character(row$V),
          measure = as.character(row$measure),
          value = as.numeric(row$value.v[[1]]),
          q2_total = as.numeric(row$value.Q2.total[[1]]),
          mean = as.numeric(row$mean),
          sd = as.numeric(row$sd)
        )
      }
    )
  )
)

## ------------------------------------------------------------------ ##
## Missing values: the behaviour of mixOmics.
## ------------------------------------------------------------------ ##

X_missing <- X_lin
X_missing[1, 1] <- NA
missing_regression <- tryCatch(
  {
    perf(
      pls(X_missing, Y_lin, ncomp = 2),
      validation = "Mfold", folds = 4, nrepeat = 1, seed = SEED
    )
    "no error"
  },
  error = function(e) conditionMessage(e)
)

X_nutri_missing <- X_nutri
X_nutri_missing[1, 1] <- NA
missing_discriminant <- tryCatch(
  {
    perf(
      plsda(X_nutri_missing, y_nutri, ncomp = 2),
      validation = "Mfold", folds = 4, nrepeat = 1, dist = "all", seed = SEED
    )
    "no error"
  },
  error = function(e) conditionMessage(e)
)

remove_traces()

na_fixture <- list(
  meta = list(
    r_version = R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132"
  ),
  regression_error = missing_regression,
  discriminant_error = missing_discriminant
)

## ------------------------------------------------------------------ ##
## Write the fixtures.
## ------------------------------------------------------------------ ##

write_fixture <- function(payload, name) {
  path <- file.path(output_dir, name)
  writeLines(
    jsonlite::toJSON(payload, auto_unbox = TRUE, digits = 16, na = "null"),
    con = path
  )
  cat(sprintf("written: %s (%.1f KB)\n", path, file.info(path)$size / 1024))
}

write_fixture(linnerud_fixture, "perf_tune_linnerud.json")
write_fixture(nutrimouse_fixture, "perf_tune_nutrimouse.json")
write_fixture(srbct_fixture, "perf_tune_srbct.json")
write_fixture(liver_fixture, "perf_tune_liver.json")
write_fixture(na_fixture, "perf_tune_nan.json")
