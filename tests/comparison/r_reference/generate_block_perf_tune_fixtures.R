# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Generate the reference fixtures of the performance assessment and of the
#' model selection of the block models.
#'
#' The script fits `block.splsda` with mixOmics, assesses it with
#' `perf.diablo` and selects the number of variables with
#' `tune.block.splsda`.  The initialisation of the loadings of every model
#' that is fitted inside the cross-validation is captured with a trace of
#' `initialisation_by_svd`, because mixOmics initialises them with an
#' approximate singular value decomposition whose sign is randomised.
#'
#' The fixtures are not used yet: the comparison of the assessment still
#' needs the same folds and the same initialisation in the two
#' implementations.  The script is kept as the reference of the values that
#' mixOmics returns.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/generate_block_perf_tune_fixtures.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

SEED <- 42L
options(device = function(...) grDevices::pdf(NULL))
pdf(NULL)

data(nutrimouse, package = "mixOmics")
data(breast.TCGA, package = "mixOmics")

## ------------------------------------------------------------------ ##
## The capture of the initialisation.
## ------------------------------------------------------------------ ##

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

reset_init <- function() {
  capture_env$init <- list()
}

matrix_to_json <- function(values) {
  if (is.null(values) || !is.matrix(values)) {
    return(NULL)
  }
  lapply(seq_len(nrow(values)), function(row) as.numeric(values[row, ]))
}

write_fixture <- function(payload, name) {
  path <- file.path(output_dir, paste0(name, ".json"))
  writeLines(
    toJSON(payload, auto_unbox = TRUE, digits = 16, na = "null"),
    con = path
  )
  cat(sprintf("written: %s (%.1f KB)\n", path, file.info(path)$size / 1024))
}

capture_error_rates <- function(assessment) {
  distances <- c("max.dist", "centroids.dist", "mahalanobis.dist")
  distances <- c("max.dist", "centroids.dist", "mahalanobis.dist")
  list(
    error_rate = lapply(assessment$error.rate, function(values) {
      as.numeric(values)
    }),
    error_rate_per_class = lapply(assessment$error.rate.per.class, function(values) {
      lapply(seq_along(values), function(index) {
        as.numeric(values[[index]])
      })
    }),
    majority_vote = lapply(assessment$Y.vote.res, function(values) {
      matrix_to_json(values)
    }),
    weighted_vote = lapply(assessment$Y.weighted.vote.res, function(values) {
      matrix_to_json(values)
    }),
    averaged = matrix_to_json(assessment$Y.mean.res),
    weighted_predict = matrix_to_json(assessment$Y.WeightedPredict.res),
    weights = matrix_to_json(as.matrix(assessment$weights)),
    features = lapply(assessment$list.features, function(block) {
      lapply(block, function(values) as.character(values))
    })
  )
}

## ------------------------------------------------------------------ ##
## nutrimouse: the assessment of a block model.
## ------------------------------------------------------------------ ##

X_nutri <- list(
  gene = as.matrix(nutrimouse$gene[, 1:40]),
  lipid = as.matrix(nutrimouse$lipid[, 1:20])
)
diet_nutri <- nutrimouse$diet

set.seed(SEED)
fit_nutri <- block.splsda(
  X_nutri, Y = diet_nutri, ncomp = 2, design = 1,
  keepX = list(gene = c(10, 5), lipid = c(5, 3))
)

## The folds are given explicitly, so that the comparison is exact.
folds_nutri <- list(
  c(1:10, 21:30),
  c(11:20, 31:40)
)

reset_init()
set.seed(SEED)
assessment_nutri <- perf(
  fit_nutri,
  validation = "Mfold", folds = folds_nutri, nrepeat = 1,
  dist = "all", seed = SEED
)
init_nutri <- capture_env$init

write_fixture(
  list(
    meta = list(
      r_version = R.version$version.string,
      mixomics_version = as.character(packageVersion("mixOmics")),
      mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
      seed = SEED
    ),
    blocks = list(
      gene = list(
        names = as.character(colnames(nutrimouse$gene[, 1:40])),
        samples = as.character(rownames(nutrimouse$gene[, 1:40]))
      ),
      lipid = list(
        names = as.character(colnames(nutrimouse$lipid[, 1:20])),
        samples = as.character(rownames(nutrimouse$lipid[, 1:20]))
      )
    ),
    classes = levels(diet_nutri),
    folds = list(lapply(folds_nutri, function(fold) as.integer(fold) - 1L)),
    distances = c("max.dist", "centroids.dist", "mahalanobis.dist"),
    initialisation = init_nutri,
    perf = capture_error_rates(assessment_nutri)
  ),
  "block_perf_tune_nutrimouse"
)

## ------------------------------------------------------------------ ##
## breast.TCGA: the example of DIABLO.
## ------------------------------------------------------------------ ##

X_tcga <- list(
  mrna = as.matrix(breast.TCGA$data.train$mrna),
  mirna = as.matrix(breast.TCGA$data.train$mirna),
  protein = as.matrix(breast.TCGA$data.train$protein)
)
subtype_tcga <- breast.TCGA$data.train$subtype

set.seed(SEED)
fit_tcga <- block.splsda(
  X_tcga, Y = subtype_tcga, ncomp = 2, design = 0.1,
  keepX = list(mrna = c(10, 5), mirna = c(5, 3), protein = c(2, 2))
)

folds_tcga <- list(
  c(1:15, 76:90),
  c(16:30, 91:105),
  c(31:45, 106:120),
  c(46:60, 121:135),
  c(61:75, 136:150)
)

reset_init()
set.seed(SEED)
assessment_tcga <- perf(
  fit_tcga,
  validation = "Mfold", folds = folds_tcga, nrepeat = 1,
  dist = "all", seed = SEED
)
init_tcga <- capture_env$init

write_fixture(
  list(
    meta = list(
      r_version = R.version$version.string,
      mixomics_version = as.character(packageVersion("mixOmics")),
      mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
      seed = SEED
    ),
    blocks = list(
      mrna = list(
        names = as.character(colnames(breast.TCGA$data.train$mrna)),
        samples = as.character(rownames(breast.TCGA$data.train$mrna))
      ),
      mirna = list(
        names = as.character(colnames(breast.TCGA$data.train$mirna)),
        samples = as.character(rownames(breast.TCGA$data.train$mirna))
      ),
      protein = list(
        names = as.character(colnames(breast.TCGA$data.train$protein)),
        samples = as.character(rownames(breast.TCGA$data.train$protein))
      )
    ),
    classes = levels(subtype_tcga),
    folds = list(lapply(folds_tcga, function(fold) as.integer(fold) - 1L)),
    distances = c("max.dist", "centroids.dist", "mahalanobis.dist"),
    initialisation = init_tcga,
    perf = capture_error_rates(assessment_tcga)
  ),
  "block_perf_tune_breastTCGA"
)

untrace("initialisation_by_svd", where = asNamespace("mixOmics"))
