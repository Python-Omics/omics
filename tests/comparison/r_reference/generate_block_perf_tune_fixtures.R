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
#' The fixture holds the error rates of every block and of every distance,
#' the error rate of every class, the error rates of the votes and of the
#' averaged and of the weighted predictions, the stability of the variables
#' and the predicted classes, so that the comparison of the assessment is
#' exact.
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
capture_env$folds <- list()
NSPACE <- asNamespace("mixOmics")

trace(
  "initialisation_by_svd",
  where = NSPACE,
  exit = quote({
    capture_env$init[[length(capture_env$init) + 1]] <- lapply(
      loadings.A, function(values) as.numeric(values)
    )
  }),
  print = FALSE
)

## The folds that mixOmics draws are captured with a trace of the internal
## routine that stratifies the samples.
trace(
  "stratified.subsampling",
  where = NSPACE,
  exit = quote({
    capture_env$folds[[length(capture_env$folds) + 1]] <- lapply(
      returnValue()$SAMPLE,
      function(fold) as.integer(fold) - 1L
    )
  }),
  print = FALSE
)

reset_init <- function() {
  capture_env$init <- list()
}

reset_folds <- function() {
  capture_env$folds <- list()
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

## The stability of the variables of every block and component.
capture_features <- function(assessment) {
  lapply(assessment$features$stable$nrep1, function(block) {
    lapply(block, function(values) {
      list(
        name = as.character(names(values)),
        count = as.numeric(values)
      )
    })
  })
}

## The predicted classes of every block and distance.
capture_classes <- function(assessment) {
  lapply(assessment$class$nrep1, function(block) {
    lapply(block, function(values) {
      lapply(seq_len(ncol(values)), function(component) {
        as.character(values[, component])
      })
    })
  })
}

## The error rates of every block, of every class and of the votes.
capture_error_rates <- function(assessment) {
  weights <- assessment$weights
  list(
    weights = list(
      values = lapply(seq_len(nrow(weights)), function(row) {
        as.numeric(weights[row, c("comp1", "comp2")])
      }),
      fold = as.integer(weights$fold),
      rep = as.integer(weights$rep),
      block = as.character(weights$block)
    ),
    ## The stability of the variables of every block and component.
    features = capture_features(assessment),
    feature_names = names(assessment$features$stable$nrep1),
    ## The error rate of every block, one matrix per block.
    error_rate = lapply(assessment$error.rate, matrix_to_json),
    error_rate_names = names(assessment$error.rate),
    ## The error rate of every class, one matrix per block and distance.
    error_rate_per_class = lapply(assessment$error.rate.per.class, function(block) {
      lapply(block, matrix_to_json)
    }),
    error_rate_per_class_names = names(assessment$error.rate.per.class),
    ## The error rate of the averaged and of the weighted prediction.
    averaged_predict_error_rate = matrix_to_json(
      assessment$AveragedPredict.error.rate
    ),
    weighted_predict_error_rate = matrix_to_json(
      assessment$WeightedPredict.error.rate
    ),
    ## The error rate of the majority and of the weighted vote.
    majority_vote_error_rate = lapply(
      assessment$MajorityVote.error.rate, matrix_to_json
    ),
    majority_vote_names = names(assessment$MajorityVote.error.rate),
    weighted_vote_error_rate = lapply(
      assessment$WeightedVote.error.rate, matrix_to_json
    ),
    weighted_vote_names = names(assessment$WeightedVote.error.rate),
    ## The predicted classes of every block and distance.
    classes = capture_classes(assessment)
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

## ------------------------------------------------------------------ ##
## The repeated assessment: the folds that mixOmics draws are captured.
## ------------------------------------------------------------------ ##

NREPEAT <- 3L
FOLDS <- 5L

## The error rates of the repeated assessment and of their deviation.
capture_repeated <- function(fit, folds, nrepeat) {
  reset_init()
  reset_folds()
  set.seed(SEED)
  assessment <- perf(
    fit,
    validation = "Mfold", folds = folds, nrepeat = nrepeat,
    dist = "all", seed = SEED
  )
  list(
    folds = capture_env$folds,
    initialisation = capture_env$init,
    error_rate = lapply(assessment$error.rate, matrix_to_json),
    error_rate_sd = lapply(assessment$error.rate.sd, matrix_to_json),
    error_rate_per_class = lapply(
      assessment$error.rate.per.class,
      function(block) lapply(block, matrix_to_json)
    ),
    error_rate_per_class_sd = lapply(
      assessment$error.rate.per.class.sd,
      function(block) lapply(block, matrix_to_json)
    ),
    averaged_predict_error_rate = matrix_to_json(
      assessment$AveragedPredict.error.rate
    ),
    averaged_predict_error_rate_sd = matrix_to_json(
      assessment$AveragedPredict.error.rate.sd
    ),
    weighted_predict_error_rate = matrix_to_json(
      assessment$WeightedPredict.error.rate
    ),
    weighted_predict_error_rate_sd = matrix_to_json(
      assessment$WeightedPredict.error.rate.sd
    ),
    majority_vote_error_rate = lapply(
      assessment$MajorityVote.error.rate, matrix_to_json
    ),
    majority_vote_error_rate_sd = lapply(
      assessment$MajorityVote.error.rate.sd, matrix_to_json
    ),
    weighted_vote_error_rate = lapply(
      assessment$WeightedVote.error.rate, matrix_to_json
    ),
    weighted_vote_error_rate_sd = lapply(
      assessment$WeightedVote.error.rate.sd, matrix_to_json
    ),
    choice_ncomp = lapply(assessment$choice.ncomp, matrix_to_json)
  )
}

repeated_nutri <- capture_repeated(fit_nutri, FOLDS, NREPEAT)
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
    folds = FOLDS,
    nrepeat = NREPEAT,
    distances = c("max.dist", "centroids.dist", "mahalanobis.dist"),
    repetition = repeated_nutri
  ),
  "block_perf_repeat_nutrimouse"
)

repeated_tcga <- capture_repeated(fit_tcga, FOLDS, NREPEAT)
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
    folds = FOLDS,
    nrepeat = NREPEAT,
    distances = c("max.dist", "centroids.dist", "mahalanobis.dist"),
    repetition = repeated_tcga
  ),
  "block_perf_repeat_breastTCGA"
)


## ------------------------------------------------------------------ ##
## The selection of the number of variables: the folds and the
## initialisations are captured as well.
## ------------------------------------------------------------------ ##

## The model selection of the blocks of one dataset.
capture_tune <- function(X, Y, ncomp, test.keepX, design, measure, weighted,
                         folds, nrepeat) {
  reset_folds()
  reset_init()
  set.seed(SEED)
  assessment <- tune.block.splsda(
    X, Y, ncomp = ncomp, test.keepX = test.keepX, design = design,
    validation = "Mfold", folds = folds, nrepeat = nrepeat,
    dist = "max.dist", measure = measure, weighted = weighted,
    seed = SEED
  )
  list(
    folds = capture_env$folds,
    initialisation = capture_env$init,
    error_rate = matrix_to_json(assessment$error.rate),
    error_rate_sd = matrix_to_json(assessment$error.rate.sd),
    error_rate_all = lapply(assessment$error.rate.all, matrix_to_json),
    error_rate_class = lapply(assessment$error.rate.class, matrix_to_json),
    choice_keepX = assessment$choice.keepX,
    choice_ncomp = list(
      ncomp = assessment$choice.ncomp$ncomp,
      values = matrix_to_json(assessment$choice.ncomp$values)
    )
  )
}

## The variants of the selection: the measure and the vote.
TUNE_VARIANTS <- list(
  list(name = "BER_weighted", measure = "BER", weighted = TRUE),
  list(name = "BER_majority", measure = "BER", weighted = FALSE),
  list(name = "overall_weighted", measure = "overall", weighted = TRUE),
  list(name = "overall_majority", measure = "overall", weighted = FALSE)
)

tune_nutri <- list()
for (variant in TUNE_VARIANTS) {
  tune_nutri[[variant$name]] <- capture_tune(
    X_nutri, diet_nutri, ncomp = 2,
    test.keepX = list(gene = c(5, 10), lipid = c(3, 5)),
    design = 1, measure = variant$measure, weighted = variant$weighted,
    folds = FOLDS, nrepeat = NREPEAT
  )
}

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
    ncomp = 2,
    folds = FOLDS,
    nrepeat = NREPEAT,
    test_keepX = list(gene = c(5, 10), lipid = c(3, 5)),
    design = 1,
    variants = tune_nutri
  ),
  "block_tune_nutrimouse"
)

## The blocks of breast.TCGA are reduced to a deterministic subset of their
## variables, so that the selection stays fast.  The number of variables that
## is tested is large enough for the models of the folds to be well
## conditioned.
X_tcga_small <- lapply(X_tcga, function(x) x[, 1:60, drop = FALSE])
test_keepX_tcga <- list(mrna = c(30, 15), mirna = c(27, 13), protein = c(21, 10))

tune_tcga <- list()
for (variant in TUNE_VARIANTS) {
  tune_tcga[[variant$name]] <- capture_tune(
    X_tcga_small, subtype_tcga, ncomp = 2,
    test.keepX = test_keepX_tcga,
    design = 0.1, measure = variant$measure, weighted = variant$weighted,
    folds = FOLDS, nrepeat = NREPEAT
  )
}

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
        names = as.character(colnames(X_tcga_small$mrna)),
        samples = as.character(rownames(X_tcga_small$mrna))
      ),
      mirna = list(
        names = as.character(colnames(X_tcga_small$mirna)),
        samples = as.character(rownames(X_tcga_small$mirna))
      ),
      protein = list(
        names = as.character(colnames(X_tcga_small$protein)),
        samples = as.character(rownames(X_tcga_small$protein))
      )
    ),
    classes = levels(subtype_tcga),
    ncomp = 2,
    folds = FOLDS,
    nrepeat = NREPEAT,
    test_keepX = test_keepX_tcga,
    design = 0.1,
    variants = tune_tcga
  ),
  "block_tune_breastTCGA"
)

untrace("initialisation_by_svd", where = NSPACE)
untrace("stratified.subsampling", where = NSPACE)
