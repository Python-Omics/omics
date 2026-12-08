# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Generate the reference fixtures of the PCA family.
#'
#' The script fits the sparse, independent and sparse independent component
#' analyses of mixOmics, together with the tuning of the PCA, and stores the
#' data that they return, so that the Python implementation can be compared
#' with them.  The figures of the plots are captured as well.
#'
#' The folds of the cross-validation of `tune.spca` are captured with a
#' trace of `spca`: every call of the function receives the rows of the
#' training set, so the test folds can be recovered.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/generate_pca_family_fixtures.R [output_dir]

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
NSPACE <- asNamespace("mixOmics")

## The plots are not drawn and the default device is discarded, so that no
## file is written in the working directory.
options(device = function(...) grDevices::pdf(NULL))
pdf(NULL)

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "capture_helpers.R"))

data(multidrug, package = "mixOmics")
data(liver.toxicity, package = "mixOmics")
data(srbct, package = "mixOmics")
data(nutrimouse, package = "mixOmics")

## ------------------------------------------------------------------ ##
## The captures.
## ------------------------------------------------------------------ ##

capture_env <- new.env()
capture_env$spca_rows <- list()

trace(
  "spca",
  where = as.environment("package:mixOmics"),
  exit = quote({
    capture_env$spca_rows[[length(capture_env$spca_rows) + 1]] <- rownames(X)
  }),
  print = FALSE
)

untrace_spca <- function() {
  untrace("spca", where = as.environment("package:mixOmics"))
}

capture_matrix <- function(values) {
  lapply(seq_len(ncol(values)), function(index) as.numeric(values[, index]))
}

capture_pca_model <- function(object, group = NULL) {
  list(
    keepX = if (is.null(object$keepX)) NULL else as.integer(object$keepX),
    iter = if (is.null(object$iter)) NULL else as.integer(object$iter),
    prop_expl_var = as.numeric(object$prop_expl_var$X),
    cum_var = as.numeric(object$cum.var),
    loadings = capture_matrix(object$loadings$X),
    variates = capture_matrix(object$variates$X),
    names = list(
      X = as.character(object$names$X),
      sample = as.character(object$names$sample)
    ),
    plots = capture_model(
      object, group = group,
      parts = c("indiv", "var", "loadings", "selectvar", "selectvar2")
    )
  )
}

capture_ipca_model <- function(object, group = NULL) {
  result <- capture_pca_model(object, group = group)
  result$kurtosis <- as.numeric(object$kurtosis)
  result$unmixing <- capture_matrix(object$unmixing)
  result$mixing <- capture_matrix(object$mixing)
  result
}

capture_tune_pca <- function(object) {
  list(
    prop_expl_var = as.numeric(object$prop_expl_var$X),
    cum_var = as.numeric(object$cum.var),
    sdev = as.numeric(object$sdev),
    names = list(
      X = as.character(object$names$X),
      sample = as.character(object$names$sample)
    )
  )
}

## The rows of every call of 'spca' are captured; the first call of a
## candidate fits the full data and the next ones fit the training rows of
## every fold.
folds_from_rows <- function(rows, sample_names, folds) {
  train_rows <- rows[-1]
  repetitions <- list()
  for (repetition in seq_len(length(train_rows) %/% folds)) {
    chunk <- train_rows[((repetition - 1) * folds + 1):(repetition * folds)]
    folds_of_repetition <- list()
    for (fold in seq_along(chunk)) {
      train <- match(chunk[[fold]], sample_names)
      test <- setdiff(seq_along(sample_names), train)
      folds_of_repetition[[fold]] <- sort(as.integer(test) - 1L)
    }
    repetitions[[repetition]] <- folds_of_repetition
  }
  repetitions
}

capture_tune_spca <- function(X, ncomp, nrepeat, folds, test_keepX, center, scale) {
  capture_env$spca_rows <- list()
  set.seed(SEED)
  tuning <- tune.spca(
    X, ncomp = ncomp, nrepeat = nrepeat, folds = folds,
    test.keepX = test_keepX, center = center, scale = scale,
    seed = SEED
  )
  rows <- capture_env$spca_rows
  components <- list()
  ## One call of the full data and one call per fold and repetition.
  per_candidate <- 1L + nrepeat * folds
  for (component in seq_len(ncomp)) {
    candidates <- list()
    for (index in seq_along(test_keepX)) {
      start <- (index - 1L) * per_candidate + 1L
      chunk <- rows[start:(start + per_candidate - 1L)]
      candidates[[index]] <- folds_from_rows(chunk, rownames(X), folds)
    }
    components[[component]] <- candidates
  }
  correlations <- list()
  for (component in seq_along(tuning$cor.comp)) {
    frame <- tuning$cor.comp[[component]]
    correlations[[component]] <- list(
      keepX = as.integer(frame$keepX),
      cor_mean = as.numeric(frame$cor.mean),
      cor_sd = as.numeric(frame$cor.sd),
      opt_keepX = as.logical(frame$opt.keepX)
    )
  }
  list(
    folds = components,
    keep_x_grid = as.integer(test_keepX),
    cor_comp = correlations,
    choice_keepX = if (is.numeric(tuning$choice.keepX)) {
      as.integer(tuning$choice.keepX)
    } else {
      as.character(tuning$choice.keepX)
    },
    ncomp = ncomp,
    nrepeat = nrepeat,
    folds_number = folds
  )
}

meta <- list(
  r_version = R.version$version.string,
  mixomics_version = as.character(packageVersion("mixOmics")),
  mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
  seed = SEED
)

## ------------------------------------------------------------------ ##
## multidrug: the sparse model and the tuning of the PCA.
## ------------------------------------------------------------------ ##

X_md <- as.matrix(multidrug$ABC.trans)
group_md <- factor(rep(c("a", "b", "c"), length.out = nrow(X_md)))

set.seed(SEED)
fit_spca_md <- spca(X_md, ncomp = 2, keepX = c(5, 3))
set.seed(SEED)
fit_tune_pca_md <- tune.pca(X_md, ncomp = 3)

write_fixture(
  list(
    meta = meta,
    group = levels(group_md),
    spca = capture_pca_model(fit_spca_md, group = group_md),
    tune_pca = capture_tune_pca(fit_tune_pca_md)
  ),
  "pca_family_multidrug"
)

## ------------------------------------------------------------------ ##
## liver.toxicity: the sparse, the independent and the sparse independent
## models, and the tuning of the sparse model.
## ------------------------------------------------------------------ ##

liver_genes <- sort(unique(c(1:120, 500:560, 1200:1260)))
X_liv <- as.matrix(liver.toxicity$gene[, liver_genes])
group_liv <- factor(rep(c("a", "b", "c"), length.out = nrow(X_liv)))

set.seed(SEED)
fit_spca_liv <- spca(X_liv, ncomp = 2, keepX = c(10, 5))
set.seed(SEED)
fit_spca_liv_unscaled <- spca(X_liv, ncomp = 2, keepX = c(10, 5), scale = FALSE)
set.seed(SEED)
fit_ipca_liv <- ipca(X_liv, ncomp = 2)
set.seed(SEED)
fit_ipca_liv_parallel <- ipca(X_liv, ncomp = 2, mode = "parallel")
set.seed(SEED)
fit_ipca_liv_exp <- ipca(X_liv, ncomp = 2, fun = "exp")
set.seed(SEED)
fit_ipca_liv_three <- ipca(X_liv, ncomp = 3)
set.seed(SEED)
fit_sipca_liv <- sipca(X_liv, ncomp = 2, keepX = c(10, 5))
set.seed(SEED)
fit_sipca_liv_parallel <- sipca(X_liv, ncomp = 2, keepX = c(10, 5), mode = "parallel")
set.seed(SEED)
fit_sipca_liv_exp <- sipca(X_liv, ncomp = 2, keepX = c(10, 5), fun = "exp")
set.seed(SEED)
fit_sipca_liv_three <- sipca(X_liv, ncomp = 3, keepX = c(10, 5, 5))
set.seed(SEED)
fit_tune_pca_liv <- tune.pca(X_liv, ncomp = 3)

## The multilevel design repeats the measurements of every subject.
multilevel_liv <- factor(rep(seq_len(nrow(X_liv) %/% 2), each = 2))
set.seed(SEED)
fit_spca_liv_multilevel <- spca(
  X_liv, ncomp = 2, keepX = c(10, 5), multilevel = multilevel_liv
)

capture_env$spca_rows <- list()
set.seed(SEED)
fit_tune_spca_liv <- capture_tune_spca(
  X_liv, ncomp = 2, nrepeat = 3, folds = 4,
  test_keepX = c(5, 10, 20, 30), center = TRUE, scale = TRUE
)

write_fixture(
  list(
    meta = meta,
    group = levels(group_liv),
    genes = liver_genes - 1L,
    spca = capture_pca_model(fit_spca_liv, group = group_liv),
    spca_unscaled = capture_pca_model(fit_spca_liv_unscaled, group = group_liv),
    spca_multilevel = capture_pca_model(
      fit_spca_liv_multilevel, group = group_liv
    ),
    ipca = capture_ipca_model(fit_ipca_liv, group = group_liv),
    ipca_parallel = capture_ipca_model(fit_ipca_liv_parallel, group = group_liv),
    ipca_exp = capture_ipca_model(fit_ipca_liv_exp, group = group_liv),
    ipca_ncomp3 = capture_ipca_model(fit_ipca_liv_three, group = group_liv),
    sipca = capture_ipca_model(fit_sipca_liv, group = group_liv),
    sipca_parallel = capture_ipca_model(fit_sipca_liv_parallel, group = group_liv),
    sipca_exp = capture_ipca_model(fit_sipca_liv_exp, group = group_liv),
    sipca_ncomp3 = capture_ipca_model(fit_sipca_liv_three, group = group_liv),
    tune_pca = capture_tune_pca(fit_tune_pca_liv),
    tune_spca = fit_tune_spca_liv
  ),
  "pca_family_liver_toxicity"
)

## ------------------------------------------------------------------ ##
## srbct: the sparse model with many variables.
## ------------------------------------------------------------------ ##

srbct_genes <- sort(unique(c(1:120, 400:460, 900:960)))
X_srbct <- as.matrix(srbct$gene[, srbct_genes])
group_srbct <- factor(rep(c("a", "b"), length.out = nrow(X_srbct)))

set.seed(SEED)
fit_spca_srbct <- spca(X_srbct, ncomp = 2, keepX = c(10, 5))

write_fixture(
  list(
    meta = meta,
    group = levels(group_srbct),
    genes = srbct_genes - 1L,
    spca = capture_pca_model(fit_spca_srbct, group = group_srbct)
  ),
  "pca_family_srbct"
)

## ------------------------------------------------------------------ ##
## nutrimouse: the sparse model of the lipids.
## ------------------------------------------------------------------ ##

X_nutri <- as.matrix(nutrimouse$lipid)
group_nutri <- factor(rep(c("a", "b", "c", "d"), length.out = nrow(X_nutri)))

set.seed(SEED)
fit_spca_nutri <- spca(X_nutri, ncomp = 2, keepX = c(10, 5))
set.seed(SEED)
fit_tune_pca_nutri <- tune.pca(X_nutri, ncomp = 3)

write_fixture(
  list(
    meta = meta,
    group = levels(group_nutri),
    spca = capture_pca_model(fit_spca_nutri, group = group_nutri),
    tune_pca = capture_tune_pca(fit_tune_pca_nutri)
  ),
  "pca_family_nutrimouse"
)

## ------------------------------------------------------------------ ##
## diverse.16S: the sparse model with the log-ratio transformation.
## ------------------------------------------------------------------ ##

data(diverse.16S, package = "mixOmics")
X_16s <- as.matrix(diverse.16S$data.TSS)
group_16s <- factor(rep(c("a", "b"), length.out = nrow(X_16s)))

set.seed(SEED)
fit_spca_16s <- spca(
  X_16s, ncomp = 2, keepX = c(10, 5), logratio = "CLR"
)

write_fixture(
  list(
    meta = meta,
    group = levels(group_16s),
    spca_clr = capture_pca_model(fit_spca_16s, group = group_16s)
  ),
  "pca_family_diverse16S"
)

untrace_spca()
