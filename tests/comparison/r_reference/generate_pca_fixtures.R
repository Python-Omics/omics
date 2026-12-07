# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Generate PCA reference fixtures from mixOmics.
#'
#' Writes one ``pca_fixtures_<group>.json`` file per group of cases, so that
#' every file stays small. The fixtures cover the complete-data (SVD), NIPALS,
#' CLR, ILR and multilevel branches, the ``center``/``scale`` options and the
#' validation errors. Every file records the version of R and mixOmics used and
#' the fixed random seed of the cases that inject missing values.
#'
#' Large processed matrices are stored as a numeric digest (sum, sum of
#' squares, column means and row means) instead of the full matrix; the
#' remaining outputs (loadings, variates, sdev, explained variance) are stored
#' in full.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/generate_pca_fixtures.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) args[[1]] else dirname(
  sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
)

SEED <- 42L
MAX_FULL_CELLS <- 20000L

m2list <- function(x) {
  x <- as.matrix(x)
  unname(split(x, row(x)))
}

digest <- function(x) {
  x <- as.matrix(x)
  list(
    sum = sum(x),
    sum_squares = sum(x ^ 2),
    col_mean = as.numeric(colMeans(x, na.rm = TRUE)),
    row_mean = as.numeric(rowMeans(x, na.rm = TRUE)),
    na = as.integer(sum(is.na(x)))
  )
}

fit_fixture <- function(fit) {
  cells <- nrow(fit$X) * ncol(fit$X)
  within_cells <- if (is.null(fit$Xw)) 0L else nrow(fit$Xw) * ncol(fit$Xw)
  list(
    X = if (cells <= MAX_FULL_CELLS) m2list(fit$X) else NULL,
    X_digest = if (cells <= MAX_FULL_CELLS) NULL else digest(fit$X),
    ncomp = as.integer(fit$ncomp),
    center = if (isFALSE(fit$center)) FALSE else as.numeric(fit$center),
    scale = if (isFALSE(fit$scale)) FALSE else as.numeric(fit$scale),
    names = list(
      X = as.character(fit$names$X),
      sample = as.character(fit$names$sample)
    ),
    sdev = as.numeric(fit$sdev),
    loadings = m2list(fit$loadings$X),
    variates = m2list(fit$variates$X),
    prop_expl_var = as.numeric(fit$prop_expl_var$X),
    var_tot = as.numeric(fit$var.tot),
    cum_var = as.numeric(fit$cum.var),
    Xw = if (is.null(fit$Xw) || within_cells > MAX_FULL_CELLS) {
      NULL
    } else {
      m2list(fit$Xw)
    },
    Xw_digest = if (is.null(fit$Xw) || within_cells <= MAX_FULL_CELLS) {
      NULL
    } else {
      digest(fit$Xw)
    },
    design = if (is.null(fit$design)) NULL else as.numeric(fit$design$multilevel)
  )
}

error_fixture <- function(expr) {
  message <- tryCatch({
    force(expr)
    NA_character_
  }, error = function(e) conditionMessage(e))
  if (is.na(message)) {
    stop("Expected an error but the expression succeeded.")
  }
  message
}

data(multidrug, package = "mixOmics")
data(nutrimouse, package = "mixOmics")
data(diverse.16S, package = "mixOmics")
data(liver.toxicity, package = "mixOmics")
data(linnerud, package = "mixOmics")

groups <- list()
groups$linnerud <- list(
  linnerud_default = list(
    dataset = "linnerud",
    element = "exercise",
    arguments = list(ncomp = 3),
    fit = fit_fixture(pca(linnerud$exercise, ncomp = 3))
  ),
  linnerud_scaled = list(
    dataset = "linnerud",
    element = "exercise",
    arguments = list(ncomp = 3, scale = TRUE),
    fit = fit_fixture(pca(linnerud$exercise, ncomp = 3, scale = TRUE))
  ),
  linnerud_uncentered = list(
    dataset = "linnerud",
    element = "exercise",
    arguments = list(ncomp = 3, center = FALSE),
    fit = fit_fixture(pca(linnerud$exercise, ncomp = 3, center = FALSE))
  ),
  linnerud_vector_options = list(
    dataset = "linnerud",
    element = "exercise",
    arguments = list(
      ncomp = 2, center = c(0, 0, 0), scale = c(2, 2, 2)
    ),
    fit = fit_fixture(pca(
      linnerud$exercise, ncomp = 2, center = c(0, 0, 0), scale = c(2, 2, 2)
    ))
  ),
  linnerud_ncomp_null = list(
    dataset = "linnerud",
    element = "exercise",
    arguments = list(ncomp = NULL),
    fit = fit_fixture(pca(linnerud$exercise, ncomp = NULL))
  )
)

groups$multidrug <- list(
  multidrug_nipals = list(
    dataset = "multidrug",
    element = "ABC.trans",
    arguments = list(ncomp = 4, scale = TRUE),
    fit = fit_fixture(pca(multidrug$ABC.trans, ncomp = 4, scale = TRUE))
  )
)

set.seed(SEED)
nutri_lipid <- as.matrix(nutrimouse$lipid)
nutri_lipid_missing <- nutri_lipid
na_index <- sample(seq_along(nutri_lipid_missing), size = 20)
nutri_lipid_missing[na_index] <- NA
nutri_lipid_imputed <- impute.nipals(nutri_lipid_missing, ncomp = 10)

groups$nutrimouse <- list(
  nutrimouse_nipals = list(
    dataset = "nutrimouse",
    element = "lipid",
    arguments = list(ncomp = 2, scale = TRUE),
    seed = SEED,
    na_index = as.integer(na_index),
    fit = fit_fixture(pca(nutri_lipid_missing, ncomp = 2, scale = TRUE))
  ),
  nutrimouse_imputed = list(
    dataset = "nutrimouse",
    element = "lipid",
    arguments = list(ncomp = 2, scale = TRUE),
    seed = SEED,
    na_index = as.integer(na_index),
    imputed = m2list(nutri_lipid_imputed),
    fit = fit_fixture(pca(nutri_lipid_imputed, ncomp = 2, scale = TRUE))
  )
)

groups$diverse16S <- list(
  diverse_clr = list(
    dataset = "diverse.16S",
    element = "data.TSS",
    arguments = list(ncomp = 3, logratio = "CLR"),
    fit = fit_fixture(pca(diverse.16S$data.TSS, ncomp = 3, logratio = "CLR"))
  ),
  diverse_clr_multilevel = list(
    dataset = "diverse.16S",
    element = "data.TSS",
    arguments = list(ncomp = 3, logratio = "CLR", multilevel = "sample"),
    fit = fit_fixture(pca(
      diverse.16S$data.TSS, ncomp = 3, logratio = "CLR",
      multilevel = diverse.16S$sample
    ))
  )
)

ilr_input <- matrix(
  c(
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
    2.0, 3.0, 5.0, 7.0, 11.0, 13.0,
    4.0, 1.0, 9.0, 2.0, 6.0, 8.0,
    3.0, 8.0, 2.0, 5.0, 4.0, 7.0
  ),
  nrow = 6,
  byrow = TRUE
)
groups$small <- list(
  small_ilr = list(
    dataset = "small_ilr",
    element = "compositional",
    arguments = list(ncomp = 2, logratio = "ILR"),
    input = m2list(ilr_input),
    fit = fit_fixture(pca(ilr_input, ncomp = 2, logratio = "ILR"))
  )
)

groups$liver_toxicity <- list(
  liver_scaled = list(
    dataset = "liver.toxicity",
    element = "gene",
    arguments = list(ncomp = 3, scale = TRUE),
    fit = fit_fixture(pca(liver.toxicity$gene, ncomp = 3, scale = TRUE))
  ),
  liver_unscaled = list(
    dataset = "liver.toxicity",
    element = "gene",
    arguments = list(ncomp = 3, scale = FALSE),
    fit = fit_fixture(pca(liver.toxicity$gene, ncomp = 3, scale = FALSE))
  )
)

groups$errors <- list(
  errors = list(
    ncomp_negative = error_fixture(pca(linnerud$exercise, ncomp = -1)),
    ncomp_too_large = error_fixture(pca(linnerud$exercise, ncomp = 99)),
    max_iter_invalid = error_fixture(pca(linnerud$exercise, max.iter = 0)),
    tol_invalid = error_fixture(pca(linnerud$exercise, tol = -1)),
    center_invalid = error_fixture(pca(linnerud$exercise, center = "a")),
    center_wrong_length = error_fixture(pca(linnerud$exercise, center = c(1, 2))),
    scale_invalid = error_fixture(pca(linnerud$exercise, scale = "a")),
    logratio_invalid = error_fixture(pca(linnerud$exercise, logratio = "bad")),
    logratio_negative = error_fixture(
      pca(linnerud$exercise - 100, logratio = "CLR")
    ),
    zero_variance = error_fixture({
      constant <- linnerud$exercise
      constant[, 2] <- 3
      pca(constant, scale = TRUE)
    }),
    multilevel_rows = error_fixture(
      pca(linnerud$exercise, multilevel = c(1, 2))
    ),
    multilevel_columns = error_fixture(
      pca(linnerud$exercise, multilevel = data.frame(a = 1:20, b = 1:20))
    )
  )
)

session <- sessionInfo()
for (group in names(groups)) {
  fixture <- list(
    meta = list(
      generator = "tests/comparison/r_reference/generate_pca_fixtures.R",
      group = group,
      r_version = session$R.version$version.string,
      mixomics_version = as.character(packageVersion("mixOmics")),
      mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
      r_platform = session$platform,
      seed = SEED,
      rotation_equals_loadings = TRUE,
      x_equals_variates = TRUE
    ),
    cases = groups[[group]]
  )
  path <- file.path(output_dir, sprintf("pca_fixtures_%s.json", group))
  writeLines(
    jsonlite::toJSON(fixture, auto_unbox = TRUE, digits = 16, na = "null"),
    con = path
  )
  cat(sprintf("written: %s (%.1f KB)\n", path, file.info(path)$size / 1024))
}
