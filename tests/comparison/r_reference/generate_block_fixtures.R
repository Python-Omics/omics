# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Generate the reference fixtures of the native block models.
#'
#' The script fits `block.pls`, `block.spls`, `block.plsda` and
#' `block.splsda` with mixOmics and stores the data that they return, so that
#' the Python implementation can be compared with them.  The predictions of
#' the models are captured as well, with the votes of the discriminant ones.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/generate_block_fixtures.R [output_dir]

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
data(linnerud, package = "mixOmics")
data(breast.TCGA, package = "mixOmics")

matrix_to_json <- function(values) {
  lapply(seq_len(nrow(values)), function(row) as.numeric(values[row, ]))
}

## The initialisation of the algorithm is captured with a trace: mixOmics
## initialises the loadings with an approximate singular value decomposition
## whose sign is randomised, so the reference needs it to be reproduced.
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

capture_initialisation <- function() {
  ## One entry per component; the first one is the initialisation of the
  ## first component.
  capture_env$init
}

capture_block <- function(object, initialisation = NULL) {
  blocks <- names(object$X)
  list(
    blocks = blocks,
    ncomp = as.integer(unlist(object$ncomp)),
    mode = as.character(object$mode),
    indY = as.integer(object$indY),
    design = matrix_to_json(object$design),
    scheme = as.character(object$scheme),
    init = as.character(object$init),
    tol = as.numeric(object$tol),
    max_iter = as.integer(object$max.iter),
    iter = as.numeric(unlist(object$iter)),
    crit = as.numeric(unlist(object$crit)),
    scale = as.logical(object$scale),
    variates = lapply(object$variates, matrix_to_json),
    loadings = lapply(object$loadings, matrix_to_json),
    loadings_star = if (is.null(object$loadings.star)) {
      NULL
    } else {
      lapply(object$loadings.star, matrix_to_json)
    },
    ave_x = lapply(object$AVE$AVE_X, as.numeric),
    ave_outer = as.numeric(object$AVE$AVE_outer),
    ave_inner = as.numeric(object$AVE$AVE_inner),
    prop_expl_var = lapply(object$prop_expl_var, as.numeric),
    weights = matrix_to_json(as.matrix(object$weights)),
    weight_names = rownames(as.matrix(object$weights)),
    names = list(
      sample = as.character(object$names$sample),
      blocks = as.character(object$names$blocks),
      colnames = lapply(object$names$colnames, as.character)
    ),
    keepX = if (is.null(object$keepX)) {
      NULL
    } else {
      lapply(object$keepX, function(block) {
        if (is.null(block)) NULL else as.integer(unlist(block))
      })
    },
    initialisation = initialisation,
    classes = if (is.null(object$Y)) {
      NULL
    } else {
      as.character(object$Y)
    },
    ind_mat = if (is.null(object$ind.mat)) {
      NULL
    } else {
      matrix_to_json(object$ind.mat)
    }
  )
}

capture_predict <- function(object, newdata) {
  prediction <- predict(object, newdata = newdata)
  list(
    predict = lapply(prediction$predict, function(values) {
      lapply(seq_len(dim(values)[3]), function(component) {
        matrix_to_json(values[, , component])
      })
    }),
    averaged = if (is.null(prediction$AveragedPredict)) {
      NULL
    } else {
      lapply(seq_len(dim(prediction$AveragedPredict)[3]), function(component) {
        matrix_to_json(prediction$AveragedPredict[, , component])
      })
    },
    weighted = if (is.null(prediction$WeightedPredict)) {
      NULL
    } else {
      lapply(seq_len(dim(prediction$WeightedPredict)[3]), function(component) {
        matrix_to_json(prediction$WeightedPredict[, , component])
      })
    },
    classes = if (is.null(prediction$class)) {
      NULL
    } else {
      lapply(prediction$class, function(distance) {
        lapply(distance, function(values) {
          lapply(seq_len(ncol(values)), function(component) {
            as.character(values[, component])
          })
        })
      })
    },
    majority_vote = if (is.null(prediction$MajorityVote)) {
      NULL
    } else {
      lapply(prediction$MajorityVote, function(values) {
        lapply(seq_len(ncol(values)), function(component) {
          as.character(values[, component])
        })
      })
    },
    weighted_vote = if (is.null(prediction$WeightedVote)) {
      NULL
    } else {
      lapply(prediction$WeightedVote, function(values) {
        lapply(seq_len(ncol(values)), function(component) {
          as.character(values[, component])
        })
      })
    }
  )
}

write_fixture <- function(payload, name) {
  path <- file.path(output_dir, paste0(name, ".json"))
  writeLines(
    toJSON(payload, auto_unbox = TRUE, digits = 16, na = "null"),
    con = path
  )
  cat(sprintf("written: %s (%.1f KB)\n", path, file.info(path)$size / 1024))
}

## ------------------------------------------------------------------ ##
## nutrimouse: the gene and the lipid blocks.
## ------------------------------------------------------------------ ##

X_nutri <- list(
  gene = as.matrix(nutrimouse$gene[, 1:40]),
  lipid = as.matrix(nutrimouse$lipid[, 1:20])
)
Y_nutri <- as.matrix(nutrimouse$lipid[, 1:3])
diet_nutri <- nutrimouse$diet

capture_env$init <- list()
set.seed(SEED)
fit_pls <- block.pls(
  X_nutri, Y = Y_nutri, ncomp = 2, design = 1, mode = "regression"
)
init_pls <- capture_initialisation()
capture_env$init <- list()
set.seed(SEED)
fit_pls_design0 <- block.pls(
  X_nutri, Y = Y_nutri, ncomp = 2, design = 0, mode = "regression"
)
init_pls_design0 <- capture_initialisation()
## The modes of the algorithm need the response to be a block of the data:
## mixOmics does not extend the number of components when the response is
## given apart, and the modes "invariant" and "classic" fail.
X_nutri_modes <- c(X_nutri, list(Y = Y_nutri))
capture_env$init <- list()
set.seed(SEED)
fit_pls_canonical <- block.pls(
  X_nutri_modes, indY = 3, ncomp = 2, design = 1, mode = "canonical"
)
init_pls_canonical <- capture_initialisation()
capture_env$init <- list()
set.seed(SEED)
fit_pls_invariant <- block.pls(
  X_nutri_modes, indY = 3, ncomp = 2, design = 1, mode = "invariant"
)
init_pls_invariant <- capture_initialisation()
capture_env$init <- list()
set.seed(SEED)
fit_pls_classic <- block.pls(
  X_nutri_modes, indY = 3, ncomp = 2, design = 1, mode = "classic"
)
init_pls_classic <- capture_initialisation()
capture_env$init <- list()
set.seed(SEED)
fit_spls <- block.spls(
  X_nutri, Y = Y_nutri, ncomp = 2,
  keepX = list(gene = c(10, 5), lipid = c(5, 3)), keepY = c(2, 2),
  design = 0.1, mode = "regression"
)
init_spls <- capture_initialisation()
capture_env$init <- list()
set.seed(SEED)
fit_plsda <- block.plsda(X_nutri, Y = diet_nutri, ncomp = 2, design = 1)
init_plsda <- capture_initialisation()
capture_env$init <- list()
set.seed(SEED)
fit_splsda <- block.splsda(
  X_nutri, Y = diet_nutri, ncomp = 2,
  keepX = list(gene = c(10, 5), lipid = c(5, 3)), design = 0.1
)
init_splsda <- capture_initialisation()

## A block with missing values.
X_nutri_nan <- X_nutri
X_nutri_nan$gene[1, 1] <- NA
X_nutri_nan$gene[6, 4] <- NA
capture_env$init <- list()
set.seed(SEED)
fit_pls_nan <- block.pls(
  X_nutri_nan, Y = Y_nutri, ncomp = 2, design = 1, mode = "regression"
)
init_pls_nan <- capture_initialisation()

newdata_nutri <- list(
  gene = as.matrix(nutrimouse$gene[1:5, 1:40]),
  lipid = as.matrix(nutrimouse$lipid[1:5, 1:20])
)

## The prediction with a block that is missing and with the blocks in
## another order.
newdata_nutri_missing <- list(
  gene = as.matrix(nutrimouse$gene[1:5, 1:40])
)
newdata_nutri_reordered <- list(
  lipid = as.matrix(nutrimouse$lipid[1:5, 1:20]),
  gene = as.matrix(nutrimouse$gene[1:5, 1:40])
)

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
    response = list(
      names = as.character(colnames(nutrimouse$lipid[, 1:3])),
      samples = as.character(rownames(nutrimouse$lipid[, 1:3]))
    ),
    pls = capture_block(fit_pls, init_pls),
    pls_design0 = capture_block(fit_pls_design0, init_pls_design0),
    pls_canonical = capture_block(fit_pls_canonical, init_pls_canonical),
    pls_invariant = capture_block(fit_pls_invariant, init_pls_invariant),
    pls_classic = capture_block(fit_pls_classic, init_pls_classic),
    spls = capture_block(fit_spls, init_spls),
    plsda = capture_block(fit_plsda, init_plsda),
    splsda = capture_block(fit_splsda, init_splsda),
    pls_nan = capture_block(fit_pls_nan, init_pls_nan),
    predict_pls = capture_predict(fit_pls, newdata_nutri),
    predict_spls = capture_predict(fit_spls, newdata_nutri),
    predict_plsda = capture_predict(fit_plsda, newdata_nutri),
    predict_splsda = capture_predict(fit_splsda, newdata_nutri),
    predict_pls_missing = capture_predict(fit_pls, newdata_nutri_missing),
    predict_pls_reordered = capture_predict(fit_pls, newdata_nutri_reordered)
  ),
  "block_nutrimouse"
)

## ------------------------------------------------------------------ ##
## linnerud: the exercise and the physiological blocks.
## ------------------------------------------------------------------ ##

X_lin <- list(
  exercise = as.matrix(linnerud$exercise),
  physiological = as.matrix(linnerud$physiological)
)

capture_env$init <- list()
set.seed(SEED)
fit_pls_lin <- block.pls(
  X_lin, Y = as.matrix(linnerud$physiological), ncomp = 2,
  design = 1, mode = "regression"
)
init_pls_lin <- capture_initialisation()
capture_env$init <- list()
set.seed(SEED)
fit_spls_lin <- block.spls(
  X_lin, Y = as.matrix(linnerud$physiological), ncomp = 2,
  keepX = list(exercise = c(2, 1), physiological = c(2, 1)), keepY = c(2, 2),
  design = 1, mode = "regression"
)
init_spls_lin <- capture_initialisation()

newdata_lin <- list(
  exercise = as.matrix(linnerud$exercise[1:4, ]),
  physiological = as.matrix(linnerud$physiological[1:4, ])
)

write_fixture(
  list(
    meta = list(
      r_version = R.version$version.string,
      mixomics_version = as.character(packageVersion("mixOmics")),
      mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
      seed = SEED
    ),
    blocks = list(
      exercise = list(
        names = as.character(colnames(linnerud$exercise)),
        samples = as.character(rownames(linnerud$exercise))
      ),
      physiological = list(
        names = as.character(colnames(linnerud$physiological)),
        samples = as.character(rownames(linnerud$physiological))
      )
    ),
    response = list(
      names = as.character(colnames(linnerud$physiological)),
      samples = as.character(rownames(linnerud$physiological))
    ),
    pls = capture_block(fit_pls_lin, init_pls_lin),
    spls = capture_block(fit_spls_lin, init_spls_lin),
    predict_pls = capture_predict(fit_pls_lin, newdata_lin),
    predict_spls = capture_predict(fit_spls_lin, newdata_lin)
  ),
  "block_linnerud"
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

capture_env$init <- list()
set.seed(SEED)
fit_splsda_tcga <- block.splsda(
  X_tcga, Y = subtype_tcga, ncomp = 2, design = 0.1,
  keepX = list(mrna = c(10, 5), mirna = c(5, 3), protein = c(2, 2))
)
init_splsda_tcga <- capture_initialisation()

## The test data of breast.TCGA hold no proteomics: the prediction is made
## with a block that is missing.
newdata_tcga <- list(
  mrna = as.matrix(breast.TCGA$data.test$mrna),
  mirna = as.matrix(breast.TCGA$data.test$mirna)
)
newdata_tcga_reordered <- list(
  mirna = as.matrix(breast.TCGA$data.test$mirna),
  mrna = as.matrix(breast.TCGA$data.test$mrna)
)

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
    test_blocks = list(
      mrna = list(
        names = as.character(colnames(breast.TCGA$data.test$mrna)),
        samples = as.character(rownames(breast.TCGA$data.test$mrna))
      ),
      mirna = list(
        names = as.character(colnames(breast.TCGA$data.test$mirna)),
        samples = as.character(rownames(breast.TCGA$data.test$mirna))
      )
    ),
    classes = levels(subtype_tcga),
    splsda = capture_block(fit_splsda_tcga, init_splsda_tcga),
    predict_splsda = capture_predict(fit_splsda_tcga, newdata_tcga),
    predict_splsda_reordered = capture_predict(
      fit_splsda_tcga, newdata_tcga_reordered
    )
  ),
  "block_breastTCGA"
)
