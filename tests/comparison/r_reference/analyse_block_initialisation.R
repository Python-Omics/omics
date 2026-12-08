# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Show why the block models of mixOmics need their initialisation.
#'
#' The block engine of mixOmics initialises the loadings of every block with
#' `initsvd`, which uses an approximate singular value decomposition
#' (`svds`) whose sign is randomised.  The iteration is not convex, so the
#' sign of the initialisation decides which solution is found.
#'
#' The script writes the initialisation that mixOmics used, so that the
#' Python implementation can be fitted with it and reproduce the results of R.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/analyse_block_initialisation.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))
suppressPackageStartupMessages(library(jsonlite))

## The approximate singular value decomposition of R is the one of the
## 'RSpectra' package, which mixOmics imports.
if (!exists("svds")) {
  suppressPackageStartupMessages(library(RSpectra))
}

approx_svd <- function(x) {
  if (ncol(x) > 3) {
    if (nrow(x) >= ncol(x)) {
      svds(x, k = 1, nu = 1, nv = 1)$v
    } else {
      svds(x, k = 1, nu = 1, nv = 1)$u
    }
  } else {
    if (nrow(x) >= ncol(x)) {
      svd(x, nu = 0, nv = 1)$v
    } else {
      svd(x, nu = 1, nv = 0)$u
    }
  }
}

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

data(nutrimouse, package = "mixOmics")

X_nutri <- list(
  gene = as.matrix(nutrimouse$gene[, 1:40]),
  lipid = as.matrix(nutrimouse$lipid[, 1:20])
)
Y_nutri <- as.matrix(nutrimouse$lipid[, 1:3])

## The initialisation of the engine, with the approximate and with the exact
## singular value decomposition.
A <- c(X_nutri, list(Y = Y_nutri))
scaled <- lapply(A, function(x) scale(x, center = TRUE, scale = TRUE))
initialisation <- lapply(scaled, approx_svd)
exact <- lapply(scaled, function(x) {
  if (nrow(x) >= ncol(x)) {
    svd(x, nu = 0, nv = 1)$v
  } else {
    svd(x, nu = 1, nv = 0)$u
  }
})

cat("The approximate and the exact singular value decomposition:\n")
for (index in seq_along(initialisation)) {
  cat(
    sprintf(
      "  block %d: correlation %.6f, maximum difference %.6f\n",
      index,
      cor(as.vector(initialisation[[index]]), as.vector(exact[[index]])),
      max(abs(as.vector(initialisation[[index]]) - as.vector(exact[[index]])))
    )
  )
}

## The sign of the approximate decomposition is randomised: two calls with
## different seeds give different signs.
set.seed(1)
first <- approx_svd(scaled[[2]])
set.seed(2)
second <- approx_svd(scaled[[2]])
cat(
  sprintf(
    "The sign of the randomised decomposition: %.6f and %.6f\n",
    first[1], second[1]
  )
)

writeLines(
  toJSON(
    lapply(initialisation, function(x) as.numeric(x)),
    auto_unbox = TRUE, digits = 16
  ),
  con = file.path(output_dir, "block_initialisation.json")
)
cat("written:", file.path(output_dir, "block_initialisation.json"), "\n")
