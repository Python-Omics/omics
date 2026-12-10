# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Draw the circular plot of the block models with mixOmics.
#'
#' The script fits the block models of mixOmics with the same initialisation
#' as the fixtures and draws their circular plot with the lines of the
#' expression, so that the figure of Python can be compared with it.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/draw_block_circos.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

SEED <- 42L
CUTOFF <- 0.3

data(nutrimouse, package = "mixOmics")
data(breast.TCGA, package = "mixOmics")

## ------------------------------------------------------------------ ##
## nutrimouse: the gene and the lipid blocks.
## ------------------------------------------------------------------ ##

X_nutri <- list(
  gene = as.matrix(nutrimouse$gene[, 1:40]),
  lipid = as.matrix(nutrimouse$lipid[, 1:20])
)
diet_nutri <- nutrimouse$diet

set.seed(SEED)
fit_nutri <- block.splsda(
  X_nutri, Y = diet_nutri, ncomp = 2,
  keepX = list(gene = c(10, 5), lipid = c(5, 3)), design = 1
)
png(file.path(output_dir, "r_nutrimouse_circos_line_true.png"), width = 800, height = 800)
circosPlot(fit_nutri, comp = c(1, 2), cutoff = CUTOFF, line = TRUE)
dev.off()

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
png(file.path(output_dir, "r_breastTCGA_circos_line_true.png"), width = 800, height = 800)
circosPlot(fit_tcga, comp = c(1, 2), cutoff = CUTOFF, line = TRUE)
dev.off()

cat("done\n")
