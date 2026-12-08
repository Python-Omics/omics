# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Export the figures of the PCA family that the notebook compares with
#' Python.
#'
#' The script draws the sample plot, the correlation circle and the loading
#' plot of the sparse, the independent and the sparse independent models, and
#' saves them as PNG files, so that the notebook can show them next to the
#' figures of `pythomics`.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/render_pca_family_figures.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

SEED <- 42L
SIZE <- c(8, 6)

## The figures are saved with their own device; the default one is discarded
## so that no file is written in the working directory.
options(device = function(...) grDevices::pdf(NULL))
pdf(NULL)

save_device <- function(name, expression) {
  path <- file.path(output_dir, name)
  grDevices::png(
    path, width = SIZE[1], height = SIZE[2], units = "in", res = 120
  )
  force(expression)
  grDevices::dev.off()
  cat(sprintf("written: %s\n", path))
}

data(liver.toxicity, package = "mixOmics")
liver_genes <- sort(unique(c(1:120, 500:560, 1200:1260)))
X_liv <- as.matrix(liver.toxicity$gene[, liver_genes])
group_liv <- factor(rep(c("a", "b", "c"), length.out = nrow(X_liv)))

set.seed(SEED)
fit_spca <- spca(X_liv, ncomp = 2, keepX = c(10, 5))
set.seed(SEED)
fit_ipca <- ipca(X_liv, ncomp = 2)
set.seed(SEED)
fit_sipca <- sipca(X_liv, ncomp = 2, keepX = c(10, 5))

for (name in c("spca", "ipca", "sipca")) {
  fit <- get(paste0("fit_", name))
  save_device(
    paste0("r_", name, "_indiv.png"),
    plotIndiv(
      fit, comp = c(1, 2), group = group_liv, ellipse = TRUE, centroid = TRUE
    )
  )
  save_device(
    paste0("r_", name, "_var.png"),
    plotVar(fit, comp = c(1, 2))
  )
  save_device(
    paste0("r_", name, "_loadings.png"),
    plotLoadings(fit, comp = 1)
  )
}
