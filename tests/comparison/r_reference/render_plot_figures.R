# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Export the figures of mixOmics that the notebook compares with Python.
#'
#' The script draws the sample plot with its confidence ellipses, the
#' correlation circle and the loading plot of a discriminant model, and saves
#' them as PNG files, so that the notebook can show them next to the figures
#' of `pythomics`.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/render_plot_figures.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))
suppressPackageStartupMessages(library(ggplot2))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}

SEED <- 42L
SIZE <- c(8, 6)

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

## The figures are saved with their own device; the default one is discarded
## so that no file is written in the working directory.
options(device = function(...) grDevices::pdf(NULL))
pdf(NULL)

save_plot <- function(plot, name) {
  path <- file.path(output_dir, name)
  ggsave(path, plot, width = SIZE[1], height = SIZE[2], dpi = 120)
  cat(sprintf("written: %s\n", path))
}

## The functions of mixOmics draw the plot and return their data; the plot is
## drawn on the current device, so a device is opened to save it.
save_device <- function(name, expression) {
  path <- file.path(output_dir, name)
  grDevices::png(
    path, width = SIZE[1], height = SIZE[2], units = "in", res = 120
  )
  force(expression)
  grDevices::dev.off()
  cat(sprintf("written: %s\n", path))
}

data(nutrimouse, package = "mixOmics")
X_nutri <- as.matrix(nutrimouse$lipid)
y_nutri <- nutrimouse$diet

set.seed(SEED)
fit_plsda <- plsda(X_nutri, y_nutri, ncomp = 2)

save_device(
  "r_plot_indiv.png",
  plotIndiv(
    fit_plsda, comp = c(1, 2), ellipse = TRUE, centroid = TRUE, star = TRUE,
    legend = TRUE
  )
)

save_device("r_plot_var.png", plotVar(fit_plsda, comp = c(1, 2)))

save_device(
  "r_plot_loadings.png",
  plotLoadings(fit_plsda, comp = 1, contrib = "max", method = "mean")
)

## The background of the discriminant model, with the predicted regions.
background <- background.predict(
  fit_plsda, comp.predicted = 2, dist = "max.dist", resolution = 20
)
save_device(
  "r_plot_indiv_background.png",
  plotIndiv(
    fit_plsda, comp = c(1, 2), ellipse = TRUE, centroid = TRUE,
    background = background
  )
)
