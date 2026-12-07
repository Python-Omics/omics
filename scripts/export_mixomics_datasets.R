# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Export mixOmics example datasets to compressed CSV files.
#'
#' Reads the ``.rda`` datasets shipped with mixOmics and writes one
#' ``<dataset>_<element>.csv.gz`` file per element into
#' ``pythomics/datasets/data``. Matrices keep their row and column names,
#' factors are written as integer codes plus a ``levels`` sidecar, and
#' numeric values are written with 17 significant digits so that they
#' round-trip exactly to IEEE-754 doubles.
#'
#' Usage:
#'   Rscript scripts/export_mixomics_datasets.R [output_directory]
#'
#' @keywords internal

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) args[[1]] else file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
  "pythomics", "datasets", "data"
)
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

options(digits = 17, scipen = 999)

write_matrix <- function(matrix, path) {
  matrix <- as.matrix(matrix)
  frame <- as.data.frame(matrix, check.names = FALSE)
  rownames(frame) <- rownames(matrix)
  if (is.null(rownames(frame))) {
    rownames(frame) <- as.character(seq_len(nrow(matrix)))
  }
  lines <- capture.output(write.csv(frame, row.names = TRUE, quote = TRUE))
  connection <- gzfile(path, open = "wt")
  writeLines(lines, connection)
  close(connection)
}

write_factor <- function(factor, path) {
  codes <- as.integer(factor)
  frame <- data.frame(value = codes)
  lines <- capture.output(write.csv(frame, row.names = FALSE, quote = TRUE))
  connection <- gzfile(path, open = "wt")
  writeLines(lines, connection)
  close(connection)
  writeLines(levels(factor), paste0(path, ".levels"))
}

write_list <- function(values, path) {
  elements <- names(values)
  frame <- data.frame(values, stringsAsFactors = FALSE, check.names = FALSE)
  lines <- capture.output(write.csv(frame, row.names = FALSE, quote = TRUE))
  connection <- gzfile(path, open = "wt")
  writeLines(lines, connection)
  close(connection)
  writeLines(elements, paste0(path, ".names"))
}

export_dataset <- function(name, elements) {
  data(list = name, package = "mixOmics")
  object <- get(name)
  for (element in elements) {
    value <- object[[element]]
    path <- file.path(output_dir, sprintf("%s_%s.csv.gz", name, element))
    if (is.matrix(value) || is.data.frame(value)) {
      write_matrix(value, path)
    } else if (is.factor(value)) {
      write_factor(value, path)
    } else if (is.list(value)) {
      write_list(value, path)
    } else if (is.numeric(value)) {
      frame <- data.frame(value = as.numeric(value))
      lines <- capture.output(write.csv(frame, row.names = FALSE, quote = TRUE))
      connection <- gzfile(path, open = "wt")
      writeLines(lines, connection)
      close(connection)
    } else {
      stop(sprintf("Unsupported element type for %s$%s", name, element))
    }
  }
  cat(sprintf("exported %s -> %s\n", name, output_dir))
}

export_dataset("linnerud", c("exercise", "physiological"))
export_dataset("nutrimouse", c("gene", "lipid", "diet", "genotype"))
export_dataset("multidrug", c("ABC.trans", "compound", "cell.line", "comp.name"))
export_dataset("liver.toxicity", c("gene", "clinic", "treatment"))
export_dataset("diverse.16S", c("data.TSS", "data.raw", "taxonomy", "indiv", "bodysite", "sample"))
export_dataset("srbct", c("gene", "class"))

cat("done\n")
