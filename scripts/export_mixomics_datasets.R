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
#' data frames keep their column types (factor columns are written as integer
#' codes), factors are written as integer codes plus a ``.levels.json``
#' sidecar, and numeric values are written with 17 significant digits so that
#' they round-trip exactly to IEEE-754 doubles.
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

write_lines <- function(lines, path) {
  connection <- gzfile(path, open = "wt")
  writeLines(lines, connection)
  close(connection)
}

#' Render numeric columns with 17 significant digits.
#'
#' `write.table` formats a numeric column with a common format for the whole
#' vector, which truncates the precision of the smallest values. Writing each
#' value with `%.17g` keeps every double exactly recoverable.
text_columns <- function(columns) {
  rendered <- list()
  for (name in names(columns)) {
    column <- columns[[name]]
    if (is.numeric(column) && !is.integer(column)) {
      rendered[[name]] <- sprintf("%.17g", as.numeric(column))
    } else {
      rendered[[name]] <- column
    }
  }
  rendered
}

write_frame <- function(frame, path, row_names = TRUE) {
  lines <- capture.output(
    write.csv(frame, row.names = row_names, quote = TRUE)
  )
  write_lines(lines, path)
}

write_sidecar <- function(payload, path) {
  writeLines(
    jsonlite::toJSON(payload, auto_unbox = TRUE, digits = 17),
    con = path
  )
}

write_matrix <- function(matrix, path) {
  matrix <- as.matrix(matrix)
  frame <- as.data.frame(matrix, check.names = FALSE)
  frame <- as.data.frame(
    text_columns(as.list(frame)), stringsAsFactors = FALSE, check.names = FALSE
  )
  rownames(frame) <- rownames(matrix)
  if (is.null(rownames(frame))) {
    rownames(frame) <- as.character(seq_len(nrow(matrix)))
  }
  write_frame(frame, path)
}

write_data_frame <- function(frame, path) {
  columns <- list()
  factor_levels <- list()
  for (name in names(frame)) {
    column <- frame[[name]]
    if (is.factor(column)) {
      factor_levels[[name]] <- levels(column)
      columns[[name]] <- as.integer(column)
    } else {
      columns[[name]] <- column
    }
  }
  exported <- as.data.frame(
    text_columns(columns), stringsAsFactors = FALSE, check.names = FALSE
  )
  rownames(exported) <- rownames(frame)
  if (is.null(rownames(exported))) {
    rownames(exported) <- as.character(seq_len(nrow(frame)))
  }
  write_frame(exported, path)
  write_sidecar(factor_levels, paste0(path, ".levels.json"))
}

write_factor <- function(factor, path) {
  frame <- data.frame(value = as.integer(factor))
  write_frame(frame, path, row_names = FALSE)
  write_sidecar(list(value = levels(factor)), paste0(path, ".levels.json"))
}

write_list <- function(values, path) {
  elements <- names(values)
  frame <- data.frame(values, stringsAsFactors = FALSE, check.names = FALSE)
  write_frame(frame, path, row_names = FALSE)
  write_sidecar(list(elements = elements), paste0(path, ".names.json"))
}

export_dataset <- function(name, elements) {
  data(list = name, package = "mixOmics")
  object <- get(name)
  for (element in elements) {
    value <- object[[element]]
    path <- file.path(output_dir, sprintf("%s_%s.csv.gz", name, element))
    if (is.data.frame(value)) {
      write_data_frame(value, path)
    } else if (is.matrix(value)) {
      write_matrix(value, path)
    } else if (is.factor(value)) {
      write_factor(value, path)
    } else if (is.list(value)) {
      write_list(value, path)
    } else if (is.numeric(value)) {
      frame <- data.frame(value = sprintf("%.17g", as.numeric(value)))
      write_frame(frame, path, row_names = FALSE)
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

#' The DIABLO example of mixOmics is a list of two lists, the training and
#' the test data, with one matrix per block.  Every block is written in its own
#' file, with the name of the part and of the block.
export_breast_tcga <- function() {
  data("breast.TCGA", package = "mixOmics")
  object <- get("breast.TCGA")
  for (part in names(object)) {
    for (block in names(object[[part]])) {
      value <- object[[part]][[block]]
      path <- file.path(
        output_dir, sprintf("breast.TCGA_%s_%s.csv.gz", part, block)
      )
      if (is.data.frame(value)) {
        write_data_frame(value, path)
      } else if (is.matrix(value)) {
        write_matrix(value, path)
      } else if (is.factor(value)) {
        write_factor(value, path)
      } else {
        stop(sprintf("Unsupported element type for breast.TCGA$%s$%s", part, block))
      }
    }
  }
  cat("exported breast.TCGA ->", output_dir, "\n")
}

export_breast_tcga()

cat("done\n")
