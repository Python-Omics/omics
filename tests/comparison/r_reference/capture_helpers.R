# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Helpers to capture the data that the plots of mixOmics return.
#'
#' The file is sourced by the generators of the fixtures, so that every
#' generator stores the data of the plots in the same way.

to_list <- function(values) {
  if (is.null(values)) {
    return(list())
  }
  if (is.data.frame(values)) {
    return(lapply(values, function(column) {
      if (is.numeric(column)) as.numeric(column) else as.character(column)
    }))
  }
  if (is.list(values)) {
    return(to_list(values))
  }
  if (is.numeric(values)) {
    return(as.numeric(values))
  }
  as.character(values)
}

char_column <- function(values, name) {
  if (is.null(values) || !(name %in% names(values))) {
    return(character(0))
  }
  as.character(values[[name]])
}

num_column <- function(values, name) {
  if (is.null(values) || !(name %in% names(values))) {
    return(numeric(0))
  }
  as.numeric(values[[name]])
}

## The plots of mixOmics do not support every model; the error is recorded so
## that the Python implementation can be compared with it.
safe_capture <- function(expression) {
  tryCatch(
    expression,
    error = function(e) list(error = as.character(conditionMessage(e)))
  )
}

capture_indiv <- function(object, group = NULL, rep.space = NULL) {
  ## The group is only passed when it is given: mixOmics checks whether the
  ## argument is missing.  The representation space is only passed when it is
  ## given, so that the default of mixOmics is used.
  arguments <- list(
    object,
    ellipse = TRUE, centroid = TRUE, star = TRUE,
    legend = TRUE, plot = FALSE
  )
  if (!is.null(rep.space)) {
    arguments$rep.space <- rep.space
  }
  if (!is.null(group)) {
    arguments$group <- group
  }
  result <- do.call(plotIndiv, arguments)
  df <- result$df
  ellipse <- result$df.ellipse
  list(
    df = to_list(df),
    df_ellipse = to_list(ellipse),
    df_block = char_column(df, "Block"),
    df_group = char_column(df, "group"),
    df_names = char_column(df, "names"),
    df_col = char_column(df, "col"),
    df_x0 = num_column(df, "x0"),
    df_y0 = num_column(df, "y0"),
    df_ellipse_block = char_column(ellipse, "Block"),
    df_ellipse_level = num_column(ellipse, "ellipse.level"),
    levels = if (is.null(df)) character(0) else levels(factor(df$group)),
    col_per_group = as.character(result$col.per.group),
    title = as.character(result$title)
  )
}

capture_var <- function(object, ...) {
  result <- plotVar(object, plot = FALSE, ...)
  list(
    df = to_list(result),
    names = rownames(result),
    block = char_column(result, "Block"),
    col = char_column(result, "col"),
    variables = char_column(result, "names")
  )
}

capture_loadings <- function(object, ..., ndisplay = NULL,
                             contrib = NULL, method = NULL) {
  arguments <- list(object, plot = FALSE)
  if (!is.null(ndisplay)) {
    arguments$ndisplay <- ndisplay
  }
  if (!is.null(contrib)) {
    arguments$contrib <- contrib
    arguments$method <- if (is.null(method)) "mean" else method
  }
  result <- do.call(plotLoadings, arguments)
  if (is.data.frame(result)) {
    ## pca returns a single data frame with the importance and the names.
    return(list(
      kind = "data.frame",
      blocks = "X",
      df = list(to_list(result)),
      rownames = list(rownames(result)),
      variables = list(char_column(result, "names")),
      colnames = list(colnames(result)),
      col = list(character(0)),
      group = list(character(0))
    ))
  }
  blocks <- names(result)
  list(
    kind = "list",
    blocks = blocks,
    df = lapply(blocks, function(block) to_list(result[[block]])),
    rownames = lapply(blocks, function(block) rownames(result[[block]])),
    variables = lapply(blocks, function(block) rownames(result[[block]])),
    colnames = lapply(blocks, function(block) colnames(result[[block]])),
    col = lapply(blocks, function(block) char_column(result[[block]], "color")),
    group = lapply(blocks, function(block) {
      char_column(result[[block]], "GroupContrib")
    })
  )
}

capture_selectvar <- function(object, ...) {
  result <- selectVar(object, ...)
  if (!is.null(result$X)) {
    ## The regression models return one entry per block.
    blocks <- setdiff(names(result), "comp")
    return(list(
      blocks = blocks,
      names = lapply(blocks, function(block) as.character(result[[block]]$name)),
      values = lapply(
        blocks, function(block) as.numeric(unlist(result[[block]]$value))
      )
    ))
  }
  ## The discriminant models return a single entry with the selected variables
  ## of the first component.
  values <- result$value
  if (is.matrix(values)) {
    values <- values[1, ]
  }
  list(
    blocks = "X",
    names = as.character(result$name),
    values = as.numeric(unlist(values))
  )
}

capture_model <- function(object, group = NULL,
                          parts = c("indiv", "indiv_multi", "indiv_xy", "var",
                                    "loadings", "loadings_contrib",
                                    "loadings_min", "selectvar",
                                    "selectvar2")) {
  result <- list()
  if ("indiv" %in% parts) {
    result$indiv <- tryCatch(
      capture_indiv(object, group = group),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  if ("indiv_multi" %in% parts) {
    result$indiv_multi <- tryCatch(
      capture_indiv(object, group = group, rep.space = "multi"),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  if ("indiv_xy" %in% parts) {
    result$indiv_xy <- tryCatch(
      capture_indiv(object, group = group, rep.space = "XY-variate"),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  if ("var" %in% parts) {
    result$var <- tryCatch(
      capture_var(object),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  if ("loadings" %in% parts) {
    result$loadings <- tryCatch(
      capture_loadings(object),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  if ("loadings_contrib" %in% parts) {
    result$loadings_contrib <- tryCatch(
      capture_loadings(object, contrib = "max", method = "mean"),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  if ("loadings_min" %in% parts) {
    result$loadings_min <- tryCatch(
      capture_loadings(object, contrib = "min", method = "median"),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  if ("selectvar" %in% parts) {
    result$selectvar <- tryCatch(
      capture_selectvar(object, comp = 1),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  if ("selectvar2" %in% parts) {
    result$selectvar2 <- tryCatch(
      capture_selectvar(object, comp = 2),
      error = function(e) list(error = as.character(conditionMessage(e)))
    )
  }
  result
}

write_fixture <- function(payload, name) {
  path <- file.path(output_dir, paste0(name, ".json"))
  writeLines(
    jsonlite::toJSON(payload, auto_unbox = TRUE, digits = 16, na = "null"),
    con = path
  )
  cat(sprintf("written: %s (%.1f KB)\n", path, file.info(path)$size / 1024))
}

matrix_to_json <- function(values) {
  as.matrix(values)
}

columns_to_json <- function(values) {
  ## One list of numbers per column of a matrix.
  lapply(seq_len(ncol(values)), function(index) as.numeric(values[, index]))
}
