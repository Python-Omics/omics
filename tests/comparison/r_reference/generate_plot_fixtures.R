# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Generate the reference fixtures of the sample, variable and loading plots.
#'
#' The script fits the models of mixOmics, calls `plotIndiv`, `plotVar`,
#' `plotLoadings` and `selectVar` and stores the data that they return, so
#' that the Python implementation can be compared with them.  The fixtures are
#' written per dataset, so that the cases of the next session can be added
#' without rewriting the script.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/generate_plot_fixtures.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}

SEED <- 42L

## The plots are not drawn: the device is discarded.
pdf(NULL)

## mixOmics 6.39.0 does not register a method of 'selectVar' for the
## canonical correlation models; the workaround of the upstream issue is used
## to compare the selection with the Python implementation.
selectVar.rcc <- mixOmics:::selectVar.mixo_pls
registerS3method("selectVar", "rcc", selectVar.rcc)

data(linnerud, package = "mixOmics")
data(nutrimouse, package = "mixOmics")
data(srbct, package = "mixOmics")
data(liver.toxicity, package = "mixOmics")
data(multidrug, package = "mixOmics")

## ------------------------------------------------------------------ ##
## Helpers.
## ------------------------------------------------------------------ ##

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

capture_indiv <- function(object, group = NULL, rep.space = "multi") {
  ## The group is only passed when it is given: mixOmics checks whether the
  ## argument is missing.
  arguments <- list(
    object, rep.space = rep.space,
    ellipse = TRUE, centroid = TRUE, star = TRUE,
    legend = TRUE, plot = FALSE
  )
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
                          parts = c("indiv", "indiv_xy", "var",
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

meta <- list(
  r_version = R.version$version.string,
  mixomics_version = as.character(packageVersion("mixOmics")),
  mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
  seed = SEED
)

## ------------------------------------------------------------------ ##
## linnerud: the regression and the canonical correlation models.
## ------------------------------------------------------------------ ##

X_lin <- as.matrix(linnerud$exercise)
Y_lin <- as.matrix(linnerud$physiological)
group_lin <- factor(rep(c("a", "b", "c"), length.out = nrow(X_lin)))

set.seed(SEED)
fit_pls_lin <- pls(X_lin, Y_lin, ncomp = 2)
set.seed(SEED)
fit_rcc_lin <- rcc(X_lin, Y_lin, ncomp = 2, lambda1 = 0.1, lambda2 = 0.1)

write_fixture(
  list(
    meta = meta,
    group = levels(group_lin),
    pls = capture_model(fit_pls_lin, group = group_lin),
    rcc = capture_model(fit_rcc_lin, group = group_lin)
  ),
  "plots_linnerud"
)

## ------------------------------------------------------------------ ##
## nutrimouse: the discriminant models and the principal components.
## ------------------------------------------------------------------ ##

X_nutri <- as.matrix(nutrimouse$lipid)
y_nutri <- nutrimouse$diet
group_nutri <- factor(rep(c("a", "b", "c", "d"), length.out = nrow(X_nutri)))

set.seed(SEED)
fit_plsda_nutri <- plsda(X_nutri, y_nutri, ncomp = 2)
set.seed(SEED)
fit_splsda_nutri <- splsda(X_nutri, y_nutri, ncomp = 2, keepX = c(5, 3))
set.seed(SEED)
fit_pca_nutri <- pca(X_nutri, ncomp = 2)

write_fixture(
  list(
    meta = meta,
    group = levels(group_nutri),
    plsda = capture_model(fit_plsda_nutri),
    splsda = capture_model(fit_splsda_nutri),
    pca = capture_model(fit_pca_nutri, group = group_nutri)
  ),
  "plots_nutrimouse"
)

## ------------------------------------------------------------------ ##
## srbct: the discriminant models with many variables.
## ------------------------------------------------------------------ ##

X_srbct <- as.matrix(srbct$gene[, sort(unique(c(1:60, 200:240)))])
y_srbct <- srbct$class

set.seed(SEED)
fit_plsda_srbct <- plsda(X_srbct, y_srbct, ncomp = 2)
set.seed(SEED)
fit_splsda_srbct <- splsda(X_srbct, y_srbct, ncomp = 2, keepX = c(5, 3))

write_fixture(
  list(
    meta = meta,
    plsda = capture_model(fit_plsda_srbct),
    splsda = capture_model(fit_splsda_srbct)
  ),
  "plots_srbct"
)

## ------------------------------------------------------------------ ##
## liver.toxicity: principal components of a gene subset.
## ------------------------------------------------------------------ ##

X_liv <- as.matrix(liver.toxicity$gene)[, 1:200, drop = FALSE]
group_liv <- factor(rep(c("a", "b", "c", "d"), length.out = nrow(X_liv)))

set.seed(SEED)
fit_pca_liv <- pca(X_liv, ncomp = 2, scale = FALSE)

write_fixture(
  list(
    meta = meta,
    group = levels(group_liv),
    pca = capture_model(fit_pca_liv, group = group_liv)
  ),
  "plots_liver_toxicity"
)

## ------------------------------------------------------------------ ##
## multidrug: principal components of the ABC transporter block.
## ------------------------------------------------------------------ ##

X_md <- as.matrix(multidrug$ABC.trans)
group_md <- factor(rep(c("a", "b", "c"), length.out = nrow(X_md)))

set.seed(SEED)
fit_pca_md <- pca(X_md, ncomp = 2, scale = TRUE)

write_fixture(
  list(
    meta = meta,
    group = levels(group_md),
    pca = capture_model(fit_pca_md, group = group_md)
  ),
  "plots_multidrug"
)
