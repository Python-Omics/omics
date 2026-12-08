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

## The plots are not drawn: the device is discarded.  The default device is
## also discarded, so that no file is written in the working directory.
options(device = function(...) grDevices::pdf(NULL))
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

## The helpers that capture the data of the plots are shared with the
## generator of the PCA family.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "capture_helpers.R"))

## ------------------------------------------------------------------ ##
## The predicted background, the network and the arrows.
## ------------------------------------------------------------------ ##

## The internals of 'background.predict' are captured with a trace, so that
## the grid and the class of every point of the grid are stored.
capture_env <- new.env()
capture_env$background <- list()

trace_background <- function() {
  trace(
    "background.predict",
    where = as.environment("package:mixOmics"),
    exit = quote({
      capture_env$background[[length(capture_env$background) + 1]] <- list(
        grid = t.pred[[1]], cls = cls[[dist]][[1]], poly = poly.save
      )
    }),
    print = FALSE
  )
}

untrace_background <- function() {
  untrace("background.predict", where = as.environment("package:mixOmics"))
}

capture_background <- function(object, comp.predicted = 1,
                               dist = "max.dist", resolution = 20) {
  capture_env$background <- list()
  result <- tryCatch(
    background.predict(
      object,
      comp.predicted = comp.predicted, dist = dist, resolution = resolution
    ),
    error = function(e) list(error = as.character(conditionMessage(e)))
  )
  if (!is.null(result$error)) {
    return(result)
  }
  internals <- capture_env$background[[1]]
  polygons <- list()
  for (level in names(internals$poly)) {
    polygon <- internals$poly[[level]]
    rows <- if (is.null(polygon)) 0L else NROW(polygon)
    if (is.null(rows) || rows == 0L) {
      polygons[[level]] <- NULL
    } else if (is.null(dim(polygon))) {
      ## A region with a single point is a vector and not a matrix.
      polygons[[level]] <- list(as.numeric(polygon))
    } else {
      polygons[[level]] <- lapply(
        seq_len(rows), function(row) as.numeric(polygon[row, ])
      )
    }
  }
  list(
    grid = lapply(
      seq_len(nrow(internals$grid)),
      function(row) as.numeric(internals$grid[row, ])
    ),
    cls = lapply(
      seq_len(nrow(internals$cls)),
      function(row) as.list(as.character(internals$cls[row, , drop = FALSE]))
    ),
    polygons = polygons,
    levels = names(internals$poly),
    dist = dist,
    comp_predicted = comp.predicted,
    resolution = resolution
  )
}

capture_network <- function(object, cutoff = 0, comp = NULL) {
  result <- tryCatch(
    network(object, cutoff = cutoff, comp = comp, plot.graph = FALSE),
    error = function(e) list(error = as.character(conditionMessage(e)))
  )
  if (!is.null(result$error)) {
    return(result)
  }
  edges <- igraph::as_data_frame(result$gR, what = "edges")
  vertices <- igraph::as_data_frame(result$gR, what = "vertices")
  list(
    M = lapply(
      seq_len(nrow(result$M)), function(row) as.numeric(result$M[row, ])
    ),
    M_names = list(
      rownames = rownames(result$M), colnames = colnames(result$M)
    ),
    cutoff = result$cutoff,
    edges = list(
      from = as.character(edges$from),
      to = as.character(edges$to),
      weight = as.numeric(edges$weight),
      color = as.character(edges$color)
    ),
    vertices = list(
      name = as.character(vertices$name),
      group = as.character(vertices$group),
      color = as.character(vertices$color),
      shape = as.character(vertices$shape)
    )
  )
}

capture_arrow <- function(object, comp = c(1, 2)) {
  result <- tryCatch(
    plotArrow(object, comp = comp),
    error = function(e) list(error = as.character(conditionMessage(e)))
  )
  if (!is.null(result$error)) {
    return(result)
  }
  frame <- result$data
  list(
    names = rownames(frame),
    df = to_list(frame),
    group = as.character(frame$group),
    levels = levels(factor(frame$group))
  )
}

## ------------------------------------------------------------------ ##
## The performance and the tuning.
## ------------------------------------------------------------------ ##

capture_env$folds <- list()
capture_env$stratified <- list()

trace_folds <- function() {
  namespace <- asNamespace("mixOmics")
  unlockBinding("stratified.subsampling", namespace)
  trace(
    "stratified.subsampling",
    where = namespace,
    exit = quote({
      capture_env$stratified[[length(capture_env$stratified) + 1]] <-
        returnValue()$SAMPLE
    }),
    print = FALSE
  )
  unlockBinding(".perf.mixo_pls_cv", namespace)
  trace(
    ".perf.mixo_pls_cv",
    where = namespace,
    exit = quote({
      capture_env$folds[[length(capture_env$folds) + 1]] <- folds
    }),
    print = FALSE
  )
}

untrace_folds <- function() {
  namespace <- asNamespace("mixOmics")
  untrace("stratified.subsampling", where = namespace)
  untrace(".perf.mixo_pls_cv", where = namespace)
}

folds_to_json <- function(folds) {
  unname(lapply(folds, function(fold) as.list(as.integer(fold) - 1L)))
}

fold_sets_to_json <- function(sets) {
  lapply(sets, folds_to_json)
}

reset_folds <- function() {
  capture_env$folds <- list()
  capture_env$stratified <- list()
}

capture_perf_pls <- function(object, folds = 4, nrepeat = 3) {
  reset_folds()
  set.seed(SEED)
  assessment <- perf(
    object, validation = "Mfold", folds = folds, nrepeat = nrepeat, seed = SEED
  )
  summaries <- list()
  for (name in names(assessment$measures)) {
    summary <- assessment$measures[[name]]$summary
    summaries[[name]] <- list(
      feature = as.character(summary$feature),
      comp = as.character(summary$comp),
      mean = as.numeric(summary$mean),
      sd = as.numeric(summary$sd)
    )
  }
  list(
    folds = fold_sets_to_json(capture_env$folds),
    measures = summaries
  )
}

capture_perf_plsda <- function(object, folds = 4, nrepeat = 3) {
  reset_folds()
  set.seed(SEED)
  assessment <- perf(
    object,
    validation = "Mfold", folds = folds, nrepeat = nrepeat,
    dist = "all", seed = SEED
  )
  error_rate <- list()
  error_rate_sd <- list()
  for (name in names(assessment$error.rate)) {
    error_rate[[name]] <- lapply(
      seq_len(nrow(assessment$error.rate[[name]])),
      function(row) as.numeric(assessment$error.rate[[name]][row, ])
    )
    error_rate_sd[[name]] <- lapply(
      seq_len(nrow(assessment$error.rate.sd[[name]])),
      function(row) as.numeric(assessment$error.rate.sd[[name]][row, ])
    )
  }
  list(
    folds = fold_sets_to_json(capture_env$stratified[1:3]),
    error_rate = error_rate,
    error_rate_sd = error_rate_sd,
    components = rownames(assessment$error.rate[[1]]),
    distances = colnames(assessment$error.rate[[1]])
  )
}

capture_tune_splsda <- function(object, keep_x = c(3, 5, 8, 10), folds = 4,
                                nrepeat = 3) {
  reset_folds()
  set.seed(SEED)
  tuning <- tune.splsda(
    object$X, object$Y,
    ncomp = 2, test.keepX = keep_x, measure = "BER", dist = "max.dist",
    validation = "Mfold", folds = folds, nrepeat = nrepeat, seed = SEED
  )
  list(
    folds = lapply(
      seq_len(2),
      function(component) fold_sets_to_json(
        capture_env$stratified[((component - 1) * 3 + 1):(component * 3)]
      )
    ),
    keep_x_grid = keep_x,
    error_rate = lapply(
      seq_len(nrow(tuning$error.rate)),
      function(row) as.numeric(tuning$error.rate[row, ])
    ),
    error_rate_sd = lapply(
      seq_len(nrow(tuning$error.rate.sd)),
      function(row) as.numeric(tuning$error.rate.sd[row, ])
    ),
    features = rownames(tuning$error.rate),
    components = colnames(tuning$error.rate),
    choice_keep_x = as.integer(tuning$choice.keepX),
    choice_ncomp = tuning$choice.ncomp
  )
}

capture_tune_spls <- function(X, Y, keep_x = c(10, 20, 30),
                              keep_y = c(1, 2, 3), folds = 4, nrepeat = 3) {
  reset_folds()
  set.seed(SEED)
  tuning <- tune.spls(
    X, Y,
    test.keepX = keep_x, test.keepY = keep_y,
    ncomp = 2, validation = "Mfold", folds = folds, nrepeat = nrepeat,
    seed = SEED
  )
  frame <- tuning$measure.pred
  sets <- fold_sets_to_json(capture_env$folds)
  list(
    folds = lapply(
      seq_len(2),
      function(component) {
        lapply(seq_len(9), function(candidate) {
          start <- (component - 1) * 9 * 3 + (candidate - 1) * 3 + 1
          sets[start:(start + 2)]
        })
      }
    ),
    keep_x_grid = keep_x,
    keep_y_grid = keep_y,
    comp = as.integer(frame$comp),
    keep_x = as.integer(frame$keepX),
    keep_y = as.integer(frame$keepY),
    V = as.character(frame$V),
    measure = as.character(frame$measure),
    optimum = as.logical(frame$optimum.keepA),
    mean = as.numeric(frame$mean),
    sd = as.numeric(frame$sd),
    choice_keep_x = as.integer(tuning$choice.keepX),
    choice_keep_y = as.integer(tuning$choice.keepY),
    choice_ncomp = as.integer(tuning$choice.ncomp)
  )
}


meta <- list(
  r_version = R.version$version.string,
  mixomics_version = as.character(packageVersion("mixOmics")),
  mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
  seed = SEED
)

## The internals of the background and the folds of the cross-validation are
## captured with traces.
trace_background()
trace_folds()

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
    rcc = capture_model(fit_rcc_lin, group = group_lin),
    network = capture_network(fit_rcc_lin, cutoff = 0, comp = 1:2),
    arrow = capture_arrow(fit_rcc_lin, comp = c(1, 2)),
    perf_pls = capture_perf_pls(fit_pls_lin)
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
    pca = capture_model(fit_pca_nutri, group = group_nutri),
    background_plsda = capture_background(fit_plsda_nutri, 2, "max.dist", 20),
    background_splsda = capture_background(fit_splsda_nutri, 2, "max.dist", 20),
    background_centroids = capture_background(
      fit_plsda_nutri, 2, "centroids.dist", 20
    ),
    background_mahalanobis = capture_background(
      fit_plsda_nutri, 2, "mahalanobis.dist", 20
    ),
    perf_plsda = capture_perf_plsda(fit_plsda_nutri),
    tune_splsda = capture_tune_splsda(list(X = X_nutri, Y = y_nutri))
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
    splsda = capture_model(fit_splsda_srbct),
    perf_plsda = capture_perf_plsda(fit_plsda_srbct)
  ),
  "plots_srbct"
)

## ------------------------------------------------------------------ ##
## liver.toxicity: principal components of a gene subset.
## ------------------------------------------------------------------ ##

X_liv <- as.matrix(liver.toxicity$gene)[, 1:200, drop = FALSE]
Y_liv <- as.matrix(liver.toxicity$clinic)[
  , c("BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L."), drop = FALSE
]
group_liv <- factor(rep(c("a", "b", "c", "d"), length.out = nrow(X_liv)))

set.seed(SEED)
fit_pca_liv <- pca(X_liv, ncomp = 2, scale = FALSE)
set.seed(SEED)
fit_pls_liv <- pls(X_liv, Y_liv, ncomp = 2)

write_fixture(
  list(
    meta = meta,
    group = levels(group_liv),
    pca = capture_model(fit_pca_liv, group = group_liv),
    perf_pls = capture_perf_pls(fit_pls_liv),
    tune_spls = capture_tune_spls(X_liv, Y_liv)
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

untrace_background()
untrace_folds()
