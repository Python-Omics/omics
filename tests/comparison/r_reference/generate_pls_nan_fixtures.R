# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

suppressPackageStartupMessages(library(mixOmics))

args <- commandArgs(trailingOnly = TRUE)
output <- if (length(args) >= 1) args[[1]] else file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
  "pls_nan_fixtures.json"
)

m2list <- function(x) {
  x <- as.matrix(x)
  unname(split(x, row(x)))
}

array_fixture <- function(x) {
  list(values = unname(as.numeric(x)), dim = as.integer(dim(x)))
}

mask_matrix <- function(x, modulus) {
  idx <- which(outer(seq_len(nrow(x)), seq_len(ncol(x)),
                     function(i, j) ((i * 7 + j * 13) %% modulus) == 0),
               arr.ind = TRUE)
  x[idx] <- NA_real_
  x
}

make_data <- function() {
  n <- 20
  p <- 6
  q <- 4
  X <- matrix(sin(seq_len(n * p) * 0.17) + cos(seq_len(n * p) * 0.07), n, p)
  Y <- matrix(cos(seq_len(n * q) * 0.13) + sin(seq_len(n * q) * 0.11), n, q)
  colnames(X) <- paste0("x", seq_len(p))
  colnames(Y) <- paste0("y", seq_len(q))
  rownames(X) <- rownames(Y) <- paste0("s", seq_len(n))
  list(X = X, Y = Y, classes = factor(rep(c("a", "b", "c", "d"), length.out = n)))
}

fit_fixture <- function(fit, da = FALSE) {
  list(
    X = m2list(fit$X),
    Y = if (da) as.character(fit$Y) else m2list(fit$Y),
    ind_mat = if (da) m2list(fit$ind.mat) else NULL,
    input_X = m2list(fit$input.X),
    variates = list(X = m2list(fit$variates$X), Y = m2list(fit$variates$Y)),
    loadings = list(X = m2list(fit$loadings$X), Y = m2list(fit$loadings$Y)),
    loadings_star = list(
      X = m2list(fit$loadings.star[[1]]),
      Y = m2list(fit$loadings.star[[2]])
    ),
    mat_c = if (is.null(fit$mat.c)) NULL else m2list(fit$mat.c),
    prop_expl_var = list(
      X = as.numeric(fit$prop_expl_var$X),
      Y = as.numeric(fit$prop_expl_var$Y)
    ),
    ncomp = as.integer(fit$ncomp),
    mode = as.character(fit$mode),
    scale = isTRUE(fit$scale),
    logratio = as.character(fit$logratio),
    iter = as.integer(fit$iter),
    nzv = if (is.null(fit$nzv)) NULL else as.integer(fit$nzv$Position),
    keep_x = if (is.null(fit$keepX)) NULL else as.numeric(fit$keepX),
    keep_y = if (is.null(fit$keepY)) NULL else as.numeric(fit$keepY),
    names = list(
      sample = as.character(rownames(fit$X)),
      colnames = list(
        X = as.character(colnames(fit$X)),
        Y = as.character(if (da) colnames(fit$ind.mat) else colnames(fit$Y))
      )
    )
  )
}

predict_fixture <- function(fit, newdata, da = FALSE) {
  pred <- if (da) predict(fit, newdata = newdata, dist = "all") else {
    predict(fit, newdata = newdata)
  }
  out <- list(
    newdata = m2list(newdata),
    predict = array_fixture(pred$predict),
    variates = array_fixture(pred$variates),
    B_hat = array_fixture(pred$B.hat)
  )
  if (da) {
    out$class <- lapply(pred$class, function(x) {
      list(values = as.character(x), dim = as.integer(dim(x)))
    })
    out$centroids <- array_fixture(pred$centroids)
    out$dist <- as.character(pred$dist)
  }
  out
}

make_case <- function(data, name, model, pattern_x = "none", pattern_y = "none",
                      scale = TRUE, mode = "regression", ncomp = 2,
                      keep_x = NULL, keep_y = NULL, near_zero_var = FALSE,
                      prediction = FALSE) {
  X <- data$X
  Y <- data$Y
  if (pattern_x == "5") X <- mask_matrix(X, 17)
  if (pattern_x == "20") X <- mask_matrix(X, 5)
  if (pattern_x == "row") X[1, ] <- NA_real_
  if (pattern_x == "column") X[, 1] <- NA_real_
  if (pattern_x == "constant") {
    X[, ncol(X)] <- 5
    X[1, ncol(X)] <- NA_real_
  }
  if (pattern_y == "5") Y <- mask_matrix(Y, 17)
  if (pattern_y == "20") Y <- mask_matrix(Y, 5)
  if (pattern_y == "row") Y[1, ] <- NA_real_
  if (pattern_y == "column") Y[, 1] <- NA_real_

  args <- list(X = X, ncomp = ncomp, scale = scale, all.outputs = TRUE)
  if (model %in% c("pls", "spls")) {
    args$Y <- Y
    args$mode <- mode
    if (model == "spls") {
      args$keepX <- keep_x
      args$keepY <- keep_y
    }
  } else {
    args$Y <- data$classes
    if (model == "splsda") args$keepX <- keep_x
  }
  if (near_zero_var) args$near.zero.var <- TRUE
  set.seed(2025)
  fit <- do.call(get(model), args)
  entry <- list(
    model = model,
    pattern_x = pattern_x,
    pattern_y = pattern_y,
    scale = scale,
    mode = mode,
    ncomp = as.integer(fit$ncomp),
    keep_x = keep_x,
    keep_y = keep_y,
    near_zero_var = near_zero_var,
    X = m2list(X),
    Y = if (model %in% c("plsda", "splsda")) as.character(data$classes) else m2list(Y),
    class_levels = if (model %in% c("plsda", "splsda")) levels(data$classes) else NULL,
    fit = fit_fixture(fit, da = model %in% c("plsda", "splsda"))
  )
  if (prediction) {
    newdata <- data$X[1:5, , drop = FALSE]
    newdata[1, 2] <- NA_real_
    entry$prediction <- predict_fixture(
      fit, newdata, da = model %in% c("plsda", "splsda")
    )
  }
  entry
}

data <- make_data()
cases <- list()
for (scale_value in c(TRUE, FALSE)) {
  for (rate in c("5", "20")) {
    for (target in c("X", "Y", "both")) {
      pattern_x <- if (target %in% c("X", "both")) rate else "none"
      pattern_y <- if (target %in% c("Y", "both")) rate else "none"
      key <- paste("pls", target, rate, ifelse(scale_value, "scaleT", "scaleF"), sep = "_")
      cases[[key]] <- make_case(
        data, key, "pls", pattern_x, pattern_y, scale = scale_value,
        prediction = target == "X" && rate == "5" && scale_value
      )
    }
  }
}
for (mode in c("canonical", "classic", "invariant")) {
  key <- paste0("pls_mode_", mode)
  cases[[key]] <- make_case(data, key, "pls", "5", "5", mode = mode)
}
cases$spls_both_5 <- make_case(
  data, "spls_both_5", "spls", "5", "5", keep_x = c(4, 3), keep_y = c(3, 2),
  prediction = TRUE
)
cases$spls_canonical_both_5 <- make_case(
  data, "spls_canonical_both_5", "spls", "5", "5", mode = "canonical",
  keep_x = c(4, 3), keep_y = c(3, 2)
)
cases$pls_no_na_prediction <- make_case(
  data, "pls_no_na_prediction", "pls", prediction = TRUE
)
cases$plsda_no_na_prediction <- make_case(
  data, "plsda_no_na_prediction", "plsda", prediction = TRUE
)
cases$plsda_X_5 <- make_case(data, "plsda_X_5", "plsda", "5", prediction = TRUE)
cases$splsda_X_5 <- make_case(
  data, "splsda_X_5", "splsda", "5", keep_x = c(5, 4), prediction = TRUE
)
cases$pls_X_all_nan_row <- make_case(data, "pls_X_all_nan_row", "pls", "row")
cases$pls_X_all_nan_column <- make_case(data, "pls_X_all_nan_column", "pls", "column")
cases$pls_Y_all_nan_row <- make_case(data, "pls_Y_all_nan_row", "pls", "none", "row")
cases$pls_Y_all_nan_column <- make_case(data, "pls_Y_all_nan_column", "pls", "none", "column")
cases$pls_constant_one_na <- make_case(data, "pls_constant_one_na", "pls", "constant")
cases$pls_constant_one_na_no_scale <- make_case(
  data, "pls_constant_one_na_no_scale", "pls", "constant", scale = FALSE
)
cases$pls_constant_one_na_nzv <- make_case(
  data, "pls_constant_one_na_nzv", "pls", "constant", near_zero_var = TRUE
)

nipals_X <- matrix(
  c(2, 4, 1, 8, 3, 5, 6, 9, 7, 10, 4, 3, 8, 2, 6, 5, 1, 7, 9, 4),
  nrow = 5,
  byrow = TRUE
)
nipals_X_missing <- nipals_X
nipals_X_missing[2, 3] <- NA_real_
nipals_fixture <- function(X, ncomp) {
  result <- nipals(X, ncomp = ncomp)
  list(
    ncomp = as.integer(ncomp),
    eig = as.numeric(result$eig),
    t = m2list(result$t),
    p = m2list(result$p)
  )
}
imputed_n2 <- impute.nipals(nipals_X_missing, ncomp = 2)
imputed_n4 <- impute.nipals(nipals_X_missing, ncomp = 4)

fixture <- list(
  meta = list(
    generator = "tests/comparison/r_reference/generate_pls_nan_fixtures.R",
    r_version = R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
    pattern_5_percent = "((i * 7 + j * 13) %% 17) == 0; R indices are one-based",
    pattern_20_percent = "((i * 7 + j * 13) %% 5) == 0; R indices are one-based",
    svd_seed = 2025L
  ),
  data = list(
    X = m2list(data$X),
    Y = m2list(data$Y),
    classes = as.character(data$classes),
    class_levels = levels(data$classes),
    x_names = colnames(data$X),
    y_names = colnames(data$Y),
    sample_names = rownames(data$X)
  ),
  nipals = list(
    X = m2list(nipals_X),
    X_missing = m2list(nipals_X_missing),
    no_missing = nipals_fixture(nipals_X, ncomp = 2),
    with_missing = nipals_fixture(nipals_X_missing, ncomp = 2),
    imputed_n2 = m2list(imputed_n2),
    imputed_n4 = m2list(imputed_n4)
  ),
  cases = cases
)

writeLines(
  jsonlite::toJSON(fixture, auto_unbox = TRUE, digits = 16, na = "null"),
  con = output
)
cat("written:", output, "\n")
