suppressPackageStartupMessages(library(mixOmics))

# Generates tests/comparison/r_reference/pls_fixtures_<dataset>.json with
# numbers computed by R. The fixtures are split by dataset to keep each file
# below roughly 2 MB.
# Usage: Rscript tests/comparison/r_reference/generate_pls_fixtures.R [output_directory]

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) args[[1]] else dirname(
  sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
)

m2list <- function(m) {
  m <- as.matrix(m)
  unname(split(m, row(m)))
}
v <- function(x) unname(as.numeric(x))

mat_fixture <- function(m) {
  m <- as.matrix(m)
  rn <- rownames(m)
  cn <- colnames(m)
  list(
    values = m2list(m),
    rownames = if (is.null(rn)) as.character(seq_len(nrow(m))) else as.character(rn),
    colnames = if (is.null(cn)) as.character(seq_len(ncol(m))) else as.character(cn)
  )
}

fit_fixture <- function(fit) {
  da <- is(fit, "DA")
  list(
    X = m2list(fit$X),
    Y = if (da) as.character(fit$Y) else m2list(fit$Y),
    ind_mat = if (da) m2list(fit$ind.mat) else NULL,
    ncomp = as.integer(fit$ncomp),
    mode = as.character(fit$mode),
    variates = list(X = m2list(fit$variates$X), Y = m2list(fit$variates$Y)),
    loadings = list(X = m2list(fit$loadings$X), Y = m2list(fit$loadings$Y)),
    loadings_star = list(
      X = m2list(fit$loadings.star[[1]]),
      Y = m2list(fit$loadings.star[[2]])
    ),
    names = list(
      sample = as.character(rownames(fit$X)),
      colnames = list(
        X = as.character(colnames(fit$X)),
        Y = as.character(if (da) colnames(fit$ind.mat) else colnames(fit$Y))
      ),
      blocks = as.character(names(fit$names$blocks))
    ),
    tol = as.numeric(fit$tol),
    iter = as.integer(fit$iter),
    max_iter = as.integer(fit$max.iter),
    nzv = if (is.null(fit$nzv)) NULL else as.integer(fit$nzv$Position),
    scale = isTRUE(fit$scale),
    logratio = as.character(fit$logratio),
    prop_expl_var = list(
      X = v(fit$prop_expl_var$X),
      Y = v(fit$prop_expl_var$Y)
    ),
    input_X = m2list(fit$input.X),
    mat_c = m2list(fit$mat.c),
    keep_x = if (!is.null(fit$keepX)) v(fit$keepX) else NULL,
    keep_y = if (!is.null(fit$keepY)) v(fit$keepY) else NULL
  )
}

array_fixture <- function(values) {
  list(values = v(values), dim = as.integer(dim(values)))
}

class_fixture <- function(values) {
  list(values = as.character(values), dim = as.integer(dim(values)))
}

predict_fixture <- function(pred) {
  out <- list(
    predict = array_fixture(pred$predict),
    variates = array_fixture(pred$variates),
    B.hat = array_fixture(pred$B.hat)
  )
  if (!is.null(pred$class)) {
    out$class <- lapply(pred$class, class_fixture)
    out$centroids <- array_fixture(pred$centroids)
    out$dist <- as.character(pred$dist)
  }
  out
}

prediction_fixture <- function(fit, newdata) {
  prediction <- if (is(fit, "DA")) {
    predict(fit, newdata = newdata, dist = "all")
  } else {
    predict(fit, newdata = newdata)
  }
  list(
    newdata = m2list(newdata),
    result = predict_fixture(prediction)
  )
}

select_fixture <- function(fit, comp) {
  selected <- selectVar(fit, comp = comp)
  out <- list(comp = as.integer(selected$comp))
  for (block in intersect(c("X", "Y"), names(selected))) {
    out[[block]] <- list(
      name = as.character(selected[[block]]$name),
      value = v(selected[[block]]$value$value.var)
    )
  }
  out
}

summary_fixture <- function(fit) {
  s <- summary(fit)
  list(
    ncomp = as.integer(s$ncomp),
    mode = as.character(s$mode),
    method = as.character(s$method),
    keep_var = list(
      X = as.character(s$keep.var$X),
      Y = as.character(s$keep.var$Y)
    ),
    keep_x = if (!is.null(s$keepX)) v(s$keepX) else NULL,
    keep_y = if (!is.null(s$keepY)) v(s$keepY) else NULL,
    what = as.character(s$what),
    digits = as.integer(s$digits),
    cm_x_own = mat_fixture(s$Cm.X$own),
    cm_x_opp = mat_fixture(s$Cm.X$opp),
    cm_y_own = mat_fixture(s$Cm.Y$own),
    cm_y_opp = mat_fixture(s$Cm.Y$opp),
    rd_x_own = mat_fixture(s$Rd.X$own),
    rd_x_opp = mat_fixture(s$Rd.X$opp),
    rd_y_own = mat_fixture(s$Rd.Y$own),
    rd_y_opp = mat_fixture(s$Rd.Y$opp),
    vip = mat_fixture(s$VIP)
  )
}

methods_fixture <- function(fit) {
  out <- list(
    vip = mat_fixture(vip(fit)),
    select_comp_1 = select_fixture(fit, 1),
    select_comp_2 = select_fixture(fit, min(2, fit$ncomp))
  )
  if (!is(fit, "DA")) out$summary <- summary_fixture(fit)
  out
}

model_fixture <- function(data, fit, prediction = NULL, model = NULL,
                          include_data = TRUE) {
  out <- list()
  if (include_data) out$data <- data
  out$fit <- fit_fixture(fit)
  if (!is.null(model)) out$model <- model
  if (!is.null(prediction)) out$prediction <- prediction
  out$methods <- methods_fixture(fit)
  out
}

data(linnerud)
data(nutrimouse)
data(srbct)
data(diverse.16S)

X_lin <- as.matrix(linnerud$exercise)
Y_lin <- as.matrix(linnerud$physiological)
X_nut <- as.matrix(nutrimouse$gene)
y_nut <- nutrimouse$diet

srbct_features <- unique(round(seq(1, ncol(srbct$gene), length.out = 40)))
X_srb <- as.matrix(srbct$gene)[, srbct_features, drop = FALSE]
y_srb <- srbct$class

diverse_features <- unique(round(seq(
  1, ncol(diverse.16S$data.TSS), length.out = 60
)))
X_div <- diverse.16S$data.TSS[, diverse_features, drop = FALSE]
y_div <- diverse.16S$bodysite

linnerud_data <- list(
  X = m2list(X_lin),
  Y = m2list(Y_lin),
  x_names = as.character(colnames(X_lin)),
  y_names = as.character(colnames(Y_lin)),
  sample_names = as.character(rownames(X_lin))
)
nutrimouse_data <- list(
  X = m2list(X_nut),
  y = as.character(y_nut),
  x_names = as.character(colnames(X_nut)),
  sample_names = as.character(rownames(X_nut))
)
srbct_data <- list(
  X = m2list(X_srb),
  y = as.character(y_srb),
  x_names = as.character(colnames(X_srb)),
  sample_names = as.character(rownames(X_srb)),
  source_n_features = ncol(srbct$gene),
  feature_index = as.integer(srbct_features)
)
diverse_data <- list(
  X = m2list(X_div),
  y = as.character(y_div),
  x_names = as.character(colnames(X_div)),
  sample_names = as.character(rownames(X_div)),
  source_n_features = ncol(diverse.16S$data.TSS),
  feature_index = as.integer(diverse_features)
)

new_lin <- X_lin[seq(1, nrow(X_lin), by = 3), , drop = FALSE]
new_nut <- X_nut[seq(1, nrow(X_nut), by = 8), , drop = FALSE]
new_srb <- X_srb[seq(1, nrow(X_srb), by = 7), , drop = FALSE]
new_div <- X_div[seq(1, nrow(X_div), by = 10), , drop = FALSE]

linnerud_pls <- pls(
  X_lin, Y_lin, ncomp = 3, scale = TRUE, all.outputs = TRUE
)
linnerud_spls <- spls(
  X_lin, Y_lin, ncomp = 2, keepX = c(2, 1), keepY = c(3, 2),
  scale = TRUE, all.outputs = TRUE
)

X_clr <- X_lin - min(X_lin) + 1
linnerud_clr <- pls(
  X_clr, Y_lin, ncomp = 2, scale = TRUE, logratio = "CLR",
  all.outputs = TRUE
)

X_nzv <- cbind(X_lin, constant = rep(1, nrow(X_lin)))
colnames(X_nzv) <- c(colnames(X_lin), "constant")
linnerud_nzv <- pls(
  X_nzv, Y_lin, ncomp = 2, scale = TRUE, near.zero.var = TRUE,
  all.outputs = TRUE
)
linnerud_nzv_pred <- predict(linnerud_nzv, newdata = X_nzv)

linnerud_extra <- list()
for (mode in c("regression", "canonical", "classic", "invariant")) {
  for (scale in c(TRUE, FALSE)) {
    if (mode == "regression" && scale) next
    ncomp <- if (mode == "canonical") 2 else 3
    key <- sprintf("pls_%s_scale_%s", mode, tolower(as.character(scale)))
    fit <- pls(
      X_lin, Y_lin, ncomp = ncomp, mode = mode, scale = scale,
      all.outputs = TRUE
    )
    linnerud_extra[[key]] <- model_fixture(
      linnerud_data, fit,
      prediction = prediction_fixture(fit, new_lin),
      model = "pls", include_data = FALSE
    )
  }
}

spls_configs <- list(
  canonical_keep = list(
    ncomp = 2, keepX = c(1, 2), keepY = c(1, 2)
  ),
  three_component = list(
    ncomp = 3, keepX = c(2, 1, 1), keepY = c(3, 2, 1)
  ),
  variant_keep = list(
    ncomp = 2, keepX = c(2, 1), keepY = c(3, 2)
  )
)
spls_plan <- list(
  regression_FALSE = "three_component",
  canonical_TRUE = "canonical_keep",
  canonical_FALSE = "canonical_keep",
  classic_TRUE = "three_component",
  classic_FALSE = "canonical_keep",
  invariant_TRUE = "variant_keep",
  invariant_FALSE = "three_component"
)
for (name in names(spls_plan)) {
  parts <- strsplit(name, "_", fixed = TRUE)[[1]]
  mode <- parts[[1]]
  scale <- parts[[2]] == "TRUE"
  config <- spls_configs[[spls_plan[[name]]]]
  fit <- spls(
    X_lin, Y_lin, ncomp = config$ncomp, keepX = config$keepX,
    keepY = config$keepY, mode = mode, scale = scale, all.outputs = TRUE
  )
  key <- sprintf("spls_%s_scale_%s", mode, tolower(as.character(scale)))
  linnerud_extra[[key]] <- model_fixture(
    linnerud_data, fit,
    prediction = prediction_fixture(fit, new_lin),
    model = "spls", include_data = FALSE
  )
}

nutrimouse_plsda <- plsda(
  X_nut, y_nut, ncomp = 2, scale = TRUE, all.outputs = TRUE
)
nutrimouse_splsda <- splsda(
  X_nut, y_nut, ncomp = 2, keepX = c(10, 5), scale = TRUE,
  all.outputs = TRUE
)

srbct_plsda <- plsda(
  X_srb, y_srb, ncomp = 2, scale = TRUE, all.outputs = TRUE
)
srbct_splsda <- splsda(
  X_srb, y_srb, ncomp = 2, keepX = c(10, 5), scale = TRUE,
  all.outputs = TRUE
)

diverse_plsda <- plsda(
  X_div, y_div, ncomp = 2, scale = TRUE, logratio = "CLR",
  all.outputs = TRUE
)
diverse_splsda <- splsda(
  X_div, y_div, ncomp = 2, keepX = c(10, 5), scale = TRUE,
  logratio = "CLR", all.outputs = TRUE
)

si <- sessionInfo()
fixture <- list(
  meta = list(
    generator = "tests/comparison/r_reference/generate_pls_fixtures.R",
    r_version = si$R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
    r_platform = si$platform
  ),
  linnerud = c(
    list(
      data = linnerud_data,
      pls = model_fixture(
        linnerud_data, linnerud_pls,
        prediction = prediction_fixture(linnerud_pls, new_lin)
      ),
      spls = model_fixture(
        linnerud_data, linnerud_spls,
        prediction = prediction_fixture(linnerud_spls, new_lin)
      ),
      clr = list(
        X = m2list(X_clr),
        fit = model_fixture(
          c(linnerud_data, list(X = m2list(X_clr))), linnerud_clr
        )$fit,
        methods = model_fixture(
          c(linnerud_data, list(X = m2list(X_clr))), linnerud_clr
        )$methods
      ),
      nzv = list(
        X = m2list(X_nzv),
        fit = model_fixture(
          c(linnerud_data, list(X = m2list(X_nzv))), linnerud_nzv
        )$fit,
        methods = model_fixture(
          c(linnerud_data, list(X = m2list(X_nzv))), linnerud_nzv
        )$methods,
        prediction = list(
          newdata = m2list(X_nzv),
          result = predict_fixture(linnerud_nzv_pred)
        )
      )
    ),
    linnerud_extra
  ),
  nutrimouse = list(
    data = nutrimouse_data,
    plsda = model_fixture(
      nutrimouse_data,
      nutrimouse_plsda,
      prediction = prediction_fixture(nutrimouse_plsda, new_nut)
    ),
    splsda = model_fixture(
      nutrimouse_data,
      nutrimouse_splsda,
      prediction = prediction_fixture(nutrimouse_splsda, new_nut)
    )
  ),
  srbct = list(
    data = srbct_data,
    plsda = model_fixture(
      srbct_data,
      srbct_plsda,
      prediction = prediction_fixture(srbct_plsda, new_srb),
      include_data = FALSE
    ),
    splsda = model_fixture(
      srbct_data,
      srbct_splsda,
      prediction = prediction_fixture(srbct_splsda, new_srb),
      include_data = FALSE
    )
  ),
  diverse16S = list(
    data = diverse_data,
    plsda = model_fixture(
      diverse_data,
      diverse_plsda,
      prediction = prediction_fixture(diverse_plsda, new_div),
      include_data = FALSE
    ),
    splsda = model_fixture(
      diverse_data,
      diverse_splsda,
      prediction = prediction_fixture(diverse_splsda, new_div),
      include_data = FALSE
    )
  )
)

for (dataset in setdiff(names(fixture), "meta")) {
  dataset_fixture <- list(meta = fixture$meta)
  dataset_fixture[[dataset]] <- fixture[[dataset]]
  output <- file.path(
    output_dir, paste0("pls_fixtures_", dataset, ".json")
  )
  writeLines(
    jsonlite::toJSON(
      dataset_fixture, auto_unbox = TRUE, digits = 16, na = "null"
    ),
    con = output
  )
  cat("written:", output, "\n")
}
