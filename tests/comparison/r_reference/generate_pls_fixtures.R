suppressPackageStartupMessages(library(mixOmics))

# Generates tests/comparison/r_reference/pls_fixtures.json with numbers computed by R.
# Usage: Rscript tests/comparison/r_reference/generate_pls_fixtures.R [output_path.json]

args <- commandArgs(trailingOnly = TRUE)
output <- if (length(args) >= 1) args[[1]] else file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
  "pls_fixtures.json"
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

model_fixture <- function(data, fit, prediction = NULL) {
  out <- list(data = data, fit = fit_fixture(fit))
  if (!is.null(prediction)) out$prediction <- prediction
  c(out, list(methods = methods_fixture(fit)))
}

data(linnerud)
data(nutrimouse)

X_lin <- as.matrix(linnerud$exercise)
Y_lin <- as.matrix(linnerud$physiological)
X_nut <- as.matrix(nutrimouse$gene)
y_nut <- nutrimouse$diet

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

linnerud_pls <- pls(
  X_lin, Y_lin, ncomp = 3, scale = TRUE, all.outputs = TRUE
)
linnerud_spls <- spls(
  X_lin, Y_lin, ncomp = 2, keepX = c(2, 1), keepY = c(3, 2),
  scale = TRUE, all.outputs = TRUE
)

new_lin <- X_lin[seq(1, nrow(X_lin), by = 3), , drop = FALSE]
linnerud_pls_pred <- predict(linnerud_pls, newdata = new_lin)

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

nutrimouse_plsda <- plsda(
  X_nut, y_nut, ncomp = 2, scale = TRUE, all.outputs = TRUE
)
nutrimouse_splsda <- splsda(
  X_nut, y_nut, ncomp = 2, keepX = c(10, 5), scale = TRUE,
  all.outputs = TRUE
)

new_nut <- X_nut[seq(1, nrow(X_nut), by = 8), , drop = FALSE]
nutrimouse_plsda_pred <- predict(
  nutrimouse_plsda, newdata = new_nut, dist = "all"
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
  linnerud = list(
    data = linnerud_data,
    pls = model_fixture(
      linnerud_data, linnerud_pls,
      prediction = list(
        newdata = m2list(new_lin),
        result = predict_fixture(linnerud_pls_pred)
      )
    ),
    spls = model_fixture(linnerud_data, linnerud_spls),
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
  nutrimouse = list(
    data = nutrimouse_data,
    plsda = model_fixture(
      nutrimouse_data,
      nutrimouse_plsda,
      prediction = list(
        newdata = m2list(new_nut),
        result = predict_fixture(nutrimouse_plsda_pred)
      )
    ),
    splsda = model_fixture(nutrimouse_data, nutrimouse_splsda)
  )
)

writeLines(
  jsonlite::toJSON(fixture, auto_unbox = TRUE, digits = 16, na = "null"),
  con = output
)
cat("written:", output, "\n")
