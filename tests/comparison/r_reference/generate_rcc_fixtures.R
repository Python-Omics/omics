suppressPackageStartupMessages(library(mixOmics))

# Generates tests/comparison/r_reference/rcc_fixtures.json with numbers computed by R.
# Usage: Rscript tests/comparison/r_reference/generate_rcc_fixtures.R [output_path.json]

args <- commandArgs(trailingOnly = TRUE)
output <- if (length(args) >= 1) args[[1]] else file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
  "rcc_fixtures.json"
)

m2list <- function(m) unname(split(as.matrix(m), row(as.matrix(m))))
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

rcc_fixture <- function(X, Y, ncomp, method = "ridge", lambda1 = 0, lambda2 = 0) {
  fit <- rcc(X, Y, ncomp = ncomp, method = method,
             lambda1 = lambda1, lambda2 = lambda2)
  list(
    cor = v(fit$cor),
    xcoef = m2list(fit$loadings$X),
    ycoef = m2list(fit$loadings$Y),
    variates_x = m2list(fit$variates$X),
    variates_y = m2list(fit$variates$Y),
    prop_expl_var_x = v(fit$prop_expl_var$X),
    prop_expl_var_y = v(fit$prop_expl_var$Y),
    lambda = v(fit$lambda),
    ncomp = as.integer(ncomp)
  )
}

# Mfold with the same sign convention as tune_rcc(normalize_sign=True):
# the component with the largest |xcoef| is positive in each fold.
MfoldNormalized <- function(X, Y, lambda1, lambda2, folds) {
  X <- as.matrix(X); Y <- as.matrix(Y)
  M <- length(folds); n <- nrow(X)
  xs <- matrix(NA_real_, n, M); ys <- matrix(NA_real_, n, M)
  for (m in seq_len(M)) {
    omit <- folds[[m]]
    fit <- rcc(X[-omit, , drop = FALSE], Y[-omit, , drop = FALSE],
               ncomp = 1, lambda1, lambda2, method = "ridge")
    xc <- fit$loadings$X[, 1]; yc <- fit$loadings$Y[, 1]
    if (xc[which.max(abs(xc))] < 0) { xc <- -xc; yc <- -yc }
    X[omit, ][is.na(X[omit, ])] <- 0
    Y[omit, ][is.na(Y[omit, ])] <- 0
    xs[omit, m] <- X[omit, , drop = FALSE] %*% xc
    ys[omit, m] <- Y[omit, , drop = FALSE] %*% yc
  }
  cor(as.vector(xs), as.vector(ys), use = "pairwise")
}

dataset_fixture <- function(X, Y, ridge_lambdas, ncomp) {
  g <- seq(0.001, 1, length = 5)
  tuned <- tune.rcc(X, Y, validation = "loo", seed = 20)
  loo_folds <- split(seq_len(nrow(X)), seq_len(nrow(X)))
  normalized <- outer(g, g, Vectorize(function(a, b)
    MfoldNormalized(X, Y, a, b, loo_folds)))
  ridge <- list()
  for (i in seq_along(ridge_lambdas)) {
    l <- ridge_lambdas[[i]]
    key <- paste0("ridge_", format(l, scientific = FALSE, trim = TRUE))
    ridge[[key]] <- rcc_fixture(X, Y, ncomp, "ridge", l, l)
  }
  list(
    X = m2list(X),
    Y = m2list(Y),
    tune_loo = list(
      grid1 = v(g), grid2 = v(g), mat = m2list(tuned$mat),
      opt_lambda1 = as.numeric(tuned$opt.lambda1[[1]]),
      opt_lambda2 = as.numeric(tuned$opt.lambda2[[1]]),
      opt_score = as.numeric(tuned$opt.score[[1]])
    ),
    tune_loo_normalized = list(
      grid1 = v(g), grid2 = v(g), mat = m2list(normalized)
    ),
    rcc = c(ridge, list(shrinkage = rcc_fixture(X, Y, ncomp, "shrinkage")))
  )
}

data(linnerud)
data(nutrimouse)
X_lin <- as.matrix(linnerud$exercise)
Y_lin <- as.matrix(linnerud$physiological)
X_nut <- as.matrix(nutrimouse$lipid)
Y_nut <- as.matrix(nutrimouse$gene)

set.seed(7)
ev_data <- matrix(rnorm(60), nrow = 12, ncol = 5)
ev_data[1, 2] <- NA
ev_data[4, 1] <- NA
ev_variates <- matrix(rnorm(24), nrow = 12, ncol = 2)

set.seed(123)
nan_X <- matrix(rnorm(24), nrow = 8, ncol = 3)
nan_Y <- matrix(rnorm(16), nrow = 8, ncol = 2)
nan_X[1, 1] <- NA
nan_X[2, 2] <- NA
nan_Y[2, 1] <- NA
nan_folds <- split(seq_len(8), seq_len(8))
nan_X_original <- nan_X
nan_Y_original <- nan_Y
nan_score <- mixOmics:::Mfold(nan_X, nan_Y, 0.5, 0.5, nan_folds)

summary_fixture <- function(s) {
  list(
    can_cor = v(s$can.cor),
    keep = list(X = as.character(s$keep$X), Y = as.character(s$keep$Y)),
    cm_x_own = mat_fixture(s$Cm.X$own),
    cm_x_opp = mat_fixture(s$Cm.X$opp),
    cm_y_own = mat_fixture(s$Cm.Y$own),
    cm_y_opp = mat_fixture(s$Cm.Y$opp),
    rd_x_own = mat_fixture(s$Rd.X$own),
    rd_x_opp = mat_fixture(s$Rd.X$opp),
    rd_y_own = mat_fixture(s$Rd.Y$own),
    rd_y_opp = mat_fixture(s$Rd.Y$opp),
    what = as.character(s$what),
    digits = as.integer(s$digits),
    method = as.character(s$method)
  )
}

methods_fixture <- function(X, Y, fit, lambdas) {
  summary_plain <- summary_fixture(summary(fit))
  summary_cut <- tryCatch(
    summary_fixture(summary(fit, cutoff = 0.5)),
    error = function(e) conditionMessage(e)
  )
  summary_error <- tryCatch(
    summary(fit, cutoff = 0.99),
    error = function(e) conditionMessage(e)
  )

  cim_comp_specs <- list(
    comp_1 = 1L,
    comp_1_2 = 1:2,
    comp_all = seq_len(fit$ncomp)
  )
  cim_comp <- lapply(cim_comp_specs, function(comp) {
    tryCatch({
      pdf(NULL)
      mat_fixture(cim(fit, comp = comp, cluster = "none")$mat)
    }, error = function(e) list(error = conditionMessage(e)),
    finally = dev.off())
  })
  cim_cutoff <- tryCatch({
    pdf(NULL)
    mat_fixture(cim(fit, comp = 1:2, cutoff = 0.5, cluster = "none")$mat)
  }, error = function(e) list(error = conditionMessage(e)),
  finally = dev.off())
  cim_error <- tryCatch({
    pdf(NULL)
    cim(fit, comp = 1:2, cutoff = 0.99, cluster = "none")
    "no error"
  }, error = function(e) conditionMessage(e),
  finally = dev.off())
  cim_mapping_x <- tryCatch({
    pdf(NULL)
    mat_fixture(cim(fit, comp = 1:2, mapping = "X", cutoff = 0.5,
                     cluster = "none")$mat)
  }, error = function(e) list(error = conditionMessage(e)),
  finally = dev.off())
  cim_mapping_y <- tryCatch({
    pdf(NULL)
    mat_fixture(cim(fit, comp = 1:2, mapping = "Y", cluster = "none")$mat)
  }, error = function(e) list(error = conditionMessage(e)),
  finally = dev.off())

  plotvar_specs <- list(comp_1_2 = c(1L, 2L), comp_2_3 = c(2L, 3L))
  plotvar <- lapply(plotvar_specs, function(comps) {
    pdf(NULL)
    pv <- plotVar(fit, comp = comps, plot = FALSE)
    dev.off()
    list(
      comp = v(comps),
      x = v(pv$x), y = v(pv$y),
      block = as.character(pv$Block),
      names = as.character(pv$names),
      col = as.character(pv$col)
    )
  })

  plotindiv_specs <- c("XY-variate", "X-variate", "Y-variate", "multi")
  plotindiv <- setNames(lapply(plotindiv_specs, function(space) {
    pdf(NULL)
    pi <- plotIndiv(fit, comp = 1:2, rep.space = space, style = "graphics")
    dev.off()
    list(
      x = v(pi$df$x), y = v(pi$df$y),
      block = as.character(pi$df$Block),
      names = as.character(pi$df$names),
      labels = list(
        x = as.character(pi$graph$labels$x),
        y = as.character(pi$graph$labels$y)
      )
    )
  }), plotindiv_specs)

  loadings <- list()
  for (block in c("X", "Y")) {
    for (k in seq_len(fit$ncomp)) {
      lv <- mixOmics:::get.name.and.value(fit$loadings[[block]], k)
      loadings[[paste0(tolower(block), "_comp_", k)]] <- list(
        name = as.character(lv$name),
        value = v(lv$value$value.var)
      )
    }
  }

  plotloadings_error <- tryCatch({
    pdf(NULL)
    plotLoadings(fit, comp = 1, block = "X")
    "no error"
  }, error = function(e) conditionMessage(e),
  finally = dev.off())

  list(
    ncomp = as.integer(fit$ncomp),
    lambdas = v(lambdas),
    fit = c(
      rcc_fixture(X, Y, fit$ncomp, "ridge", lambdas[[1]], lambdas[[2]]),
      list(
        x_names = as.character(colnames(X)),
        y_names = as.character(colnames(Y)),
        sample_names = as.character(rownames(X))
      )
    ),
    summary = list(
      no_cutoff = summary_plain,
      cutoff_0_5 = summary_cut,
      cutoff_error = summary_error
    ),
    cim = list(
      comp = cim_comp,
      cutoff_0_5 = cim_cutoff,
      cutoff_error = cim_error,
      mapping_x = cim_mapping_x,
      mapping_y = cim_mapping_y
    ),
    plotvar = plotvar,
    plotindiv = plotindiv,
    loadings = loadings,
    notes = list(
      summary_has_ncomp_arg = FALSE,
      cim_has_plot_arg = FALSE,
      plotLoadings_rcc_error = plotloadings_error
    )
  )
}

cor_pairwise_fixture <- function() {
  set.seed(11)
  cmp_X <- matrix(rnorm(30), nrow = 10, ncol = 3)
  cmp_Y <- matrix(rnorm(20), nrow = 10, ncol = 2)
  cmp_X[1, 1] <- NA
  cmp_X[3, 2] <- NA
  cmp_Y[2, 1] <- NA
  zero_X <- cbind(a = 1:5, b = rep(2, 5), c = c(1, 3, 2, 4, 5))
  zero_Y <- cbind(d = c(2, 4, 3, 5, 4), e = c(1, 1, 2, 2, 3))
  list(
    nan = list(
      X = m2list(cmp_X), Y = m2list(cmp_Y),
      expected = m2list(suppressWarnings(cor(cmp_X, cmp_Y, use = "pairwise")))
    ),
    zero_variance = list(
      X = m2list(zero_X), Y = m2list(zero_Y),
      expected = m2list(suppressWarnings(cor(zero_X, zero_Y, use = "pairwise")))
    )
  )
}

si <- sessionInfo()
fixture <- list(
  meta = list(
    generator = "tests/comparison/r_reference/generate_rcc_fixtures.R",
    r_version = si$R.version$version.string,
    mixomics_version = as.character(packageVersion("mixOmics")),
    mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
    r_platform = si$platform,
    matrix_products = "default",
    lapack_version = sub(".*LAPACK version ([0-9.]+).*", "\\1",
                         grep("LAPACK version", capture.output(sessionInfo()), value = TRUE)),
    seed = 20
  ),
  linnerud = dataset_fixture(X_lin, Y_lin, list(0, 0.1, 1), 3L),
  nutrimouse = dataset_fixture(X_nut, Y_nut, list(0.001, 0.1, 1), 3L),
  explained_variance = list(
    data = m2list(ev_data),
    variates = m2list(ev_variates),
    ncomp = 2L,
    expected = v(mixOmics:::explained_variance(ev_data, ev_variates, 2L))
  ),
  nan_mfold = list(
    X = m2list(nan_X_original),
    Y = m2list(nan_Y_original),
    grid = c(0.5),
    score = as.numeric(nan_score)
  )
)

fixture$linnerud$methods <- methods_fixture(
  X_lin, Y_lin,
  rcc(X_lin, Y_lin, ncomp = 3, lambda1 = 0.1, lambda2 = 0.1),
  c(0.1, 0.1)
)
fixture$nutrimouse$methods <- methods_fixture(
  X_nut, Y_nut,
  rcc(X_nut, Y_nut, ncomp = 3, lambda1 = 0.064, lambda2 = 0.008),
  c(0.064, 0.008)
)
fixture$cor_pairwise <- cor_pairwise_fixture()

writeLines(jsonlite::toJSON(fixture, auto_unbox = TRUE, digits = 16,
                             na = "null"), con = output)
cat("written:", output, "\n")
