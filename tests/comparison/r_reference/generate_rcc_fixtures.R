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

writeLines(jsonlite::toJSON(fixture, auto_unbox = TRUE, digits = 16,
                            na = "null"), con = output)
cat("written:", output, "\n")
