# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

#' Generate the reference fixtures of the plots of the block models.
#'
#' The script fits the block models of mixOmics and stores the data that the
#' plots of mixOmics compute, so that the Python implementation can be
#' compared with them:
#'
#' * `plotIndiv` stores the variates of every block and the average of the
#'   variates;
#' * `plotVar` stores the correlations of the variables with the components;
#' * `plotLoadings` stores the loadings and the contributions of the selected
#'   variables;
#' * `network` stores the similarity matrix of every pair of blocks;
#' * `plot.perf` stores the error rates of the votes;
#' * `plot.tune` stores the error rate of every candidate;
#' * `circosPlot` stores the similarity matrix, the links and the expression
#'   profiles;
#' * `cimDiablo` stores the matrix of the map and the order of its rows and
#'   of its columns;
#' * `plotDiablo` stores the variates of every block and their
#'   correlations.
#'
#' The initialisation of the loadings is captured with a trace, because
#' mixOmics initialises them with an approximate singular value
#' decomposition whose sign is randomised.
#'
#' Usage:
#'   Rscript tests/comparison/r_reference/generate_block_plot_fixtures.R [output_dir]

suppressPackageStartupMessages(library(mixOmics))
suppressPackageStartupMessages(library(jsonlite))
suppressPackageStartupMessages(library(RColorBrewer))
suppressPackageStartupMessages(library(reshape2))
suppressPackageStartupMessages(library(tidyr))
suppressPackageStartupMessages(library(dplyr))

args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args) >= 1) {
  args[[1]]
} else {
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

SEED <- 42L
options(device = function(...) grDevices::pdf(NULL))
pdf(NULL)

data(nutrimouse, package = "mixOmics")
data(breast.TCGA, package = "mixOmics")

NSPACE <- asNamespace("mixOmics")

matrix_to_json <- function(values) {
  if (is.null(values) || !is.matrix(values)) {
    return(NULL)
  }
  lapply(seq_len(nrow(values)), function(row) as.numeric(values[row, ]))
}

capture_env <- new.env()
capture_env$init <- list()

trace(
  "initialisation_by_svd",
  where = NSPACE,
  exit = quote({
    capture_env$init[[length(capture_env$init) + 1]] <- lapply(
      loadings.A, function(values) as.numeric(values)
    )
  }),
  print = FALSE
)

write_fixture <- function(payload, name) {
  path <- file.path(output_dir, paste0(name, ".json"))
  writeLines(
    toJSON(payload, auto_unbox = TRUE, digits = 16, na = "null"),
    con = path
  )
  cat(sprintf("written: %s (%.1f KB)\n", path, file.info(path)$size / 1024))
}

## The data of the plots of one block model.
capture_plots <- function(object, X, Y, comp = c(1, 2), ncomp = 1) {
  blocks <- names(X)
  initialisation <- capture_env$init
  capture_env$init <- list()

  ##-- plotIndiv: the variates of every block and their average.
  average_object <- mixOmics:::.add_average_blocks(
    block_object = object, average_blocks = c("average", "weighted.average")
  )
  indiv <- list()
  for (name in c(blocks, "average", "weighted.average")) {
    indiv[[name]] <- as.numeric(average_object$variates[[name]][, comp])
  }

  ##-- plotVar: the correlations of the variables with the components.
  var_cor <- list()
  var_names <- list()
  for (name in blocks) {
    selected <- unique(unlist(lapply(comp, function(y) {
      selectVar(object, block = name, comp = y)[[1]]$name
    })))
    keep <- colnames(X[[name]]) %in% selected
    cord <- mixOmics:::.cor_orthogonalised(
      X[[name]][, keep, drop = FALSE], object$variates[[name]][, comp]
    )
    var_cor[[name]] <- matrix_to_json(cord)
    var_names[[name]] <- colnames(X[[name]])[keep]
  }

  ##-- plotLoadings: the loadings and the contributions.
  loadings <- list()
  contributions <- list()
  groups <- list()
  colors <- list()
  for (name in blocks) {
    selected <- selectVar(object, comp = comp[1], block = name)[[1]]
    loadings[[name]] <- as.numeric(selected$value[, 1])
    positions <- match(selected$name, rownames(object$loadings[[name]]))
    X.dat <- X[[name]][, positions, drop = FALSE]
    contrib <- mixOmics:::get.contrib.df(
      Y = Y,
      X = X.dat,
      method = "mean",
      contrib = "max",
      value.selected.var = selected$value[, 1],
      colnames.X = selected$name,
      name.selected.var = selected$name,
      legend.color = color.mixo(1:nlevels(Y)),
      col.ties = "white"
    )
    contributions[[name]] <- lapply(seq_len(nrow(contrib)), function(i) {
      as.numeric(contrib[i, levels(Y)])
    })
    groups[[name]] <- as.character(contrib$GroupContrib)
    colors[[name]] <- as.character(contrib$color)
  }

  ##-- network: the similarity matrix of every pair of blocks.
  coord <- list()
  kept <- list()
  for (name in blocks) {
    load <- object$loadings[[name]]
    keep <- apply(abs(load[, comp, drop = FALSE]), 1, sum) > 0
    kept[[name]] <- rownames(load)[keep]
    coord[[name]] <- cor(
      X[[name]][, keep, drop = FALSE],
      object$variates[[name]][, comp],
      use = "pairwise"
    )
  }
  network_matrices <- list()
  for (i in seq_along(blocks[-1])) {
    for (j in (i + 1):length(blocks)) {
      first <- blocks[i]
      second <- blocks[j]
      network_matrices[[paste(first, second, sep = "|")]] <- list(
        matrix = matrix_to_json(coord[[first]] %*% t(coord[[second]])),
        row_names = paste0(kept[[first]], "_", first),
        col_names = paste0(kept[[second]], "_", second)
      )
    }
  }

  ##-- circosPlot: the similarity matrix, the links and the profiles.
  sim_list <- list()
  for (i in seq_along(blocks)) {
    sim_list[[i]] <- lapply(seq_along(blocks), function(j) {
      coord[[blocks[i]]] %*% t(coord[[blocks[j]]])
    })
  }
  sim_list <- lapply(sim_list, function(i) do.call(cbind, i))
  sim_mat <- do.call(rbind, sim_list)
  sim_names <- unlist(lapply(blocks, function(name) paste0(kept[[name]], "_", name)))
  links <- expand.grid(i = seq_len(nrow(sim_mat)), j = seq_len(ncol(sim_mat)))
  links$value <- as.numeric(sim_mat[cbind(links$i, links$j)])
  links <- links[links$i != links$j, ]
  links <- links[abs(links$value) >= 0.3, ]
  ## The links of R are the pairs of the matrix, in the order of the columns.
  links <- links[order(links$j, links$i), ]
  circos_links <- list(
    feat1 = sim_names[links$i],
    feat2 = sim_names[links$j],
    value = links$value
  )
  profiles <- list()
  for (name in blocks) {
    data <- X[[name]][, kept[[name]], drop = FALSE]
    means <- list()
    deviations <- list()
    for (level in levels(Y)) {
      mask <- Y == level
      means[[level]] <- as.numeric(colMeans(data[mask, , drop = FALSE]))
      deviations[[level]] <- as.numeric(apply(data[mask, , drop = FALSE], 2, sd))
    }
    profiles[[name]] <- list(
      names = paste0(kept[[name]], "_", name),
      mean = means,
      sd = deviations
    )
  }

  ##-- circosPlot: the order of the variables of the bands and the
  ## expression that is drawn.  The pipeline is the one of circosPlot: the
  ## scaled data of the model is gathered, the mean and the deviation of
  ## every variable are computed in every class, the pairs are sorted by
  ## their mean and the bands of the blocks are built with genChr.
  circos_object <- object
  if (inherits(circos_object, c("block.plsda", "block.splsda"))) {
    circos_object$variates[circos_object$indY] <- NULL
    circos_object$loadings[circos_object$indY] <- NULL
  }
  circos_object$X <- mapply(
    circos_object$X, names(circos_object$X), FUN = function(mat, blockname) {
      colnames(mat) <- sprintf("%s_%s", colnames(mat), blockname)
      mat
    }, SIMPLIFY = FALSE
  )
  circos_object$loadings <- mapply(
    circos_object$loadings, names(circos_object$loadings), FUN = function(mat, blockname) {
      rownames(mat) <- sprintf("%s_%s", rownames(mat), blockname)
      mat
    }, SIMPLIFY = FALSE
  )
  keep_circos <- lapply(circos_object$loadings, function(i) {
    apply(abs(i)[, comp, drop = FALSE], 1, sum) > 0
  })
  Xdat <- as.data.frame(do.call(cbind, circos_object$X)[, sim_names])
  AvgFeatExp0 <- suppressMessages(mutate(.data = Xdat, Y = Y))
  AvgFeatExp0 <- suppressMessages(gather(data = AvgFeatExp0, Features, Exp, -Y))
  AvgFeatExp0 <- suppressMessages(group_by(.data = AvgFeatExp0, Y, Features))
  AvgFeatExp0 <- suppressMessages(summarise(
    .data = AvgFeatExp0,
    Mean = mean(Exp, na.rm = TRUE),
    SD = sd(Exp, na.rm = TRUE)
  ))
  AvgFeatExp0$Dataset <- factor(
    rep(names(circos_object$X), unlist(lapply(keep_circos, sum))),
    levels = names(circos_object$X)
  )[match(AvgFeatExp0$Features, colnames(Xdat))]
  featExp <- group_by(.data = AvgFeatExp0, Dataset, Y)
  featExp <- suppressMessages(arrange(.data = featExp, Mean))
  chr <- mixOmics:::genChr(
    featExp, color.blocks = brewer.pal(n = 12, name = "Paired")
  )
  Xblocks <- unique(paste0("chr", names(circos_object$X)))
  chr$block <- factor(chr$chrom, levels = Xblocks, ordered = TRUE)
  chr <- chr[order(chr$block), ]
  chr$block <- NULL
  layout <- mixOmics:::.circos_layout(
    chr, blocks = unique(chr$chrom), centre = 400
  )
  expr <- dcast(as.data.frame(featExp), formula = Features ~ Y, value.var = "Mean")
  levels_y <- setdiff(colnames(expr), "Features")
  circos_order <- list()
  circos_means <- list()
  circos_angles <- list()
  for (name in names(circos_object$X)) {
    rows <- which(layout$bands$chrom == paste0("chr", name))
    circos_order[[name]] <- as.character(layout$bands$name[rows])
    means <- as.matrix(expr[
      match(layout$bands$name[rows], expr$Features), levels_y, drop = FALSE
    ])
    circos_means[[name]] <- lapply(seq_along(levels_y), function(j) {
      as.numeric(means[, j])
    })
    names(circos_means[[name]]) <- levels_y
    circos_angles[[name]] <- list(
      start = as.numeric(layout$bands$angle.start[rows]),
      end = as.numeric(layout$bands$angle.end[rows]),
      mid = as.numeric(layout$bands$angle.mid[rows])
    )
  }

  ##-- cimDiablo: the matrix of the map and its orders.
  keepA <- lapply(object$loadings, function(i) apply(abs(i)[, comp, drop = FALSE], 1, sum) > 0)
  XDatList <- mapply(function(x, y) x[, y], x = X, y = keepA[-length(keepA)], SIMPLIFY = FALSE)
  XDat <- do.call(cbind, XDatList)
  XDat[is.na(XDat)] <- 0
  XDat[which(XDat > 3)] <- 3
  XDat[which(XDat < -3)] <- -3
  VarLabels <- factor(
    rep(names(keepA[-length(keepA)]), lapply(keepA[-length(keepA)], sum)),
    levels = names(X)
  )
  cim_result <- mixOmics::cim(
    XDat,
    cluster = "both",
    dist.method = c("euclidean", "euclidean"),
    clust.method = c("complete", "complete"),
    row.sideColors = color.mixo(1:nlevels(Y))[as.numeric(Y)],
    col.sideColors = brewer.pal(n = 12, name = "Paired")[seq(2, 12, by = 2)][
      as.numeric(VarLabels)
    ]
  )

  ##-- plotDiablo: the variates and their correlations.
  diablo_variates <- list()
  for (name in blocks) {
    diablo_variates[[name]] <- as.numeric(object$variates[[name]][, ncomp])
  }
  diablo_cor <- list()
  for (i in seq_along(blocks)) {
    for (j in seq_along(blocks)) {
      diablo_cor[[paste(i, j, sep = "|")]] <- as.numeric(
        cor(diablo_variates[[blocks[i]]], diablo_variates[[blocks[j]]])
      )
    }
  }

  list(
    initialisation = initialisation,
    indiv = indiv,
    var_cor = var_cor,
    var_names = var_names,
    loadings = loadings,
    contributions = contributions,
    groups = groups,
    colors = colors,
    network = network_matrices,
    circos = list(
      matrix = matrix_to_json(sim_mat),
      names = sim_names,
      links = circos_links,
      profiles = profiles,
      order = circos_order,
      band_means = circos_means,
      band_angles = circos_angles
    ),
    cim = list(
      mat = matrix_to_json(cim_result$mat),
      raw = matrix_to_json(XDat),
      row_names = as.character(cim_result$row.names),
      col_names = as.character(cim_result$col.names),
      rowInd = as.integer(cim_result$rowInd),
      colInd = as.integer(cim_result$colInd),
      row_merge = matrix_to_json(
        hclust(dist(XDat), method = "complete")$merge
      ),
      col_merge = matrix_to_json(
        hclust(dist(t(XDat)), method = "complete")$merge
      ),
      row_dist = matrix_to_json(as.matrix(dist(XDat))),
      col_dist = matrix_to_json(as.matrix(dist(t(XDat)))),
      row_order = as.integer(
        order.dendrogram(as.dendrogram(hclust(dist(XDat), method = "complete")))
      ),
      col_order = as.integer(
        order.dendrogram(as.dendrogram(hclust(dist(t(XDat)), method = "complete")))
      )
    ),
    diablo = list(variates = diablo_variates, correlations = diablo_cor)
  )
}

## ------------------------------------------------------------------ ##
## nutrimouse: the gene and the lipid blocks.
## ------------------------------------------------------------------ ##

X_nutri <- list(
  gene = as.matrix(nutrimouse$gene[, 1:40]),
  lipid = as.matrix(nutrimouse$lipid[, 1:20])
)
diet_nutri <- nutrimouse$diet

capture_env$init <- list()
set.seed(SEED)
fit_nutri <- block.splsda(
  X_nutri, Y = diet_nutri, ncomp = 2,
  keepX = list(gene = c(10, 5), lipid = c(5, 3)), design = 1
)
plots_nutri <- capture_plots(fit_nutri, X_nutri, diet_nutri)

write_fixture(
  list(
    meta = list(
      r_version = R.version$version.string,
      mixomics_version = as.character(packageVersion("mixOmics")),
      mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
      seed = SEED
    ),
    blocks = list(
      gene = list(
        names = as.character(colnames(X_nutri$gene)),
        samples = as.character(rownames(X_nutri$gene))
      ),
      lipid = list(
        names = as.character(colnames(X_nutri$lipid)),
        samples = as.character(rownames(X_nutri$lipid))
      )
    ),
    classes = levels(diet_nutri),
    ncomp = 2,
    keepX = list(gene = c(10, 5), lipid = c(5, 3)),
    design = 1,
    plots = plots_nutri
  ),
  "block_plots_nutrimouse"
)

## ------------------------------------------------------------------ ##
## breast.TCGA: the example of DIABLO.
## ------------------------------------------------------------------ ##

X_tcga <- list(
  mrna = as.matrix(breast.TCGA$data.train$mrna),
  mirna = as.matrix(breast.TCGA$data.train$mirna),
  protein = as.matrix(breast.TCGA$data.train$protein)
)
subtype_tcga <- breast.TCGA$data.train$subtype

capture_env$init <- list()
set.seed(SEED)
fit_tcga <- block.splsda(
  X_tcga, Y = subtype_tcga, ncomp = 2, design = 0.1,
  keepX = list(mrna = c(10, 5), mirna = c(5, 3), protein = c(2, 2))
)
plots_tcga <- capture_plots(fit_tcga, X_tcga, subtype_tcga)

write_fixture(
  list(
    meta = list(
      r_version = R.version$version.string,
      mixomics_version = as.character(packageVersion("mixOmics")),
      mixomics_commit = "b46a71a431d95435da6578ea4652b5e7dec69132",
      seed = SEED
    ),
    blocks = list(
      mrna = list(
        names = as.character(colnames(X_tcga$mrna)),
        samples = as.character(rownames(X_tcga$mrna))
      ),
      mirna = list(
        names = as.character(colnames(X_tcga$mirna)),
        samples = as.character(rownames(X_tcga$mirna))
      ),
      protein = list(
        names = as.character(colnames(X_tcga$protein)),
        samples = as.character(rownames(X_tcga$protein))
      )
    ),
    classes = levels(subtype_tcga),
    ncomp = 2,
    keepX = list(mrna = c(10, 5), mirna = c(5, 3), protein = c(2, 2)),
    design = 0.1,
    plots = plots_tcga
  ),
  "block_plots_breastTCGA"
)

untrace("initialisation_by_svd", where = NSPACE)
