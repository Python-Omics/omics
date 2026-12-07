# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the performance and tuning routines against mixOmics."""

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.models import pls, plsda
from pythomics.tools.perf import perf_pls, perf_plsda
from pythomics.tools.tune_pls import tune_plsda, tune_splsda

ATOL = 1e-6


def _r_runtime():
    ro = pytest.importorskip("rpy2").robjects
    R = ro.r
    R("suppressPackageStartupMessages(library(mixOmics))")
    return ro, R


def _assign_frame(ro, R, name, frame):
    """Assign a data frame with its row and column names to R."""
    values = frame.to_numpy(dtype=float)
    R.assign(
        name,
        ro.r.matrix(
            ro.FloatVector(values.ravel(order="F").tolist()),
            nrow=values.shape[0],
            ncol=values.shape[1],
        ),
    )
    R.assign(f"{name}_rows", ro.StrVector([str(v) for v in frame.index]))
    R.assign(f"{name}_cols", ro.StrVector([str(v) for v in frame.columns]))
    R(f"dimnames({name}) <- list({name}_rows, {name}_cols)")


def _run(R, lines):
    """Evaluate a list of R statements."""
    R("\n".join(lines))


def _r_perf_measures(R):
    """Return the long table of the R performance measures."""
    _run(
        R,
        [
            "long_measures <- do.call(rbind, lapply(names(fit_perf$measures),",
            "  function(name) {",
            "    values <- fit_perf$measures[[name]]$values",
            "    data.frame(measure = name,",
            "      feature = as.character(values$feature),",
            "      comp = as.character(values$comp),",
            "      value = as.numeric(values$value),",
            "      stringsAsFactors = FALSE)",
            "  }))",
        ],
    )
    measures = R("long_measures")
    return pd.DataFrame(
        {
            "measure": [str(value) for value in measures.rx2("measure")],
            "feature": [str(value) for value in measures.rx2("feature")],
            "comp": [str(value) for value in measures.rx2("comp")],
            "value": np.asarray(measures.rx2("value"), dtype=float),
        }
    )


@pytest.mark.r_oracle
def test_perf_regression_matches_mixomics():
    """perf() with explicit folds gives the same measures."""
    ro, R = _r_runtime()
    dataset = load_linnerud()
    _assign_frame(ro, R, "X", dataset.exercise)
    _assign_frame(ro, R, "Y", dataset.physiological)
    _run(
        R,
        [
            "folds <- list(1:5, 6:10, 11:15, 16:20)",
            "fit_perf <- perf(pls(X, Y, ncomp = 2),",
            "  validation = 'Mfold', folds = folds)",
        ],
    )

    outcome = perf_pls(
        pls(dataset.exercise, dataset.physiological, ncomp=2),
        folds_list=[
            np.arange(0, 5),
            np.arange(5, 10),
            np.arange(10, 15),
            np.arange(15, 20),
        ],
    )

    expected = _r_perf_measures(R)
    merged = pd.merge(
        expected,
        outcome.measures,
        on=["measure", "feature", "comp"],
        how="outer",
        suffixes=("_r", "_py"),
    )
    assert len(merged) == len(expected)
    difference = np.abs(merged["value_r"] - merged["value_py"])
    assert np.nanmax(difference.to_numpy()) <= ATOL


@pytest.mark.r_oracle
def test_perf_plsda_matches_mixomics():
    """The error rates of the DA assessment match the mixOmics oracle.

    ``perf`` does not accept an explicit list of folds for the discriminant
    models, so the oracle trains one model per fold and aggregates the
    predictions, which is the protocol of the internal ``MCVfold`` routine.
    """
    ro, R = _r_runtime()
    dataset = load_nutrimouse()
    _assign_frame(ro, R, "X", dataset.lipid)
    R.assign("y", ro.StrVector([str(v) for v in dataset.diet.astype(str)]))
    _run(
        R,
        [
            "y <- factor(y)",
            "folds <- list(1:10, 11:20, 21:30, 31:40)",
            "classes <- levels(y)",
            "distances <- c('max.dist', 'centroids.dist', 'mahalanobis.dist')",
            "error_rate <- matrix(0, nrow = 2, ncol = 3)",
            "for (index in 1:3) {",
            "  distance <- distances[index]",
            "  predictions <- matrix('', nrow(X), 2)",
            "  for (fold in folds) {",
            "    omit <- fold",
            "    keep <- setdiff(seq_len(nrow(X)), omit)",
            "    model <- plsda(X[keep, ], y[keep], ncomp = 2)",
            "    predicted <- predict(model, X[omit, ], dist = distance)",
            "    for (component in 1:2) {",
            "      predictions[omit, component] <- predicted$class[[distance]][, component]",
            "    }",
            "  }",
            "  for (component in 1:2) {",
            "    confusion <- get.confusion_matrix(",
            "      truth = factor(y, levels = classes), predicted = predictions[, component])",
            "    values <- as.matrix(confusion)",
            "    error_rate[component, index] <- 1 - sum(diag(values)) / sum(values)",
            "  }",
            "}",
        ],
    )

    outcome = perf_plsda(
        plsda(dataset.lipid, dataset.diet.astype(str), ncomp=2),
        folds_list=[
            np.arange(0, 10),
            np.arange(10, 20),
            np.arange(20, 30),
            np.arange(30, 40),
        ],
    )

    np.testing.assert_allclose(
        outcome.error_rate.to_numpy(),
        np.asarray(R("error_rate"), dtype=float),
        atol=ATOL,
        rtol=0,
    )


_GRID_SCRIPT = [
    "y <- factor(y)",
    "folds <- list(1:10, 11:20, 21:30, 31:40)",
    "keep_x_grid <- c(@GRID@)",
    "classes <- levels(y)",
    "chosen <- list()",
    "rates <- matrix(0, nrow = 2, ncol = 3)",
    "distances <- c('max.dist', 'centroids.dist', 'mahalanobis.dist')",
    "for (distance in distances) {",
    "  chosen[[distance]] <- integer(0)",
    "}",
    "for (component in 1:2) {",
    "  for (index in 1:3) {",
    "    distance <- distances[index]",
    "    candidate_rates <- numeric(length(keep_x_grid))",
    "    for (candidate in seq_along(keep_x_grid)) {",
    "      predictions <- matrix('', nrow(X), 1)",
    "      for (fold in folds) {",
    "        omit <- fold",
    "        keep <- setdiff(seq_len(nrow(X)), omit)",
    "        model <- @MODEL@(X[keep, ], y[keep], ncomp = component@KEEPX@)",
    "        predicted <- predict(model, X[omit, ], dist = distance)",
    "        predictions[omit, 1] <- predicted$class[[distance]][, component]",
    "      }",
    "      confusion <- get.confusion_matrix(",
    "        truth = factor(y, levels = classes), predicted = predictions[, 1])",
    "      values <- as.matrix(confusion)",
    "      candidate_rates[candidate] <- 1 - sum(diag(values)) / sum(values)",
    "    }",
    "    best <- which.min(candidate_rates)",
    "    chosen[[distance]] <- c(chosen[[distance]], keep_x_grid[best])",
    "    rates[component, index] <- min(candidate_rates)",
    "  }",
    "}",
]


def _run_grid(R, grid, model, keepx):
    """Run the grid search of mixOmics and return the selection."""
    script = [
        line.replace("@GRID@", ", ".join(str(value) for value in grid))
        .replace("@MODEL@", model)
        .replace("@KEEPX@", keepx)
        for line in _GRID_SCRIPT
    ]
    _run(R, script)
    return {
        distance: [int(value) for value in R(f"chosen[['{distance}']]")]
        for distance in ("max.dist", "centroids.dist", "mahalanobis.dist")
    }


@pytest.mark.r_oracle
def test_tune_splsda_matches_mixomics_grid():
    """The variable selection of the sparse DA tuning matches mixOmics."""
    ro, R = _r_runtime()
    dataset = load_nutrimouse()
    _assign_frame(ro, R, "X", dataset.lipid)
    R.assign("y", ro.StrVector([str(v) for v in dataset.diet.astype(str)]))
    expected = _run_grid(
        R,
        [3, 5, 8, 10],
        "splsda",
        ", keepX = c(chosen[[distance]], keep_x_grid[candidate])",
    )

    outcome = tune_splsda(
        dataset.lipid,
        dataset.diet.astype(str),
        ncomp=2,
        folds_list=[
            np.arange(0, 10),
            np.arange(10, 20),
            np.arange(20, 30),
            np.arange(30, 40),
        ],
        keep_x_grid=[3, 5, 8, 10],
    )

    for distance, values in expected.items():
        assert list(outcome.choice_keep_x[distance]) == values
    np.testing.assert_allclose(
        outcome.error_rate.to_numpy(),
        np.asarray(R("rates"), dtype=float),
        atol=ATOL,
        rtol=0,
    )


@pytest.mark.r_oracle
def test_tune_plsda_matches_mixomics_grid():
    """The dense DA tuning gives the same error rates as mixOmics."""
    ro, R = _r_runtime()
    dataset = load_nutrimouse()
    _assign_frame(ro, R, "X", dataset.lipid)
    R.assign("y", ro.StrVector([str(v) for v in dataset.diet.astype(str)]))
    _run(
        R,
        [
            "y <- factor(y)",
            "folds <- list(1:10, 11:20, 21:30, 31:40)",
            "classes <- levels(y)",
            "distances <- c('max.dist', 'centroids.dist', 'mahalanobis.dist')",
            "error_rate <- matrix(0, nrow = 2, ncol = 3)",
            "for (index in 1:3) {",
            "  distance <- distances[index]",
            "  predictions <- matrix('', nrow(X), 2)",
            "  for (fold in folds) {",
            "    omit <- fold",
            "    keep <- setdiff(seq_len(nrow(X)), omit)",
            "    model <- plsda(X[keep, ], y[keep], ncomp = 2)",
            "    predicted <- predict(model, X[omit, ], dist = distance)",
            "    for (component in 1:2) {",
            "      predictions[omit, component] <- predicted$class[[distance]][, component]",
            "    }",
            "  }",
            "  for (component in 1:2) {",
            "    confusion <- get.confusion_matrix(",
            "      truth = factor(y, levels = classes), predicted = predictions[, component])",
            "    values <- as.matrix(confusion)",
            "    error_rate[component, index] <- 1 - sum(diag(values)) / sum(values)",
            "  }",
            "}",
        ],
    )

    outcome = tune_plsda(
        dataset.lipid,
        dataset.diet.astype(str),
        ncomp=2,
        folds_list=[
            np.arange(0, 10),
            np.arange(10, 20),
            np.arange(20, 30),
            np.arange(30, 40),
        ],
    )

    np.testing.assert_allclose(
        outcome.error_rate.to_numpy(),
        np.asarray(R("error_rate"), dtype=float),
        atol=ATOL,
        rtol=0,
    )
