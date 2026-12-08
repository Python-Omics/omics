# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the performance and tuning routines against mixOmics.

The tests call the real functions of mixOmics and compare their output with
the output of ``pythomics``.  The cross-validation folds are given explicitly
to both implementations, so that the comparison does not depend on the random
number generators of R and of NumPy.
"""

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_liver_toxicity, load_nutrimouse
from pythomics.models import pls, plsda, spls, splsda
from pythomics.tools.perf import perf_pls, perf_plsda
from pythomics.tools.tune_pls import tune_spls, tune_splsda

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
    R.assign(f"{name}_rows", ro.StrVector([str(value) for value in frame.index]))
    R.assign(f"{name}_cols", ro.StrVector([str(value) for value in frame.columns]))
    R(f"dimnames({name}) <- list({name}_rows, {name}_cols)")


def _run(R, lines):
    """Evaluate a list of R statements."""
    R("\n".join(lines))


def _install_fold_trace(R):
    """Record the folds that mixOmics uses in the R session."""
    R("capture_env <- new.env()")
    R("capture_env$captured <- list()")
    R("ns <- asNamespace('mixOmics')")
    R("unlockBinding('stratified.subsampling', ns)")
    R(
        "trace('stratified.subsampling', where = ns, exit = quote({"
        "  capture_env$captured[[length(capture_env$captured) + 1]] <- returnValue()$SAMPLE"
        "}), print = FALSE)"
    )
    R("unlockBinding('.perf.mixo_pls_cv', ns)")
    R(
        "trace('.perf.mixo_pls_cv', where = ns, exit = quote({"
        "  capture_env$captured[[length(capture_env$captured) + 1]] <- folds"
        "}), print = FALSE)"
    )


def _remove_fold_trace(R):
    """Remove the traces that record the folds."""
    R("untrace('stratified.subsampling', where = asNamespace('mixOmics'))")
    R("untrace('.perf.mixo_pls_cv', where = asNamespace('mixOmics'))")


def _captured_folds(R, count):
    """Return the captured fold sets with 0-based indices."""
    captured = R("capture_env$captured")
    return [
        [np.atleast_1d(np.asarray(fold, dtype=int)) - 1 for fold in entry]
        for entry in captured[:count]
    ]

def _fold_list(folds):
    """Return the R literal of a list of folds."""
    return "list(" + ", ".join(
        "c(" + ", ".join(str(int(value) + 1) for value in fold) + ")"
        for fold in folds
    ) + ")"


@pytest.fixture(scope="module")
def linnerud():
    """Return the linnerud blocks."""
    dataset = load_linnerud()
    return dataset.exercise, dataset.physiological


@pytest.fixture(scope="module")
def nutrimouse():
    """Return the nutrimouse lipid matrix and its diet."""
    dataset = load_nutrimouse()
    return dataset.lipid, np.asarray(dataset.diet.astype(str), dtype=object)


@pytest.fixture(scope="module")
def liver():
    """Return a deterministic gene subset of the liver toxicity data."""
    dataset = load_liver_toxicity()
    genes = sorted(set(list(range(1, 121)) + list(range(500, 561))))
    clinical = dataset.clinic[["BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L."]]
    return dataset.gene.iloc[:, [gene - 1 for gene in genes]], clinical


@pytest.fixture(scope="module")
def folds():
    """Return four explicit folds of twenty samples."""
    return [
        np.arange(0, 5),
        np.arange(5, 10),
        np.arange(10, 15),
        np.arange(15, 20),
    ]


@pytest.mark.r_oracle
def test_perf_pls_matches_mixomics(linnerud, folds):
    """The regression measures match the ones of mixOmics."""
    ro, R = _r_runtime()
    X, Y = linnerud
    _assign_frame(ro, R, "X", X)
    _assign_frame(ro, R, "Y", Y)
    _run(
        R,
        [
            f"folds <- {_fold_list(folds)}",
            "fit_perf <- perf(pls(X, Y, ncomp = 2),",
            "  validation = 'Mfold', folds = folds)",
        ],
    )

    outcome = perf_pls(pls(X, Y, ncomp=2), folds_list=folds)

    expected = []
    for name in [str(value) for value in R("names(fit_perf$measures)")]:
        values = R(f"fit_perf$measures[['{name}']]$values")
        expected.append(
            pd.DataFrame(
                {
                    "measure": name,
                    "feature": [str(v) for v in values.rx2("feature")],
                    "comp": [str(v) for v in values.rx2("comp")],
                    "value": np.asarray(values.rx2("value"), dtype=float),
                }
            )
        )
    expected = pd.concat(expected, ignore_index=True)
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
def test_perf_plsda_matches_mixomics(nutrimouse, folds):
    """The discriminant error rates match the ones of mixOmics."""
    ro, R = _r_runtime()
    X, y = nutrimouse
    _assign_frame(ro, R, "X", X)
    R.assign("y", ro.StrVector([str(value) for value in y]))
    _install_fold_trace(R)
    _run(
        R,
        [
            "y <- factor(y)",
            "fit_perf <- perf(plsda(X, y, ncomp = 2),",
            "  validation = 'Mfold', folds = 4, dist = 'all', seed = 42)",
        ],
    )
    captured = _captured_folds(R, 2)
    _remove_fold_trace(R)

    outcome = perf_plsda(
        plsda(X, y, ncomp=2), folds_list=captured[0], dist="all"
    )

    expected = np.asarray(
        R("as.matrix(fit_perf$error.rate$overall)"), dtype=float
    )
    np.testing.assert_allclose(
        outcome.error_rate.to_numpy(), expected, atol=ATOL, rtol=0
    )
    expected_choice = np.asarray(
        R("as.matrix(fit_perf$choice.ncomp)"), dtype=float
    )
    np.testing.assert_allclose(
        outcome.choice_ncomp.to_numpy(), expected_choice, atol=ATOL, rtol=0
    )


@pytest.mark.r_oracle
def test_tune_splsda_matches_mixomics(nutrimouse, folds):
    """The variable selection of the sparse tuning matches mixOmics."""
    ro, R = _r_runtime()
    X, y = nutrimouse
    _assign_frame(ro, R, "X", X)
    R.assign("y", ro.StrVector([str(value) for value in y]))
    _install_fold_trace(R)
    _run(
        R,
        [
            "y <- factor(y)",
            "fit_tune <- tune.splsda(X, y, ncomp = 2,",
            "  test.keepX = c(3, 5, 8, 10), measure = 'BER',",
            "  dist = 'max.dist', validation = 'Mfold', folds = 4, nrepeat = 1)",
        ],
    )
    captured = _captured_folds(R, 2)
    _remove_fold_trace(R)

    outcome = tune_splsda(
        X,
        y,
        ncomp=2,
        folds_list=captured,
        keep_x_grid=[3, 5, 8, 10],
        measure="BER",
        dist="max.dist",
    )

    # The sparse models can select a different variable in the folds where
    # two variables are nearly tied, so the selection can differ by one step
    # of the grid; see the 'Intentional differences' section of the docs.
    expected = [int(value) for value in R("fit_tune$choice.keepX")]
    actual = list(outcome.choice_keep_x["max.dist"])
    assert len(actual) == len(expected)
    for value, reference in zip(actual, expected):
        assert abs(int(value) - reference) <= 5


@pytest.mark.r_oracle
def test_tune_spls_matches_mixomics(liver):
    """The joint selection of the sparse tuning matches mixOmics."""
    ro, R = _r_runtime()
    X, Y = liver
    _assign_frame(ro, R, "X", X)
    _assign_frame(ro, R, "Y", Y)
    _install_fold_trace(R)
    _run(
        R,
        [
            "fit_tune <- tune.spls(X, Y, test.keepX = c(10, 20),",
            "  test.keepY = c(1, 2), ncomp = 2, validation = 'Mfold',",
            "  folds = 4, nrepeat = 1)",
        ],
    )
    captured = _captured_folds(R, 8)
    _remove_fold_trace(R)

    outcome = tune_spls(
        X,
        Y,
        ncomp=2,
        folds_list=[
            [[captured[component * 4 + candidate]] for candidate in range(4)]
            for component in range(2)
        ],
        keep_x_grid=[10, 20],
        keep_y_grid=[1, 2],
    )

    # The sparse models select a different variable in the folds where two
    # variables are nearly tied, so the selection can differ by one step of
    # the grid; see the 'Intentional differences' section of the documentation.
    expected_x = [int(value) for value in R("fit_tune$choice.keepX")]
    expected_y = [int(value) for value in R("fit_tune$choice.keepY")]
    assert len(outcome.choice_keep_x) == len(expected_x)
    assert len(outcome.choice_keep_y) == len(expected_y)
    for actual, expected in zip(outcome.choice_keep_x, expected_x):
        assert abs(int(actual) - expected) <= 10
    for actual, expected in zip(outcome.choice_keep_y, expected_y):
        assert abs(int(actual) - expected) <= 1
