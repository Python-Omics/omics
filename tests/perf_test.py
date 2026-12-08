# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for the performance assessment of the PLS family."""

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.models import pls, plsda
from pythomics.tools.perf import perf_pls, perf_plsda

FOLDS = [np.arange(0, 5), np.arange(5, 10), np.arange(10, 15), np.arange(15, 20)]


@pytest.fixture(scope="module")
def regression_data():
    """Return the linnerud blocks as float arrays."""
    dataset = load_linnerud()
    return (
        dataset.exercise.to_numpy(dtype=float),
        dataset.physiological.to_numpy(dtype=float),
    )


@pytest.fixture(scope="module")
def classification_data():
    """Return the nutrimouse lipid matrix and its diet factor."""
    dataset = load_nutrimouse()
    return (
        dataset.lipid.to_numpy(dtype=float),
        np.asarray(dataset.diet.astype(str), dtype=object),
    )


def test_perf_pls_reports_every_measure(regression_data):
    """The regression assessment reports the measures of mixOmics."""
    X, Y = regression_data

    outcome = perf_pls(pls(X, Y, ncomp=2), folds_list=FOLDS)

    measures = outcome.measures
    assert set(measures["measure"]) >= {
        "MSEP",
        "RMSEP",
        "R2",
        "Q2",
        "Q2.total",
        "RSS",
        "PRESS",
    }
    assert np.isfinite(measures["value"]).all()
    assert measures["nrep"].unique().tolist() == [1]


def test_perf_pls_is_deterministic(regression_data):
    """Two assessments with the same folds give the same measures."""
    X, Y = regression_data

    first = perf_pls(pls(X, Y, ncomp=2), folds_list=FOLDS)
    second = perf_pls(pls(X, Y, ncomp=2), folds_list=FOLDS)

    pd.testing.assert_frame_equal(first.measures, second.measures)


def test_perf_pls_rejects_the_invariant_mode(regression_data):
    """The invariant mode cannot be assessed."""
    X, Y = regression_data
    model = pls(X, Y, ncomp=2, mode="invariant")

    with pytest.raises(ValueError, match="'perf' is only available"):
        perf_pls(model, folds_list=FOLDS)


def test_perf_pls_rejects_missing_values(regression_data):
    """Missing values in the processed blocks stop the assessment."""
    X, Y = regression_data
    X = X.copy()
    X[0, 0] = np.nan

    with pytest.raises(ValueError, match="missing data in 'X' and/or 'Y'"):
        perf_pls(pls(X, Y, ncomp=2), folds_list=FOLDS)


def test_perf_plsda_reports_the_error_rates(classification_data):
    """The discriminant assessment reports the error rates per distance."""
    X, y = classification_data
    folds = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30), np.arange(30, 40)]

    outcome = perf_plsda(plsda(X, y, ncomp=2), folds_list=folds)

    assert list(outcome.error_rate.columns) == [
        "max.dist",
        "centroids.dist",
        "mahalanobis.dist",
    ]
    assert list(outcome.error_rate.index) == ["comp1", "comp2"]
    assert ((outcome.error_rate >= 0) & (outcome.error_rate <= 1)).all().all()
    assert list(outcome.error_rate_ber.columns) == list(outcome.error_rate.columns)
    assert outcome.error_rate_class["max.dist"].shape == (5, 2)
    assert list(outcome.choice_ncomp.index) == ["overall", "BER"]
    assert outcome.choice_ncomp.shape == (2, 3)


def test_perf_plsda_rejects_a_single_sample_class(classification_data):
    """A class with a single sample cannot be assessed."""
    X, _ = classification_data
    y = np.asarray(["a"] * 19 + ["b"] * 20 + ["c"], dtype=object)

    with pytest.raises(ValueError, match="only a single associated sample"):
        perf_plsda(plsda(X, y, ncomp=2), folds_list=FOLDS)


def test_pls_result_exposes_perf_and_auroc(classification_data):
    """The result offers the performance and the AUC of a DA model."""
    X, y = classification_data
    model = plsda(X, y, ncomp=2)

    outcome = model.perf(folds_list=[np.arange(0, 10), np.arange(10, 40)])
    assert outcome.error_rate.shape == (2, 3)

    auc = model.auroc()
    assert auc.auc.shape[1] == 2
    assert ((auc.auc >= 0) & (auc.auc <= 1)).all().all()
