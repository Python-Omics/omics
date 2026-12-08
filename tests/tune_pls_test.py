# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for the tuning routines of the PLS family."""

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.tools import (
    perf_pls,
    tune,
    tune_pls,
    tune_plsda,
    tune_rcc,
    tune_spls,
    tune_splsda,
)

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


def test_tune_pls_returns_the_performance_measures(regression_data):
    """Tuning a regression PLS model returns its performance measures."""
    X, Y = regression_data

    outcome = tune_pls(X, Y, ncomp=2, folds_list=FOLDS)

    assert "MSEP" in set(outcome.measures["measure"])
    assert outcome.call["validation"] == "Mfold"


def test_tune_pls_matches_the_direct_performance_assessment(regression_data):
    """Tuning a PLS model is the performance assessment of that model."""
    X, Y = regression_data

    tuned = tune_pls(X, Y, ncomp=2, folds_list=FOLDS)
    direct = perf_pls(
        tune_pls_model(X, Y), folds_list=FOLDS
    )

    pd.testing.assert_frame_equal(tuned.measures, direct.measures)


def tune_pls_model(X, Y):
    """Return the PLS model used by the tuning routine."""
    from pythomics.models import pls

    return pls(X, Y, ncomp=2)


def test_tune_spls_selects_variables(regression_data):
    """Tuning an sPLS model selects the number of variables."""
    X, Y = regression_data

    outcome = tune_spls(X, Y, ncomp=2, folds_list=FOLDS, keep_x_grid=[1, 2, 3])

    assert len(outcome.choice_keep_x) == 2
    assert all(1 <= value <= 3 for value in outcome.choice_keep_x)
    assert 1 <= outcome.choice_ncomp <= 2


def test_tune_spls_is_deterministic(regression_data):
    """Two tunings with the same folds give the same selection."""
    X, Y = regression_data

    first = tune_spls(X, Y, ncomp=2, folds_list=FOLDS, keep_x_grid=[1, 2, 3])
    second = tune_spls(X, Y, ncomp=2, folds_list=FOLDS, keep_x_grid=[1, 2, 3])

    assert first.choice_keep_x == second.choice_keep_x
    assert first.choice_ncomp == second.choice_ncomp


def test_tune_plsda_selects_the_components(classification_data):
    """Tuning a PLS-DA model selects the number of components."""
    X, y = classification_data
    folds = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30), np.arange(30, 40)]

    outcome = tune_plsda(X, y, ncomp=2, folds_list=folds)

    assert 1 <= int(outcome.choice_ncomp.loc["overall", "max.dist"]) <= 2
    assert list(outcome.error_rate.columns) == [
        "max.dist",
        "centroids.dist",
        "mahalanobis.dist",
    ]
    assert outcome.error_rate.shape == (2, 3)
    assert ((outcome.error_rate >= 0) & (outcome.error_rate <= 1)).all().all()


def test_tune_splsda_selects_variables_and_components(classification_data):
    """Tuning an sPLS-DA model selects the variables and the components."""
    X, y = classification_data
    folds = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30), np.arange(30, 40)]

    outcome = tune_splsda(X, y, ncomp=2, folds_list=folds, keep_x_grid=[5, 10])

    assert set(outcome.choice_keep_x) == {
        "max.dist",
        "centroids.dist",
        "mahalanobis.dist",
    }
    for values in outcome.choice_keep_x.values():
        assert len(values) == 2
        assert all(value in (5, 10) for value in values)
    assert outcome.error_rate.shape == (2, 2)
    assert outcome.error_rate_class.shape == (5, 2)


def test_tune_splsda_reuses_the_selected_variables(classification_data):
    """Every component of the sparse tuning reuses the previous selection."""
    X, y = classification_data
    folds = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30), np.arange(30, 40)]

    outcome = tune_splsda(X, y, ncomp=2, folds_list=folds, keep_x_grid=[5, 10])

    # The grid is sorted and every component selects one of its values.
    assert list(outcome.error_rate.index) == ["5", "10"]
    for values in outcome.choice_keep_x.values():
        assert all(value in (5, 10) for value in values)


def test_generic_tune_dispatches_to_every_method(regression_data):
    """The generic routine dispatches to the PLS and RCC methods."""
    X, Y = regression_data

    pls_outcome = tune(X, Y, method="pls", ncomp=2, folds_list=FOLDS)
    rcc_outcome = tune(X, Y, method="rcc", validation="loo")

    assert "MSEP" in set(pls_outcome.measures["measure"])
    assert rcc_outcome.opt_score == tune_rcc(
        X, Y, validation="loo"
    ).opt_score

    with pytest.raises(NotImplementedError, match="not implemented"):
        tune(X, Y, method="unknown")
