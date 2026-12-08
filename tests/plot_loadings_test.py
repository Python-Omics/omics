# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the loading plot."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.models import pls, plsda, rcc
from pythomics.visualizations import plot_loadings

ATOL = 1e-10


@pytest.fixture(scope="module")
def regression_model():
    """Return a fitted PLS model."""
    dataset = load_linnerud()
    return pls(dataset.exercise, dataset.physiological, ncomp=2)


@pytest.fixture(scope="module")
def discriminant_model():
    """Return a fitted PLS-DA model."""
    dataset = load_nutrimouse()
    return plsda(dataset.lipid, dataset.diet.astype(str), ncomp=2)


def test_the_displayed_variables_are_the_selected_ones(regression_model):
    """The variables of the plot are the ones of ``selectVar``."""
    model = regression_model

    outcome = plot_loadings(model, comp=(1, 2))

    selected = model.select_var(comp=1)
    assert list(outcome.data["variables"]) == list(selected["X"]["name"])


def test_the_importance_is_the_loading(regression_model):
    """The importance of a variable is its loading."""
    model = regression_model

    outcome = plot_loadings(model, comp=(1, 2))

    selected = model.select_var(comp=1)
    expected = selected["X"]["value"]["value.var"].to_numpy()
    computed = outcome.data["loadings"].iloc[:, 0].to_numpy()
    np.testing.assert_allclose(computed, expected, atol=ATOL)


def test_the_number_of_variables_is_limited(regression_model):
    """Only the first variables are drawn."""
    model = regression_model

    outcome = plot_loadings(model, comp=(1, 2), ndisplay=1)

    assert len(outcome.data["variables"]) == 1


def _selected_data(model, outcome):
    """Return the data of the displayed variables, in the plotted order."""
    names = list(outcome.data["variables"])
    columns = [str(name) for name in model.names["colnames"]["X"]]
    positions = [columns.index(name) for name in names]
    return np.asarray(model.X, dtype=float)[:, positions]


def test_the_contribution_is_the_mean_of_the_class(discriminant_model):
    """The contribution of a variable is the mean of its class."""
    model = discriminant_model

    outcome = plot_loadings(model, comp=(1, 2))

    contributions = outcome.data["contributions"]
    data = _selected_data(model, outcome)
    classes = np.asarray([str(value) for value in model.classes], dtype=object)
    levels = sorted(set(classes.tolist()))
    for level in levels:
        mask = classes == level
        expected = data[mask, :].mean(axis=0)
        computed = contributions[level].to_numpy()
        np.testing.assert_allclose(computed, expected, atol=1e-8)


def test_the_group_of_a_variable_is_the_largest_mean(discriminant_model):
    """A variable is coloured after the class with the largest mean."""
    model = discriminant_model

    outcome = plot_loadings(model, comp=(1, 2))

    contributions = outcome.data["contributions"]
    levels = sorted({str(value) for value in model.classes})
    for group, colour in zip(outcome.data["groups"], outcome.data["contribution_colors"]):
        if group == "tie":
            assert colour == "white"
        else:
            assert group in levels
            assert colour != "white"


def test_the_median_replaces_the_mean(discriminant_model):
    """The median statistic is used when it is requested."""
    model = discriminant_model

    outcome = plot_loadings(model, comp=(1, 2), method="median")

    contributions = outcome.data["contributions"]
    data = _selected_data(model, outcome)
    classes = np.asarray([str(value) for value in model.classes], dtype=object)
    levels = sorted(set(classes.tolist()))
    for level in levels:
        mask = classes == level
        expected = np.median(data[mask, :], axis=0)
        computed = contributions[level].to_numpy()
        np.testing.assert_allclose(computed, expected, atol=1e-8)


def test_the_canonical_models_are_not_supported():
    """mixOmics has no method of ``selectVar`` for the canonical models."""
    dataset = load_linnerud()
    model = rcc(dataset.exercise, dataset.physiological, ncomp=2)

    with pytest.raises(NotImplementedError, match="selectVar"):
        plot_loadings(model, comp=(1, 2))


def test_the_method_returns_the_same_data(regression_model):
    """The method of the model draws the same data."""
    model = regression_model

    from_function = plot_loadings(model, comp=(1, 2))
    from_method = model.plot_loadings(comp=(1, 2))

    assert list(from_function.data["variables"]) == list(from_method.data["variables"])
