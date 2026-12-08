# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the sample plot."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.models import pls, plsda
from pythomics.visualizations import plot_indiv
from pythomics.visualizations.background import background_predict

ATOL = 1e-10


@pytest.fixture(scope="module")
def regression_model():
    """Return a fitted PLS model and its blocks."""
    dataset = load_linnerud()
    return pls(dataset.exercise, dataset.physiological, ncomp=2)


@pytest.fixture(scope="module")
def discriminant_model():
    """Return a fitted PLS-DA model and its blocks."""
    dataset = load_nutrimouse()
    return plsda(dataset.lipid, dataset.diet.astype(str), ncomp=2)


def test_coordinates_are_the_variates_of_the_model(regression_model):
    """The coordinates of a panel are the variates of its block."""
    model = regression_model

    outcome = plot_indiv(model, comp=(1, 2))

    expected = np.asarray(model.variates["X"])
    computed = outcome.data["coordinates"]["X"]
    np.testing.assert_allclose(computed["x"].to_numpy(), expected[:, 0], atol=ATOL)
    np.testing.assert_allclose(computed["y"].to_numpy(), expected[:, 1], atol=ATOL)


def test_multi_draws_one_panel_per_block(regression_model):
    """The ``multi`` space draws one panel per block."""
    model = regression_model

    outcome = plot_indiv(model, rep_space="multi")

    assert set(outcome.data["coordinates"]) == {"X", "Y"}
    expected = np.asarray(model.variates["Y"])
    computed = outcome.data["coordinates"]["Y"]
    np.testing.assert_allclose(computed["x"].to_numpy(), expected[:, 0], atol=ATOL)


def test_x_variate_draws_the_predictors(regression_model):
    """The ``X-variate`` space draws the variates of the predictors."""
    model = regression_model

    outcome = plot_indiv(model, rep_space="X-variate")

    assert set(outcome.data["coordinates"]) == {"X-variate"}
    expected = np.asarray(model.variates["X"])
    computed = outcome.data["coordinates"]["X-variate"]
    np.testing.assert_allclose(computed["x"].to_numpy(), expected[:, 0], atol=ATOL)


def test_xy_variate_averages_the_two_blocks(regression_model):
    """The ``XY-variate`` space averages the variates of the two blocks."""
    model = regression_model

    outcome = plot_indiv(model, rep_space="XY-variate")

    computed = outcome.data["coordinates"]["XY-variate"]
    expected = (np.asarray(model.variates["X"]) + np.asarray(model.variates["Y"])) / 2.0
    np.testing.assert_allclose(computed["x"].to_numpy(), expected[:, 0], atol=ATOL)
    np.testing.assert_allclose(computed["y"].to_numpy(), expected[:, 1], atol=ATOL)


def test_the_group_defines_the_colours(regression_model):
    """The colour of a sample is the colour of its group."""
    model = regression_model
    group = np.array(["a", "b"] * 10)

    outcome = plot_indiv(model, group=group)

    assert list(outcome.data["levels"]) == ["a", "b"]
    assert len(outcome.data["colors"]) == len(group)
    assert outcome.data["colors"][0] == outcome.data["colors"][2]


def test_the_classes_are_the_groups_of_a_discriminant_model(discriminant_model):
    """The classes of a discriminant model are the groups."""
    model = discriminant_model

    outcome = plot_indiv(model)

    assert outcome.data["levels"] == ["coc", "fish", "lin", "ref", "sun"]


def test_the_samples_without_a_group_share_one_level(regression_model):
    """The samples of a model without group are drawn in a single level."""
    model = regression_model

    outcome = plot_indiv(model)

    assert outcome.data["levels"] == ["No group"]
    assert len(outcome.data["group"]) == len(model.variates["X"])
    assert len(set(outcome.data["colors"])) == 1


def test_the_centroid_is_the_mean_of_the_group(regression_model):
    """The centroid of a group is the mean of its samples."""
    model = regression_model
    group = np.array(["a", "b"] * 10)

    outcome = plot_indiv(model, group=group, centroid=True)

    centroid = outcome.data["centroid"]["X"]
    points = outcome.data["coordinates"]["X"].to_numpy()
    np.testing.assert_allclose(
        centroid["a"], points[group == "a"].mean(axis=0), atol=ATOL
    )


def test_the_ellipse_surrounds_the_group(regression_model):
    """The ellipse of a group contains its centroid."""
    model = regression_model
    group = np.array(["a", "b"] * 10)

    outcome = plot_indiv(model, group=group, ellipse=True)

    ellipse = outcome.data["ellipse"]["X"]["a"]
    assert ellipse.shape == (100, 2)
    points = outcome.data["coordinates"]["X"].to_numpy()
    centre = points[group == "a"].mean(axis=0)
    distances = np.linalg.norm(ellipse - centre, axis=1)
    assert distances.min() < distances.max()


def test_the_background_is_the_predicted_class(regression_model):
    """The background of the panel holds the predicted class."""
    model = regression_model
    prediction = np.array(["x", "y"] * 10)

    outcome = plot_indiv(model, background_predict=prediction)

    background = outcome.data["background"]
    assert list(background[:2]) == ["x", "y"]


def test_the_method_returns_the_same_data(regression_model):
    """The method of the model draws the same data."""
    model = regression_model

    from_function = plot_indiv(model, comp=(1, 2))
    from_method = model.plot_indiv(comp=(1, 2))

    pd.testing.assert_frame_equal(
        from_function.data["coordinates"]["X"], from_method.data["coordinates"]["X"]
    )


def test_the_background_grid_covers_the_variates(discriminant_model):
    """The grid of the background covers the range of the variates."""
    model = discriminant_model

    outcome = background_predict(model, comp_predicted=2, resolution=20)

    variates = np.asarray(model.variates["X"], dtype=float)
    expected = np.vstack([variates.min(axis=0), variates.max(axis=0)]) * 1.2
    assert outcome.xlim == pytest.approx(tuple(expected[:, 0]))
    assert outcome.ylim == pytest.approx(tuple(expected[:, 1]))
    assert outcome.grid.shape[0] == outcome.grid.shape[0]
    assert outcome.grid["x"].min() == pytest.approx(expected[0, 0])
    assert outcome.grid["y"].max() == pytest.approx(expected[1, 1])


def test_the_background_assigns_a_class_to_every_point(discriminant_model):
    """Every point of the grid is assigned to a class of the model."""
    model = discriminant_model

    outcome = background_predict(model, comp_predicted=2, resolution=15)

    levels = {"coc", "fish", "lin", "ref", "sun"}
    assert set(outcome.classes.columns) == {"comp1", "comp2"}
    for column in outcome.classes.columns:
        assert set(outcome.classes[column]) <= levels
    assert len(outcome.grid) == len(outcome.classes)


def test_the_background_draws_a_region_per_class(discriminant_model):
    """Every class of the model has a region in the background."""
    model = discriminant_model

    outcome = background_predict(model, comp_predicted=2, resolution=15)

    assert set(outcome.polygons) <= {"coc", "fish", "lin", "ref", "sun"}
    for polygon in outcome.polygons.values():
        assert list(polygon.columns) == ["x", "y"]
        assert len(polygon) > 2


def test_the_background_is_drawn_on_the_panel(discriminant_model):
    """The regions of the background are drawn on the panel of the predictors."""
    model = discriminant_model

    background = background_predict(model, comp_predicted=2, resolution=15)
    outcome = plot_indiv(model, background=background)

    assert set(outcome.data["background_polygons"]) == set(background.polygons)


def test_the_background_needs_a_discriminant_model(regression_model):
    """The background is only defined for a discriminant model."""
    with pytest.raises(ValueError, match="background"):
        background_predict(regression_model)


def test_an_unknown_distance_is_rejected(discriminant_model):
    """An unknown distance is rejected."""
    with pytest.raises(ValueError, match="distance"):
        background_predict(discriminant_model, dist="unknown")


def test_an_unknown_component_is_rejected(discriminant_model):
    """A component other than one or two is rejected."""
    with pytest.raises(ValueError, match="components"):
        background_predict(discriminant_model, comp_predicted=3)


def test_an_unknown_space_is_rejected(regression_model):
    """An unknown representation space is rejected."""
    model = regression_model

    with pytest.raises(ValueError, match="rep_space"):
        plot_indiv(model, rep_space="unknown")
