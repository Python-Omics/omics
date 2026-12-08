# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the network and of the arrows of the canonical models."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud
from pythomics.models import rcc
from pythomics.visualizations import network, plot_arrow
from pythomics.visualizations.network import network_matrix
from pythomics.visualizations.plot_arrow import _scaled_variates

ATOL = 1e-10


@pytest.fixture(scope="module")
def canonical_model():
    """Return a fitted canonical correlation model."""
    dataset = load_linnerud()
    return rcc(
        dataset.exercise, dataset.physiological, ncomp=2, lambda1=0.1, lambda2=0.1
    )


def test_the_similarity_matrix_correlates_with_the_bisect(canonical_model):
    """The similarity matrix is the product of the correlations of R."""
    model = canonical_model

    matrix, names_x, names_y = network_matrix(model, comp=(1, 2))

    bisect = np.asarray(model.variates["X"]) + np.asarray(model.variates["Y"])
    cord_x = np.corrcoef(np.asarray(model.X, dtype=float).T, bisect[:, :2].T)[:3, 3:]
    cord_y = np.corrcoef(np.asarray(model.Y, dtype=float).T, bisect[:, :2].T)[:3, 3:]
    np.testing.assert_allclose(matrix, cord_x @ cord_y.T, atol=ATOL)
    assert names_x == ["Chins", "Situps", "Jumps"]
    assert names_y == ["Weight", "Waist", "Pulse"]


def test_the_network_only_keeps_the_edges_above_the_cutoff(canonical_model):
    """The edges below the cutoff are not drawn."""
    model = canonical_model

    outcome = network(model, comp=(1, 2), cutoff=0.3)

    weights = outcome.data["edges"]["weight"].to_numpy()
    assert np.all(np.abs(weights) >= 0.3)
    assert len(outcome.data["edges"]) == int(np.sum(np.abs(outcome.data["M"].to_numpy()) >= 0.3))


def test_the_network_keeps_the_nodes_of_the_edges(canonical_model):
    """The nodes without an edge are removed."""
    model = canonical_model

    outcome = network(model, comp=(1, 2), cutoff=0.3)

    names = set(outcome.data["edges"]["from"]) | set(outcome.data["edges"]["to"])
    assert set(outcome.data["nodes"]["name"]) == names


def test_the_network_rejects_a_high_cutoff(canonical_model):
    """A cutoff above the maximum of the matrix is rejected."""
    model = canonical_model

    with pytest.raises(ValueError, match="cutoff"):
        network(model, comp=(1, 2), cutoff=1.0)


def test_the_variates_are_scaled_to_the_centre():
    """The variates of the arrows are scaled to the centre of the square."""
    values = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]])

    scaled = _scaled_variates(values)

    np.testing.assert_allclose(scaled[:, 0], [-0.5, 0.0, 0.5], atol=ATOL)
    np.testing.assert_allclose(scaled[:, 1], [-0.5, 0.0, 0.5], atol=ATOL)


def test_the_arrows_join_the_two_blocks(canonical_model):
    """Every arrow joins a sample of the predictors with its outcome."""
    model = canonical_model

    outcome = plot_arrow(model, comp=(1, 2))

    frame = outcome.data["arrows"]
    assert len(frame) == len(model.variates["X"])
    np.testing.assert_allclose(
        frame["x_X"].to_numpy(), _scaled_variates(model.variates["X"][:, [0, 1]])[:, 0],
        atol=ATOL,
    )
    np.testing.assert_allclose(
        frame["y_Y"].to_numpy(), _scaled_variates(model.variates["Y"][:, [0, 1]])[:, 1],
        atol=ATOL,
    )


def test_the_arrows_are_shortened_at_both_ends(canonical_model):
    """The arrows start and end before the points, as in R."""
    model = canonical_model

    outcome = plot_arrow(model, comp=(1, 2), arrow_offset=0.04, point_size=2.0)

    frame = outcome.data["arrows"]
    offset = 0.04 * 2.0 / 2.0
    np.testing.assert_allclose(
        frame["start_x"].to_numpy(),
        frame["x_X"].to_numpy() + (frame["x_Y"] - frame["x_X"]).to_numpy() * offset,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        frame["end_x"].to_numpy(),
        frame["x_Y"].to_numpy() - (frame["x_Y"] - frame["x_X"]).to_numpy() * offset,
        atol=ATOL,
    )


def test_the_network_method_returns_the_same_data(canonical_model):
    """The method of the model draws the same data."""
    model = canonical_model

    from_function = network(model, comp=(1, 2))
    from_method = model.network(comp=(1, 2))

    pd.testing.assert_frame_equal(from_function.data["M"], from_method.data["M"])
    pd.testing.assert_frame_equal(
        from_function.data["edges"], from_method.data["edges"]
    )


def test_the_arrow_method_returns_the_same_data(canonical_model):
    """The method of the model draws the same data."""
    model = canonical_model

    from_function = plot_arrow(model, comp=(1, 2))
    from_method = model.plot_arrow(comp=(1, 2))

    pd.testing.assert_frame_equal(
        from_function.data["arrows"], from_method.data["arrows"]
    )
