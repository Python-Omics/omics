# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the variable plot."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from pythomics.datasets import load_linnerud
from pythomics.models import pls
from pythomics.visualizations import plot_var
from pythomics.visualizations.plot_var import block_correlations, orthogonalise

ATOL = 1e-10


@pytest.fixture(scope="module")
def model():
    """Return a fitted PLS model."""
    dataset = load_linnerud()
    return pls(dataset.exercise, dataset.physiological, ncomp=2)


def test_the_orthogonalised_variates_are_uncorrelated():
    """The orthogonalised variates have a null correlation matrix."""
    rng = np.random.default_rng(0)
    variates = rng.normal(size=(30, 3))

    values = orthogonalise(variates)

    correlation = np.corrcoef(values, rowvar=False)
    np.testing.assert_allclose(correlation, np.eye(3), atol=1e-8)


def test_the_correlations_are_the_correlation_of_the_data():
    """The correlations are the ones of the data with the variates."""
    rng = np.random.default_rng(1)
    data = rng.normal(size=(30, 4))
    variates = rng.normal(size=(30, 2))

    values = block_correlations(data, variates)

    scores = orthogonalise(variates)
    scores = scores - scores.mean(axis=0)
    centered = data - data.mean(axis=0)
    expected = (
        centered.T @ scores
        / np.sqrt(
            np.sum(centered**2, axis=0)[:, None] * np.sum(scores**2, axis=0)[None, :]
        )
    )
    np.testing.assert_allclose(values, expected, atol=1e-10)


def test_the_correlations_of_the_model(model):
    """The correlations of the plot are the ones of the model."""
    outcome = plot_var(model, comp=(1, 2))

    computed = outcome.data["correlations"]["X"]
    expected = block_correlations(
        np.asarray(model.X, dtype=float), np.asarray(model.variates["X"], dtype=float)
    )
    np.testing.assert_allclose(
        computed.iloc[:, :2].to_numpy(), expected[:, :2], atol=ATOL
    )


def test_the_cutoff_removes_the_variables(model):
    """The variables below the cutoff are not drawn."""
    outcome = plot_var(model, comp=(1, 2), cutoff=0.5)

    computed = outcome.data["correlations"]["X"]
    assert (computed.abs().to_numpy() > 0.5).any(axis=1).all()


def test_an_empty_selection_is_rejected(model):
    """A cutoff that removes every variable is rejected."""
    with pytest.raises(ValueError, match="Cutoff"):
        plot_var(model, comp=(1, 2), cutoff=1.0)


def test_the_radius_of_the_inner_circle_is_kept(model):
    """The radius of the inner circle is stored."""
    outcome = plot_var(model, comp=(1, 2), rad_in=0.25)

    assert outcome.data["rad_in"] == 0.25


def test_an_invalid_radius_is_rejected(model):
    """A radius outside of the unit interval is rejected."""
    with pytest.raises(ValueError, match="rad_in"):
        plot_var(model, rad_in=1.5)


def test_the_method_returns_the_same_data(model):
    """The method of the model draws the same data."""
    from_function = plot_var(model, comp=(1, 2))
    from_method = model.plot_var(comp=(1, 2))

    assert list(from_function.data["correlations"]) == list(
        from_method.data["correlations"]
    )
    np.testing.assert_allclose(
        from_function.data["correlations"]["X"].to_numpy(),
        from_method.data["correlations"]["X"].to_numpy(),
        atol=ATOL,
    )
