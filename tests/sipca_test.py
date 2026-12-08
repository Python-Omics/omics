# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the sparse independent component analysis."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from pythomics.datasets import load_liver_toxicity
from pythomics.tools.ipca import sipca
from pythomics.visualizations import plot_indiv, plot_loadings, plot_var

ATOL = 1e-10


@pytest.fixture(scope="module")
def block():
    """Return the gene block of the liver data."""
    dataset = load_liver_toxicity()
    genes = sorted(set(list(range(1, 61)) + list(range(500, 561))))
    return dataset.gene.iloc[:, [gene - 1 for gene in genes]]


@pytest.fixture(scope="module")
def model(block):
    """Return a fitted sparse independent model."""
    return sipca(block, ncomp=2, keepX=[10, 5])


def test_the_loadings_of_a_component_are_sparse(model):
    """Every component keeps at most ``keepX`` variables."""
    loadings = model.loadings["X"].to_numpy()

    assert int(np.sum(loadings[:, 0] != 0)) <= 10
    assert int(np.sum(loadings[:, 1] != 0)) <= 5


def test_the_keep_x_of_every_component_is_stored(model):
    """The number of variables of every component is stored."""
    assert [int(value) for value in model.keepX] == [10, 5]


def test_the_components_are_ordered_by_kurtosis(model):
    """The components are sorted by decreasing kurtosis."""
    kurtosis = np.asarray(model.kurtosis, dtype=float)

    assert kurtosis[0] >= kurtosis[1]


def test_the_scores_are_normalised(model):
    """Every component of the scores has a unit norm."""
    scores = model.variates["X"].to_numpy()

    for column in range(scores.shape[1]):
        assert float(scores[:, column] @ scores[:, column]) == pytest.approx(
            1.0, abs=1e-8
        )


def test_the_names_of_the_components_keep_the_space_of_r(model):
    """The names of the components are the ones of R."""
    assert list(model.loadings["X"].columns) == ["IPC 1", "IPC 2"]


def test_the_missing_values_are_rejected(block):
    """The sparse independent analysis does not accept missing values."""
    values = block.to_numpy(dtype=float)
    values[0, 0] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        sipca(values, ncomp=2, keepX=[5, 5])


def test_a_wrong_length_of_keep_x_is_rejected(block):
    """The number of variables of every component is checked."""
    with pytest.raises(ValueError, match="length of 'keepX'"):
        sipca(block, ncomp=2, keepX=[5])


def test_an_invalid_mode_is_rejected(block):
    """An unknown flavour of the algorithm is rejected."""
    with pytest.raises(ValueError, match="mode"):
        sipca(block, ncomp=2, mode="unknown")


def test_the_report_mentions_the_sparse_model(model):
    """The report of the result follows the one of R."""
    text = model.print()

    assert "Sparse IPCA with 2 independent components" in text
    assert "Selection of" in text


def test_the_plots_use_the_data_of_the_model(model, block):
    """The plots of the model draw its own data."""
    outcome = plot_indiv(model, comp=(1, 2))
    assert outcome.data["coordinates"]["X"].shape == (block.shape[0], 2)

    outcome = plot_var(model, comp=(1, 2))
    assert 0 < outcome.data["correlations"]["X"].shape[0] <= block.shape[1]

    outcome = plot_loadings(model, comp=(1, 2))
    assert len(outcome.data["variables"]) <= 10
