# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the independent component analysis."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from pythomics.datasets import load_liver_toxicity
from pythomics.tools.ipca import _kurtosis_rows, ipca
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
    """Return a fitted independent model."""
    return ipca(block, ncomp=2)


def test_the_kurtosis_follows_the_formula_of_r():
    """The kurtosis of a component is the one of R."""
    values = np.array([[1.0, 2.0, 3.0, 4.0], [0.5, -0.5, 1.5, -1.5]])

    kurtosis = _kurtosis_rows(values)

    expected = []
    for row in values:
        centred = row - row.mean()
        size = row.size
        expected.append(
            size * np.sum(centred ** 4) / np.sum(centred ** 2) ** 2 - 3.0
        )
    np.testing.assert_allclose(kurtosis, expected, atol=ATOL)


def test_the_components_are_ordered_by_kurtosis(model):
    """The components are sorted by decreasing kurtosis."""
    kurtosis = np.asarray(model.kurtosis, dtype=float)

    assert kurtosis[0] >= kurtosis[1]
    assert list(model.kurtosis.index) == ["IPC1", "IPC2"]


def test_the_scores_are_normalised(model):
    """Every component of the scores has a unit norm."""
    scores = model.variates["X"].to_numpy()

    for column in range(scores.shape[1]):
        assert float(scores[:, column] @ scores[:, column]) == pytest.approx(
            1.0, abs=1e-8
        )


def test_the_matrices_of_the_model_have_the_right_shape(model):
    """The unmixing and the mixing matrices are square."""
    assert model.unmixing.shape == (2, 2)
    assert model.mixing.shape == (2, 2)
    assert model.loadings["X"].shape[1] == 2
    assert model.variates["X"].shape[1] == 2


def test_the_explained_variance_is_a_proportion(model):
    """The explained variance is a proportion."""
    proportions = np.asarray(model.prop_expl_var["X"], dtype=float)

    assert np.all(proportions >= 0)
    assert np.all(proportions <= 1)


def test_the_parallel_mode_is_available(block):
    """The parallel flavour of the algorithm returns a model."""
    model = ipca(block, ncomp=2, mode="parallel")

    assert model.variates["X"].shape == (block.shape[0], 2)
    assert np.all(np.isfinite(model.loadings["X"].to_numpy()))


def test_the_exp_non_linearity_is_available(block):
    """The exponential non-linearity returns a model."""
    model = ipca(block, ncomp=2, fun="exp")

    assert np.all(np.isfinite(model.variates["X"].to_numpy()))


def test_the_missing_values_are_rejected(block):
    """The independent analysis does not accept missing values."""
    values = block.to_numpy(dtype=float)
    values[0, 0] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        ipca(values, ncomp=2)


def test_an_invalid_number_of_components_is_rejected(block):
    """A number of components that is too large is rejected."""
    with pytest.raises(ValueError, match="use smaller 'ncomp'"):
        ipca(block, ncomp=1000)


def test_an_invalid_mode_is_rejected(block):
    """An unknown flavour of the algorithm is rejected."""
    with pytest.raises(ValueError, match="mode"):
        ipca(block, ncomp=2, mode="unknown")


def test_an_invalid_non_linearity_is_rejected(block):
    """An unknown non-linearity is rejected."""
    with pytest.raises(ValueError, match="fun"):
        ipca(block, ncomp=2, fun="unknown")


def test_a_wrong_initial_matrix_is_rejected(block):
    """The initial unmixing matrix is checked."""
    with pytest.raises(ValueError, match="w.init"):
        ipca(block, ncomp=2, w_init=np.ones((3, 3)))


def test_a_null_initial_matrix_is_rejected(block):
    """The initial unmixing matrix cannot be null."""
    with pytest.raises(ValueError, match="non-zero"):
        ipca(block, ncomp=2, w_init=np.zeros((2, 2)))


def test_the_report_mentions_the_independent_model(model):
    """The report of the result follows the one of R."""
    text = model.print()

    assert "IPCA with 2 independent components" in text
    assert "kurtosis" in text


def test_the_plots_use_the_data_of_the_model(model, block):
    """The plots of the model draw its own data."""
    outcome = plot_indiv(model, comp=(1, 2))
    assert outcome.data["coordinates"]["X"].shape == (block.shape[0], 2)

    outcome = plot_var(model, comp=(1, 2))
    assert outcome.data["correlations"]["X"].shape[0] == block.shape[1]

    outcome = plot_loadings(model, comp=(1, 2))
    assert len(outcome.data["variables"]) == block.shape[1]
