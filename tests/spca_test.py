# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the sparse principal component analysis."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_multidrug
from pythomics.tools.spca import spca
from pythomics.visualizations import plot_indiv, plot_loadings, plot_var

ATOL = 1e-10


@pytest.fixture(scope="module")
def block():
    """Return the ABC transporter block of the multidrug data."""
    return load_multidrug().ABC_trans


@pytest.fixture(scope="module")
def model(block):
    """Return a fitted sparse model."""
    return spca(block, ncomp=2, keepX=[5, 3])


def test_the_loadings_of_a_component_are_sparse(model):
    """Every component keeps at most ``keepX`` variables."""
    loadings = model.loadings["X"].to_numpy()
    assert int(np.sum(loadings[:, 0] != 0)) <= 5
    assert int(np.sum(loadings[:, 1] != 0)) <= 3


def test_the_keep_x_of_every_component_is_stored(model):
    """The number of variables of every component is stored."""
    assert [int(value) for value in model.keepX] == [5, 3]


def test_the_components_are_orthogonal(block):
    """The sparse algorithm returns orthogonal components."""
    model = spca(block, ncomp=2, keepX=[5, 3], scale=False)

    variates = model.variates["X"].to_numpy()
    correlation = np.corrcoef(variates, rowvar=False)
    np.testing.assert_allclose(correlation - np.eye(2), 0.0, atol=1e-8)


def test_the_explained_variance_is_a_proportion(model):
    """The explained variance is a proportion and it accumulates."""
    proportions = np.asarray(model.prop_expl_var["X"], dtype=float)
    cumulative = np.asarray(model.cum_var, dtype=float)
    assert np.all(proportions >= 0)
    assert np.all(proportions <= 1)
    assert cumulative[-1] >= cumulative[0]


def test_the_iterations_are_counted(model):
    """Every component counts its iterations."""
    assert list(model.iter) == [int(value) for value in model.iter]
    assert int(model.iter.min()) >= 1


def test_the_missing_values_are_set_to_zero(block):
    """The model is fitted with the missing values set to zero."""
    values = block.to_numpy(dtype=float)
    values[0, 0] = np.nan

    model = spca(values, ncomp=2, keepX=[5, 3])

    assert np.all(np.isfinite(model.variates["X"].to_numpy()))


def test_the_names_of_the_variables_are_kept(block):
    """The names of the variables and of the samples are kept."""
    model = spca(block, ncomp=2, keepX=[5, 3])

    assert list(model.loadings["X"].index) == list(block.columns)
    assert list(model.variates["X"].index) == list(block.index)


def test_an_invalid_number_of_components_is_rejected(block):
    """A number of components that is too large is rejected."""
    with pytest.raises(ValueError, match="use smaller 'ncomp'"):
        spca(block, ncomp=1000)


def test_a_wrong_length_of_keep_x_is_rejected(block):
    """The number of variables of every component is checked."""
    with pytest.raises(ValueError, match="length of 'keepX'"):
        spca(block, ncomp=2, keepX=[5])


def test_too_many_variables_are_rejected(block):
    """A candidate with more variables than the block is rejected."""
    with pytest.raises(ValueError, match="no greater than"):
        spca(block, ncomp=2, keepX=[5, 1000])


def test_the_log_ratio_transformation_rejects_the_missing_values(block):
    """The log-ratio transformation needs data without missing values."""
    with pytest.raises(ValueError, match="missing or negative values"):
        spca(block, ncomp=2, keepX=[5, 3], logratio="CLR")


def test_a_negative_log_ratio_is_rejected(block):
    """The log-ratio transformation needs non-negative values."""
    values = block.to_numpy(dtype=float)
    values = np.nan_to_num(values, nan=0.0)
    values[0, 0] = -1.0

    with pytest.raises(ValueError, match="nonnegative"):
        spca(values, ncomp=2, keepX=[5, 3], logratio="CLR")


def test_an_invalid_maximum_of_iterations_is_rejected(block):
    """The maximum number of iterations is checked."""
    with pytest.raises(ValueError, match="max.iter"):
        spca(block, ncomp=2, keepX=[5, 3], max_iter=0)


def test_an_invalid_tolerance_is_rejected(block):
    """The tolerance is checked."""
    with pytest.raises(ValueError, match="tol"):
        spca(block, ncomp=2, keepX=[5, 3], tol=-1)


def test_a_constant_column_is_rejected(block):
    """A column without variance cannot be scaled."""
    values = block.to_numpy(dtype=float)
    values[:, 0] = 1.0

    with pytest.raises(ValueError, match="constant/zero column"):
        spca(values, ncomp=2, keepX=[5, 3])


def test_the_report_mentions_the_sparse_model(model):
    """The report of the result follows the one of R."""
    text = model.print()

    assert "sparse PCA with 2 principal components" in text
    assert "Number of selected variables" in text


def test_the_plots_use_the_data_of_the_model(model, block):
    """The plots of the model draw its own data."""
    outcome = plot_indiv(model, comp=(1, 2))
    assert outcome.data["coordinates"]["X"].shape == (block.shape[0], 2)

    outcome = plot_var(model, comp=(1, 2))
    assert outcome.data["correlations"]["X"].shape[1] == 2

    outcome = plot_loadings(model, comp=(1, 2))
    assert len(outcome.data["variables"]) <= 5


def test_the_selection_holds_the_sparse_variables(model):
    """The selection of the variables holds the ones of the component."""
    selected = model.select_var(comp=1)

    assert len(selected["name"]) <= 5
    assert set(selected["name"]) == {
        name
        for name, value in zip(model.loadings["X"].index, model.loadings["X"]["PC1"])
        if value != 0
    }
