# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the sample, variable and loading plots with the mixOmics fixtures.

The fixtures are produced by
``tests/comparison/r_reference/generate_plot_fixtures.R``, which calls the
real functions of mixOmics and stores the data that they return.  The tests
do not need R.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse, load_srbct
from pythomics.models import pls, plsda, rcc, splsda
from pythomics.tools import pca

REFERENCE = Path(__file__).parent / "r_reference"
ATOL = 1e-6


def _fixture(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads((REFERENCE / f"plots_{name}.json").read_text(encoding="utf-8"))


def _difference(expected, actual) -> float:
    """Return the maximum absolute difference of two arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    assert expected.shape == actual.shape, (expected.shape, actual.shape)
    return float(np.max(np.abs(expected - actual)))


def _ordered(values, names, block=None):
    """Return the rows of a fixture in the order of the samples.

    The data frames of mixOmics are sorted by the group when the style is
    ``ggplot2``, so the rows are aligned with the names of the samples when
    they are numbered.
    """
    values = np.asarray(values, dtype=float)
    names = np.asarray(names)
    if names.dtype.kind in "iu":
        order = np.argsort(names.astype(int) - 1)
    else:
        order = np.arange(values.size)
    if block is not None:
        order = order[np.asarray(block, dtype=int)[order] == 1]
    return values[order]


def _groups(values: int) -> np.ndarray:
    """Return the group of every sample, as the fixtures of mixOmics do."""
    return np.repeat(np.arange(1, 4), values // 3 + 1)[:values]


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
def srbct():
    """Return the deterministic gene subset of the srbct data."""
    dataset = load_srbct()
    genes = sorted(set(list(range(1, 61)) + list(range(200, 241))))
    return (
        dataset.gene.iloc[:, [gene - 1 for gene in genes]],
        np.asarray(dataset.label.astype(str), dtype=object),
    )


def test_plot_indiv_matches_r_fixture(linnerud):
    """The coordinates of the sample plot match the ones of mixOmics."""
    fixture = _fixture("linnerud")
    X, Y = linnerud
    group = _groups(len(X))
    model = pls(X, Y, ncomp=2)

    from pythomics.visualizations import plot_indiv

    outcome = plot_indiv(model, group=group, comp=(1, 2))

    reference = fixture["pls"]["indiv"]["df"]
    names = reference["names"]
    block = np.asarray(reference["Block"], dtype=int)
    for index, name in enumerate(("X", "Y")):
        expected_x = _ordered(reference["x"], names, block == index + 1)
        expected_y = _ordered(reference["y"], names, block == index + 1)
        computed = outcome.data["coordinates"][name]
        assert _difference(expected_x, computed["x"].to_numpy()) <= ATOL
        assert _difference(expected_y, computed["y"].to_numpy()) <= ATOL


def test_plot_var_matches_r_fixture(linnerud):
    """The correlations of the variable plot match the ones of mixOmics."""
    fixture = _fixture("linnerud")
    X, Y = linnerud
    model = pls(X, Y, ncomp=2)

    from pythomics.visualizations import plot_var

    outcome = plot_var(model, comp=(1, 2))

    reference = fixture["pls"]["var"]["df"]
    names = fixture["pls"]["var"]["names"]
    block = np.asarray(reference["Block"], dtype=int)
    for index, name in enumerate(("X", "Y")):
        mask = block == index + 1
        expected_x = _ordered(reference["x"], names, mask)
        expected_y = _ordered(reference["y"], names, mask)
        computed = outcome.data["correlations"][name]
        variables = [str(value) for value in np.asarray(names)[mask]]
        assert list(computed.index) == variables
        assert _difference(expected_x, computed.iloc[:, 0].to_numpy()) <= ATOL
        assert _difference(expected_y, computed.iloc[:, 1].to_numpy()) <= ATOL


def test_select_var_matches_r_fixture(linnerud):
    """The selection of the variables matches the one of mixOmics."""
    fixture = _fixture("linnerud")
    X, Y = linnerud
    model = pls(X, Y, ncomp=2)

    reference = fixture["pls"]["selectvar"]
    selected = model.select_var(comp=1)
    for index, name in enumerate(reference["blocks"]):
        assert list(selected[name]["name"]) == list(reference["names"][index])
        assert _difference(
            reference["values"][index], selected[name]["value"]["value.var"].to_numpy()
        ) <= ATOL


def test_plot_loadings_matches_r_fixture(nutrimouse):
    """The loadings of the loading plot match the ones of mixOmics."""
    fixture = _fixture("nutrimouse")
    X, y = nutrimouse
    model = plsda(X, y, ncomp=2)

    from pythomics.visualizations import plot_loadings

    outcome = plot_loadings(model, comp=(1, 2))

    reference = fixture["plsda"]["loadings"]
    for index, name in enumerate(reference["blocks"]):
        expected = np.asarray(reference["df"][index]["importance"], dtype=float)
        computed = outcome.data["loadings"].iloc[:, 0].to_numpy()
        assert _difference(expected, computed) <= ATOL


def test_plot_indiv_of_a_discriminant_model_matches_r_fixture(nutrimouse):
    """The sample plot of a discriminant model matches the one of mixOmics."""
    fixture = _fixture("nutrimouse")
    X, y = nutrimouse
    model = plsda(X, y, ncomp=2)

    from pythomics.visualizations import plot_indiv

    outcome = plot_indiv(model, comp=(1, 2))

    reference = fixture["plsda"]["indiv"]["df"]
    names = reference["names"]
    block = np.asarray(reference["Block"], dtype=int)
    for index, name in enumerate(("X", "Y")):
        expected_x = _ordered(reference["x"], names, block == index + 1)
        expected_y = _ordered(reference["y"], names, block == index + 1)
        computed = outcome.data["coordinates"][name]
        assert _difference(expected_x, computed["x"].to_numpy()) <= ATOL
        assert _difference(expected_y, computed["y"].to_numpy()) <= ATOL


def test_plot_indiv_of_the_principal_components_matches_r_fixture(nutrimouse):
    """The sample plot of the principal components matches the one of mixOmics."""
    fixture = _fixture("nutrimouse")
    X, _ = nutrimouse
    group = _groups(len(X))
    model = pca(X, ncomp=2)

    from pythomics.visualizations import plot_indiv

    outcome = plot_indiv(model, group=group, comp=(1, 2))

    reference = fixture["pca"]["indiv"]["df"]
    expected_x = np.asarray(reference["x"], dtype=float)
    expected_y = np.asarray(reference["y"], dtype=float)
    computed = outcome.data["coordinates"]["X"]
    assert _difference(expected_x, computed["x"].to_numpy()) <= ATOL
    assert _difference(expected_y, computed["y"].to_numpy()) <= ATOL


def test_plot_indiv_of_a_canonical_model_matches_r_fixture(linnerud):
    """The sample plot of a canonical model matches the one of mixOmics."""
    fixture = _fixture("linnerud")
    X, Y = linnerud
    group = _groups(len(X))
    model = rcc(X, Y, ncomp=2, lambda1=0.1, lambda2=0.1)

    from pythomics.visualizations import plot_indiv

    outcome = plot_indiv(model, group=group, comp=(1, 2))

    reference = fixture["rcc"]["indiv"]["df"]
    names = reference["names"]
    block = np.asarray(reference["Block"], dtype=int)
    for index, name in enumerate(("X", "Y")):
        expected_x = _ordered(reference["x"], names, block == index + 1)
        expected_y = _ordered(reference["y"], names, block == index + 1)
        computed = outcome.data["coordinates"][name]
        assert _difference(expected_x, computed["x"].to_numpy()) <= ATOL
        assert _difference(expected_y, computed["y"].to_numpy()) <= ATOL


def test_plot_indiv_of_a_sparse_discriminant_model_matches_r_fixture(nutrimouse):
    """The sample plot of a sparse discriminant model matches the one of mixOmics."""
    fixture = _fixture("nutrimouse")
    X, y = nutrimouse
    model = splsda(X, y, ncomp=2, keep_x=[5, 3])

    from pythomics.visualizations import plot_indiv

    outcome = plot_indiv(model, comp=(1, 2))

    reference = fixture["splsda"]["indiv"]["df"]
    names = reference["names"]
    block = np.asarray(reference["Block"], dtype=int)
    for index, name in enumerate(("X", "Y")):
        expected_x = _ordered(reference["x"], names, block == index + 1)
        expected_y = _ordered(reference["y"], names, block == index + 1)
        computed = outcome.data["coordinates"][name]
        assert _difference(expected_x, computed["x"].to_numpy()) <= ATOL
        assert _difference(expected_y, computed["y"].to_numpy()) <= ATOL


def test_plot_indiv_of_the_srbct_model_matches_r_fixture(srbct):
    """The sample plot of the srbct model matches the one of mixOmics."""
    fixture = _fixture("srbct")
    X, y = srbct
    model = plsda(X, y, ncomp=2)

    from pythomics.visualizations import plot_indiv

    outcome = plot_indiv(model, comp=(1, 2))

    reference = fixture["plsda"]["indiv"]["df"]
    names = reference["names"]
    block = np.asarray(reference["Block"], dtype=int)
    for index, name in enumerate(("X", "Y")):
        expected_x = _ordered(reference["x"], names, block == index + 1)
        expected_y = _ordered(reference["y"], names, block == index + 1)
        computed = outcome.data["coordinates"][name]
        assert _difference(expected_x, computed["x"].to_numpy()) <= ATOL
        assert _difference(expected_y, computed["y"].to_numpy()) <= ATOL


def test_plot_var_of_a_discriminant_model_matches_r_fixture(nutrimouse):
    """The correlations of a discriminant model match the ones of mixOmics."""
    fixture = _fixture("nutrimouse")
    X, y = nutrimouse
    model = plsda(X, y, ncomp=2)

    from pythomics.visualizations import plot_var

    outcome = plot_var(model, comp=(1, 2))

    reference = fixture["plsda"]["var"]["df"]
    names = fixture["plsda"]["var"]["names"]
    block = np.asarray(reference["Block"], dtype=int)
    # Only the block of the predictors is compared: the outcome of a
    # discriminant model is a factor and the response variables are not kept by
    # the Python implementation.
    mask = block == 1
    expected_x = _ordered(reference["x"], names, mask)
    expected_y = _ordered(reference["y"], names, mask)
    computed = outcome.data["correlations"]["X"]
    variables = [str(value) for value in np.asarray(names)[mask]]
    assert list(computed.index) == variables
    assert _difference(expected_x, computed.iloc[:, 0].to_numpy()) <= ATOL
    assert _difference(expected_y, computed.iloc[:, 1].to_numpy()) <= ATOL
