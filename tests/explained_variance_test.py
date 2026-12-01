# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for explained_variance (R: R/explained_variance.R)."""

import numpy as np
import pandas as pd
import pytest

from pythomics.models import explained_variance
from pythomics.models.rcc import rcc


def test_returns_series_with_comp_index():
    X = np.arange(30, dtype=float).reshape(10, 3)
    variates = np.random.default_rng(0).normal(size=(10, 2))
    out = explained_variance(X, variates, 2)
    assert isinstance(out, pd.Series)
    assert list(out.index) == ["comp1", "comp2"]


def test_accepts_dataframe_variates_and_data():
    X = pd.DataFrame(
        np.random.default_rng(1).normal(size=(12, 3)), columns=list("abc")
    )
    t = pd.DataFrame(
        np.random.default_rng(2).normal(size=(12, 2)), columns=["t1", "t2"]
    )
    out = explained_variance(X, t, 2)
    assert len(out) == 2
    assert np.all(out >= 0)


def test_nan_treated_as_zero():
    X = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]])
    t = np.array([[1.0], [0.0], [-1.0]])
    out = explained_variance(X, t, 1)
    assert np.isfinite(out.iloc[0])


def test_invalid_ncomp():
    X = np.zeros((5, 2))
    t = np.zeros((5, 3))
    for ncomp in (0, 4, np.nan, np.inf):
        with pytest.raises(ValueError):
            explained_variance(X, t, ncomp)


def test_invalid_shapes():
    with pytest.raises(ValueError):
        explained_variance(np.zeros(5), np.zeros((5, 1)), 1)
    with pytest.raises(TypeError):
        explained_variance([[1, 2], [3, 4]], np.zeros((2, 1)), 1)


def test_rcc_dataframe_names_and_r_style_properties():
    X = pd.DataFrame(
        np.random.default_rng(5).normal(size=(10, 3)),
        columns=["a", "b", "c"],
        index=[f"s{i}" for i in range(10)],
    )
    Y = pd.DataFrame(
        np.random.default_rng(6).normal(size=(10, 2)),
        columns=["u", "v"],
    )
    result = rcc(X, Y, ncomp=2)
    assert result.x_names == ["a", "b", "c"]
    assert result.y_names == ["u", "v"]
    assert result.sample_names == [f"s{i}" for i in range(10)]
    assert set(result.loadings) == {"X", "Y"}
    assert set(result.variates) == {"X", "Y"}
    assert set(result.lambda_) == {"lambda1", "lambda2"}
    assert set(result.prop_expl_var) == {"X", "Y"}
    assert list(result.cor_named.index) == ["1", "2"]


def test_rcc_uses_uncentered_original_data():
    X = np.random.default_rng(3).normal(size=(15, 3)) + 10.0
    Y = np.random.default_rng(4).normal(size=(15, 2)) + 20.0
    result = rcc(X, Y, ncomp=2)
    np.testing.assert_allclose(
        result.prop_expl_var_x.to_numpy(),
        explained_variance(X, result.variates_x, 2).to_numpy(),
    )
    np.testing.assert_allclose(
        result.prop_expl_var_y.to_numpy(),
        explained_variance(Y, result.variates_y, 2).to_numpy(),
    )
