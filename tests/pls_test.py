# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for the PLS model family."""

import numpy as np
import pytest
from sklearn.datasets import load_iris, load_linnerud

from pythomics.models import PLSResult, pls, plsda, spls, splsda


@pytest.fixture(scope="module")
def linnerud():
    data = load_linnerud()
    return data["data"].astype(float), data["target"].astype(float)


@pytest.fixture(scope="module")
def iris():
    data = load_iris()
    return data["data"].astype(float), data["target"].astype(int)


def test_pls_shapes_and_fields(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2)
    assert isinstance(result, PLSResult)
    assert result.X.shape == X.shape
    assert result.Y.shape == Y.shape
    assert result.variates["X"].shape == (X.shape[0], 2)
    assert result.variates["Y"].shape == (X.shape[0], 2)
    assert result.loadings["X"].shape == (X.shape[1], 2)
    assert result.loadings["Y"].shape == (Y.shape[1], 2)
    assert result.loadings_star["X"].shape == (X.shape[1], 2)
    assert result.loadings_star["Y"].shape == (Y.shape[1], 2)
    assert result.mat_c.shape == (X.shape[1], 2)
    assert list(result.prop_expl_var) == ["X", "Y"]
    assert result.iter.tolist() == [1, 1]


def test_pls_centers_and_scales_inputs(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2, scale=True)
    expected_X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    expected_Y = (Y - Y.mean(axis=0)) / Y.std(axis=0, ddof=1)
    np.testing.assert_allclose(result.X, expected_X, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.Y, expected_Y, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.input_X, X, atol=0, rtol=0)


def test_pls_unscaled_inputs(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2, scale=False)
    np.testing.assert_allclose(result.X, X - X.mean(axis=0), atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.Y, Y - Y.mean(axis=0), atol=1e-12, rtol=0)


def test_spls_respects_keep_counts(linnerud):
    X, Y = linnerud
    result = spls(X, Y, ncomp=2, keep_x=[2, 1], keep_y=[3, 2])
    for comp, (kx, ky) in enumerate(zip(result.keep_x, result.keep_y)):
        assert np.count_nonzero(result.loadings["X"][:, comp]) <= kx
        assert np.count_nonzero(result.loadings["Y"][:, comp]) <= ky


def test_pls_prop_expl_var_range(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2)
    for block in ("X", "Y"):
        values = np.asarray(result.prop_expl_var[block], dtype=float)
        assert values.shape == (2,)
        assert np.all(values >= -1e-12)
        assert np.all(values <= 1 + 1e-12)


def test_plsda_classes_and_indicator(iris):
    X, y = iris
    result = plsda(X, y, ncomp=2)
    assert result.is_da
    np.testing.assert_array_equal(result.classes, y)
    assert result.ind_mat.shape == (X.shape[0], 3)
    assert list(result.ind_mat.levels) == [0, 1, 2]
    assert result.Y is result.classes


def test_splsda_respects_keep_counts(iris):
    X, y = iris
    result = splsda(X, y, ncomp=2, keep_x=[2, 1])
    for comp, kx in enumerate(result.keep_x):
        assert np.count_nonzero(result.loadings["X"][:, comp]) <= kx


def test_all_outputs_false_omits_derived_outputs(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2, all_outputs=False)
    assert result.loadings_star is None
    assert result.prop_expl_var is None
    assert result.mat_c is None
    assert result.AVE is None


def test_invalid_mode_raises(linnerud):
    X, Y = linnerud
    with pytest.raises(ValueError, match="four following modes"):
        pls(X, Y, mode="invalid")


def test_keep_x_above_n_features_raises(linnerud):
    X, Y = linnerud
    with pytest.raises(ValueError, match="no greater than"):
        spls(X, Y, keep_x=[4, 4])


def test_canonical_ncomp_above_y_columns_raises(linnerud):
    X, Y = linnerud
    with pytest.raises(ValueError, match="canonical mode"):
        pls(X, Y, ncomp=4, mode="canonical")


def test_repr_reports_kind(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=1)
    assert "PLSResult" in repr(result)
    assert "ncomp=1" in repr(result)


def test_logratio_clr_fit_and_predict(linnerud):
    X, Y = linnerud
    X = X - X.min(axis=0) + 1.0
    result = pls(X, Y, ncomp=2, logratio="CLR")
    assert result.logratio == "CLR"
    predicted = result.predict(X)
    assert predicted["predict"].shape == (X.shape[0], Y.shape[1], 2)
