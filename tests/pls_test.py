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


def test_vip_shape_and_names(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2)
    table = result.vip()
    assert table.shape == (X.shape[1], 2)
    assert list(table.columns) == ["comp1", "comp2"]
    assert np.all(np.asarray(table) >= 0)


def test_select_var_orders_by_absolute_loading(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2)
    selected = result.select_var(comp=1)
    assert set(selected) == {"X", "Y", "comp"}
    for block in ("X", "Y"):
        values = selected[block]["value"].to_numpy().ravel()
        assert np.all(np.diff(np.abs(values)) <= 0)
        assert selected[block]["name"].shape == values.shape


def test_select_var_da_only_returns_x(iris):
    X, y = iris
    result = plsda(X, y, ncomp=2)
    selected = result.select_var(comp=1)
    assert set(selected) == {"name", "value", "comp"}


def test_summary_shapes_and_vip(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2)
    summary = result.summary()
    assert summary.Cm_X["own"].shape == (X.shape[1], 2)
    assert summary.Cm_Y["own"].shape == (Y.shape[1], 2)
    assert summary.Rd_X["own"].shape == (2, 2)
    assert summary.Rd_Y["own"].shape == (2, 2)
    assert summary.VIP.shape == (X.shape[1], 2)
    assert summary.method == "pls"
    assert "Communalities Analysis" in str(summary)


def test_predict_output_shapes(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2)
    predicted = result.predict(X)
    assert predicted["predict"].shape == (X.shape[0], Y.shape[1], 2)
    assert predicted["variates"].shape == (X.shape[0], 2)
    assert predicted["B.hat"].shape == (X.shape[1], Y.shape[1], 2)


def test_predict_da_outputs_classes(iris):
    X, y = iris
    result = plsda(X, y, ncomp=2)
    predicted = result.predict(X)
    assert set(predicted["class"]) == {
        "max.dist", "centroids.dist", "mahalanobis.dist"
    }
    assert predicted["centroids"].shape == (3, 2)
    for values in predicted["class"].values():
        assert values.shape == (X.shape[0], 2)


def test_select_var_rejects_invalid_component(linnerud):
    X, Y = linnerud
    result = pls(X, Y, ncomp=2)
    with pytest.raises(ValueError, match="greater than"):
        result.select_var(comp=3)


def test_near_zero_var_filters_input_and_predicts(linnerud):
    X, Y = linnerud
    X_aug = np.column_stack([X, np.ones(X.shape[0])])
    result = pls(X_aug, Y, ncomp=2, near_zero_var=True)
    np.testing.assert_array_equal(result.nzv, [X.shape[1]])
    assert result.X.shape[1] == X.shape[1]
    assert result.input_X.shape[1] == X.shape[1]
    predicted_full = result.predict(X_aug)
    predicted_reduced = result.predict(X)
    np.testing.assert_allclose(
        predicted_full["predict"], predicted_reduced["predict"],
        atol=1e-12, rtol=0,
    )


def test_logratio_clr_fit_and_predict(linnerud):
    X, Y = linnerud
    X = X - X.min(axis=0) + 1.0
    result = pls(X, Y, ncomp=2, logratio="CLR")
    assert result.logratio == "CLR"
    predicted = result.predict(X)
    assert predicted["predict"].shape == (X.shape[0], Y.shape[1], 2)
