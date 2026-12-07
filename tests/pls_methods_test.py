# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for the PLS-family result methods."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, load_linnerud

from pythomics.models import pls, plsda, spls, splsda
from pythomics.models.pls_methods import format_pls

MODES = ("regression", "canonical", "classic", "invariant")
DISTANCES = ("max.dist", "centroids.dist", "mahalanobis.dist")


@pytest.fixture(scope="module")
def linnerud():
    data = load_linnerud()
    X = data["data"].astype(float)
    Y = data["target"].astype(float)
    columns_x = [f"x{i}" for i in range(X.shape[1])]
    columns_y = [f"y{i}" for i in range(Y.shape[1])]
    return (
        X,
        Y,
        pd.DataFrame(X, columns=columns_x),
        pd.DataFrame(Y, columns=columns_y),
    )


@pytest.fixture(scope="module")
def iris():
    data = load_iris()
    X = data["data"].astype(float)
    y = data["target"].astype(int)
    columns_x = [f"x{i}" for i in range(X.shape[1])]
    return X, y, pd.DataFrame(X, columns=columns_x)


def _fit_non_da(linnerud, sparse=False, **kwargs):
    X, Y, Xdf, Ydf = linnerud
    if sparse:
        return spls(
            Xdf,
            Ydf,
            ncomp=2,
            keep_x=[2, 1],
            keep_y=[3, 2],
            **kwargs,
        )
    return pls(Xdf, Ydf, ncomp=2, **kwargs)


def _fit_da(iris, sparse=False):
    _, y, Xdf = iris
    if sparse:
        return splsda(Xdf, y, ncomp=2, keep_x=[3, 2])
    return plsda(Xdf, y, ncomp=2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("sparse", (False, True))
def test_predict_pls_all_modes(linnerud, mode, sparse):
    X, Y, Xdf, _ = linnerud
    fit = _fit_non_da(linnerud, sparse=sparse, mode=mode)
    predicted = fit.predict(Xdf)
    assert predicted["predict"].shape == (X.shape[0], Y.shape[1], 2)
    assert predicted["variates"].shape == (X.shape[0], 2)
    assert predicted["B.hat"].shape == (X.shape[1], Y.shape[1], 2)
    assert np.all(np.isfinite(predicted["predict"]))
    assert np.all(np.isfinite(predicted["variates"]))
    assert np.all(np.isfinite(predicted["B.hat"]))


def test_predict_output_shapes(linnerud):
    X, Y, Xdf, _ = linnerud
    fit = _fit_non_da(linnerud)
    predicted = fit.predict(Xdf)
    assert predicted["predict"].shape == (X.shape[0], Y.shape[1], 2)
    assert predicted["variates"].shape == (X.shape[0], 2)
    assert predicted["B.hat"].shape == (X.shape[1], Y.shape[1], 2)


@pytest.mark.parametrize("dist", (*DISTANCES, "all"))
def test_predict_da_each_distance(iris, dist):
    X, _, Xdf = iris
    fit = _fit_da(iris)
    predicted = fit.predict(Xdf, dist=dist)
    expected = set(DISTANCES) if dist == "all" else {dist}
    assert set(predicted["class"]) == expected
    assert predicted["dist"] == dist
    assert predicted["centroids"].shape == (3, 2)
    for values in predicted["class"].values():
        assert values.shape == (X.shape[0], 2)


def test_predict_da_outputs_classes(iris):
    X, _, Xdf = iris
    fit = _fit_da(iris)
    predicted = fit.predict(Xdf)
    assert set(predicted["class"]) == set(DISTANCES)
    assert predicted["centroids"].shape == (3, 2)
    for values in predicted["class"].values():
        assert values.shape == (X.shape[0], 2)


def test_predict_rejects_invalid_distance_with_r_message(iris):
    _, _, Xdf = iris
    fit = _fit_da(iris)
    message = (
        "ERROR : choose one of the four following modes: 'all', 'max.dist', "
        "'centroids.dist' or 'mahalanobis.dist'"
    )
    with pytest.raises(ValueError) as exc_info:
        fit.predict(Xdf, dist="bad")
    assert str(exc_info.value) == message


@pytest.mark.parametrize(
    ("name", "mutate"),
    (
        ("missing", lambda frame: frame.iloc[:, :-1]),
        ("extra", lambda frame: frame.assign(extra=1.0)),
        ("unordered", lambda frame: frame.iloc[:, ::-1]),
    ),
    ids=("missing", "extra", "unordered"),
)
def test_predict_rejects_bad_newdata_columns(linnerud, name, mutate):
    _, _, Xdf, _ = linnerud
    fit = _fit_non_da(linnerud)
    message = "'newdata' must include all the variables of 'object$X'"
    with pytest.raises(ValueError) as exc_info:
        fit.predict(mutate(Xdf))
    assert str(exc_info.value) == message


def test_near_zero_var_predicts_with_full_and_filtered_dataframes(linnerud):
    X, _, Xdf, Ydf = linnerud
    X_aug = Xdf.assign(constant=1.0)
    fit = pls(X_aug, Ydf, ncomp=2, near_zero_var=True)
    np.testing.assert_array_equal(fit.nzv, [X.shape[1]])
    assert fit.X.shape[1] == X.shape[1]

    predicted_full = fit.predict(X_aug)
    predicted_reduced = fit.predict(X_aug.drop(columns="constant"))
    np.testing.assert_allclose(
        predicted_full["predict"],
        predicted_reduced["predict"],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        predicted_full["variates"],
        predicted_reduced["variates"],
        atol=1e-12,
        rtol=0,
    )


def test_vip_shape_and_names(linnerud):
    X, _, _, _ = linnerud
    fit = _fit_non_da(linnerud)
    table = fit.vip()
    assert table.shape == (X.shape[1], 2)
    assert list(table.columns) == ["comp1", "comp2"]
    assert np.all(np.asarray(table) >= 0)


def test_vip_da_shape_and_names(iris):
    X, _, _ = iris
    fit = _fit_da(iris)
    table = fit.vip()
    assert table.shape == (X.shape[1], 2)
    assert list(table.columns) == ["comp1", "comp2"]
    assert np.all(np.asarray(table) >= 0)


def test_select_var_orders_by_absolute_loading(linnerud):
    fit = _fit_non_da(linnerud)
    selected = fit.select_var(comp=1)
    assert set(selected) == {"X", "Y", "comp"}
    for block in ("X", "Y"):
        values = selected[block]["value"].to_numpy().ravel()
        assert np.all(np.diff(np.abs(values)) <= 0)
        assert selected[block]["name"].shape == values.shape


def test_select_var_da_only_returns_x(iris):
    fit = _fit_da(iris)
    selected = fit.select_var(comp=1)
    assert set(selected) == {"name", "value", "comp"}


def test_select_var_accepts_block_name(linnerud):
    fit = _fit_non_da(linnerud)
    selected = fit.select_var(comp=1, block="X")
    assert set(selected) == {"X", "comp"}
    assert "Y" not in selected


def test_select_var_rejects_invalid_component(linnerud):
    fit = _fit_non_da(linnerud)
    message = "'comp' is greater than the number of components in the fitted model"
    with pytest.raises(ValueError) as exc_info:
        fit.select_var(comp=3)
    assert str(exc_info.value) == message


def test_select_var_rejects_vector_component(linnerud):
    fit = _fit_non_da(linnerud)
    with pytest.raises(ValueError) as exc_info:
        fit.select_var(comp=[1, 2])
    assert str(exc_info.value) == "Expecting one single value for 'comp'"


def test_select_var_rejects_invalid_block_number(linnerud):
    fit = _fit_non_da(linnerud)
    message = (
        "'block' needs to be lower than the number of blocks in the fitted "
        "model, which is length(object$names$blocks)"
    )
    with pytest.raises(ValueError) as exc_info:
        fit.select_var(comp=1, block=3)
    assert str(exc_info.value) == message


def test_select_var_rejects_unknown_block_name(linnerud):
    fit = _fit_non_da(linnerud)
    with pytest.raises(ValueError) as exc_info:
        fit.select_var(comp=1, block="Z")
    assert str(exc_info.value) == "No entry of 'block'  match object$names$blocks"


def test_summary_shapes_and_vip(linnerud):
    X, Y, _, _ = linnerud
    fit = _fit_non_da(linnerud)
    summary = fit.summary()
    assert summary.Cm_X["own"].shape == (X.shape[1], 2)
    assert summary.Cm_Y["own"].shape == (Y.shape[1], 2)
    assert summary.Rd_X["own"].shape == (2, 2)
    assert summary.Rd_Y["own"].shape == (2, 2)
    assert list(summary.Cm_X["own"].columns) == ["comp 1", "comp 2"]
    assert summary.VIP.shape == (X.shape[1], 2)
    assert summary.method == "pls"
    assert "Communalities Analysis" in str(summary)


@pytest.mark.parametrize("sparse", (False, True))
def test_summary_pls_family(linnerud, sparse):
    fit = _fit_non_da(linnerud, sparse=sparse)
    summary = fit.summary(keep_var=True)
    assert summary.method == ("spls" if sparse else "pls")
    assert summary.keep_var["X"]
    assert summary.VIP is not None
    assert summary.keep_x == (fit.keep_x if sparse else None)
    assert summary.keep_y == (fit.keep_y if sparse else None)


@pytest.mark.parametrize("sparse", (False, True))
def test_summary_da_family(iris, sparse):
    X, _, _ = iris
    fit = _fit_da(iris, sparse=sparse)
    summary = fit.summary()
    assert summary.method == ("spls" if sparse else "pls")
    assert summary.Cm_X["own"].shape == (X.shape[1], 2)
    assert summary.Cm_Y["own"].shape == (3, 2)
    assert summary.VIP.shape == (X.shape[1], 2)


def test_summary_what_vip_omits_other_outputs(linnerud):
    fit = _fit_non_da(linnerud)
    summary = fit.summary(what="VIP")
    assert summary.what == ("VIP",)
    assert summary.Cm_X is None
    assert summary.Cm_Y is None
    assert summary.Rd_X is None
    assert summary.Rd_Y is None
    assert summary.VIP is not None


def test_summary_rejects_invalid_what(linnerud):
    fit = _fit_non_da(linnerud)
    message = (
        "'what' should be a subset of 'all', 'communalities', "
        "'redundancy' and 'VIP'"
    )
    with pytest.raises(ValueError) as exc_info:
        fit.summary(what="bad")
    assert str(exc_info.value) == message


def test_print_pls_and_spls(linnerud, capsys):
    fit = _fit_non_da(linnerud)
    text = fit.print()
    assert capsys.readouterr().out.strip() == text.strip()
    assert "PLS with a 'regression' mode with 2 PLS components." in text
    assert "No variable selection." in text
    assert text == format_pls(fit)

    sparse = _fit_non_da(linnerud, sparse=True)
    text = sparse.print()
    assert "sPLS with a 'regression' mode with 2 sPLS components." in text
    assert "Selection of [2] [1] variables" in text
    assert "Selection of [3] [2] variables" in text


def test_print_plsda_and_splsda(iris, capsys):
    fit = _fit_da(iris)
    text = fit.print()
    assert capsys.readouterr().out.strip() == text.strip()
    assert "PLS-DA (regression mode) with 2 PLS-DA components." in text
    assert "You entered data Y with 3 classes." in text
    assert "No variable selection." in text

    sparse = _fit_da(iris, sparse=True)
    text = sparse.print()
    assert "sPLS-DA (regression mode) with 2 sPLS-DA components." in text
    assert "Selection of [3] [2] variables" in text
    assert "No Y variables can be selected." in text


def test_predict_handles_nan_newdata_with_complete_training(iris):
    X, _, Xdf = iris
    fit = _fit_da(iris)
    newdata = Xdf.iloc[:8].copy()
    newdata.iloc[1, 2] = np.nan
    predicted = fit.predict(newdata, dist="all")
    assert np.isfinite(predicted["predict"]).all()
    assert np.isfinite(predicted["variates"]).all()
    assert np.isfinite(predicted["B.hat"]).all()
    assert np.isfinite(predicted["centroids"]).all()
    assert set(predicted["class"]) == set(DISTANCES)


@pytest.mark.parametrize("dist", DISTANCES)
def test_predict_da_nan_newdata_supports_each_distance(iris, dist):
    _, _, Xdf = iris
    fit = _fit_da(iris)
    newdata = Xdf.iloc[:6].copy()
    newdata.iloc[0, 0] = np.nan
    predicted = fit.predict(newdata, dist=dist)
    assert set(predicted["class"]) == {dist}
    assert np.isfinite(predicted["variates"]).all()


def test_predict_handles_nan_newdata_after_nan_training(linnerud):
    _, _, Xdf, Ydf = linnerud
    X_train = Xdf.copy()
    X_train.iloc[1, 2] = np.nan
    fit = pls(X_train, Ydf, ncomp=2)
    newdata = Xdf.iloc[:5].copy()
    newdata.iloc[2, 1] = np.nan
    predicted = fit.predict(newdata)
    assert np.isfinite(predicted["predict"]).all()
    assert np.isfinite(predicted["variates"]).all()
    assert np.isfinite(predicted["B.hat"]).all()


def test_vip_select_var_and_summary_accept_nan_training(linnerud):
    _, _, Xdf, Ydf = linnerud
    X_train = Xdf.copy()
    X_train.iloc[1, 2] = np.nan
    fit = pls(X_train, Ydf, ncomp=2)

    vip = fit.vip()
    selected = fit.select_var(comp=1)
    summary = fit.summary()

    assert np.isfinite(vip.to_numpy()).all()
    assert selected["X"]["name"].size > 0
    assert np.isfinite(selected["X"]["value"].to_numpy()).all()
    assert np.isfinite(summary.Cm_X["own"].to_numpy()).all()
    assert np.isfinite(summary.Rd_X["own"].to_numpy()).all()
