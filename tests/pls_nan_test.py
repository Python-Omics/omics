# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for NaN handling in the two-block PLS model path."""

import numpy as np
import pandas as pd
import pytest

from pythomics.models import near_zero_var, pls, plsda, spls, splsda


def _data():
    n, p, q = 20, 6, 4
    X = np.sin(np.arange(1, n * p + 1) * 0.17).reshape(n, p, order="F")
    X += np.cos(np.arange(1, n * p + 1) * 0.07).reshape(n, p, order="F")
    Y = np.cos(np.arange(1, n * q + 1) * 0.13).reshape(n, q, order="F")
    Y += np.sin(np.arange(1, n * q + 1) * 0.11).reshape(n, q, order="F")
    x_names = [f"x{i + 1}" for i in range(p)]
    y_names = [f"y{i + 1}" for i in range(q)]
    samples = [f"s{i + 1}" for i in range(n)]
    return (
        pd.DataFrame(X, columns=x_names, index=samples),
        pd.DataFrame(Y, columns=y_names, index=samples),
    )


def _masked(values, modulus):
    result = values.to_numpy(copy=True)
    rows, columns = np.indices(result.shape)
    result[((rows + 1) * 7 + (columns + 1) * 13) % modulus == 0] = np.nan
    return pd.DataFrame(result, index=values.index, columns=values.columns)


@pytest.mark.parametrize("modulus", [17, 5])
@pytest.mark.parametrize("target", ["X", "Y", "both"])
@pytest.mark.parametrize("scale", [True, False])
def test_pls_accepts_deterministic_nan_patterns(modulus, target, scale):
    X, Y = _data()
    X_fit = _masked(X, modulus) if target in ("X", "both") else X.copy()
    Y_fit = _masked(Y, modulus) if target in ("Y", "both") else Y.copy()
    result = pls(X_fit, Y_fit, ncomp=2, scale=scale, all_outputs=True)

    np.testing.assert_array_equal(np.isnan(result.input_X), np.isnan(X_fit))
    np.testing.assert_array_equal(np.isnan(result.X), np.isnan(X_fit))
    np.testing.assert_array_equal(np.isnan(result.input_Y), np.isnan(Y_fit))
    np.testing.assert_array_equal(np.isnan(result.Y), np.isnan(Y_fit))
    for block in ("X", "Y"):
        assert np.isfinite(result.variates[block]).all()
        assert np.isfinite(result.loadings[block]).all()
        assert np.isfinite(result.loadings_star[block]).all()
        assert np.isfinite(result.prop_expl_var[block]).all()


def test_nan_fit_is_deterministic():
    X, Y = _data()
    first = pls(_masked(X, 17), _masked(Y, 17), ncomp=2, all_outputs=True)
    second = pls(_masked(X, 17), _masked(Y, 17), ncomp=2, all_outputs=True)
    for attribute in ("X", "Y", "input_X", "input_Y", "mat_c"):
        np.testing.assert_array_equal(
            getattr(first, attribute), getattr(second, attribute)
        )
    for block in ("X", "Y"):
        for field in ("variates", "loadings", "loadings_star"):
            np.testing.assert_array_equal(
                getattr(first, field)[block], getattr(second, field)[block]
            )


@pytest.mark.parametrize("target", ["X", "Y"])
@pytest.mark.parametrize("shape", ["row", "column"])
def test_pls_accepts_entirely_missing_row_or_column(target, shape):
    X, Y = _data()
    values = X if target == "X" else Y
    raw = values.to_numpy(copy=True)
    if shape == "row":
        raw[0, :] = np.nan
    else:
        raw[:, 0] = np.nan
    changed = pd.DataFrame(raw, index=values.index, columns=values.columns)
    if target == "X":
        X = changed
    else:
        Y = changed
    result = pls(X, Y, ncomp=2, all_outputs=True)
    assert np.isfinite(result.variates["X"]).all()
    assert np.isfinite(result.variates["Y"]).all()
    if target == "X" and shape == "column":
        assert np.isnan(result.mat_c[0]).all()


def test_scale_constant_with_nan_and_near_zero_var(caplog):
    X, Y = _data()
    raw = X.to_numpy(copy=True)
    raw[:, -1] = 5.0
    raw[0, -1] = np.nan
    constant = pd.DataFrame(raw, index=X.index, columns=X.columns)

    with pytest.warns(UserWarning, match="standard deviation is zero"):
        scaled = pls(constant, Y, ncomp=2, scale=True)
    np.testing.assert_array_equal(scaled.X[:, -1], np.zeros(X.shape[0]))
    assert np.isnan(scaled.input_X[0, -1])

    unscaled = pls(constant, Y, ncomp=2, scale=False)
    assert np.isnan(unscaled.X[0, -1])

    nzv = near_zero_var(constant)
    np.testing.assert_array_equal(nzv.position, [5])
    with caplog.at_level("WARNING", logger="pythomics.models.pls_internal"):
        filtered = pls(constant, Y, ncomp=2, near_zero_var=True)
    assert "Zero- or near-zero variance predictors" in caplog.text
    assert filtered.X.shape[1] == 5
    np.testing.assert_array_equal(filtered.nzv, [5])


def test_pls_clr_rejects_nan_with_r_message():
    X, Y = _data()
    values = _masked(X, 17) + 2.0
    with pytest.raises(
        ValueError,
        match="For CLR transformation, data must be non-negative with no missing values",
    ):
        pls(values, Y, ncomp=2, logratio="CLR")


@pytest.mark.parametrize("sparse", [False, True])
def test_plsda_accepts_nan_predictors_and_rejects_nan_classes(sparse):
    X, _ = _data()
    classes = pd.Categorical(np.resize(["a", "b", "c", "d"], len(X)))
    if sparse:
        fit = splsda(_masked(X, 17), classes, ncomp=2, keep_x=[5, 4])
    else:
        fit = plsda(_masked(X, 17), classes, ncomp=2)
    assert np.isnan(fit.input_X).any()
    assert np.isfinite(fit.variates["X"]).all()
    broken = np.asarray(classes, dtype=object)
    broken[2] = None
    with pytest.raises(
        ValueError,
        match="Unmapped Y contains samples with no associated class. May be caused by NAs in input Y vector",
    ):
        if sparse:
            splsda(X, broken, ncomp=2, keep_x=[5, 4])
        else:
            plsda(X, broken, ncomp=2)


def test_high_ncomp_is_clipped_to_x_dimension():
    X, Y = _data()
    fit = pls(_masked(X, 17), Y, ncomp=10)
    assert fit.ncomp == X.shape[1]
