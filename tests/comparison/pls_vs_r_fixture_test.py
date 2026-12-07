# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Fixture-based comparison of the PLS family against R/mixOmics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pythomics.models import pls, plsda, spls, splsda


def _load_fixtures():
    fixture = {}
    directory = Path(__file__).parent / "r_reference"
    for path in sorted(directory.glob("pls_fixtures_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key, value in payload.items():
            if key == "meta":
                fixture["meta"] = value
            else:
                fixture[key] = value
    return fixture


FIXTURE = _load_fixtures()
ATOL = 1e-10


def _matrix(value):
    return np.asarray(value, dtype=float)


def _classes(value, levels=None):
    values = np.asarray(value, dtype=str)
    if levels is not None:
        return pd.Categorical(
            values, categories=[str(level) for level in levels]
        )
    return values


def _array(value, dtype=float):
    return np.asarray(value["values"], dtype=dtype).reshape(
        tuple(value["dim"]), order="F"
    )


def _nullable(value):
    if isinstance(value, dict) and not value:
        return None
    return value


def _measure_sign_flips(result, reference):
    flips = {}
    for block in ("X", "Y"):
        expected = _matrix(reference["variates"][block])
        actual = np.asarray(result.variates[block], dtype=float)
        columns = np.flatnonzero(np.sum(expected * actual, axis=0) < 0)
        flips[block] = (columns + 1).tolist()
    return flips


def _apply_sign_flips(result, flips):
    for block in ("X", "Y"):
        signs = np.ones(result.variates[block].shape[1], dtype=float)
        signs[np.asarray(flips[block], dtype=int) - 1] = -1.0
        result.variates[block] = (
            np.asarray(result.variates[block], dtype=float) * signs
        )
        result.loadings[block] = (
            np.asarray(result.loadings[block], dtype=float) * signs
        )
        if result.loadings_star is not None:
            result.loadings_star[block] = (
                np.asarray(result.loadings_star[block], dtype=float) * signs
            )
    if result.mat_c is not None:
        signs = np.ones(result.mat_c.shape[1], dtype=float)
        signs[np.asarray(flips["X"], dtype=int) - 1] = -1.0
        result.mat_c = (
            np.asarray(result.mat_c, dtype=float)
            * signs
        )
    return result


def _fit(dataset, key):
    entry = FIXTURE[dataset][key]
    fit = entry["fit"]
    data = entry.get("data", FIXTURE[dataset]["data"])
    X_values = _matrix(entry["X"]) if "X" in entry else _matrix(data["X"])
    columns = fit["names"]["colnames"]["X"]
    if key == "nzv":
        columns = FIXTURE[dataset]["data"]["x_names"] + ["constant"]
    X = pd.DataFrame(
        X_values,
        columns=columns,
        index=fit["names"]["sample"],
    )
    common = {
        "ncomp": int(fit["ncomp"]),
        "scale": bool(fit["scale"]),
        "logratio": fit["logratio"],
        "all_outputs": True,
    }
    model = entry.get("model", "pls" if key in ("clr", "nzv") else key)
    if model == "pls":
        return pls(
            X,
            _y_frame(data, fit),
            mode=fit["mode"],
            near_zero_var=key == "nzv",
            **common,
        )
    if model == "spls":
        return spls(
            X,
            _y_frame(data, fit),
            keep_x=_nullable(fit["keep_x"]),
            keep_y=_nullable(fit["keep_y"]),
            mode=fit["mode"],
            **common,
        )
    if model == "plsda":
        return plsda(
            X,
            _classes(data["y"], fit["names"]["colnames"]["Y"]),
            **common,
        )
    if model == "splsda":
        return splsda(
            X,
            _classes(data["y"], fit["names"]["colnames"]["Y"]),
            keep_x=_nullable(fit["keep_x"]),
            **common,
        )
    raise AssertionError(f"unknown fixture model: {key}")


def _y_frame(data, fit):
    return pd.DataFrame(
        _matrix(data["Y"]),
        columns=fit["names"]["colnames"]["Y"],
        index=fit["names"]["sample"],
    )


def _compare_fit(result, reference):
    np.testing.assert_allclose(result.X, _matrix(reference["X"]), atol=ATOL, rtol=0)
    if result.is_da:
        np.testing.assert_array_equal(result.classes, _classes(reference["Y"]))
        np.testing.assert_allclose(
            result.ind_mat, _matrix(reference["ind_mat"]), atol=ATOL, rtol=0
        )
    else:
        np.testing.assert_allclose(result.Y, _matrix(reference["Y"]), atol=ATOL, rtol=0)

    for block in ("X", "Y"):
        np.testing.assert_allclose(
            result.variates[block],
            _matrix(reference["variates"][block]),
            atol=ATOL, rtol=0,
        )
        np.testing.assert_allclose(
            result.loadings[block],
            _matrix(reference["loadings"][block]),
            atol=ATOL, rtol=0,
        )
        np.testing.assert_allclose(
            result.loadings_star[block],
            _matrix(reference["loadings_star"][block]),
            atol=ATOL, rtol=0,
        )
        np.testing.assert_allclose(
            result.prop_expl_var[block],
            _matrix(reference["prop_expl_var"][block]),
            atol=ATOL, rtol=0,
        )

    np.testing.assert_allclose(result.mat_c, _matrix(reference["mat_c"]), atol=ATOL, rtol=0)
    np.testing.assert_allclose(
        result.input_X, _matrix(reference["input_X"]), atol=0, rtol=0
    )
    np.testing.assert_array_equal(result.iter, np.asarray(reference["iter"], dtype=int))
    assert result.ncomp == reference["ncomp"]
    assert result.mode == reference["mode"]
    assert result.scale == reference["scale"]
    assert result.logratio == reference["logratio"]
    assert result.tol == reference["tol"]
    assert result.max_iter == reference["max_iter"]
    assert result.names["sample"] == reference["names"]["sample"]
    assert result.names["colnames"] == reference["names"]["colnames"]
    assert result.names["blocks"] == ["X", "Y"]

    expected_nzv = _nullable(reference["nzv"])
    if expected_nzv is None:
        assert result.nzv is None
    else:
        np.testing.assert_array_equal(
            result.nzv, np.asarray(expected_nzv, dtype=int) - 1
        )

    expected_keep_x = _nullable(reference["keep_x"])
    expected_keep_y = _nullable(reference["keep_y"])
    assert result.keep_x == (expected_keep_x or result.keep_x)
    assert result.keep_y == (expected_keep_y or result.keep_y)


def _compare_prediction(result, entry, key):
    prediction = entry["prediction"]
    fit = entry["fit"]
    values = _matrix(prediction["newdata"])
    columns = fit["names"]["colnames"]["X"]
    if values.shape[1] != len(columns):
        columns = FIXTURE["linnerud"]["data"]["x_names"] + ["constant"]
    newdata = pd.DataFrame(values, columns=columns)
    predicted = result.predict(newdata)
    reference = prediction["result"]
    np.testing.assert_allclose(
        predicted["predict"], _array(reference["predict"]), atol=ATOL, rtol=0
    )
    np.testing.assert_allclose(
        predicted["B.hat"], _array(reference["B.hat"]), atol=ATOL, rtol=0
    )
    expected_variates = _array(reference["variates"])
    np.testing.assert_allclose(
        predicted["variates"], expected_variates, atol=ATOL, rtol=0
    )
    if "class" in reference:
        np.testing.assert_allclose(
            predicted["centroids"],
            _array(reference["centroids"]),
            atol=ATOL,
            rtol=0,
        )
        for distance, expected in reference["class"].items():
            np.testing.assert_array_equal(
                predicted["class"][distance], _array(expected, dtype=str)
            )
        assert predicted["dist"] == reference["dist"]


def _compare_selection(selected, expected):
    expected = dict(expected)
    assert selected["comp"] == expected["comp"]
    if "X" in expected and "name" in expected["X"]:
        actual = selected["X"] if "X" in selected else selected
        np.testing.assert_array_equal(actual["name"], expected["X"]["name"])
        np.testing.assert_allclose(
            actual["value"].to_numpy().ravel(),
            _matrix(expected["X"]["value"]),
            atol=ATOL,
            rtol=0,
        )
    if "Y" in expected and "name" in expected["Y"]:
        np.testing.assert_array_equal(selected["Y"]["name"], expected["Y"]["name"])
        np.testing.assert_allclose(
            selected["Y"]["value"].to_numpy().ravel(),
            _matrix(expected["Y"]["value"]),
            atol=ATOL,
            rtol=0,
        )
    if "name" in expected:
        np.testing.assert_array_equal(selected["name"], expected["name"])
        np.testing.assert_allclose(
            selected["value"].to_numpy().ravel(),
            _matrix(expected["value"]),
            atol=ATOL,
            rtol=0,
        )


def _compare_methods(result, methods):
    vip = result.vip()
    np.testing.assert_allclose(
        vip.to_numpy(), _matrix(methods["vip"]["values"]), atol=ATOL, rtol=0
    )
    assert list(vip.index) == methods["vip"]["rownames"]
    assert list(vip.columns) == methods["vip"]["colnames"]
    _compare_selection(result.select_var(comp=1), methods["select_comp_1"])
    _compare_selection(result.select_var(comp=2), methods["select_comp_2"])

    if "summary" not in methods:
        return
    summary = result.summary()
    expected = methods["summary"]
    assert summary.ncomp == expected["ncomp"]
    assert summary.mode == expected["mode"]
    assert summary.method == expected["method"]
    assert summary.keep_var == expected["keep_var"]
    assert summary.what == tuple(expected["what"])
    assert summary.digits == expected["digits"]
    assert summary.keep_x == _nullable(expected["keep_x"])
    assert summary.keep_y == _nullable(expected["keep_y"])
    for key, actual in (
        ("cm_x_own", summary.Cm["X"]["own"]),
        ("cm_x_opp", summary.Cm["X"]["opp"]),
        ("cm_y_own", summary.Cm["Y"]["own"]),
        ("cm_y_opp", summary.Cm["Y"]["opp"]),
        ("rd_x_own", summary.Rd["X"]["own"]),
        ("rd_x_opp", summary.Rd["X"]["opp"]),
        ("rd_y_own", summary.Rd["Y"]["own"]),
        ("rd_y_opp", summary.Rd["Y"]["opp"]),
        ("vip", summary.VIP),
    ):
        expected_frame = expected[key]
        np.testing.assert_allclose(
            actual.to_numpy(), _matrix(expected_frame["values"]), atol=ATOL, rtol=0
        )
        assert list(actual.index) == expected_frame["rownames"]
        assert list(actual.columns) == expected_frame["colnames"]


CASES = (
    (("linnerud", "pls"), ("linnerud", "spls"))
    + tuple(
        ("linnerud", key)
        for key in sorted(FIXTURE["linnerud"])
        if key.startswith(("pls_", "spls_"))
    )
    + (
        ("linnerud", "clr"),
        ("linnerud", "nzv"),
        ("nutrimouse", "plsda"),
        ("nutrimouse", "splsda"),
        ("srbct", "plsda"),
        ("srbct", "splsda"),
        ("diverse16S", "plsda"),
        ("diverse16S", "splsda"),
    )
)


expected_sign_flips = {case: {"X": [], "Y": []} for case in CASES}
expected_sign_flips[("nutrimouse", "plsda")] = {"X": [2], "Y": [2]}


@pytest.mark.parametrize(("dataset", "key"), CASES)
def test_fit_matches_r_fixture(dataset, key):
    entry = FIXTURE[dataset][key]
    result = _fit(dataset, key)
    expected_flips = expected_sign_flips[(dataset, key)]
    actual_flips = _measure_sign_flips(result, entry["fit"])
    assert actual_flips == expected_flips
    result = _apply_sign_flips(result, expected_flips)
    _compare_fit(result, entry["fit"])
    _compare_methods(result, entry["methods"])
    if "prediction" in entry:
        _compare_prediction(result, entry, key)
