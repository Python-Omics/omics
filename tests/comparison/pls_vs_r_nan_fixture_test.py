# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare PLS-family NaN behavior with deterministic mixOmics fixtures."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pythomics.models import pls, plsda, spls, splsda
from pythomics.tools import impute_nipals, nipals


FIXTURE = json.loads(
    (Path(__file__).parent / "r_reference" / "pls_nan_fixtures.json").read_text(
        encoding="utf-8"
    )
)
ATOL = 1e-6


def _matrix(value):
    return np.asarray(value, dtype=float)


def _array(value, dtype=float):
    return np.asarray(value["values"], dtype=dtype).reshape(
        tuple(value["dim"]), order="F"
    )


def _fit_case(key):
    entry = FIXTURE["cases"][key]
    reference = entry["fit"]
    data = FIXTURE["data"]
    X = pd.DataFrame(
        _matrix(entry["X"]),
        columns=data["x_names"],
        index=data["sample_names"],
    )
    model = entry["model"]
    common = {
        "ncomp": int(reference["ncomp"]),
        "scale": bool(reference["scale"]),
        "all_outputs": True,
    }
    if model in ("pls", "spls"):
        Y = pd.DataFrame(
            _matrix(entry["Y"]),
            columns=data["y_names"],
            index=data["sample_names"],
        )
        common["mode"] = reference["mode"]
        if model == "spls":
            return spls(
                X,
                Y,
                keep_x=reference["keep_x"],
                keep_y=reference["keep_y"],
                **common,
            )
        return pls(
            X,
            Y,
            near_zero_var=bool(entry["near_zero_var"]),
            **common,
        )

    Y = pd.Categorical(
        entry["Y"], categories=reference["names"]["colnames"]["Y"]
    )
    if model == "splsda":
        return splsda(X, Y, keep_x=reference["keep_x"], **common)
    return plsda(X, Y, **common)


def _measure_sign_flips(result, reference):
    flips = {}
    for block in ("X", "Y"):
        expected = _matrix(reference["variates"][block])
        actual = np.asarray(result.variates[block], dtype=float)
        columns = np.flatnonzero(np.sum(expected * actual, axis=0) < 0)
        flips[block] = (columns + 1).tolist()
    return flips


def _apply_sign_flips(result, flips):
    signs = {}
    for block in ("X", "Y"):
        signs[block] = np.ones(result.variates[block].shape[1], dtype=float)
        signs[block][np.asarray(flips[block], dtype=int) - 1] = -1.0
        result.variates[block] = np.asarray(result.variates[block]) * signs[block]
        result.loadings[block] = np.asarray(result.loadings[block]) * signs[block]
        if result.loadings_star is not None:
            result.loadings_star[block] = (
                np.asarray(result.loadings_star[block]) * signs[block]
            )
    if result.mat_c is not None:
        result.mat_c = np.asarray(result.mat_c) * signs["X"]
    return result


def _assert_close(actual, expected):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        atol=ATOL,
        rtol=0,
        equal_nan=True,
    )


def _compare_fit(result, entry):
    reference = entry["fit"]
    _assert_close(result.X, _matrix(reference["X"]))
    _assert_close(result.input_X, _matrix(reference["input_X"]))

    if result.is_da:
        np.testing.assert_array_equal(
            np.asarray(result.classes, dtype=str), np.asarray(reference["Y"], dtype=str)
        )
        _assert_close(result.ind_mat, _matrix(reference["ind_mat"]))
    else:
        _assert_close(result.Y, _matrix(reference["Y"]))
        _assert_close(result.input_Y, _matrix(entry["Y"]))

    for block in ("X", "Y"):
        _assert_close(
            result.variates[block], _matrix(reference["variates"][block])
        )
        _assert_close(
            result.loadings[block], _matrix(reference["loadings"][block])
        )
        _assert_close(
            result.loadings_star[block],
            _matrix(reference["loadings_star"][block]),
        )
        _assert_close(
            result.prop_expl_var[block],
            np.asarray(reference["prop_expl_var"][block], dtype=float),
        )

    if reference["mat_c"] is None:
        assert result.mat_c is None
    else:
        _assert_close(result.mat_c, _matrix(reference["mat_c"]))

    assert result.ncomp == reference["ncomp"]
    assert result.mode == reference["mode"]
    assert result.scale is reference["scale"]
    assert result.names["sample"] == reference["names"]["sample"]
    assert result.names["colnames"] == reference["names"]["colnames"]
    np.testing.assert_array_equal(result.iter, reference["iter"])

    expected_nzv = reference["nzv"]
    if expected_nzv is None or expected_nzv == {}:
        assert result.nzv is None
    else:
        np.testing.assert_array_equal(result.nzv, np.asarray(expected_nzv) - 1)


EXPECTED_SIGN_FLIPS = {
    key: {"X": [2], "Y": [2]} for key in FIXTURE["cases"]
}
EXPECTED_SIGN_FLIPS["pls_Y_all_nan_column"] = {"X": [1], "Y": [1]}
EXPECTED_SIGN_FLIPS["splsda_X_5"] = {"X": [2], "Y": [2]}


@pytest.mark.parametrize("key", sorted(FIXTURE["cases"]))
def test_nan_fit_matches_r_fixture(key):
    entry = FIXTURE["cases"][key]
    reference = entry["fit"]
    result = _fit_case(key)
    measured = _measure_sign_flips(result, reference)
    expected = EXPECTED_SIGN_FLIPS[key]
    assert measured == expected, (
        f"{key}: measured sign flips {measured}, expected {expected}"
    )
    result = _apply_sign_flips(result, expected)
    _compare_fit(result, entry)

    if "prediction" in entry:
        prediction = entry["prediction"]
        newdata = pd.DataFrame(
            _matrix(prediction["newdata"]), columns=FIXTURE["data"]["x_names"]
        )
        actual = result.predict(newdata)
        _assert_close(actual["predict"], _array(prediction["predict"]))
        _assert_close(actual["variates"], _array(prediction["variates"]))
        _assert_close(actual["B.hat"], _array(prediction["B_hat"]))
        if "class" in prediction:
            _assert_close(actual["centroids"], _array(prediction["centroids"]))
            for distance, classes in prediction["class"].items():
                expected_class = _array(classes, dtype=str)
                np.testing.assert_array_equal(actual["class"][distance], expected_class)
            assert actual["dist"] == prediction["dist"]


def test_nipals_decomposition_matches_r_fixture():
    reference = FIXTURE["nipals"]
    for key in ("no_missing", "with_missing"):
        result = nipals(_matrix(reference["X" if key == "no_missing" else "X_missing"]), ncomp=2)
        expected = reference[key]
        _assert_close(result["eig"], expected["eig"])
        _assert_close(result["t"], _matrix(expected["t"]))
        _assert_close(result["p"], _matrix(expected["p"]))


def test_impute_nipals_matches_r_fixture():
    reference = FIXTURE["nipals"]
    X = _matrix(reference["X_missing"])
    with pytest.warns(UserWarning, match="consider high 'ncomp'"):
        imputed_n2 = impute_nipals(X, ncomp=2)
    _assert_close(imputed_n2, _matrix(reference["imputed_n2"]))
    imputed_n4 = impute_nipals(X, ncomp=4)
    _assert_close(imputed_n4, _matrix(reference["imputed_n4"]))
    assert not np.isnan(imputed_n2).any()
    assert not np.isnan(imputed_n4).any()
