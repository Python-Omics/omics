# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Verificación de ``tune_rcc`` contra R/mixOmics (A1-A4, A5)."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from pythomics.tools import tune_rcc

tune_rcc_module = importlib.import_module("pythomics.tools.tune_rcc")
from pythomics.tools.tune_rcc import _make_folds, _mfold

FIXTURE_PATH = Path(__file__).parent / "r_reference" / "rcc_fixtures.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _data(name):
    block = FIXTURE[name]
    return np.asarray(block["X"], dtype=float), np.asarray(block["Y"], dtype=float)


def _fixture_mat(name, key="tune_loo"):
    return np.asarray(FIXTURE[name][key]["mat"], dtype=float)


@pytest.fixture(scope="module")
def linn_tuned():
    X, Y = _data("linnerud")
    g = np.asarray(FIXTURE["linnerud"]["tune_loo"]["grid1"], dtype=float)
    return tune_rcc(X, Y, validation="loo", grid1=g, grid2=g)


@pytest.fixture(scope="module")
def nutri_tuned():
    X, Y = _data("nutrimouse")
    g = np.asarray(FIXTURE["nutrimouse"]["tune_loo"]["grid1"], dtype=float)
    return (
        tune_rcc(X, Y, validation="loo", grid1=g, grid2=g),
        tune_rcc(X, Y, validation="loo", grid1=g, grid2=g, normalize_sign=True),
    )


def test_tune_loo_linnerud_matches_r_fixture(linn_tuned):
    expected = _fixture_mat("linnerud")
    np.testing.assert_allclose(linn_tuned.mat, expected, atol=1e-6, rtol=0)
    block = FIXTURE["linnerud"]["tune_loo"]
    assert linn_tuned.opt_lambda1 == pytest.approx(block["opt_lambda1"], abs=1e-12)
    assert linn_tuned.opt_lambda2 == pytest.approx(block["opt_lambda2"], abs=1e-12)


@pytest.mark.parametrize(
    ("i", "j"),
    [
        pytest.param(0, 0, marks=pytest.mark.xfail(
            strict=True,
            reason="A1: LAPACK elige un signo distinto en el pliegue 40; "
                   "el valor por defecto conserva el signo de NumPy, no el de R",
        )),
        *[(i, j) for i in range(5) for j in range(5) if (i, j) != (0, 0)],
    ],
)
def test_tune_loo_nutrimouse_cell_matches_r_fixture(nutri_tuned, i, j):
    got = nutri_tuned[0].mat[i, j]
    expected = _fixture_mat("nutrimouse")[i, j]
    np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("name", ["linnerud", "nutrimouse"])
def test_normalize_sign_matches_r_with_same_rule(name, linn_tuned, nutri_tuned):
    result = linn_tuned if name == "linnerud" else nutri_tuned[1]
    expected = _fixture_mat(name, "tune_loo_normalized")
    np.testing.assert_allclose(result.mat, expected, atol=1e-6, rtol=0)


def test_default_optimum_matches_r_fixture(nutri_tuned):
    block = FIXTURE["nutrimouse"]["tune_loo"]
    default = nutri_tuned[0]
    assert (default.opt_lambda1, default.opt_lambda2) == pytest.approx(
        (block["opt_lambda1"], block["opt_lambda2"])
    )


def test_random_folds_are_interleaved_like_r():
    rng = np.random.default_rng(7)
    perm = rng.permutation(10)
    folds = _make_folds("Mfold", 3, 10, 7)
    assert all(np.array_equal(a, b) for a, b in zip(folds, [perm[i::3] for i in range(3)]))


def test_folds_list_takes_priority_and_is_used_exactly():
    X, Y = _data("linnerud")
    folds = [np.array([0, 5, 10, 15]), np.array([1, 6, 11, 16]),
             np.array([2, 7, 12, 17])]
    g = [0.25, 0.75]
    result = tune_rcc(X, Y, validation="Mfold", folds=2, folds_list=folds,
                      grid1=g, grid2=g)
    expected = np.array([
        [_mfold(X, Y, a, b, folds) for a in g] for b in g
    ])
    np.testing.assert_allclose(result.mat, expected.T, atol=1e-12, rtol=0)
    assert result.call["folds_list"] is True
    assert result.call["folds"] is None


@pytest.mark.parametrize(
    "folds_list",
    [
        [np.array([-1]), np.array([0])],
        [np.array([0]), np.array([99])],
        [np.array([0, 0]), np.array([1])],
        [np.array([1]), np.array([1])],
        [],
    ],
)
def test_invalid_folds_list(folds_list):
    X, Y = _data("linnerud")
    with pytest.raises(ValueError):
        tune_rcc(X, Y, validation="Mfold", folds_list=folds_list,
                 grid1=[0.5], grid2=[0.5])


def test_folds_list_rejected_for_loo():
    X, Y = _data("linnerud")
    with pytest.raises(ValueError, match="only valid with validation"):
        tune_rcc(X, Y, validation="loo", folds_list=[np.arange(20)])


def test_nan_blocks_match_r_mutation_fixture():
    case = FIXTURE["nan_mfold"]
    X = np.asarray(case["X"], dtype=float)
    Y = np.asarray(case["Y"], dtype=float)
    result = tune_rcc(X, Y, validation="loo", grid1=case["grid"], grid2=case["grid"])
    np.testing.assert_allclose(result.mat, [[case["score"]]], atol=1e-8, rtol=0)


def test_ties_choose_first_cell_in_expand_grid_order(monkeypatch):
    X, Y = _data("linnerud")
    monkeypatch.setattr(tune_rcc_module, "_mfold", lambda *a, **k: 0.5)
    result = tune_rcc(X, Y, validation="loo", grid1=[0.1, 0.2], grid2=[0.3, 0.4])
    assert (result.opt_lambda1, result.opt_lambda2) == pytest.approx((0.1, 0.3))


def test_nan_cell_is_ignored_by_optimum(monkeypatch):
    X, Y = _data("linnerud")
    calls = {"n": 0}

    def fake_mfold(X_, Y_, l1, l2, folds, normalize_sign=False):
        calls["n"] += 1
        return np.nan if calls["n"] == 1 else 0.2

    monkeypatch.setattr(tune_rcc_module, "_mfold", fake_mfold)
    result = tune_rcc(X, Y, validation="loo", grid1=[0.1, 0.2], grid2=[0.3])
    assert np.isnan(result.mat[0, 0])
    assert result.opt_lambda1 == pytest.approx(0.2)


def test_all_nan_scores_raise_clear_error(monkeypatch):
    X, Y = _data("linnerud")
    monkeypatch.setattr(tune_rcc_module, "_mfold", lambda *a, **k: np.nan)
    with pytest.raises(ValueError, match="All CV scores are NaN"):
        tune_rcc(X, Y, validation="loo", grid1=[0.5], grid2=[0.5])


def _r_bridge():
    ro = pytest.importorskip("rpy2").robjects
    R = ro.r
    R("suppressPackageStartupMessages(library(mixOmics))")
    if not bool(R("isTRUE(requireNamespace('mixOmics', quietly=TRUE))")):
        pytest.skip("mixOmics no disponible")

    def rmat(a):
        a = np.asarray(a, dtype=float)
        return ro.r.matrix(
            ro.FloatVector(a.ravel(order="F").tolist()),
            nrow=a.shape[0], ncol=a.shape[1],
        )

    def rfolds(folds):
        return ro.r["list"](
            *[ro.IntVector(np.asarray(f, dtype=int) + 1) for f in folds]
        )

    return R, rmat, rfolds


@pytest.mark.r_oracle
def test_mfold_same_permutation_matches_r():
    R, rmat, rfolds = _r_bridge()
    X, Y = _data("nutrimouse")
    R("data(nutrimouse)")
    perm = np.asarray(R("local({set.seed(20); sample(40) - 1})"), dtype=int)
    folds = [perm[i::4] for i in range(4)]
    g = np.asarray(FIXTURE["nutrimouse"]["tune_loo"]["grid1"], dtype=float)

    py = tune_rcc(X, Y, validation="Mfold", folds_list=folds, grid1=g, grid2=g)
    r_mat = np.empty((len(g), len(g)))
    for i, a in enumerate(g):
        for j, b in enumerate(g):
            r_mat[i, j] = float(R("mixOmics:::Mfold")(
                rmat(X), rmat(Y), float(a), float(b), rfolds(folds)
            )[0])
    np.testing.assert_allclose(py.mat, r_mat, atol=1e-6, rtol=0)


@pytest.mark.r_oracle
def test_nan_mfold_matches_live_r():
    R, rmat, rfolds = _r_bridge()
    rng = np.random.default_rng(123)
    X = rng.normal(size=(8, 3))
    Y = rng.normal(size=(8, 2))
    X[0, 0] = np.nan
    X[1, 1] = np.nan
    Y[1, 0] = np.nan
    folds = [np.array([i]) for i in range(8)]
    expected = float(R("mixOmics:::Mfold")(
        rmat(X), rmat(Y), 0.5, 0.5, rfolds(folds)
    )[0])
    got = tune_rcc(X, Y, validation="loo", grid1=[0.5], grid2=[0.5]).opt_score
    np.testing.assert_allclose(got, expected, atol=1e-8, rtol=0)
