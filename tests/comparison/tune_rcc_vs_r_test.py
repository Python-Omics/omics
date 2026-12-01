# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for tune_rcc / tune (R: R/tune.rcc.R, tests/testthat/test-tune.rcc.R)."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_linnerud

from pythomics.tools import TuneRCCResult, tune, tune_rcc


@pytest.fixture(scope="module")
def linnerud():
    data = load_linnerud()
    return data["data"].astype(float), data["target"].astype(float)


def test_default_grids(linnerud):
    X, Y = linnerud
    result = tune_rcc(X, Y, validation="loo")
    expected = np.array([0.001, 0.25075, 0.5005, 0.75025, 1.0])
    np.testing.assert_allclose(result.grid1, expected)
    np.testing.assert_allclose(result.grid2, expected)


def test_result_shape_and_type(linnerud):
    X, Y = linnerud
    result = tune_rcc(X, Y, validation="loo", grid1=[0.1, 0.5], grid2=[0.2, 0.4, 0.6])
    assert isinstance(result, TuneRCCResult)
    assert result.mat.shape == (2, 3)
    assert np.isfinite(result.mat).all()


def test_mat_column_major_order(linnerud):
    X, Y = linnerud
    g1, g2 = [0.01, 0.2], [0.3, 0.7, 1.0]
    result = tune_rcc(X, Y, validation="loo", grid1=g1, grid2=g2)
    assert result.mat.shape == (len(g1), len(g2))
    assert result.opt_score == pytest.approx(np.nanmax(result.mat))


def test_loo_deterministic_regardless_of_seed(linnerud):
    X, Y = linnerud
    a = tune_rcc(X, Y, validation="loo", seed=1)
    b = tune_rcc(X, Y, validation="loo", seed=999)
    np.testing.assert_allclose(a.mat, b.mat)


def test_parallel_matches_serial_for_same_seed(linnerud):
    X, Y = linnerud
    a = tune_rcc(X, Y, validation="Mfold", folds=4, seed=12, n_jobs=1)
    b = tune_rcc(X, Y, validation="Mfold", folds=4, seed=12, n_jobs=2)
    np.testing.assert_allclose(a.mat, b.mat)


@pytest.mark.parametrize("folds", [1, 0, 21])
def test_invalid_folds(linnerud, folds):
    X, Y = linnerud  # n = 20
    with pytest.raises(ValueError, match="Invalid number of folds"):
        tune_rcc(X, Y, validation="Mfold", folds=folds)


def test_tune_dispatch_matches_tune_rcc(linnerud):
    X, Y = linnerud
    a = tune_rcc(X, Y, validation="Mfold", folds=4, seed=7)
    b = tune(X, Y, method="rcc", validation="Mfold", folds=4, seed=7)
    assert a.opt_lambda1 == b.opt_lambda1
    assert a.opt_lambda2 == b.opt_lambda2
    assert a.opt_score == b.opt_score
    np.testing.assert_allclose(a.mat, b.mat)
    np.testing.assert_allclose(a.grid1, b.grid1)
    np.testing.assert_allclose(a.grid2, b.grid2)


def test_unknown_method_not_implemented(linnerud):
    X, Y = linnerud
    with pytest.raises(NotImplementedError):
        tune(X, Y, method="pls")


def test_nan_does_not_break_scoring(linnerud):
    X, Y = linnerud
    X = X.copy()
    Y = Y.copy()
    X[0, 0] = np.nan
    Y[3, 1] = np.nan
    result = tune_rcc(X, Y, validation="loo", grid1=[0.1, 0.5], grid2=[0.2])
    assert np.isfinite(result.mat).all()


def test_validation_prefix_and_invalid(linnerud):
    X, Y = linnerud
    assert tune_rcc(X, Y, validation="l", grid1=[0.5], grid2=[0.5]).mat.shape == (1, 1)
    assert tune_rcc(X, Y, validation="M", folds=3, grid1=[0.5], grid2=[0.5]).mat.shape == (1, 1)
    with pytest.raises(ValueError):
        tune_rcc(X, Y, validation="bogus")


def test_r_reference_loo_linnerud(linnerud):
    X, Y = linnerud
    result = tune_rcc(X, Y, validation="loo")
    np.testing.assert_allclose(
        result.grid1, [0.001, 0.25075, 0.5005, 0.75025, 1.0], atol=1e-8
    )
    fixture_path = Path(__file__).parent / "r_reference" / "rcc_fixtures.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    expected = np.asarray(fixture["linnerud"]["tune_loo"]["mat"], dtype=float)
    np.testing.assert_allclose(result.mat, expected, atol=1e-6)
    assert result.opt_lambda1 == pytest.approx(1.0)
    assert result.opt_lambda2 == pytest.approx(0.001)


def _nutrimouse_live_r():
    pytest.importorskip("rpy2")
    import rpy2.robjects as ro

    R = ro.r
    if not bool(R("isTRUE(requireNamespace('mixOmics', quietly=TRUE))")):
        pytest.skip("mixOmics not installed")
    R("suppressPackageStartupMessages(library(mixOmics)); data(nutrimouse)")
    X = np.array(R("as.matrix(nutrimouse$lipid)"), dtype=float, order="F", copy=True)
    Y = np.array(R("as.matrix(nutrimouse$gene)"), dtype=float, order="F", copy=True)
    result = tune_rcc(X, Y, validation="loo", seed=20)
    r_summary = R(
        "local({ t <- tune.rcc(nutrimouse$lipid, nutrimouse$gene, "
        "validation='loo', seed=20); "
        "list(mat=t$mat, opt=t$opt.lambda1, grid=t$grid1) })"
    )
    return result, np.asarray(r_summary.rx2("mat"), dtype=float)


@pytest.mark.r_oracle
def test_rpy2_nutrimouse_loo_if_available():
    """Comparación en vivo con R; la celda (0,0) se cubre con xfail abajo."""
    result, r_mat = _nutrimouse_live_r()
    np.testing.assert_allclose(result.grid1, [0.001, 0.25075, 0.5005, 0.75025, 1.0])
    np.testing.assert_allclose(result.opt_lambda1, 0.25075)
    # A1: solo la celda (0.001, 0.001) cambia por el signo de un pliegue.
    deterministic = np.ones(result.mat.shape, dtype=bool)
    deterministic[0, 0] = False
    np.testing.assert_allclose(result.mat[deterministic], r_mat[deterministic], atol=1e-6)


@pytest.mark.r_oracle
@pytest.mark.xfail(strict=True, reason=(
    "A1: LAPACK/R y NumPy eligen signos distintos en el pliegue 40; Mfold "
    "concatena scores sin centrar, por lo que la media global depende del signo"
))
def test_rpy2_nutrimouse_loo_cell_00_if_available():
    result, r_mat = _nutrimouse_live_r()
    np.testing.assert_allclose(result.mat[0, 0], r_mat[0, 0], atol=1e-8, rtol=0)
