# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for tune_rcc (no R dependency)."""

import numpy as np
import pytest

from pythomics.tools import tune_rcc
from pythomics.tools.tune_rcc import TuneRCCResult


def _toy_data(seed=0, n=30, p=6, q=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    Y = rng.normal(size=(n, q))
    return X, Y


def test_tune_rcc_default_grid_shape_and_fields():
    X, Y = _toy_data()
    res = tune_rcc(X, Y, validation="loo")
    assert isinstance(res, TuneRCCResult)
    assert res.grid1.shape == (5,)
    assert res.grid2.shape == (5,)
    assert res.mat.shape == (5, 5)
    np.testing.assert_allclose(res.grid1, np.linspace(0.001, 1, 5))
    assert np.isfinite(res.opt_lambda1)
    assert np.isfinite(res.opt_lambda2)
    assert np.isfinite(res.opt_score)


def test_tune_rcc_loo_deterministic():
    X, Y = _toy_data(seed=1)
    a = tune_rcc(X, Y, validation="loo", grid1=[0.1, 0.5], grid2=[0.2, 0.8])
    b = tune_rcc(X, Y, validation="loo", grid1=[0.1, 0.5], grid2=[0.2, 0.8])
    np.testing.assert_allclose(a.mat, b.mat)
    assert a.opt_lambda1 == b.opt_lambda1
    assert a.opt_lambda2 == b.opt_lambda2


def test_tune_rcc_serial_parallel_same_seed():
    X, Y = _toy_data(seed=2, n=40)
    serial = tune_rcc(X, Y, validation="Mfold", folds=5, seed=20, n_jobs=1,
                      grid1=[0.1, 0.5], grid2=[0.2, 0.8])
    parallel = tune_rcc(X, Y, validation="Mfold", folds=5, seed=20, n_jobs=2,
                        grid1=[0.1, 0.5], grid2=[0.2, 0.8])
    np.testing.assert_allclose(serial.mat, parallel.mat, atol=1e-12, rtol=0)


def test_tune_rcc_invalid_folds():
    X, Y = _toy_data()
    with pytest.raises(ValueError):
        tune_rcc(X, Y, validation="Mfold", folds=1)
    with pytest.raises(ValueError):
        tune_rcc(X, Y, validation="Mfold", folds=X.shape[0] + 1)


def test_tune_rcc_tune_method_dispatch():
    X, Y = _toy_data()
    from pythomics.tools.tune_rcc import tune

    direct = tune_rcc(X, Y, validation="loo", grid1=[0.5], grid2=[0.5])
    via_tune = tune(X, Y, method="rcc", validation="loo", grid1=[0.5], grid2=[0.5])
    np.testing.assert_allclose(direct.mat, via_tune.mat)


def test_tune_rcc_tune_method_invalid():
    X, Y = _toy_data()
    from pythomics.tools.tune_rcc import tune

    with pytest.raises(NotImplementedError):
        tune(X, Y, method="unknown")


def test_tune_rcc_validation_prefix():
    X, Y = _toy_data()
    res = tune_rcc(X, Y, validation="l", grid1=[0.5], grid2=[0.5])
    assert res.call["validation"] == "loo"
    res = tune_rcc(X, Y, validation="M", folds=3, seed=1, grid1=[0.5], grid2=[0.5])
    assert res.call["validation"] == "Mfold"


@pytest.mark.filterwarnings("ignore:invalid value encountered in scalar divide:RuntimeWarning")
def test_tune_rcc_nan_scores_raise():
    X, Y = _toy_data()
    X[:] = 0
    Y[:] = 0
    with pytest.raises(ValueError, match="All CV scores are NaN"):
        tune_rcc(X, Y, validation="loo", grid1=[0.5], grid2=[0.5])


def test_tune_rcc_print_and_summary():
    X, Y = _toy_data()
    res = tune_rcc(X, Y, validation="loo", grid1=[0.5], grid2=[0.5])
    text = res.print()
    assert "Optimal lambda1" in text
    s = res.summary()
    assert "opt_score" in s and "mat" in s
