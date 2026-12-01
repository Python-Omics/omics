# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

import matplotlib

matplotlib.use("Agg")
import numpy as np

from pythomics.models import rcc


def _fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 6))
    Y = rng.normal(size=(30, 5))
    return rcc(X, Y, ncomp=2, method="ridge", lambda1=0.1, lambda2=0.1)


def test_rcc_result_has_call_and_names():
    res = _fit()
    assert res.call["method"] == "ridge"
    assert res.call["ncomp"] == 2
    assert "X" in res.names and "Y" in res.names
    assert len(res.names["X"]) == 6


def test_rcc_print_and_summary():
    res = _fit()
    text = res.print()
    assert "rCCA with 2 components" in text
    summary = res.summary()
    assert summary.ncomp == 2
    assert len(summary.cor) == 2


def test_rcc_plot_methods_return_fig_ax():
    res = _fit()
    fig, ax = res.plot()
    assert fig is not None
    fig, ax = res.plot_indiv()
    assert fig is not None
    fig, ax = res.plot_var()
    assert fig is not None
    fig, ax = res.plot_loadings()
    assert fig is not None
    fig, ax = res.cim()
    assert fig is not None
