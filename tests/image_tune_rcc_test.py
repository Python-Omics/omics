# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for image_tune_rcc (R: R/image.tune.rcc.R). Matplotlib backend: Agg."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from pythomics.tools import tune_rcc
from pythomics.visualizations import image_tune_rcc, plot_tune_rcc


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def tune_result():
    X = np.random.default_rng(1).normal(size=(12, 3))
    Y = np.random.default_rng(2).normal(size=(12, 2))
    return tune_rcc(X, Y, validation="loo", grid1=[0.1, 0.5, 1.0], grid2=[0.2, 0.8])


def test_returns_figure_and_axes(tune_result):
    before = len(plt.get_fignums())
    fig, ax = image_tune_rcc(tune_result)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert len(plt.get_fignums()) == before + 1
    assert ax.get_xlabel() == "λ1"
    assert ax.get_ylabel() == "λ2"
    assert ax.get_title() == "CV(λ1, λ2)"
    assert len(fig.axes) == 2  # heatmap + colorbar


def test_alias(tune_result):
    assert plot_tune_rcc is image_tune_rcc
    fig, ax = plot_tune_rcc(tune_result)
    assert isinstance(fig, plt.Figure)


def test_ticks_rounded_and_y_increases_upwards(tune_result):
    fig, ax = image_tune_rcc(tune_result)
    xticks = [t.get_text() for t in ax.get_xticklabels()]
    yticks = [t.get_text() for t in ax.get_yticklabels()]
    assert xticks == ["0.1000", "0.5000", "1.0000"]
    assert yticks == ["0.2000", "0.8000"]
    assert ax.get_ylim() == (0.2, 0.8)


def test_long_grids_use_eleven_ticks():
    result = tune_rcc(
        np.random.default_rng(3).normal(size=(10, 2)),
        np.random.default_rng(4).normal(size=(10, 2)),
        validation="loo",
        grid1=np.linspace(0.001, 1, 15),
        grid2=np.linspace(0.001, 1, 12),
    )
    fig, ax = image_tune_rcc(result)
    assert len(ax.get_xticks()) == 11
    assert len(ax.get_yticks()) == 11


def test_existing_axes(tune_result):
    fig, ax = plt.subplots()
    out_fig, out_ax = image_tune_rcc(tune_result, ax=ax)
    assert out_fig is fig
    assert out_ax is ax


def test_bad_mat_shape(tune_result):
    tune_result.mat = np.zeros((2, 2))
    with pytest.raises(ValueError):
        image_tune_rcc(tune_result)
