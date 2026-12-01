# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for img_cor (R: R/imgCor.R). Matplotlib backend: Agg."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pythomics.visualizations import img_cor


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=["x1", "x2", "x3"])
    Y = pd.DataFrame(rng.normal(size=(30, 2)), columns=["y1", "y2"])
    return X, Y


def test_combine_returns_one_figure_with_labels_and_title(data):
    X, Y = data
    fig = img_cor(X, Y)
    assert isinstance(fig, plt.Figure)
    assert plt.get_fignums()
    ax = fig.axes[0]
    assert ax.get_title() == "[X,Y] correlation matrix"
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels[:3] == ["x1", "x2", "x3"]
    assert labels[3:] == ["y1", "y2"]


def test_combine_no_names_and_no_title(data):
    X, Y = data
    fig = img_cor(X, Y, x_var_names=False, y_var_names=False, title=False)
    ax = fig.axes[0]
    assert ax.get_title() == ""
    assert all(t.get_text() == "" for t in ax.get_xticklabels())


def test_separate_returns_three_figures(data):
    X, Y = data
    figs = img_cor(X, Y, type="separate")
    assert len(figs) == 3
    assert [f.axes[0].get_title() for f in figs] == [
        "X correlation matrix",
        "Y correlation matrix",
        "XY correlation matrix",
    ]


def test_prefix_type(data):
    X, Y = data
    fig = img_cor(X, Y, type="comb")
    assert isinstance(fig, plt.Figure)


def test_invalid_type_and_colors(data):
    X, Y = data
    with pytest.raises(ValueError):
        img_cor(X, Y, type="wrong")
    with pytest.raises(ValueError):
        img_cor(X, Y, side_colors=("not_a_color", "blue"))
    with pytest.raises(ValueError):
        img_cor(X, Y, side_colors=("blue",))


def test_side_colors_false(data):
    X, Y = data
    fig = img_cor(X, Y, side_colors=False)
    assert isinstance(fig, plt.Figure)


def test_invalid_inputs(data):
    X, Y = data
    with pytest.raises(ValueError):
        img_cor(X.to_numpy()[:, 0], Y)
    with pytest.raises(ValueError):
        bad = Y.to_numpy().astype(str)
        bad[0, 0] = "not_a_number"
        img_cor(X, bad)
