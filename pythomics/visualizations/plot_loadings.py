# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Loading plots, the equivalent of ``mixOmics::plotLoadings``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._plot_common import (
    PlotResult,
    as_frame,
    block_data,
    block_loadings,
    block_names,
    class_labels,
    feature_names,
    ind_matrix,
    mixo_colors,
)


def _selected_variables(model, block: str, comp: int) -> tuple[list[str], np.ndarray]:
    """Return the selected variables and their loadings."""
    selector = getattr(model, "select_var", None)
    if selector is None:
        raise ValueError("the model does not implement 'select_var'")
    selected = selector(comp=comp, block=block)
    names = selected[block]["name"]
    values = np.asarray(selected[block]["value"], dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    return [str(name) for name in names], values


def _contributions(
    data: np.ndarray,
    indicator: np.ndarray | None,
    classes: list[str],
    method: str,
    contrib: str,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Return the contribution of every variable and the colour of each one.

    The contribution of a variable is the mean or the median of its values
    inside every class, as the internal ``get.contrib.df`` routine of
    mixOmics computes it.

    Parameters
    ----------
    data : numpy.ndarray
        The data of the selected variables, with one row per sample.
    indicator : numpy.ndarray, optional
        The indicator matrix of the classes.
    classes : list of str
        The names of the classes.
    method : {"mean", "median"}
        The statistic used to summarise the values of a class.
    contrib : {"min", "max"}
        Whether the class with the largest or the smallest statistic is
        selected.

    Returns
    -------
    tuple of pandas.DataFrame, list of str, list of str
        The contribution of every variable, the colour and the group of each
        one.
    """
    if indicator is None:
        return pd.DataFrame(), [], []
    levels = classes if classes else [str(index + 1) for index in range(indicator.shape[1])]
    levels = list(levels)
    grouped = np.zeros((data.shape[1], len(levels)), dtype=float)
    for index in range(indicator.shape[1]):
        mask = indicator[:, index] == 1
        if not mask.any():
            grouped[:, index] = np.nan
            continue
        if method == "mean":
            grouped[:, index] = np.mean(data[mask, :], axis=0)
        else:
            grouped[:, index] = np.median(data[mask, :], axis=0)
    frame = as_frame(
        grouped, index=[str(index) for index in range(data.shape[1])], columns=levels
    )
    palette = mixo_colors(len(levels))
    colors = []
    groups = []
    for row in grouped:
        if np.all(np.isnan(row)):
            colors.append("white")
            groups.append("tie")
            continue
        if contrib == "max":
            candidates = np.flatnonzero(row == np.nanmax(row))
        else:
            candidates = np.flatnonzero(row == np.nanmin(row))
        if len(candidates) > 1:
            colors.append("white")
            groups.append("tie")
        else:
            colors.append(palette[candidates[0]])
            groups.append(levels[candidates[0]])
    return frame, colors, groups


def plot_loadings(
    model,
    comp: tuple[int, int] = (1, 2),
    ndisplay: int | None = None,
    contrib: str = "max",
    method: str = "mean",
    block: str | None = None,
    size_name: float = 1.0,
    title: str | None = None,
    colors=None,
    ax=None,
    figsize: tuple[float, float] = (8.0, 6.0),
) -> PlotResult:
    """Plot the loadings of a model, as ``mixOmics::plotLoadings`` does.

    Parameters
    ----------
    model : object
        A fitted PCA, PLS, sPLS, PLS-DA or sPLS-DA model.
    comp : tuple of int, default=(1, 2)
        The components drawn on the x and the y axis.
    ndisplay : int, optional
        The number of variables drawn; every selected variable is drawn by
        default.
    contrib : {"min", "max"}, default="max"
        Whether the class with the largest or the smallest contribution of a
        variable is used to colour it.
    method : {"mean", "median"}, default="mean"
        The statistic used to summarise the loadings of a class.
    block : str, optional
        The block drawn; the "X" block is drawn by default.
    size_name : float, default=1.0
        The scale of the size of the points.
    title : str, optional
        The title of the plot.
    colors : sequence of str, optional
        The colours of the classes.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(8.0, 6.0)
        The size of the figure.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt

    comp = (int(comp[0]), int(comp[1]))
    if hasattr(model, "xcoef") and hasattr(model, "ycoef"):
        raise NotImplementedError(
            "no applicable method for 'selectVar' applied to an object of "
            'class "rcc"'
        )
    if contrib not in ("min", "max"):
        raise ValueError("'contrib' must be either 'min' or 'max'")
    if method not in ("mean", "median"):
        raise ValueError("'method' must be either 'mean' or 'median'")
    if block is None:
        block = "X"
    if block not in block_names(model):
        raise ValueError(f"unknown block: {block!r}")

    names, values = _selected_variables(model, block, comp[0])
    if ndisplay is not None and int(ndisplay) < len(names):
        names = names[: int(ndisplay)]
        values = values[: int(ndisplay)]
    loadings = block_loadings(model, block)
    positions = [list(feature_names(model, block)).index(name) for name in names]
    selected_loadings = loadings[positions, :]

    indicator = ind_matrix(model)
    classes = class_labels(model)
    data = block_data(model, block)[:, positions]
    contributions, contribution_colors, groups = _contributions(
        data, indicator, classes, method, contrib
    )
    contributions.index = names

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize)
    else:
        axis = ax
        fig = axis.figure

    x_values = selected_loadings[:, comp[0] - 1]
    y_values = selected_loadings[:, comp[1] - 1]
    if contribution_colors:
        point_colors = contribution_colors
    else:
        point_colors = mixo_colors(1, colors)
    sizes = 20.0 + 200.0 * float(size_name) * np.abs(x_values) / max(
        float(np.max(np.abs(x_values))), 1e-12
    )
    axis.scatter(x_values, y_values, color=point_colors, s=sizes)
    for position, name in enumerate(names):
        axis.annotate(
            str(name),
            (x_values[position], y_values[position]),
            fontsize=8,
        )
    axis.axhline(0.0, color="grey", linewidth=0.5)
    axis.axvline(0.0, color="grey", linewidth=0.5)
    axis.set_xlabel(f"comp {comp[0]}")
    axis.set_ylabel(f"comp {comp[1]}")
    if title is not None:
        axis.set_title(title)

    return PlotResult(
        fig=fig,
        ax=axis,
        data={
            "loadings": as_frame(
                selected_loadings,
                index=names,
                columns=[f"comp{index + 1}" for index in range(selected_loadings.shape[1])],
            ),
            "contributions": contributions,
            "contribution_colors": contribution_colors,
            "groups": groups,
            "variables": names,
        },
    )
