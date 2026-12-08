# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Variable plots, the equivalent of ``mixOmics::plotVar``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._plot_common import (
    PlotResult,
    as_frame,
    block_data,
    block_names,
    block_variates,
    feature_names,
    mixo_colors,
)


def orthogonalise(variates: np.ndarray) -> np.ndarray:
    """Return the orthogonalised variates, as mixOmics does.

    The variates are centered, each column is scaled to unit norm and the
    columns are rotated with the eigenvectors of their correlation matrix, so
    that the correlations with the variables are the ones of the orthogonal
    components.

    Parameters
    ----------
    variates : numpy.ndarray
        The variates of a block, with one column per component.

    Returns
    -------
    numpy.ndarray
        The orthogonalised variates.
    """
    values = np.asarray(variates, dtype=float)
    centered = values - values.mean(axis=0)
    norms = np.sqrt(np.sum(centered ** 2, axis=0))
    norms[norms == 0] = 1.0
    normalized = centered / norms
    covariance = normalized.T @ normalized
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if float(np.min(eigenvalues)) < 1e-10:
        return normalized * np.nan
    rotation = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    return normalized @ rotation


def block_correlations(data: np.ndarray, variates: np.ndarray) -> np.ndarray:
    """Return the correlations of the variables with the components.

    Parameters
    ----------
    data : numpy.ndarray
        The data of a block.
    variates : numpy.ndarray
        The variates of the block.

    Returns
    -------
    numpy.ndarray
        The correlations, with one row per variable and one column per
        component.
    """
    values = np.asarray(data, dtype=float)
    scores = orthogonalise(variates)
    centered = values - values.mean(axis=0)
    scores = scores - scores.mean(axis=0)
    numerator = centered.T @ scores
    denominator = np.sqrt(
        np.sum(centered ** 2, axis=0)[:, None] * np.sum(scores ** 2, axis=0)[None, :]
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = np.where(denominator > 0, numerator / denominator, np.nan)
    return correlations


def plot_var(
    model,
    comp: tuple[int, int] = (1, 2),
    cutoff: float = 0.0,
    rad_in: float = 0.5,
    var_names: bool = True,
    blocks: tuple[str, ...] | None = None,
    colors=None,
    ax=None,
    figsize: tuple[float, float] = (8.0, 6.0),
) -> PlotResult:
    """Plot the correlation circles of the variables, as ``mixOmics::plotVar``.

    Parameters
    ----------
    model : object
        A fitted PCA, PLS, sPLS, PLS-DA, sPLS-DA or RCC model.
    comp : tuple of int, default=(1, 2)
        The components drawn on the x and the y axis.
    cutoff : float, default=0.0
        The variables whose correlations are below this value in absolute
        value are not drawn.
    rad_in : float, default=0.5
        The radius of the inner circle.
    var_names : bool, default=True
        Whether the names of the variables are drawn.
    blocks : tuple of str, optional
        The blocks drawn; every block of the model is drawn by default.
    colors : sequence of str, optional
        The colours of the blocks.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(8.0, 6.0)
        The size of the figure of every panel.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt

    comp = (int(comp[0]), int(comp[1]))
    if not 0.0 <= float(cutoff) <= 1.0:
        raise ValueError("'cutoff' must be between 0 and 1")
    if not 0.0 <= float(rad_in) <= 1.0:
        raise ValueError("'rad_in' must be between 0 and 1")

    available = block_names(model)
    if blocks is None:
        blocks = tuple(available)
    else:
        blocks = tuple(str(block) for block in blocks)
        unknown = [block for block in blocks if block not in available]
        if unknown:
            raise ValueError(f"unknown blocks: {', '.join(unknown)}")

    palette = mixo_colors(max(len(blocks), 1), colors)
    correlations = {}
    selected = {}
    for block in blocks:
        data = block_data(model, block)
        # mixOmics correlates the variables of every block with the variates
        # of the block "X", so the outcome block is drawn against the variates
        # of the predictors.
        variates = block_variates(model, "X")
        values = block_correlations(data, variates)
        names = feature_names(model, block)
        frame = as_frame(
            values,
            index=names,
            columns=[f"comp{index + 1}" for index in range(values.shape[1])],
        )
        if cutoff:
            keep = (
                (frame.abs() > float(cutoff)).any(axis=1).to_numpy()
            )
            frame = frame.iloc[np.flatnonzero(keep)]
            if frame.empty:
                raise ValueError(
                    "Cutoff value very high for the components "
                    f"{comp[0]} and {comp[1]}. No variable was selected."
                )
        correlations[block] = frame
        selected[block] = list(frame.index)

    if ax is None:
        fig, axes = plt.subplots(
            1,
            len(blocks),
            figsize=(figsize[0] * len(blocks), figsize[1]),
            squeeze=False,
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    for index, (axis, block) in enumerate(zip(axes, blocks)):
        frame = correlations[block]
        x_values = frame.iloc[:, comp[0] - 1].to_numpy()
        y_values = frame.iloc[:, comp[1] - 1].to_numpy()
        axis.scatter(x_values, y_values, color=palette[index], s=30)
        if var_names:
            for position, name in enumerate(frame.index):
                axis.annotate(str(name), (x_values[position], y_values[position]), fontsize=8)
        unit = np.linspace(0, 2 * np.pi, 100)
        axis.plot(np.cos(unit), np.sin(unit), color="grey", linewidth=0.8)
        axis.plot(
            float(rad_in) * np.cos(unit),
            float(rad_in) * np.sin(unit),
            color="grey",
            linewidth=0.8,
            linestyle="--",
        )
        axis.set_xlim(-1.1, 1.1)
        axis.set_ylim(-1.1, 1.1)
        axis.set_aspect("equal", adjustable="datalim")
        axis.set_xlabel(f"comp {comp[0]}")
        axis.set_ylabel(f"comp {comp[1]}")
        axis.set_title(block)

    return PlotResult(
        fig=fig,
        ax=axes,
        data={
            "correlations": correlations,
            "selected": selected,
            "rad_in": float(rad_in),
            "cutoff": float(cutoff),
        },
    )
