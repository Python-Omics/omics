# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Matrix of scatterplots of the blocks of a model, the equivalent of ``plotDiablo``.

The module ports ``mixOmics::plotDiablo``: the coordinates of the samples, the
correlations between the variates of the blocks and the names of the blocks are
the ones of R.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._ellipse import ellipse_coordinates
from ._plot_common import (
    PlotResult,
    as_frame,
    block_names,
    block_variates,
    class_labels,
    ind_matrix,
    is_block_model,
    mixo_colors,
    sample_names,
)


def diablo_data(model, ncomp: int = 1) -> dict:
    """Return the data of the matrix of scatterplots of a block model.

    The variates of every block, the correlations between them and the names
    of the blocks are the ones of ``mixOmics::plotDiablo``.

    Parameters
    ----------
    model : BlockResult
        A fitted block model.
    ncomp : int, default=1
        The component that is drawn.

    Returns
    -------
    dict
        The variates of every block, the correlations between them and the
        names of the blocks.
    """
    if not is_block_model(model):
        raise ValueError("the matrix of scatterplots needs a block model")
    ncomp = int(ncomp)
    blocks = [
        name
        for name in block_names(model)
        if int(model.ncomp[name]) >= ncomp
    ]
    if len(blocks) < 2:
        raise ValueError(
            "This function is only available when there are more than 3 blocks"
        )
    variates = {}
    for name in blocks:
        values = np.asarray(block_variates(model, name), dtype=float)
        variates[name] = values[:, ncomp - 1]
    names = list(variates)
    correlations = {}
    for i, first in enumerate(names):
        for j, second in enumerate(names):
            value = float(
                np.corrcoef(variates[first], variates[second])[0, 1]
            )
            correlations[(i, j)] = value
    return {
        "variates": variates,
        "blocks": names,
        "correlations": correlations,
        "ncomp": ncomp,
    }


def plot_diablo(
    model,
    ncomp: int = 1,
    legend: bool = True,
    legend_ncol: int | None = None,
    colors=None,
    ax=None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> PlotResult:
    """Draw the matrix of scatterplots of the blocks of a model.

    Port of ``mixOmics::plotDiablo``.  The upper triangle holds the
    scatterplots of the variates of the pairs of blocks, the lower triangle
    holds their correlations and the diagonal holds the names of the blocks.

    Parameters
    ----------
    model : BlockResult
        A fitted block model.
    ncomp : int, default=1
        The component that is drawn.
    legend : bool, default=True
        Whether the legend is drawn.
    legend_ncol : int, optional
        The number of columns of the legend.
    colors : sequence of str, optional
        The colours of the classes.
    ax : list of matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, optional
        The size of the figure.
    title : str, optional
        The title of the plot.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt

    data = diablo_data(model, ncomp=ncomp)
    blocks = data["blocks"]
    count = len(blocks)
    indicator = ind_matrix(model)
    levels = class_labels(model)
    palette = mixo_colors(max(len(levels), 1), colors)

    coordinates = {
        name: as_frame(
            np.column_stack(
                (data["variates"][name], data["variates"][name] * 0.0)
            ),
            index=sample_names(model),
            columns=["x", "y"],
        )
        for name in blocks
    }

    if ax is None:
        if figsize is None:
            figsize = (3.0 * count, 3.0 * count)
        fig, axes = plt.subplots(
            count, count, figsize=figsize, squeeze=False
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    for index, axis in enumerate(axes[: count * count]):
        i = index // count
        j = index % count
        x_values = data["variates"][blocks[j]]
        y_values = data["variates"][blocks[i]]
        if i == j:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.text(0.5, 0.5, blocks[i], ha="center", va="center", fontsize=11)
            for spine in axis.spines.values():
                spine.set_visible(True)
            continue
        if j > i:
            for position, level in enumerate(levels):
                mask = (
                    indicator[:, position] == 1
                    if indicator is not None
                    else np.ones(len(x_values), dtype=bool)
                )
                if not mask.any():
                    continue
                axis.scatter(
                    x_values[mask],
                    y_values[mask],
                    color=palette[position],
                    s=18,
                )
            if indicator is not None:
                for position, level in enumerate(levels):
                    mask = indicator[:, position] == 1
                    if int(mask.sum()) < 2:
                        continue
                    ellipse = ellipse_coordinates(
                        x_values[mask], y_values[mask], level=0.95
                    )
                    axis.plot(
                        ellipse[:, 0],
                        ellipse[:, 1],
                        color=palette[position],
                        linestyle="--",
                        linewidth=1.0,
                    )
        else:
            value = data["correlations"][(i, j)]
            axis.set_xticks([])
            axis.set_yticks([])
            axis.text(
                0.5,
                0.5,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=12,
            )
        for spine in axis.spines.values():
            spine.set_visible(True)

    if legend and levels:
        handles = [
            plt.Line2D(
                [], [], color=palette[index], marker="o", linestyle="None",
                markersize=7, label=str(level),
            )
            for index, level in enumerate(levels)
        ]
        if legend_ncol is None:
            legend_ncol = min(5, len(levels))
        axes[0].legend(
            handles=handles,
            loc="center",
            ncol=int(legend_ncol),
            frameon=False,
            bbox_to_anchor=(0.5, -0.05),
        )
    if title is not None:
        fig.suptitle(title)

    return PlotResult(
        fig=fig,
        ax=axes,
        data={
            "variates": data["variates"],
            "blocks": blocks,
            "correlations": data["correlations"],
            "coordinates": coordinates,
            "ncomp": data["ncomp"],
            "levels": levels,
            "colors": palette,
        },
    )
