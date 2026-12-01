# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Heatmap of the CV score grid returned by :func:'tune_rcc'.

Python port of "mixOmics::image.tune.rcc" / "plot.tune.rcc" (R file
"R/image.tune.rcc.R").
"""

import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def _axis_ticks(grid, max_ticks=10, n_ticks=11):
    """Return tick locations/labels, thinning long grids as in R."""
    grid = np.asarray(grid, dtype=float)
    if len(grid) > max_ticks:
        grid = np.linspace(grid.min(), grid.max(), n_ticks)
    return grid, [f"{v:.4f}" for v in grid]


def image_tune_rcc(
    tune_result: Any,
    cmap: str = "YlOrRd_r",
    ax: Axes | None = None,
    figsize=(8, 6),
):
    """Plot a cross-validation score map from :func:'tune_rcc'.

    Python equivalent of "mixOmics::image.tune.rcc" (also aliased as
    "plot.tune.rcc"). Differences from R:

    * Uses matplotlib with the diverging/reversed palette "YlOrRd_r" by
      default (R uses "heat.colors") and a single axes with an attached
      colorbar instead of R's two-panel "layout".
    * "ax" allows embedding in an existing figure; "plt.show()" is never
      called.
    * Stored "mat" has "mat[i, j] = score(grid1[i], grid2[j])", so it is
      transposed before drawing to put grid1 on X and grid2 on Y, with Y
      increasing upwards like R's "image()".

    Parameters
    ----------
    tune_result : TuneRCCResult
        Result of "tune_rcc" with "grid1", "grid2" and "mat".
    cmap : str, default="YlOrRd_r"
        Matplotlib colormap name.
    ax : matplotlib.axes.Axes or None, default=None
        Axes to draw on; a new figure/axes is created when None.
    figsize : tuple, default=(8, 6)
        Figure size when a new figure is created.

    Returns
    -------
    (Figure, Axes)
        The figure and main axes. The colorbar axes is accessible through
        "fig.axes[-1]".
    """
    grid1 = np.asarray(tune_result.grid1, dtype=float)
    grid2 = np.asarray(tune_result.grid2, dtype=float)
    mat = np.asarray(tune_result.mat, dtype=float)
    if mat.shape != (len(grid1), len(grid2)):
        raise ValueError("'mat' must have shape (len(grid1), len(grid2)).")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    vmin, vmax = float(np.nanmin(mat)), float(np.nanmax(mat))
    image = ax.pcolormesh(
        grid1,
        grid2,
        mat.T,
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("λ1")
    ax.set_ylabel("λ2")
    ax.set_title("CV(λ1, λ2)")

    xticks, xlabels = _axis_ticks(grid1)
    yticks, ylabels = _axis_ticks(grid2)
    ax.set_xticks(xticks, labels=xlabels)
    ax.set_yticks(yticks, labels=ylabels)
    ax.set_ylim(grid2.min(), grid2.max())

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("CV score")
    logger.info("image_tune_rcc plot created.")
    return fig, ax


plot_tune_rcc = image_tune_rcc
