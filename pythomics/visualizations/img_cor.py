# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Image maps of correlation matrices for two data blocks.

Python port of "mixOmics::imgCor" (R file "R/imgCor.R"). The private heatmap
helper replaces the model-oriented "pythomics.visualizations.cim.plot_cim";
"cim.py" is left untouched.
"""

import logging
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def _validate_matrix(M, name):
    """Validate a 2D numeric matrix; accepts pandas DataFrames."""
    if isinstance(M, (pd.DataFrame, pd.Series)):
        M = M.to_numpy()
    try:
        values = np.asarray(M, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("'X' and/or 'Y' must be a numeric matrix.") from None
    if values.ndim != 2:
        raise ValueError("'X' and/or 'Y' must be a numeric matrix.")
    return values


def _get_names(data, prefix, var_names):
    """Return variable labels following R's "X.var.names" semantics."""
    default = (
        [str(c) for c in data.columns]
        if isinstance(data, pd.DataFrame)
        else [f"{prefix}{i + 1}" for i in range(data.shape[1])]
    )
    return default if var_names else [""] * data.shape[1]


def _match_arg(value, choices, name):
    """Mimic R's "match.arg" with unambiguous prefixes."""
    matches = [c for c in choices if c.startswith(value)]
    if len(matches) != 1:
        raise ValueError(
            f"'{name}' should be one of {', '.join(repr(c) for c in choices)}."
        )
    return matches[0]


def _plot_matrix_heatmap(
    matrix,
    row_labels,
    col_labels,
    row_colors=None,
    col_colors=None,
    title=None,
    cmap="RdBu_r",
    figsize=None,
):
    """Private helper: draw a correlation matrix with a fixed [-1, 1] scale.

    Row colors are drawn on the left and column colors along the bottom,
    matching R's "cim" side bars. The row order is preserved; callers are
    responsible for reversing rows to mimic R's flipped diagonal.
    """
    matrix = np.asarray(matrix, dtype=float)
    if figsize is None:
        figsize = (
            max(5.0, 0.55 * len(col_labels) + 2.5),
            max(4.0, 0.55 * len(row_labels) + 2.5),
        )
    fig, ax = plt.subplots(figsize=figsize)

    image = ax.imshow(matrix, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)), labels=col_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    if title is not None:
        ax.set_title(title)

    if row_colors is not None:
        for i, color in enumerate(row_colors):
            ax.add_patch(
                plt.Rectangle(
                    (-0.65, i - 0.5), 0.3, 1.0,
                    transform=ax.transData, clip_on=False, color=color,
                )
            )
    if col_colors is not None:
        for j, color in enumerate(col_colors):
            ax.add_patch(
                plt.Rectangle(
                    (j - 0.5, len(row_labels) - 0.35), 1.0, 0.3,
                    transform=ax.transData, clip_on=False, color=color,
                )
            )
    fig.colorbar(image, ax=ax, label="correlation")
    fig.tight_layout()
    return fig, ax


def img_cor(
    X,
    Y,
    type="combine",
    x_var_names=True,
    y_var_names=True,
    side_colors=True,
    title=True,
    cmap="RdBu_r",
    figsize=None,
):
    """Plot correlation heatmaps for two blocks.

    Python equivalent of "mixOmics::imgCor" (R file "R/imgCor.R").
    Differences from R:

    * No clustering (as in R's "cluster = "none"") and no interactive
      graphics device: the R "interactive.dev" argument is ignored; all
      figures are returned instead of displayed.
    * The reversed row order used by R ("matcor[(p+q):1, ]") is applied to
      the *data* before plotting, with rows increasing downwards in
      matplotlib, to reproduce the same final flipped-diagonal appearance.
    * Uses a diverging palette with a fixed [-1, 1] range instead of R's
      "color.jet".

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame, shape (n_samples, p/q)
        Numeric blocks; NaNs are handled pairwise.
    type : {"combine", "separate"}, default="combine"
        One combined [X, Y] matrix or three matrices (Xcor, Ycor, XYcor).
        Unique prefixes are accepted.
    x_var_names, y_var_names : bool, default=True
        Whether to show X/Y variable names (empty labels when False).
    side_colors : bool or tuple of 2 colors, default=True
        "True" uses ("blue", "red") for X/Y side bars; "False" disables
        them; an explicit tuple must contain valid matplotlib colors.
    title : bool, default=True
        Whether to show plot titles.
    cmap : str, default="RdBu_r"
        Diverging matplotlib colormap.
    figsize : tuple or None, default=None
        Figure size; derived from matrix dimensions when None.

    Returns
    -------
    Figure or list of Figure
        One figure for "type="combine"", three for "type="separate""
        (Xcor, Ycor, XYcor).
    """
    type = _match_arg(type, ("combine", "separate"), "type")
    X_values = _validate_matrix(X, "X")
    Y_values = _validate_matrix(Y, "Y")
    x_labels = _get_names(X, "X", x_var_names)
    y_labels = _get_names(Y, "Y", y_var_names)
    p, q = X_values.shape[1], Y_values.shape[1]

    if isinstance(side_colors, bool):
        side_colors = ("blue", "red") if side_colors else None
    else:
        if len(side_colors) != 2 or not all(is_color_like(c) for c in side_colors):
            raise ValueError(
                "'sideColors' must be a character vector of recognized colors."
            )
        side_colors = tuple(side_colors)

    def _corr(a, b=None):
        mask_a = ~np.isnan(a)
        if b is None:
            mask = mask_a[:, None] & mask_a[None, :]
            out = np.eye(a.shape[1])
            for i in range(a.shape[1]):
                for j in range(i):
                    m = mask[:, i, j]
                    if m.sum() >= 2:
                        out[i, j] = out[j, i] = np.corrcoef(
                            a[m, i], a[m, j]
                        )[0, 1]
            return out
        mask_b = ~np.isnan(b)
        out = np.empty((a.shape[1], b.shape[1]))
        for i in range(a.shape[1]):
            for j in range(b.shape[1]):
                m = mask_a[:, i] & mask_b[:, j]
                if m.sum() >= 2 and np.std(a[m, i]) > 0 and np.std(b[m, j]) > 0:
                    out[i, j] = np.corrcoef(a[m, i], b[m, j])[0, 1]
                else:
                    out[i, j] = np.nan
        return out

    if type == "combine":
        combined = np.hstack([X_values, Y_values])
        matcor = _corr(combined)
        # R reverses rows: matcor[(p+q):1, ]. imshow draws row 0 at the top,
        # so reversing here yields the same diagonal orientation as R.
        matcor = matcor[::-1, :]
        labels = x_labels + y_labels
        row_colors = None
        col_colors = None
        if side_colors is not None:
            row_colors = [side_colors[1]] * q + [side_colors[0]] * p
            row_colors = row_colors[::-1]
            col_colors = [side_colors[0]] * p + [side_colors[1]] * q
        fig, _ = _plot_matrix_heatmap(
            matcor,
            labels,
            labels,
            row_colors=row_colors,
            col_colors=col_colors,
            title="[X,Y] correlation matrix" if title else None,
            cmap=cmap,
            figsize=figsize,
        )
        logger.info("imgCor combine plot created.")
        return fig

    xcor = _corr(X_values)[::-1, :]
    ycor = _corr(Y_values)[::-1, :]
    xycor = _corr(X_values, Y_values)[::-1, :]
    figs = []
    for matrix, row_labels, col_labels, plot_title in (
        (xcor, x_labels, x_labels, "X correlation matrix"),
        (ycor, y_labels, y_labels, "Y correlation matrix"),
        (xycor, x_labels, y_labels, "XY correlation matrix"),
    ):
        fig, _ = _plot_matrix_heatmap(
            matrix,
            row_labels,
            col_labels,
            title=plot_title if title else None,
            cmap=cmap,
            figsize=figsize,
        )
        figs.append(fig)
    logger.info("imgCor separate plots created.")
    return figs
