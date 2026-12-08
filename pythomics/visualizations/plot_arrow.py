# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Arrows between the blocks of a model.

The module ports ``mixOmics::plotArrow``, which joins the variates of the
two blocks of a model with an arrow for every sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._plot_common import (
    PlotResult,
    block_names,
    block_variates,
    class_labels,
    mixo_colors,
    sample_names,
)


def _scaled_variates(values: np.ndarray) -> np.ndarray:
    """Return the variates scaled to the square of unit, as R does.

    Every axis is scaled to the interval ``[0, 1]`` and moved to the centre
    of the square.
    """
    scaled = np.empty_like(values, dtype=float)
    for column in range(values.shape[1]):
        minimum = values[:, column].min()
        maximum = values[:, column].max()
        scaled[:, column] = (
            (values[:, column] - minimum) / (maximum - minimum) - 0.5
        )
    return scaled


def plot_arrow(
    model,
    comp: tuple[int, int] = (1, 2),
    group=None,
    colors=None,
    ind_names: bool = True,
    ind_names_position: str = "start",
    arrow_offset: float = 0.04,
    point_size: float = 2.0,
    ax=None,
    figsize: tuple[float, float] = (8.0, 6.0),
    title: str | None = None,
) -> PlotResult:
    """Draw the arrows between the two blocks of a model.

    Port of ``mixOmics::plotArrow``. Every sample is drawn twice, once in
    the space of the variates of the predictors and once in the space of the
    variates of the outcome, and the two points are joined with an arrow.

    Parameters
    ----------
    model : object
        A fitted PLS, sPLS or RCC model.
    comp : tuple of int, default=(1, 2)
        The components drawn on the x and the y axis.
    group : array-like, optional
        The group of every sample; every sample belongs to the same group
        when it is not given.
    colors : sequence of str, optional
        The colours of the groups.
    ind_names : bool, default=True
        Whether the names of the samples are drawn.
    ind_names_position : {"start", "end"}, default="start"
        Whether the names are drawn next to the predictors or next to the
        outcome.
    arrow_offset : float, default=0.04
        The relative length that is removed from both ends of the arrow.
    point_size : float, default=2.0
        The size of the points.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(8.0, 6.0)
        The size of the figure.
    title : str, optional
        The title of the plot.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt

    blocks = block_names(model)
    if "Y" not in blocks:
        raise ValueError("the arrows need a model with two blocks")
    if getattr(model, "is_da", False):
        raise ValueError(
            "'plot_arrow' is not implemented for the discriminant models"
        )
    if ind_names_position not in ("start", "end"):
        raise ValueError("'ind_names_position' must be either 'start' or 'end'")

    columns = [int(comp[0]) - 1, int(comp[1]) - 1]
    frames = {}
    for block in ("X", "Y"):
        values = np.asarray(block_variates(model, block), dtype=float)
        frames[block] = _scaled_variates(values[:, columns])

    names = sample_names(model)
    if group is None:
        labels = np.array(["1"] * len(names), dtype=object)
        levels = ["1"]
    else:
        labels = np.array([str(value) for value in group], dtype=object)
        levels = list(pd.unique(labels))
    palette = mixo_colors(max(len(levels), 1), colors)
    color_of = {level: palette[index] for index, level in enumerate(levels)}
    sample_colors = [color_of.get(value, palette[0]) for value in labels]

    frame = pd.DataFrame(
        {
            "sample": names,
            "x_X": frames["X"][:, 0],
            "y_X": frames["X"][:, 1],
            "x_Y": frames["Y"][:, 0],
            "y_Y": frames["Y"][:, 1],
            "group": labels,
            "color": sample_colors,
        }
    )
    offset = float(arrow_offset) * float(point_size) / 2.0
    frame["start_x"] = frame["x_X"] + (frame["x_Y"] - frame["x_X"]) * offset
    frame["start_y"] = frame["y_X"] + (frame["y_Y"] - frame["y_X"]) * offset
    frame["end_x"] = frame["x_Y"] - (frame["x_Y"] - frame["x_X"]) * offset
    frame["end_y"] = frame["y_Y"] - (frame["y_Y"] - frame["y_X"]) * offset

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize)
    else:
        axis = ax
        fig = axis.figure

    axis.scatter(frame["x_X"], frame["y_X"], c=frame["color"], s=point_size * 60)
    axis.scatter(frame["x_Y"], frame["y_Y"], c=frame["color"], s=point_size * 60,
                 marker="^")
    for row in frame.itertuples(index=False):
        axis.annotate(
            "",
            xy=(row.end_x, row.end_y),
            xytext=(row.start_x, row.start_y),
            arrowprops={"arrowstyle": "->", "color": row.color, "alpha": 0.6},
        )
    if ind_names:
        if ind_names_position == "start":
            positions_x = frame["x_X"]
            positions_y = frame["y_X"]
        else:
            positions_x = frame["x_Y"]
            positions_y = frame["y_Y"]
        for position, name in enumerate(frame["sample"]):
            axis.annotate(
                str(name),
                (positions_x.iloc[position], positions_y.iloc[position]),
                fontsize=8,
                xytext=(2, 2),
                textcoords="offset points",
            )
    axis.set_xlabel(f"Dimension {int(comp[0])}")
    axis.set_ylabel(f"Dimension {int(comp[1])}")
    axis.set_xticks([])
    axis.set_yticks([])
    if title is not None:
        axis.set_title(title)

    return PlotResult(
        fig=fig,
        ax=axis,
        data={
            "arrows": frame,
            "groups": levels,
            "colors": sample_colors,
            "levels": levels,
            "class_labels": class_labels(model),
        },
    )
