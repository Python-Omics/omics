# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Sample plots, the equivalent of ``mixOmics::plotIndiv``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._ellipse import ellipse_coordinates
from ._plot_common import (
    PlotResult,
    as_frame,
    block_data,
    block_names,
    block_variates,
    class_labels,
    feature_names,
    ind_matrix,
    is_block_model,
    mixo_colors,
    sample_names,
)

REP_SPACES = ("multi", "X-variate", "Y-variate", "XY-variate")


def _average_variates(model, weighted: bool) -> np.ndarray:
    """Return the average of the variates of the blocks of a model.

    The average of the blocks is the mean of their variates; the weighted
    average weighs every block with the correlation of the block with the
    response, as the internal routine of mixOmics does.
    """
    response = getattr(model, "response_name", None)
    names = [
        name
        for name in model.variates
        if name != response and not str(name).endswith("average")
    ]
    ncomp = min(int(model.ncomp[name]) for name in names)
    values = np.zeros((model.variates[names[0]].shape[0], ncomp), dtype=float)
    if weighted:
        weights = np.asarray(model.weights.to_numpy(), dtype=float)
        blocks = list(model.weights.index)
        totals = np.zeros(ncomp, dtype=float)
        for name in names:
            position = blocks.index(name)
            component_weights = weights[position, :ncomp]
            values += (
                np.asarray(model.variates[name].to_numpy(), dtype=float)[:, :ncomp]
                * component_weights
            )
            totals += component_weights
        with np.errstate(invalid="ignore", divide="ignore"):
            values = np.where(totals != 0, values / totals, values)
        return values
    for name in names:
        values += np.asarray(model.variates[name].to_numpy(), dtype=float)[:, :ncomp]
    return values / len(names)


def _panel_blocks(rep_space: str, blocks: list[str]) -> list[tuple[str, str]]:
    """Return the block drawn on every panel of the representation."""
    if rep_space == "multi":
        return [(block, block) for block in blocks]
    if rep_space == "X-variate":
        return [("X-variate", "X")]
    if rep_space == "Y-variate":
        return [("Y-variate", "Y")]
    if rep_space == "XY-variate":
        return [("XY-variate", "XY")]
    raise ValueError(
        "'rep_space' must be one of "
        + ", ".join(repr(value) for value in REP_SPACES)
    )


def _panel_coordinates(
    model, panel: str, block: str, comp: tuple[int, int]
) -> pd.DataFrame:
    """Return the coordinates of the samples of one panel.

    Every panel draws the variates of one block: the x axis holds the first
    component and the y axis the second one.  The ``XY-variate`` panel draws
    the average of the variates of the two blocks, as the internal routine of
    mixOmics does.  The ``average`` and the ``weighted.average`` panels of the
    block models draw the average of the variates of every block.
    """
    names = sample_names(model)
    if block in ("average", "weighted.average"):
        variates = _average_variates(model, weighted=block == "weighted.average")
        x_values = variates[:, comp[0] - 1]
        y_values = variates[:, comp[1] - 1]
    elif block == "XY":
        x_variates = block_variates(model, "X")
        if "Y" in block_names(model):
            # The ``XY-variate`` panel averages the variates of the two blocks.
            y_variates = block_variates(model, "Y")
            x_values = (x_variates[:, comp[0] - 1] + y_variates[:, comp[0] - 1]) / 2.0
            y_values = (x_variates[:, comp[1] - 1] + y_variates[:, comp[1] - 1]) / 2.0
        else:
            # The single-block models (PCA) always draw their variates.
            x_values = x_variates[:, comp[0] - 1]
            y_values = x_variates[:, comp[1] - 1]
    else:
        variates = block_variates(model, block)
        x_values = variates[:, comp[0] - 1]
        y_values = variates[:, comp[1] - 1]
    return as_frame(
        np.column_stack((x_values, y_values)), index=names, columns=["x", "y"]
    )


def _group_labels(model, group) -> tuple[pd.Series, list[str]]:
    """Return the group of every sample and the levels of the group."""
    if group is None:
        labels = getattr(model, "classes", None)
        if labels is None:
            # mixOmics puts every sample in a single "No group" level when no
            # group is given.
            names = sample_names(model)
            return (
                pd.Series(["No group"] * len(names), index=names, dtype=object),
                ["No group"],
            )
        values = [str(value) for value in np.asarray(labels).ravel()]
        return (
            pd.Series(values, index=sample_names(model), dtype=object),
            class_labels(model),
        )
    if isinstance(group, pd.Series):
        values = group.astype(str).to_numpy()
        index = group.index
    else:
        values = np.asarray([str(value) for value in group], dtype=object)
        index = sample_names(model)
    labels = pd.Series(values, index=index, dtype=object)
    if isinstance(group, pd.Series) and isinstance(group.dtype, pd.CategoricalDtype):
        levels = [str(value) for value in group.cat.categories]
    else:
        levels = list(pd.unique(labels))
    return labels, levels


def plot_indiv(
    model,
    group=None,
    comp: tuple[int, int] = (1, 2),
    rep_space: str | None = None,
    blocks=None,
    ind_names: bool = False,
    ellipse: bool = False,
    ellipse_level: float = 0.95,
    star: bool = False,
    centroid: bool = False,
    background_predict=None,
    background=None,
    legend: bool = True,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    colors=None,
    ax=None,
    figsize: tuple[float, float] = (8.0, 6.0),
    scatter_kws: dict | None = None,
) -> PlotResult:
    """Plot the samples of a model, as ``mixOmics::plotIndiv`` does.

    Parameters
    ----------
    model : object
        A fitted PCA, PLS, sPLS, PLS-DA, sPLS-DA, RCC or block model.
    group : array-like, optional
        The group of every sample. The classes of a discriminant model are
        used when it is not given.
    comp : tuple of int, default=(1, 2)
        The components drawn on the x and the y axis.
    rep_space : str, optional
        The space of the representation. "multi" draws one panel per block,
        "X-variate" and "Y-variate" draw the variates of one block and
        "XY-variate" draws the variates of the two blocks on the same panel.
        The default is the one of mixOmics: "X-variate" for a discriminant
        model and "multi" for the other ones.
    blocks : sequence of str, optional
        The blocks drawn, for the block models; every block of the model is
        drawn by default.  The names ``"average"`` and ``"weighted.average"``
        draw the average of the variates of the blocks.
    ind_names : bool, default=False
        Whether the names of the samples are drawn.
    ellipse : bool, default=False
        Whether a confidence ellipse is drawn for every group.
    ellipse_level : float, default=0.95
        The confidence level of the ellipses.
    star : bool, default=False
        Whether a star is drawn, that is the samples joined to their centroid.
    centroid : bool, default=False
        Whether the centroid of every group is drawn.
    background_predict : array-like, optional
        The class predicted for every sample, drawn in the background of the
        panel.
    background : BackgroundPredict, optional
        The predicted background of a discriminant model, as the one of
        ``background_predict``. The regions are drawn on the panel of the
        predictors, with the colour of their class and an opacity of ``0.1``.
    legend : bool, default=True
        Whether the legend is drawn.
    title : str, optional
        The title of the plot.
    x_label : str, optional
        The label of the x axis.
    y_label : str, optional
        The label of the y axis.
    colors : sequence of str, optional
        The colours of the groups. The palette of mixOmics is used by default.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(8.0, 6.0)
        The size of the figure of every panel.
    scatter_kws : dict, optional
        Extra keyword arguments of ``matplotlib.axes.Axes.scatter``.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt

    comp = (int(comp[0]), int(comp[1]))
    block_model = is_block_model(model)
    if rep_space is None:
        # The default of mixOmics draws the predictors of a discriminant model
        # and every block of the other models.
        if block_model:
            rep_space = "multi"
        else:
            rep_space = "X-variate" if getattr(model, "is_da", False) else "multi"
    labels, levels = _group_labels(model, group)
    palette = mixo_colors(max(len(levels), 1), colors)
    color_of = {level: palette[index] for index, level in enumerate(levels)}
    sample_colors = [color_of.get(value, palette[0]) for value in labels.to_numpy()]

    available = block_names(model)
    if block_model:
        if blocks is None:
            panels = [(name, name) for name in available]
        else:
            selected = [str(block) for block in blocks]
            unknown = [
                block
                for block in selected
                if block not in available
                and block not in ("average", "weighted.average")
            ]
            if unknown:
                raise ValueError(
                    f"Block(s) not found: {', '.join(unknown)}. Blocks must be a "
                    f"selection of: {', '.join(available)}, average, or "
                    "weighted.average"
                )
            panels = [(block, block) for block in selected]
    else:
        panels = _panel_blocks(rep_space, available)
    coordinates = {
        panel: _panel_coordinates(model, panel, block, comp)
        for panel, block in panels
    }

    ellipse_data = {}
    centroid_data = {}
    if ellipse or star or centroid:
        indicator = ind_matrix(model)
        for panel, _ in panels:
            frame = coordinates[panel]
            points = frame.to_numpy()
            if indicator is None:
                for level in levels:
                    mask = (labels.to_numpy() == level)
                    if int(mask.sum()) < 2:
                        continue
                    centroid_data.setdefault(panel, {})[level] = points[mask].mean(axis=0)
                    if ellipse:
                        ellipse_data.setdefault(panel, {})[level] = ellipse_coordinates(
                            points[mask, 0], points[mask, 1], level=ellipse_level
                        )
                continue
            for index in range(indicator.shape[1]):
                level = (
                    class_labels(model)[index]
                    if class_labels(model)
                    else str(index + 1)
                )
                mask = indicator[:, index] == 1
                if int(mask.sum()) < 2:
                    continue
                centroid_data.setdefault(panel, {})[level] = points[mask].mean(axis=0)
                if ellipse:
                    ellipse_data.setdefault(panel, {})[level] = ellipse_coordinates(
                        points[mask, 0], points[mask, 1], level=ellipse_level
                    )

    background_data = None
    if background_predict is not None:
        values = np.asarray(background_predict).ravel()
        background_data = pd.Series(
            [str(value) for value in values], index=sample_names(model), dtype=object
        )

    if ax is None:
        fig, axes = plt.subplots(
            1, len(panels), figsize=(figsize[0] * len(panels), figsize[1]), squeeze=False
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    for axis, (panel, _) in zip(axes, panels):
        frame = coordinates[panel]
        points = frame.to_numpy()
        if background is not None and panel in ("X", "X-variate"):
            for level, polygon in background.polygons.items():
                axis.fill(
                    polygon["x"].to_numpy(),
                    polygon["y"].to_numpy(),
                    color=color_of.get(level, palette[0]),
                    alpha=0.1,
                    zorder=0,
                )
        if background_data is not None:
            for level in pd.unique(background_data):
                mask = (background_data.to_numpy() == level)
                axis.scatter(
                    points[mask, 0],
                    points[mask, 1],
                    color=mixo_colors(1)[0],
                    alpha=0.15,
                    marker="s",
                    s=120,
                    zorder=0,
                )
        for index, level in enumerate(levels):
            mask = (labels.to_numpy() == level)
            if not mask.any():
                continue
            axis.scatter(
                points[mask, 0],
                points[mask, 1],
                color=palette[index],
                label=str(level),
                **(scatter_kws or {}),
            )
            if ind_names:
                for position in np.flatnonzero(mask):
                    axis.annotate(
                        str(frame.index[position]),
                        (points[position, 0], points[position, 1]),
                        fontsize=8,
                    )
        if panel in ellipse_data:
            for level, ellipse in ellipse_data[panel].items():
                axis.plot(
                    ellipse[:, 0],
                    ellipse[:, 1],
                    color=color_of.get(level, palette[0]),
                    linestyle="--",
                    linewidth=1.0,
                )
        if panel in centroid_data:
            for level, centre in centroid_data[panel].items():
                axis.scatter(
                    centre[0],
                    centre[1],
                    color=color_of.get(level, palette[0]),
                    marker="X",
                    s=90,
                    zorder=5,
                )
        if star and panel in centroid_data:
            for level, centre in centroid_data[panel].items():
                mask = (labels.to_numpy() == level)
                for position in np.flatnonzero(mask):
                    axis.plot(
                        [centre[0], points[position, 0]],
                        [centre[1], points[position, 1]],
                        color=color_of.get(level, palette[0]),
                        linewidth=0.6,
                        alpha=0.8,
                    )
        if x_label is not None:
            axis.set_xlabel(x_label)
        if y_label is not None:
            axis.set_ylabel(y_label)
        axis.set_title(panel)
        if legend and levels:
            axis.legend(title="Groups of samples")

    if title is not None:
        fig.suptitle(title)

    return PlotResult(
        fig=fig,
        ax=axes,
        data={
            "coordinates": coordinates,
            "group": labels,
            "colors": sample_colors,
            "ellipse": ellipse_data,
            "centroid": centroid_data,
            "background": background_data,
            "background_polygons": (
                {} if background is None else dict(background.polygons)
            ),
            "levels": levels,
        },
    )
