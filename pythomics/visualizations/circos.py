# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Circular plots of the blocks of a model, the equivalent of ``circosPlot``.

The module ports ``mixOmics::circosPlot``: the similarity matrix, the links
above the cut-off, the order of the variables and the expression profiles of
the variables are the ones of R.

The drawing uses ``matplotlib`` in Cartesian coordinates and not ``pycirclize``
in polar coordinates, because the layout of R is a square whose elements are
placed at given distances from its centre: the links end at 260 units, the
ring of the blocks is at 285 units, the track of the expression is between 328
and 382 units and the names of the blocks are at 400 units, on a square of 800
units.  The polar coordinates of ``pycirclize`` cannot place the legends of
R, which are the four corners of the square, nor the track of the expression
between the ring and the names of the blocks.  The user units of R are kept:
the square of the figure holds 800 units, and the widths of the bands, which
R gives in points, are converted with the size of the figure.
"""

from __future__ import annotations

import logging
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ._palette import _ramp_palette, _rgb_to_hex, adjust_color, brewer_paired
from ._plot_common import (
    PlotResult,
    block_data,
    block_loadings,
    block_names,
    block_variates,
    class_labels,
    feature_names,
    ind_matrix,
    is_block_model,
    mixo_colors,
)

logger = logging.getLogger(__name__)

#: The colours of the links: the positive and the negative correlations.
LINK_COLORS = ("#CE671C", "#343434")

#: The base font size of mixOmics, in points, on its 800 pixels wide device.
TEXT_FONT_BASE = 12.0

#: The base font size of the names of the variables, in points.  The default
#: of mixOmics, 0.25, gives 3 points with the base of 12 points, which is not
#: readable; the base of 48 points gives the names of the variables the size
#: of the names of the blocks.
VARIABLE_FONT_BASE = 48.0

#: The size of the square of the figure of mixOmics, in its user units.
FIGURE_SIZE = 800.0

#: The centre of the circle of mixOmics, in its user units.
CENTRE = FIGURE_SIZE / 2.0

#: The width of the track of the expression of mixOmics, in points.
LINE_PLOT_WIDTH = 90.0

#: The gap between the blocks of mixOmics, in degrees.
BLOCK_GAP = 2.0


def _font_size(
    size: float, figsize: tuple[float, float], base: float = TEXT_FONT_BASE
) -> float:
    """Return the size of a text in points, from the ``cex`` of mixOmics.

    mixOmics draws its labels with ``cex``, a multiplier of the 12 points
    base font of its 800 pixels wide device.  The size is scaled with the
    size of the figure, so that the labels keep their relative size.
    """
    return float(size) * float(base) * (float(figsize[0]) / 8.0)


def _pairwise_correlation(data: np.ndarray, variates: np.ndarray) -> np.ndarray:
    """Return the correlations of the variables with the components.

    The correlations use the complete observations of every pair of columns,
    as ``cor(..., use = "pairwise")`` does.
    """
    values = np.asarray(data, dtype=float)
    scores = np.asarray(variates, dtype=float)
    correlations = np.full((values.shape[1], scores.shape[1]), np.nan)
    for column in range(values.shape[1]):
        for component in range(scores.shape[1]):
            keep = np.isfinite(values[:, column]) & np.isfinite(scores[:, component])
            if int(np.sum(keep)) < 2:
                continue
            left = values[keep, column]
            right = scores[keep, component]
            left = left - left.mean()
            right = right - right.mean()
            denominator = np.sqrt(np.sum(left ** 2) * np.sum(right ** 2))
            if denominator > 0:
                correlations[column, component] = float(left @ right / denominator)
    return correlations


def _sim_names(variables: list[str]) -> list[str]:
    """Return the names of the similarity matrix, as mixOmics does.

    ``circosPlot`` removes the name of the block from the names of the
    variables of the matrix that it returns, and it keeps the names of the
    blocks when two variables of two blocks have the same name.
    """
    names = [re.sub(r"_\w+$", "", value) for value in variables]
    if len(set(names)) != len(names):
        return list(variables)
    return names


def _var_names_message(counts: list[int]) -> str:
    """Return the message of mixOmics for an invalid list of variable names.

    The message is the one of ``stop.message`` of mixOmics: it gives the
    number of blocks and the number of variables of every block.
    """
    if len(counts) == 1:
        lengths = str(counts[0])
    else:
        lengths = (
            ", ".join(str(value) for value in counts[:-1])
            + " and "
            + str(counts[-1])
        )
    return (
        f"var.names must be either a vector of length {len(counts)} or a list of "
        f"{len(counts)} vector components of length {lengths} respectively."
    )


def _resolve_var_names(model, blocks: list[str], var_names) -> dict:
    """Return the names that are drawn for the variables of every block.

    The names of the variables are the ones of the model, and the argument
    ``var_names`` replaces them, as the argument ``var.names`` of
    ``mixOmics::circosPlot`` does.  Every block needs a name for each of its
    variables, and the message of mixOmics is raised when it does not.
    """
    counts = [int(block_loadings(model, name).shape[0]) for name in blocks]
    if var_names is None:
        return {name: list(feature_names(model, name)) for name in blocks}
    if isinstance(var_names, dict):
        given = [var_names.get(name) for name in blocks]
    elif isinstance(var_names, (list, tuple)):
        given = list(var_names)
        if len(given) != len(blocks):
            raise ValueError(_var_names_message(counts))
    else:
        raise ValueError(_var_names_message(counts))
    if any(values is None for values in given):
        raise ValueError(_var_names_message(counts))
    resolved = {}
    for name, values in zip(blocks, given):
        values = [str(value) for value in values]
        if len(values) != counts[blocks.index(name)]:
            raise ValueError(_var_names_message(counts))
        resolved[name] = values
    return resolved


def _expression_order(
    profiles: dict, levels: list[str], blocks: list[str]
) -> dict:
    """Return the order of the variables of every block, as mixOmics does.

    ``circosPlot`` sorts every pair of a class and of a variable by the mean
    of the expression of the variable in the class, and it keeps, for every
    block, the order of the first appearance of its variables in that
    sorted table.  The sort is stable: two pairs with the same mean keep the
    order of the table of mixOmics, which is the order of the levels of the
    classes and then the order of the names of the variables.
    """
    order = {name: [] for name in blocks}
    rows = []
    for index, level in enumerate(levels):
        for name in blocks:
            names = profiles[name]["names"]
            means = profiles[name]["mean"][level]
            for variable, mean in sorted(zip(names, means)):
                rows.append((float(mean), index, variable, name))
    rows.sort(key=lambda row: row[0])
    seen = {name: set() for name in blocks}
    for _, _, variable, name in rows:
        if variable in seen[name]:
            continue
        seen[name].add(variable)
        order[name].append(variable)
    return order


def _band_layout(blocks: list[str], order: dict, gap: float = 2.0) -> dict:
    """Return the angles of the bands of every block, as mixOmics does.

    The blocks are placed clockwise from the top of the circle, in the order
    of the blocks of the model, and they are separated by a gap of ``gap``
    degrees.  The rest of the circle is shared equally between the variables
    of all the blocks.
    """
    sizes = [len(order[name]) for name in blocks]
    total = sum(sizes)
    per_unit = (360.0 - gap * len(blocks)) / total if total else 0.0
    blocks_out = []
    bands = []
    position = 0
    for index, name in enumerate(blocks):
        start = 270.0 + per_unit * position + gap * index
        blocks_out.append(
            {"name": name, "start": start, "end": start + per_unit * sizes[index]}
        )
        for offset, variable in enumerate(order[name]):
            band_start = start + per_unit * offset
            band_end = start + per_unit * (offset + 1)
            bands.append(
                {
                    "block": name,
                    "name": variable,
                    "index": offset,
                    "angle_start": band_start,
                    "angle_end": band_end,
                    "angle_mid": (band_start + band_end) / 2.0,
                }
            )
        position += sizes[index]
    return {"blocks": blocks_out, "bands": bands, "gap": float(gap)}


def _polar(angle, radius, centre):
    """Return the coordinates of the points of a circle.

    The angles of mixOmics increase clockwise, as the angles of a clock: the
    angle 270 is the top of the circle and the angle 0 its right side.
    """
    rad = np.radians(np.asarray(angle, dtype=float))
    return centre + radius * np.cos(rad), centre - radius * np.sin(rad)


def _block_shades(color_blocks, blocks: list[str]) -> dict:
    """Return the two shades of every block, as ``genChr`` does.

    The first band of a block uses the dark shade and the second one the
    clear shade, and the shades of a block are the same colour with two
    transparencies.
    """
    if color_blocks is None:
        palette = brewer_paired(12)
        if len(blocks) > 6:
            palette = _rgb_to_hex(_ramp_palette(palette, 2 * len(blocks)))
        shades = {}
        for index, name in enumerate(blocks):
            dark = palette[2 * index + 1]
            clear = palette[2 * index]
            shades[name] = (dark, clear)
        return shades
    if len(color_blocks) != len(blocks):
        raise ValueError(f"'color_blocks' must be of length {len(blocks)}")
    shades = {}
    for name, color in zip(blocks, color_blocks):
        shades[name] = (adjust_color(str(color), 0.5), str(color))
    return shades


def _text_width(text: str, fontsize: float) -> float:
    """Return the width of a text in points.

    The width is measured with the font of ``matplotlib``, so that the size
    of the names of the variables can be reduced when they would reach the
    track of the expression.
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    path = TextPath((0, 0), text, prop=FontProperties(size=fontsize))
    return float(path.get_extents().width)


def _label_rotation(angle: float) -> tuple[float, bool]:
    """Return the rotation of a label and whether it is on the right side.

    The labels of the variables follow the radius of the circle: they read
    outwards on the right side of the circle and inwards on the left side, so
    that they are never upside down.
    """
    direction = (360.0 - angle) % 360.0
    right = direction <= 90.0 or direction > 270.0
    rotation = (-angle) % 360.0 if right else (-angle + 180.0) % 360.0
    return rotation, right


def _tangent_rotation(angle: float) -> float:
    """Return the rotation of a label that follows the circle.

    The label is flipped when it would be upside down.
    """
    rotation = (-angle + 90.0) % 360.0
    if 90.0 < rotation < 270.0:
        rotation -= 180.0
    return rotation


def circos_data(
    model,
    comp: tuple[int, int] = (1, 2),
    cutoff: float = 0.5,
    blocks=None,
    show_intra_links: bool = False,
    var_names=None,
) -> dict:
    """Return the data of the circular plot of a block model.

    The similarity matrix, the links above the cut-off and the expression
    profiles of the variables are the ones of ``mixOmics::circosPlot``.

    The name of a variable is unique in the similarity matrix, because the
    name of its block is appended to it, as ``circosPlot`` does.  The text
    that is drawn is the name of the variable, without the suffix; the key
    ``"labels"`` holds it, and the key ``"variables"`` holds the unique
    identifiers.

    Parameters
    ----------
    model : BlockResult
        A fitted block model.
    comp : tuple of int, default=(1, 2)
        The components of the plot.
    cutoff : float, default=0.5
        The links whose absolute similarity is below this value are not drawn.
    blocks : sequence of str, optional
        The blocks drawn; every block of the model is drawn by default.
    show_intra_links : bool, default=False
        Whether the links between the variables of one block are drawn.
    var_names : dict or sequence, optional
        The names that are drawn for the variables of every block, as the
        argument ``var.names`` of ``circosPlot``.  Every block needs a name
        for each of its variables, as in R.

    Returns
    -------
    dict
        The similarity matrix, the links, the expression profiles and the
        blocks of the variables.

    Raises
    ------
    ValueError
        If the model is not a block model, if the blocks are not known, or if
        ``var_names`` does not give a name to every variable of every block,
        with the message of mixOmics.
    """
    if not is_block_model(model):
        raise ValueError("the circular plot needs a block model")
    comp = (int(comp[0]), int(comp[1]))
    available = [
        name
        for name in block_names(model)
        if int(model.ncomp[name]) > 1
    ]
    if blocks is None:
        blocks = available
    else:
        blocks = [str(block) for block in blocks]
        unknown = [block for block in blocks if block not in available]
        if unknown:
            raise ValueError(
                "One element of 'blocks' does not match with the names of the blocks"
            )
    if len(blocks) < 2:
        raise ValueError(
            "This function is only available when there are more than 3 blocks "
            "(2 in object$X + an outcome object$Y)"
        )

    # The names that are drawn for the variables of every block.
    labels = _resolve_var_names(model, blocks, var_names)

    # The names of the variables are made unique with the name of their
    # block, as mixOmics does.
    correlations = {}
    names = {}
    for name in blocks:
        data = block_data(model, name)
        loadings = np.asarray(block_loadings(model, name), dtype=float)
        columns = [comp[0] - 1, comp[1] - 1]
        keep = np.abs(loadings[:, columns]).sum(axis=1) > 0
        if not keep.any():
            keep = np.ones(loadings.shape[0], dtype=bool)
        variates = np.asarray(block_variates(model, name), dtype=float)
        correlations[name] = _pairwise_correlation(
            data[:, keep], variates[:, columns]
        )
        original = feature_names(model, name)
        names[name] = [
            f"{value}_{name}" for value, selected in zip(original, keep) if selected
        ]
        labels[name] = [
            value for value, selected in zip(labels[name], keep) if selected
        ]

    # The similarity matrix of every pair of blocks, merged in one square
    # matrix, as mixOmics does.
    blocks_order = list(blocks)
    sizes = [correlations[name].shape[0] for name in blocks_order]
    matrix = np.zeros((sum(sizes), sum(sizes)), dtype=float)
    rows = np.cumsum([0] + sizes)
    for i, first in enumerate(blocks_order):
        for j, second in enumerate(blocks_order):
            block = correlations[first] @ correlations[second].T
            matrix[
                rows[i] : rows[i + 1], rows[j] : rows[j + 1]
            ] = block
    variables = []
    block_of = []
    for name in blocks_order:
        variables.extend(names[name])
        block_of.extend([name] * len(names[name]))
    frame = pd.DataFrame(matrix, index=variables, columns=variables)

    # The links above the cut-off; the pairs are listed by the columns of the
    # matrix, as the ``melt`` function of R does.  The links between the
    # variables of one block are kept, as in R; they are only hidden by the
    # drawing.
    links = []
    for j in range(len(variables)):
        for i in range(len(variables)):
            if i == j:
                continue
            value = float(matrix[i, j])
            if abs(value) < float(cutoff):
                continue
            links.append(
                {
                    "feat1": variables[i],
                    "feat2": variables[j],
                    "value": value,
                    "chr1": block_of[i],
                    "chr2": block_of[j],
                }
            )
    links_frame = pd.DataFrame(
        links, columns=["feat1", "feat2", "value", "chr1", "chr2"]
    )

    # The mean and the deviation of the expression of every variable in every
    # class.  ``circosPlot`` draws the scaled data of the model, because the
    # blocks of a fitted model are scaled.
    indicator = ind_matrix(model)
    levels = class_labels(model)
    scaled = getattr(model, "scaled", {}) or {}
    profiles = {}
    drawn = {}
    if indicator is not None:
        for name in blocks_order:
            loadings = np.asarray(block_loadings(model, name), dtype=float)
            columns = [comp[0] - 1, comp[1] - 1]
            keep = np.abs(loadings[:, columns]).sum(axis=1) > 0
            means = {}
            deviations = {}
            for index, level in enumerate(levels):
                mask = indicator[:, index] == 1
                values = block_data(model, name)[:, keep]
                means[level] = np.nanmean(values[mask], axis=0)
                deviations[level] = np.nanstd(values[mask], axis=0, ddof=1)
            profiles[name] = {
                "names": names[name],
                "mean": means,
                "sd": deviations,
            }
            values = scaled.get(name)
            if values is None:
                values = block_data(model, name)[:, keep]
            else:
                values = np.asarray(values, dtype=float)[:, keep]
            drawn[name] = {
                "names": names[name],
                "mean": {
                    level: np.nanmean(values[indicator[:, index] == 1], axis=0)
                    for index, level in enumerate(levels)
                },
            }

    # The order of the variables of every block, and the means of the classes
    # in that order, as the bands of mixOmics do.
    order = {name: list(names[name]) for name in blocks_order}
    band_profiles = {}
    if drawn:
        order = _expression_order(drawn, levels, blocks_order)
        for name in blocks_order:
            positions = {
                variable: index for index, variable in enumerate(drawn[name]["names"])
            }
            band_profiles[name] = {
                level: [
                    float(drawn[name]["mean"][level][positions[variable]])
                    for variable in order[name]
                ]
                for level in levels
            }
    layout = _band_layout(blocks_order, order)
    positions = {
        name: {variable: index for index, variable in enumerate(names[name])}
        for name in blocks_order
    }
    band_labels = {
        name: [labels[name][positions[name][variable]] for variable in order[name]]
        for name in blocks_order
    }

    return {
        "M": frame,
        "links": links_frame,
        "blocks": blocks_order,
        "variables": variables,
        "sim_names": _sim_names(variables),
        "block_of": block_of,
        "labels": {name: labels[name] for name in blocks_order},
        "profiles": profiles,
        "order": order,
        "band_labels": band_labels,
        "band_profiles": band_profiles,
        "layout": layout,
        "cutoff": float(cutoff),
        "comp": comp,
        "levels": levels,
    }

def plot_circos(
    model,
    cutoff: float = 0.5,
    comp: tuple[int, int] = (1, 2),
    blocks=None,
    color_blocks=None,
    color_y=None,
    color_cor=LINK_COLORS,
    show_intra_links: bool = False,
    line: bool = False,
    var_names=None,
    legend: bool = True,
    legend_title: str = "Expression",
    ncol_legend: int = 1,
    size_legend: float = 0.8,
    size_variables: float = 0.25,
    size_labels: float = 1.0,
    var_adj: float = -0.33,
    block_labels_adj: float = 0.0,
    link_width: tuple[float, float] = (1.0, 1.0),
    segment_width: float = 25.0,
    title: str | None = None,
    ax=None,
    figsize: tuple[float, float] = (10.0, 10.0),
) -> PlotResult:
    """Draw the circular plot of the blocks of a model.

    Port of ``mixOmics::circosPlot``.  The similarity matrix, the links, the
    order of the variables, the expression profiles and the layout of the
    figure are the ones of R.

    The figure is a square of 800 units, as the one of R: the links end at
    260 units from its centre, the ring of the blocks is at 285 units, the
    track of the expression is between 328 and 382 units and the names of the
    blocks are at 400 units.  The widths of the bands, which R gives in
    points, are converted with the size of the figure.

    Parameters
    ----------
    model : BlockResult
        A fitted block model.
    cutoff : float, default=0.5
        The links whose absolute similarity is below this value are not drawn.
    comp : tuple of int, default=(1, 2)
        The components of the plot.
    blocks : sequence of str, optional
        The blocks drawn; every block of the model is drawn by default.
    color_blocks : sequence of str, optional
        The colours of the blocks; every block needs one colour, as the
        argument ``color.blocks`` of ``circosPlot``.
    color_y : sequence of str, optional
        The colours of the classes; one colour per class, as the argument
        ``color.Y`` of ``circosPlot``.
    color_cor : sequence of str, default=("#CE671C", "#343434")
        The colours of the positive and of the negative correlations.
    show_intra_links : bool, default=False
        Whether the links between the variables of one block are drawn.
    line : bool, default=False
        Whether the mean expression of the variables is drawn.  The default
        is the one of R.
    var_names : dict, optional
        The names that are drawn for the variables of every block, as the
        argument ``var.names`` of ``circosPlot``.  Every block needs a name
        for each of its variables, as in R.
    legend : bool, default=True
        Whether the legend is drawn.
    legend_title : str, default="Expression"
        The title of the legend of the classes.
    ncol_legend : int, default=1
        The number of columns of the legend of the classes.
    size_legend : float, default=0.8
        The size of the legend.
    size_variables : float, default=0.25
        The size of the names of the variables.
    size_labels : float, default=1.0
        The size of the names of the blocks.
    var_adj : float, default=-0.33
        The radial adjustment of the names of the variables, in units of the
        width of the band of the block.
    block_labels_adj : float, default=0.0
        The radial adjustment of the names of the blocks.
    link_width : tuple of float, default=(1.0, 1.0)
        The range of the widths of the links, in points, as the argument
        ``linkWidth`` of ``circosPlot``.
    segment_width : float, default=25.0
        The width of the bands of the blocks, in points.
    title : str, optional
        The title of the plot.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(10.0, 10.0)
        The size of the figure.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    if isinstance(comp, int):
        comp = (1, comp)
    data = circos_data(
        model, comp=comp, cutoff=cutoff, blocks=blocks,
        show_intra_links=show_intra_links, var_names=var_names,
    )
    blocks_order = data["blocks"]
    levels = data["levels"]
    shades = _block_shades(color_blocks, blocks_order)
    if color_y is None:
        color_y = mixo_colors(len(levels))
    elif len(color_y) != len(levels):
        raise ValueError(f"'color_y' must be of length {len(levels)}")

    # The geometry of the figure of mixOmics, in its user units.
    segment_width = float(segment_width)
    circle_r = CENTRE - segment_width - LINE_PLOT_WIDTH
    links_r = circle_r - segment_width
    line_plot_r = circle_r + segment_width
    track_low = line_plot_r + LINE_PLOT_WIDTH / 5.0
    track_high = line_plot_r + LINE_PLOT_WIDTH - LINE_PLOT_WIDTH / 5.0
    points_per_unit = 72.0 * float(figsize[0]) / FIGURE_SIZE

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize)
        fig.subplots_adjust(left=0.03, right=0.97, bottom=0.03, top=0.97)
    else:
        axis = ax
        fig = axis.figure
    axis.set_xlim(0.0, FIGURE_SIZE)
    axis.set_ylim(0.0, FIGURE_SIZE)
    axis.set_aspect("equal")
    axis.axis("off")

    layout = data["layout"]

    # The bands of the blocks: the first band of a block is dark and the
    # second one is clear, as ``genChr`` does.
    band_color = {}
    counters = {name: 0 for name in blocks_order}
    for band in layout["bands"]:
        dark, clear = shades[band["block"]]
        band_color[band["name"]] = dark if counters[band["block"]] % 2 == 0 else clear
        counters[band["block"]] += 1
    for band in layout["bands"]:
        span = abs(band["angle_end"] - band["angle_start"])
        angles = np.linspace(
            band["angle_end"], band["angle_start"], max(2, int(np.ceil(5 * span)))
        )
        x, y = _polar(angles, circle_r, CENTRE)
        axis.plot(
            x,
            y,
            color=band_color[band["name"]],
            linewidth=segment_width,
            solid_capstyle="butt",
            zorder=1,
        )

    # The links: a cubic Bezier curve whose control points are the centre of
    # the circle, as ``.circos_draw_links`` does.
    angles_of = {band["name"]: band["angle_mid"] for band in layout["bands"]}
    widths = sorted(float(value) for value in link_width)
    if len(widths) == 1:
        widths = widths * 2
    if len(widths) != 2:
        raise ValueError(
            "'link_width' must be a numeric of length 2 (or 1) specifying the "
            "range of widths used for link lines based on similarity measures."
        )
    values = np.abs(data["links"]["value"].to_numpy()) if len(data["links"]) else None
    weakest = float(values.min()) if values is not None and len(values) else 1.0
    t = np.linspace(0.0, 1.0, 60)
    for link in data["links"].itertuples(index=False):
        if not show_intra_links and link.chr1 == link.chr2:
            continue
        first = _polar(angles_of[link.feat1], links_r, CENTRE)
        second = _polar(angles_of[link.feat2], links_r, CENTRE)
        x = (1 - t) ** 3 * first[0] + 3 * t * (1 - t) * CENTRE + t ** 3 * second[0]
        y = (1 - t) ** 3 * first[1] + 3 * t * (1 - t) * CENTRE + t ** 3 * second[1]
        strength = abs(float(link.value))
        if weakest < 1.0:
            width = widths[0] + (strength - weakest) / (1.0 - weakest) * (
                widths[1] - widths[0]
            )
        else:
            width = widths[1]
        color = color_cor[0] if link.value > 0 else color_cor[1]
        axis.plot(x, y, color=color, linewidth=width, alpha=0.4, zorder=2)

    # The expression of the variables: one line per class and per block, on
    # the scale of the block.
    polylines = []
    if line and data["band_profiles"]:
        for block in blocks_order:
            bands = [
                band for band in layout["bands"] if band["block"] == block
            ]
            profile = data["band_profiles"][block]
            means = np.vstack([profile[level] for level in levels])
            if not means.size or np.all(np.isnan(means)):
                continue
            low = float(np.nanmin(means))
            high = float(np.nanmax(means))
            for index, level in enumerate(levels):
                values = np.asarray(profile[level], dtype=float)
                keep = ~np.isnan(values)
                if int(np.sum(keep)) < 2:
                    continue
                if high > low:
                    radius = track_low + (values[keep] - low) / (high - low) * (
                        track_high - track_low
                    )
                else:
                    radius = np.full(int(np.sum(keep)), (track_low + track_high) / 2.0)
                angles = [
                    band["angle_mid"] for band, flag in zip(bands, keep) if flag
                ]
                x, y = _polar(angles, radius, CENTRE)
                axis.plot(x, y, color=color_y[index], linewidth=1.0, zorder=3)
                polylines.append(
                    {"block": block, "level": level, "points": int(np.sum(keep))}
                )

    # The names of the variables: they are written on the ring, and they are
    # reduced when they would reach the track of the expression.
    labels = data["band_labels"]
    variable_size = _font_size(size_variables, figsize, VARIABLE_FONT_BASE)
    label_radius = circle_r + segment_width * float(var_adj)
    available = max(track_low - label_radius, 0.0) * points_per_unit
    scale = 1.0
    for name in blocks_order:
        for text in labels[name]:
            if not text:
                continue
            width = _text_width(text, variable_size)
            if width > 0:
                scale = min(scale, available / width)
    variable_size *= scale
    for name in blocks_order:
        for band in layout["bands"]:
            if band["block"] != name:
                continue
            text = labels[name][band["index"]]
            rotation, right = _label_rotation(band["angle_mid"])
            x, y = _polar(band["angle_mid"], label_radius, CENTRE)
            axis.text(
                x,
                y,
                text,
                rotation=rotation,
                rotation_mode="anchor",
                ha="left" if right else "right",
                va="center",
                fontsize=variable_size,
                color="black",
                zorder=4,
            )

    # The names of the blocks: they follow the circle, outside the track of
    # the expression.
    label_size = _font_size(size_labels, figsize)
    shift = 0.0 if line else 55.0
    block_radius = CENTRE - shift - float(block_labels_adj) * 55.0
    for block in layout["blocks"]:
        angle = (block["start"] + block["end"]) / 2.0
        x, y = _polar(angle, block_radius, CENTRE)
        axis.text(
            x,
            y,
            block["name"],
            rotation=_tangent_rotation(angle),
            rotation_mode="anchor",
            ha="center",
            va="center",
            fontsize=label_size,
            color="black",
            zorder=4,
        )

    if legend:
        legend_size = _font_size(size_legend, figsize)
        handles = [
            mlines.Line2D(
                [], [], color=color_cor[0], marker="o", linestyle="none", markersize=6
            ),
            mlines.Line2D(
                [], [], color=color_cor[1], marker="o", linestyle="none", markersize=6
            ),
        ]
        legends = [
            axis.legend(
                handles=handles,
                labels=["Positive Correlation", "Negative Correlation"],
                title="Correlations",
                loc="lower left",
                bbox_to_anchor=(0.0, 0.0),
                borderaxespad=0.0,
                frameon=False,
                fontsize=legend_size,
                title_fontsize=legend_size,
            )
        ]
        if line:
            handles = [
                mlines.Line2D(
                    [], [],
                    color=color_y[index],
                    marker="o",
                    linestyle="none",
                    markersize=6,
                )
                for index in range(len(levels))
            ]
            legends.append(
                axis.legend(
                    handles=handles,
                    labels=list(levels),
                    title=legend_title,
                    loc="lower right",
                    bbox_to_anchor=(1.0, 0.0),
                    borderaxespad=0.0,
                    frameon=False,
                    ncol=int(ncol_legend),
                    fontsize=legend_size,
                    title_fontsize=legend_size,
                )
            )
        legends.append(
            axis.legend(
                handles=[mlines.Line2D([], [], linestyle="none")],
                labels=[f"r={cutoff}"],
                title="Correlation cut-off",
                loc="upper right",
                bbox_to_anchor=(1.0, 1.0),
                borderaxespad=0.0,
                frameon=False,
                fontsize=legend_size,
                title_fontsize=legend_size,
            )
        )
        legends.append(
            axis.legend(
                handles=[mlines.Line2D([], [], linestyle="none")],
                labels=[f"Comp {comp[0]}-{comp[1]}"],
                loc="upper left",
                bbox_to_anchor=(0.0, 1.0),
                borderaxespad=0.0,
                frameon=False,
                fontsize=legend_size,
            )
        )
        # A legend replaces the previous one of the axes, so the legends that
        # are not the last one are added again.
        for legend in legends[:-1]:
            axis.add_artist(legend)
    if title is not None:
        axis.set_title(title)

    return PlotResult(
        fig=fig,
        ax=axis,
        data={
            "M": data["M"],
            "links": data["links"],
            "blocks": data["blocks"],
            "variables": data["variables"],
            "sim_names": data["sim_names"],
            "block_of": data["block_of"],
            "labels": data["labels"],
            "profiles": data["profiles"],
            "order": data["order"],
            "band_labels": data["band_labels"],
            "band_profiles": data["band_profiles"],
            "layout": data["layout"],
            "polylines": polylines,
            "cutoff": float(cutoff),
            "comp": comp,
            "levels": levels,
            "colors": [shades[name][1] for name in blocks_order],
            "colors_y": list(color_y),
        },
    )
