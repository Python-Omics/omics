# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Circular plots of the blocks of a model, the equivalent of ``circosPlot``.

The module ports ``mixOmics::circosPlot``: the similarity matrix, the links
above the cut-off and the expression profiles of the variables are the ones of
R.  The radial layout is the one of ``pycirclize``, and not the one of R.
"""

from __future__ import annotations

import logging
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ._palette import brewer_paired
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
    link_width: tuple[float, float] = (0.1, 0.5),
    segment_width: float = 1.5,
    title: str | None = None,
    ax=None,
    figsize: tuple[float, float] = (10.0, 10.0),
) -> PlotResult:
    """Draw the circular plot of the blocks of a model.

    Port of ``mixOmics::circosPlot``.  The similarity matrix, the links and
    the expression profiles are the ones of R; the radial layout is the one of
    ``pycirclize``, and not the one of R.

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
        The colours of the blocks.
    color_y : sequence of str, optional
        The colours of the classes; one colour per class, as the argument
        ``color.Y`` of ``circosPlot``.
    color_cor : sequence of str, default=("#CE671C", "#343434")
        The colours of the positive and of the negative correlations.
    show_intra_links : bool, default=False
        Whether the links between the variables of one block are drawn.
    line : bool, default=False
        Whether the mean expression of the variables is drawn.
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
    link_width : tuple of float, default=(0.1, 0.5)
        The range of the widths of the links.
    segment_width : float, default=1.5
        The width of the segments of the blocks.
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
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines
    import pycirclize

    if isinstance(comp, int):
        comp = (1, comp)
    data = circos_data(
        model, comp=comp, cutoff=cutoff, blocks=blocks,
        show_intra_links=show_intra_links, var_names=var_names,
    )
    if color_blocks is None:
        palette = brewer_paired(12)
        color_blocks = [
            palette[index % len(palette)] for index in range(len(data["blocks"]))
        ]
    if len(color_blocks) < len(data["blocks"]):
        raise ValueError(
            f"'color_blocks' must be of length {len(data['blocks'])}"
        )
    levels = data["levels"]
    if color_y is None:
        color_y = mixo_colors(len(levels))
    elif len(color_y) != len(levels):
        raise ValueError(f"'color_y' must be of length {len(levels)}")

    sectors = {
        name: len(data["order"][name]) for name in data["blocks"]
    }
    if sum(sectors.values()) == 0:
        raise ValueError(
            "No variable exceeded the variance threshold. Review keepX or cutoff."
        )
    circos = pycirclize.Circos(sectors, space=5)

    variable_size = _font_size(size_variables, figsize, VARIABLE_FONT_BASE)
    label_size = _font_size(size_labels, figsize)
    for sector in circos.sectors:
        track_block = sector.add_track((70, 75))
        color = color_blocks[data["blocks"].index(sector.name)]
        track_block.axis(fc="none", ec="black", lw=0.5, alpha=0.5)
        sector.text(
            sector.name,
            r=105 + block_labels_adj * 25,
            size=label_size,
            weight="bold",
        )
        names = data["band_labels"][sector.name]
        for index in range(len(names)):
            alpha = 0.8 if index % 2 == 0 else 0.4
            sector.rect(
                index, index + 1, r_lim=(70, 75), fc=color, alpha=alpha, ec="none"
            )
        for index, name in enumerate(names):
            sector.text(
                name,
                r=72.5 + var_adj * 5,
                x=index + 0.5,
                orientation="vertical",
                size=variable_size,
                color="black",
            )
        if line and sector.name in data["band_profiles"]:
            track_expression = sector.add_track((80, 100))
            positions = np.arange(len(names)) + 0.5
            profile = data["band_profiles"][sector.name]
            values = np.vstack([profile[level] for level in levels])
            minimum = float(values.min())
            maximum = float(values.max())
            for index, level in enumerate(levels):
                track_expression.line(
                    positions,
                    profile[level],
                    color=color_y[index],
                    lw=1.2,
                    vmin=minimum,
                    vmax=maximum,
                )

    positions_of = {}
    for band in data["layout"]["bands"]:
        positions_of[band["name"]] = (band["block"], band["index"])
    for link in data["links"].itertuples(index=False):
        if not show_intra_links and link.chr1 == link.chr2:
            continue
        first = positions_of[link.feat1]
        second = positions_of[link.feat2]
        color = color_cor[0] if link.value > 0 else color_cor[1]
        alpha = min(
            max((abs(link.value) - float(cutoff)) / (1 - float(cutoff)) * 0.8 + 0.2, 0.2),
            0.8,
        )
        circos.link(
            (first[0], first[1] + 0.48, first[1] + 0.52),
            (second[0], second[1] + 0.48, second[1] + 0.52),
            r1=68,
            r2=68,
            color=color,
            alpha=alpha,
        )

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize, subplot_kw={"polar": True})
    else:
        axis = ax
        fig = axis.figure
    circos.plotfig(ax=axis)

    axis.text(
        0.0,
        1.05,
        f"Comp {comp[0]}-{comp[1]}",
        transform=axis.transAxes,
        fontsize=10,
    )
    axis.text(
        1.0,
        1.05,
        f"Correlation cut-off\n    r={cutoff}",
        transform=axis.transAxes,
        fontsize=10,
        ha="right",
    )
    if legend:
        positive = mlines.Line2D(
            [], [], color=color_cor[0], label="Positive Correlation", linewidth=2
        )
        negative = mlines.Line2D(
            [], [], color=color_cor[1], label="Negative Correlation", linewidth=2
        )
        legend_cor = axis.legend(
            handles=[positive, negative],
            loc="lower left",
            title="Correlations",
            bbox_to_anchor=(-0.1, -0.1),
            frameon=False,
            fontsize=_font_size(size_legend, figsize),
        )
        axis.add_artist(legend_cor)
        if line:
            handles = [
                mlines.Line2D(
                    [], [], color=color_y[index], marker="o", linestyle="none"
                )
                for index in range(len(levels))
            ]
            legend_expression = axis.legend(
                handles=handles,
                labels=list(levels),
                loc="lower right",
                title=legend_title,
                bbox_to_anchor=(1.1, -0.1),
                frameon=False,
                ncol=int(ncol_legend),
                fontsize=_font_size(size_legend, figsize),
            )
            axis.add_artist(legend_expression)
    if title is not None:
        axis.set_title(title, pad=30)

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
            "cutoff": float(cutoff),
            "comp": comp,
            "colors": list(color_blocks),
            "colors_y": list(color_y),
        },
    )
