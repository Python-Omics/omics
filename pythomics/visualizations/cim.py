# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Clustered image maps of the blocks of a model, the equivalent of ``cimDiablo``.

The module ports ``mixOmics::cimDiablo`` and the internal routine
``mixOmics::cim``: the matrix of the selected variables, its scaling and the
order of the rows and of the columns of the dendrogram are the ones of R.
"""

from __future__ import annotations

import logging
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

#: The distances of the rows and of the columns.
DIST_METHODS = (
    "euclidean",
    "correlation",
    "maximum",
    "manhattan",
    "canberra",
    "binary",
    "minkowski",
)
#: The agglomeration methods of the rows and of the columns.
CLUST_METHODS = (
    "ward.D",
    "single",
    "complete",
    "average",
    "mcquitty",
    "median",
    "centroid",
)


def _leaf_order(linkage: np.ndarray, values: np.ndarray) -> list[int]:
    """Return the order of the leaves of a dendrogram, as R does.

    The leaves are reordered so that the mean of ``values`` increases inside
    every branch of the tree, as the ``reorder`` method of R does, and the
    leaves are returned from left to right.
    """
    tree = _merge_tree(linkage)
    _reorder(tree, values)
    return _leaves(tree)


def _leaves(node) -> list[int]:
    """Return the leaves of a tree, from left to right."""
    if isinstance(node, int):
        return [node]
    return _leaves(node[0]) + _leaves(node[1])


def _merge_tree(linkage: np.ndarray) -> list:
    """Return the tree of a merge matrix, as a nested list."""
    nodes: list[Any] = [index for index in range(linkage.shape[0] + 1)]
    for row in linkage:
        left = nodes[int(row[0])]
        right = nodes[int(row[1])]
        nodes.append([left, right])
    return nodes[-1]


def _reorder(node, values: np.ndarray) -> None:
    """Reorder the leaves of a tree, as the ``reorder`` method of R does."""
    if isinstance(node, int):
        return
    _reorder(node[0], values)
    _reorder(node[1], values)
    left = _mean(node[0], values)
    right = _mean(node[1], values)
    if left > right:
        node[0], node[1] = node[1], node[0]


def _mean(node, values: np.ndarray) -> float:
    """Return the mean of the values of the leaves of a branch."""
    if isinstance(node, int):
        return float(values[node])
    return float(np.mean([_mean(node[0], values), _mean(node[1], values)]))


def _distance(values: np.ndarray, method: str) -> np.ndarray:
    """Return the condensed distances of the rows of a matrix."""
    from scipy.spatial.distance import pdist

    if method == "correlation":
        correlation = np.corrcoef(np.asarray(values, dtype=float).T)
        correlation = np.nan_to_num(correlation, nan=0.0)
        return pdist(correlation.T, metric="euclidean")
    return pdist(np.asarray(values, dtype=float), metric=method)


def _linkage(values: np.ndarray, method: str, distance: str) -> np.ndarray:
    """Return the merge matrix of the hierarchical clustering of some rows."""
    from scipy.cluster.hierarchy import linkage

    condensed = _distance(values, distance)
    return linkage(condensed, method=method)


def cim_data(
    model,
    comp: tuple[int, int] = (1, 2),
    trim: float | bool = True,
    dist_method: tuple[str, str] = ("euclidean", "euclidean"),
    clust_method: tuple[str, str] = ("complete", "complete"),
    center: bool = True,
    scale: bool = False,
    transpose: bool = False,
    cluster: str = "both",
) -> dict:
    """Return the data of the clustered image map of a block model.

    The matrix of the selected variables, its scaling and the order of the
    rows and of the columns are the ones of ``mixOmics::cimDiablo``.

    Parameters
    ----------
    model : BlockResult
        A fitted block model.
    comp : tuple of int, default=(1, 2)
        The components of the map.
    trim : float or bool, default=True
        The values of the matrix are trimmed to this range; ``True`` means
        three.
    dist_method : tuple of str, default=("euclidean", "euclidean")
        The distances of the rows and of the columns.
    clust_method : tuple of str, default=("complete", "complete")
        The agglomeration methods of the rows and of the columns.
    center : bool, default=True
        Whether the columns of the matrix are centred.
    scale : bool, default=False
        Whether the columns of the matrix are scaled.
    transpose : bool, default=False
        Whether the matrix is transposed.
    cluster : {"both", "row", "column", "none"}, default="both"
        The clustering of the rows and of the columns.

    Returns
    -------
    dict
        The matrix of the map, the order of its rows and of its columns and
        the colours of the sides.
    """
    if not is_block_model(model):
        raise ValueError("the clustered image map needs a block model")
    comp = (int(comp[0]), int(comp[1]))
    available = block_names(model)
    if len(available) < 2:
        raise ValueError(
            "This function is only available when there are more than 3 blocks"
        )
    if trim is True:
        trim = 3.0
    elif trim is False:
        trim = None
    trim = abs(float(trim))

    columns = [comp[0] - 1, comp[1] - 1]
    keep = {}
    labels = {}
    for name in available:
        loadings = np.asarray(block_loadings(model, name), dtype=float)
        keep[name] = np.abs(loadings[:, columns]).sum(axis=1) > 0
        labels[name] = feature_names(model, name)

    matrix = []
    names = []
    block_of = []
    for name in available:
        data = block_data(model, name)
        selected = data[:, keep[name]]
        matrix.append(selected)
        names.extend(
            f"{value}_{name}"
            for value, flag in zip(labels[name], keep[name])
            if flag
        )
        block_of.extend([name] * int(keep[name].sum()))
    values = np.hstack(matrix) if matrix else np.zeros((0, 0))
    values = np.nan_to_num(values, nan=0.0)
    if trim is not None:
        values = np.clip(values, -trim, trim)

    # The columns are centred, as the ``scale`` function of R does.
    if center:
        values = values - values.mean(axis=0)
    if scale:
        deviation = values.std(axis=0, ddof=1)
        deviation[deviation == 0] = 1.0
        values = values / deviation

    frame = pd.DataFrame(values, index=None, columns=names)

    # The correlations of the variables with the components, used to cluster
    # the columns.
    from .circos import _pairwise_correlation

    correlations = []
    for name in available:
        data = block_data(model, name)
        variates = np.asarray(block_variates(model, name), dtype=float)
        correlations.append(
            _pairwise_correlation(data[:, keep[name]], variates[:, columns])
        )
    correlations = np.vstack(correlations) if correlations else np.zeros((0, 0))

    # The order of the rows, from the clustering of the variates.
    variates = np.asarray(block_variates(model, available[0]), dtype=float)
    row_order = list(range(values.shape[0]))
    column_order = list(range(values.shape[1]))
    if cluster in ("both", "row"):
        linkage = _linkage(variates[:, columns], clust_method[0], dist_method[0])
        row_order = _leaf_order(linkage, variates[:, columns].mean(axis=1))
    if cluster in ("both", "column"):
        linkage = _linkage(correlations, clust_method[1], dist_method[1])
        column_order = _leaf_order(linkage, correlations.mean(axis=1))

    ordered = frame.iloc[row_order, column_order]
    if transpose:
        ordered = ordered.T
        row_order, column_order = column_order, row_order

    indicator = ind_matrix(model)
    classes = class_labels(model)
    if indicator is not None:
        row_colors = []
        for index in range(indicator.shape[0]):
            row_colors.append(
                classes[int(np.argmax(indicator[index]))] if indicator[index].any() else ""
            )
    else:
        row_colors = [""] * values.shape[0]

    return {
        "mat": ordered,
        "rowInd": list(row_order),
        "colInd": list(column_order),
        "row.names": list(frame.index[row_order]),
        "col.names": list(frame.columns[column_order]),
        "blocks": list(available),
        "block_of": block_of,
        "row_colors": [row_colors[index] for index in row_order],
        "classes": classes,
        "trim": trim,
        "dist_method": list(dist_method),
        "clust_method": list(clust_method),
    }


def plot_cim(
    model,
    comp: tuple[int, int] = (1, 2),
    trim: float | bool = True,
    dist_method: tuple[str, str] = ("euclidean", "euclidean"),
    clust_method: tuple[str, str] = ("complete", "complete"),
    color_blocks=None,
    color_classes=None,
    show_var_names: bool = True,
    show_sample_names: bool = True,
    title: str | None = None,
    ax=None,
    figsize: tuple[float, float] = (12.0, 10.0),
    cmap: str = "Spectral_r",
) -> PlotResult:
    """Draw the clustered image map of the blocks of a model.

    Port of ``mixOmics::cimDiablo``.  The matrix of the map and the order of
    its rows and of its columns are the ones of R.

    Parameters
    ----------
    model : BlockResult
        A fitted block model.
    comp : tuple of int, default=(1, 2)
        The components of the map.
    trim : float or bool, default=True
        The values of the matrix are trimmed to this range; ``True`` means
        three.
    dist_method : tuple of str, default=("euclidean", "euclidean")
        The distances of the rows and of the columns.
    clust_method : tuple of str, default=("complete", "complete")
        The agglomeration methods of the rows and of the columns.
    color_blocks : dict, optional
        The colours of the blocks.
    color_classes : dict, optional
        The colours of the classes.
    show_var_names : bool, default=True
        Whether the names of the variables are drawn.
    show_sample_names : bool, default=True
        Whether the names of the samples are drawn.
    title : str, optional
        The title of the plot.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(12.0, 10.0)
        The size of the figure.
    cmap : str, default="Spectral_r"
        The name of the colour map of the matrix.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt

    data = cim_data(
        model,
        comp=comp,
        trim=trim,
        dist_method=dist_method,
        clust_method=clust_method,
    )
    matrix = data["mat"].to_numpy()
    if color_blocks is None:
        palette = brewer_paired(12)
        color_blocks = {
            name: palette[index % len(palette)]
            for index, name in enumerate(data["blocks"])
        }
    if color_classes is None:
        palette = mixo_colors(max(len(data["classes"]), 1))
        color_classes = {
            level: palette[index]
            for index, level in enumerate(data["classes"])
        }

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize)
    else:
        axis = ax
        fig = axis.figure
    image = axis.imshow(matrix, aspect="auto", cmap=cmap, interpolation="nearest")
    if show_var_names:
        axis.set_xticks(np.arange(matrix.shape[1]))
        axis.set_xticklabels(data["col.names"], rotation=90, fontsize=7)
    else:
        axis.set_xticks([])
    if show_sample_names:
        axis.set_yticks(np.arange(matrix.shape[0]))
        axis.set_yticklabels(data["row.names"], fontsize=7)
    else:
        axis.set_yticks([])
    # The colours of the blocks and of the classes are drawn on the sides.
    for index, name in enumerate(data["blocks"]):
        positions = [
            position
            for position, block in enumerate(data["block_of"])
            if block == name
        ]
        if not positions:
            continue
        axis.plot(
            [matrix.shape[1] + 0.5] * len(positions),
            positions,
            "|",
            color=color_blocks.get(name, "grey"),
            markersize=20,
            markeredgewidth=2,
            clip_on=False,
        )
    for index, level in enumerate(data["classes"]):
        positions = [
            position
            for position, value in enumerate(data["row_colors"])
            if value == level
        ]
        if not positions:
            continue
        axis.plot(
            [-0.5] * len(positions),
            positions,
            "|",
            color=color_classes.get(level, "grey"),
            markersize=20,
            markeredgewidth=2,
            clip_on=False,
        )
    figure_colorbar = fig.colorbar(image, ax=axis, fraction=0.03)
    figure_colorbar.set_label("Expression")
    if title is not None:
        axis.set_title(title)

    return PlotResult(fig=fig, ax=axis, data=data)
