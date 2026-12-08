# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Network of the variables of the two blocks of a model.

The module ports ``mixOmics::network`` for the canonical correlation models
and for the regression models of the PLS family. The similarity matrix and
the list of the edges are the ones of R; the layout of the graph is the one
of ``networkx``, and not the one of ``igraph``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._palette import adjust_color, brewer_paired, green_red
from ._plot_common import PlotResult, block_data, block_names, block_variates, feature_names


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


def _bin_color(values: np.ndarray, cutoff: float, palette: list[str]):
    """Return the bin and the colour of every value, as ``bin.color`` does.

    The bins are symmetric around zero and the colour of a value is the one
    of its bin.
    """
    maximum = float(np.max(np.abs(values)))
    minimum = -maximum
    if cutoff == 0:
        breaks = np.linspace(minimum, maximum, len(palette) + 1)
    else:
        half = len(palette) // 2
        breaks = np.concatenate(
            [
                np.linspace(minimum, -cutoff, half + 1),
                [0.0],
                np.linspace(cutoff, maximum, half + 1),
            ]
        )
        index = int(np.flatnonzero(breaks == 0)[0])
        breaks = np.delete(breaks, [index - 1, index + 1])
    bins = np.searchsorted(breaks, values, side="left")
    bins = np.where(bins == 0, 1, bins)
    bins = np.minimum(bins, len(breaks) - 1)
    return bins, [palette[value - 1] for value in bins], breaks


def network_matrix(model, comp=None) -> tuple[np.ndarray, list[str], list[str]]:
    """Return the similarity matrix of the two blocks of a model.

    The canonical models correlate both blocks with the sum of their
    variates, and the regression models of the PLS family correlate both
    blocks with the variates of the predictors.

    Parameters
    ----------
    model : object
        A fitted PLS, sPLS or RCC model.
    comp : sequence of int, optional
        The components of the similarity matrix; every component of the model
        is used by default.

    Returns
    -------
    tuple
        The matrix of the similarities, the names of the variables of the
        predictors and the names of the variables of the outcome.
    """
    blocks = block_names(model)
    if "Y" not in blocks:
        raise ValueError("the network needs a model with two blocks")
    if getattr(model, "is_da", False):
        raise ValueError("the network is not implemented for the discriminant models")
    variates_x = np.asarray(block_variates(model, "X"), dtype=float)
    variates_y = np.asarray(block_variates(model, "Y"), dtype=float)
    if comp is None:
        columns = list(range(variates_x.shape[1]))
    else:
        columns = [int(value) - 1 for value in comp]
        if any(column < 0 or column >= variates_x.shape[1] for column in columns):
            raise ValueError("the elements of 'comp' must be smaller than or equal to ncomp")
    canonical = getattr(model, "mode", None) == "canonical"
    is_rcc = hasattr(model, "xcoef") and hasattr(model, "ycoef")
    if is_rcc:
        bisect = variates_x[:, columns] + variates_y[:, columns]
        cord_x = _pairwise_correlation(block_data(model, "X"), bisect)
        cord_y = _pairwise_correlation(block_data(model, "Y"), bisect)
    else:
        scores = variates_y[:, columns] if canonical else variates_x[:, columns]
        cord_x = _pairwise_correlation(block_data(model, "X"), variates_x[:, columns])
        cord_y = _pairwise_correlation(block_data(model, "Y"), scores)
    matrix = cord_x @ cord_y.T
    names_x = feature_names(model, "X")
    names_y = feature_names(model, "Y")
    return matrix, list(names_x), list(names_y)


def network(
    model,
    comp=None,
    cutoff: float = 0.0,
    colors=None,
    node_colors=None,
    seed: int = 42,
    ax=None,
    figsize: tuple[float, float] = (10.0, 10.0),
    title: str | None = None,
) -> PlotResult:
    """Draw the network of the variables of the two blocks of a model.

    Port of ``mixOmics::network``. The similarity matrix, the list of the
    edges and their colours are the ones of R; the layout of the graph is the
    one of ``networkx``.

    Parameters
    ----------
    model : object
        A fitted PLS, sPLS or RCC model.
    comp : sequence of int, optional
        The components of the similarity matrix.
    cutoff : float, default=0.0
        The edges whose absolute weight is below this value are not drawn.
    colors : sequence of str, optional
        The colours of the edges.
    node_colors : sequence of str, optional
        The colours of the nodes of the two blocks.
    seed : int, default=42
        The seed of the layout of the graph.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(10.0, 10.0)
        The size of the figure.
    title : str, optional
        The title of the plot.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt
    import networkx as nx

    matrix, names_x, names_y = network_matrix(model, comp)
    weights = matrix.reshape(-1)
    if round(float(np.max(np.abs(weights))), 2) == 0:
        raise ValueError(
            "There is no correlation between these blocks whith these components."
        )
    if not 0.0 <= float(cutoff) <= 1.0:
        raise ValueError("'cutoff' should be a numeric between 0 and 1")
    if float(cutoff) > float(np.max(np.abs(weights))):
        raise ValueError(
            "You have chosen a high cutoff value of "
            f"{cutoff} which is greaer than the max value in the similarity "
            f"matrix which is {round(float(np.max(np.abs(weights))), 2)}"
        )

    palette = list(colors) if colors is not None else green_red(100)
    bins, edge_colors, breaks = _bin_color(weights, float(cutoff), palette)

    edges = pd.DataFrame(
        {
            "from": np.repeat(names_x, len(names_y)),
            "to": np.tile(names_y, len(names_x)),
            "weight": weights,
            "bin": bins,
            "color": edge_colors,
        }
    )
    edges = edges[np.abs(edges["weight"].to_numpy()) >= float(cutoff)].reset_index(
        drop=True
    )

    nodes = pd.DataFrame(
        {
            "name": list(names_x) + list(names_y),
            "group": ["x"] * len(names_x) + ["y"] * len(names_y),
        }
    )
    degree = nodes["name"].isin(
        np.concatenate([edges["from"].to_numpy(), edges["to"].to_numpy()])
    )
    nodes = nodes[degree].reset_index(drop=True)

    if node_colors is None:
        node_colors = [
            adjust_color(brewer_paired(12)[0], 0.85),
            adjust_color(brewer_paired(12)[2], 0.85),
        ]

    graph = nx.Graph()
    for row in nodes.itertuples(index=False):
        graph.add_node(row.name, group=row.group)
    for source, target, weight, color in zip(
        edges["from"], edges["to"], edges["weight"], edges["color"]
    ):
        graph.add_edge(source, target, weight=weight, color=color)

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize)
    else:
        axis = ax
        fig = axis.figure

    positions = nx.spring_layout(graph, k=0.5, iterations=50, seed=int(seed))
    node_colors_used = [
        node_colors[0] if data["group"] == "x" else node_colors[1]
        for _, data in graph.nodes(data=True)
    ]
    nx.draw_networkx_nodes(
        graph, positions, ax=axis, node_color=node_colors_used, node_size=600,
        edgecolors="white", linewidths=1.5,
    )
    drawn = list(graph.edges(data=True))
    nx.draw_networkx_edges(
        graph,
        positions,
        ax=axis,
        edge_color=[data["color"] for _, _, data in drawn],
        width=[1.0 + 3.0 * abs(data["weight"]) for _, _, data in drawn],
        alpha=0.7,
    )
    nx.draw_networkx_labels(
        graph,
        positions,
        labels={name: name for name in graph.nodes},
        ax=axis,
        font_size=8,
    )
    axis.set_title(title or "Network")
    axis.axis("off")

    return PlotResult(
        fig=fig,
        ax=axis,
        data={
            "M": pd.DataFrame(matrix, index=names_x, columns=names_y),
            "nodes": nodes,
            "edges": edges,
            "cutoff": float(cutoff),
            "breaks": breaks,
        },
    )
