# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Exact row/column ordering for ``cim.rcc`` dendrograms."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist

DIST_METHODS = (
    "euclidean",
    "correlation",
    "maximum",
    "manhattan",
    "canberra",
    "binary",
    "minkowski",
)
CLUST_METHODS = (
    "ward.D",
    "single",
    "complete",
    "average",
    "mcquitty",
    "median",
    "centroid",
)
_SCIPY_DIST = {
    "euclidean": "euclidean",
    "maximum": "chebyshev",
    "manhattan": "cityblock",
    "canberra": "canberra",
    "minkowski": "minkowski",
}
_SCIPY_LINKAGE = {
    "single": "single",
    "complete": "complete",
    "average": "average",
    "mcquitty": "weighted",
    "median": "median",
    "centroid": "centroid",
}


def _resolve(value: str, choices: Sequence[str], name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"'{name}' must be a string")
    if value in choices:
        return value
    matches = [choice for choice in choices if choice.startswith(value)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"ambiguous '{name}': {value!r} matches {matches}")
    raise NotImplementedError(f"unsupported {name}: {value!r}; expected one of {choices}")


def _distance(data: np.ndarray, method: str) -> np.ndarray:
    if method == "correlation":
        values = pdist(data, metric="correlation")
    elif method == "binary":
        def binary(u: np.ndarray, v: np.ndarray) -> float:
            a = u != 0
            b = v != 0
            union = np.count_nonzero(a | b)
            if union == 0:
                return 0.0
            return float(np.count_nonzero(a ^ b) / union)

        values = pdist(data, metric=binary)
    elif method == "minkowski":
        values = pdist(data, metric="minkowski", p=2)
    else:
        values = pdist(data, metric=_SCIPY_DIST[method])
    if np.any(np.isnan(values)):
        raise ValueError("distance matrix contains NaN values")
    return values


def reorder_tree(children: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return leaves in R ``reorder.dendrogram`` order.

    ``children`` follows SciPy/R linkage rows: row ``i`` joins nodes
    ``children[i, 0]`` and ``children[i, 1]``, with leaves ``0..n-1``. Internal
    nodes are sorted by the sum of their leaf weights, as R does with
    ``agglo.FUN = sum``.
    """
    weights = np.asarray(weights, dtype=float)
    n_leaves = weights.size
    if children.shape != (n_leaves - 1, 4) and children.shape != (n_leaves - 1, 2):
        raise ValueError("linkage matrix has an unexpected shape")
    if n_leaves < 2:
        return np.arange(n_leaves, dtype=int)
    weights_by_node = {int(index): float(value) for index, value in enumerate(weights)}
    leaves_by_node = {int(index): [int(index)] for index in range(n_leaves)}

    for row_index, row in enumerate(children):
        left = int(row[0])
        right = int(row[1])
        left_leaves = leaves_by_node[left]
        right_leaves = leaves_by_node[right]
        left_weight = weights_by_node[left]
        right_weight = weights_by_node[right]
        node = n_leaves + row_index
        if right_weight < left_weight:
            leaves_by_node[node] = right_leaves + left_leaves
        else:
            leaves_by_node[node] = left_leaves + right_leaves
        weights_by_node[node] = left_weight + right_weight
    return np.asarray(leaves_by_node[n_leaves + len(children) - 1], dtype=int)


def dendrogram_order(
    data: np.ndarray,
    weights: np.ndarray | None = None,
    dist_method: str = "euclidean",
    clust_method: str = "complete",
) -> np.ndarray:
    """Return the exact 0-based leaf order used by R ``cim``.

    Each row of ``data`` is an observation. ``weights`` defaults to the row
    means, matching R's ``Rowv = rowMeans(...)`` and ``Colv = ...``.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("'data' must be a two-dimensional array")
    if data.shape[0] < 2:
        return np.arange(data.shape[0], dtype=int)
    distance = _resolve(dist_method, DIST_METHODS, "dist_method")
    method = _resolve(clust_method, CLUST_METHODS, "clust_method")
    if method == "ward.D":
        raise NotImplementedError(
            "clust_method='ward.D' has no exact SciPy linkage equivalent; "
            "SciPy 'ward' implements Ward.D2"
        )
    if weights is None:
        weights = data.mean(axis=1)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (data.shape[0],):
        raise ValueError("'weights' must contain one value per row of 'data'")
    values = _distance(data, distance)
    tree = linkage(values, method=_SCIPY_LINKAGE[method])
    return reorder_tree(tree[:, :2].astype(int), weights)
