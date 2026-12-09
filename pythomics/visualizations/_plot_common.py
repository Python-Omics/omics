# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared helpers for the sample, variable and loading plots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

#: The colours of the mixOmics logo, in the order of ``color.mixo``.
MIXO_COLORS = (
    "#388ECC",
    "#F68B33",
    "#C2C2C2",
    "#009E73",
    "#CC79A7",
    "#F0E442",
    "black",
    "#D55E00",
    "#0072B2",
    "#999999",
)


@dataclass
class PlotResult:
    """The figure, the axes and the data of a plot.

    Attributes
    ----------
    fig : matplotlib.figure.Figure or None
        The figure of the plot.
    ax : matplotlib.axes.Axes or list of matplotlib.axes.Axes or None
        The axes of the plot; a list when the plot has several panels.
    data : dict
        The data that were drawn. The keys depend on the plot:

        ``"coordinates"``
            The coordinates of the samples, one data frame per panel.
        ``"group"``
            The group of every sample.
        ``"colors"``
            The colour of every sample.
        ``"ellipse"``
            The coordinates of the confidence ellipses, one data frame per
            group and panel.
        ``"centroid"``
            The centroid of every group and panel.
        ``"background"``
            The predicted class of every sample in the background.
        ``"correlations"``
            The correlations of the variables with the components, one data
            frame per block.
        ``"loadings"``
            The loadings of the displayed variables.
        ``"contributions"``
            The contribution of every displayed variable.
    """

    fig: Any = None
    ax: Any = None
    data: dict = field(default_factory=dict)

    def __iter__(self):
        """Iterate over the figure and the axes."""
        yield self.fig
        yield self.ax

    @property
    def coordinates(self):
        """Return the coordinates that were drawn."""
        return self.data.get("coordinates")

    @property
    def contributions(self):
        """Return the contributions that were drawn."""
        return self.data.get("contributions")


def mixo_colors(n: int = 1, colors=None) -> list[str]:
    """Return the colours of mixOmics, cycling when more are needed.

    Parameters
    ----------
    n : int, default=1
        Number of colours.
    colors : sequence of str, optional
        Colours to use instead of the palette of mixOmics.

    Returns
    -------
    list of str
        The colours.
    """
    if colors is not None:
        values = list(colors)
        if not values:
            raise ValueError("'colors' must contain at least one colour")
        return [values[index % len(values)] for index in range(int(n))]
    return [MIXO_COLORS[index % len(MIXO_COLORS)] for index in range(int(n))]


def is_block_model(model) -> bool:
    """Return whether the model is a block model.

    The block models of mixOmics hold several blocks of variables, with one
    set of variates and one set of loadings per block.
    """
    return isinstance(getattr(model, "ncomp", None), dict)


def sample_names(model) -> list[str]:
    """Return the names of the samples of a model."""
    names = getattr(model, "names", {}) or {}
    values = names.get("sample")
    if values is None:
        values = getattr(model, "sample_names", None)
    if values is None and is_block_model(model):
        variates = getattr(model, "variates", None)
        if isinstance(variates, dict) and variates:
            values = list(next(iter(variates.values())).index)
    if values is None:
        raise ValueError("the model does not expose the names of the samples")
    return [str(value) for value in values]


def block_names(model) -> list[str]:
    """Return the names of the blocks of a model.

    The PCA and the regression models only have an "X" block, the discriminant
    models and the canonical correlation models have an "X" and a "Y" block,
    and the block models have one block per block of variables.
    """
    if is_block_model(model):
        return [str(name) for name in model.X]
    if hasattr(model, "ind_mat") or getattr(model, "is_da", False):
        return ["X", "Y"]
    if hasattr(model, "xcoef") and hasattr(model, "ycoef"):
        return ["X", "Y"]
    return ["X"]


def block_data(model, block: str) -> np.ndarray:
    """Return the data of one block of a model.

    Parameters
    ----------
    model : object
        A fitted model.
    block : str
        The name of the block, "X" or "Y".

    Returns
    -------
    numpy.ndarray
        The data of the block.
    """
    if is_block_model(model):
        values = model.X.get(block)
        if values is None:
            raise ValueError(f"the model does not expose the data of {block!r}")
        return np.asarray(values, dtype=float)
    if block == "X":
        values = getattr(model, "X", None)
        if values is None:
            raise ValueError("the model does not expose the data of the 'X' block")
        return np.asarray(values, dtype=float)
    if block == "Y":
        values = getattr(model, "Y", None)
        if values is None:
            raise ValueError("the model does not expose the data of the 'Y' block")
        array = np.asarray(values)
        if array.dtype.kind in "OUS":
            ## The outcome of a discriminant model is a factor; the indicator
            ## matrix of the classes is used, as the internal routines of
            ## mixOmics do.
            indicator = ind_matrix(model)
            if indicator is None:
                raise ValueError(
                    "the model does not expose the classes of the 'Y' block"
                )
            return indicator
        return array.astype(float)
    raise ValueError(f"unknown block: {block!r}")


def block_variates(model, block: str) -> np.ndarray:
    """Return the variates of one block of a model."""
    variates = getattr(model, "variates", None)
    if variates is None:
        raise ValueError("the model does not expose the variates")
    if isinstance(variates, dict):
        if block not in variates:
            raise ValueError(f"the model does not expose the variates of {block!r}")
        return np.asarray(variates[block], dtype=float)
    raise ValueError("the model does not expose the variates of the blocks")


def block_loadings(model, block: str) -> np.ndarray:
    """Return the loadings of one block of a model."""
    loadings = getattr(model, "loadings", None)
    if loadings is None:
        raise ValueError("the model does not expose the loadings")
    if isinstance(loadings, dict):
        if block not in loadings:
            raise ValueError(f"the model does not expose the loadings of {block!r}")
        return np.asarray(loadings[block], dtype=float)
    raise ValueError("the model does not expose the loadings of the blocks")


def feature_names(model, block: str) -> list[str]:
    """Return the names of the variables of one block of a model."""
    names = getattr(model, "names", {}) or {}
    columns = names.get("colnames", {}) if isinstance(names, dict) else {}
    if isinstance(columns, dict) and block in columns:
        return [str(value) for value in columns[block]]
    if isinstance(names, dict):
        # The PCA stores the names of its variables directly under the block.
        direct = names.get(block)
        if isinstance(direct, (list, tuple, np.ndarray)):
            return [str(value) for value in direct]
    if is_block_model(model):
        loadings = getattr(model, "loadings", None)
        if isinstance(loadings, dict) and block in loadings:
            return [str(value) for value in loadings[block].index]
    if block == "X":
        values = getattr(model, "x_names", None)
        if values is not None:
            return [str(value) for value in values]
    if block == "Y":
        values = getattr(model, "y_names", None)
        if values is not None:
            return [str(value) for value in values]
    raise ValueError(f"the model does not expose the names of the {block!r} variables")


def sample_classes(model) -> list[str]:
    """Return the class of every sample of a discriminant model."""
    classes = getattr(model, "classes", None)
    if classes is None:
        return []
    return [str(value) for value in np.asarray(classes).ravel()]


def class_labels(model) -> list[str]:
    """Return the levels of the classes of a discriminant model."""
    classes = getattr(model, "classes", None)
    if isinstance(classes, pd.Categorical):
        return [str(value) for value in classes.categories]
    if isinstance(classes, pd.Series) and isinstance(
        classes.dtype, pd.CategoricalDtype
    ):
        return [str(value) for value in classes.cat.categories]
    return sorted(set(sample_classes(model)))


def ind_matrix(model) -> np.ndarray | None:
    """Return the indicator matrix of the classes of a discriminant model.

    The matrix has one row per sample and one column per class, with a one
    when the sample belongs to the class.  The classes follow the levels of
    the classes of the model, as the indicator matrix of mixOmics.
    """
    classes = getattr(model, "classes", None)
    if classes is None:
        return None
    values = np.asarray([str(value) for value in np.asarray(classes).ravel()], dtype=object)
    levels = class_labels(model)
    indicator = np.zeros((values.size, len(levels)), dtype=float)
    for index, level in enumerate(levels):
        indicator[:, index] = (values == level).astype(float)
    return indicator


def as_frame(values, index=None, columns=None) -> pd.DataFrame:
    """Return the values as a data frame with the given index and columns."""
    return pd.DataFrame(values, index=index, columns=columns)
