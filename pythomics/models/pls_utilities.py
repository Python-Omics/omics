# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Utility functions used by the PLS family of models.

The functions in this module mirror mixOmics helpers such as ``unmap``,
``map``, ``nearZeroVar`` and ``logratio.transfo``.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ClassIndicator(np.ndarray):
    """NumPy matrix of class indicators with attached metadata."""

    levels: list
    sample_names: list | None

    def __new__(cls, values, levels=None, sample_names=None):
        obj = np.asarray(values, dtype=float).view(cls)
        obj.levels = list(levels) if levels is not None else []
        obj.sample_names = list(sample_names) if sample_names is not None else None
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.levels = getattr(obj, "levels", [])
        self.sample_names = getattr(obj, "sample_names", None)


@dataclass
class NearZeroVarResult:
    """Result of :func:`near_zero_var`, analogous to ``nearZeroVar``."""

    position: np.ndarray
    metrics: pd.DataFrame
    freq_ratio: np.ndarray
    percent_unique: np.ndarray
    zero_var: np.ndarray
    nzv: np.ndarray


def _as_numeric_matrix(data, name):
    if isinstance(data, pd.DataFrame):
        values = data.to_numpy(dtype=float)
    else:
        values = np.asarray(data, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"'{name}' must be a numeric matrix.")
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"'{name}' must be a numeric matrix.")
    return values


def _factor_levels(values):
    if isinstance(values, pd.Series) and isinstance(values.dtype, pd.CategoricalDtype):
        return list(values.cat.categories)
    if isinstance(values, pd.Categorical):
        return list(values.categories)
    unique = sorted(set(np.asarray(values).tolist()))
    return unique


def _class_order(classification, values):
    if (
        isinstance(classification, pd.Series)
        and isinstance(classification.dtype, pd.CategoricalDtype)
    ) or isinstance(classification, pd.Categorical):
        observed = set(values.tolist())
        return [
            level
            for level in _factor_levels(classification)
            if level in observed
        ]
    return sorted(set(values.tolist()))


def _class_sample_names(classification):
    if isinstance(classification, pd.Series):
        if classification.index.nlevels == 1:
            return list(classification.index)
    return None


def unmap(classification, groups=None, noise=None):
    """Convert a class vector into a dummy indicator matrix.

    This is the Python counterpart of ``mixOmics::unmap``. The returned object
    is a :class:`ClassIndicator` (a NumPy matrix subclass) with ``levels`` and
    optional ``sample_names`` attributes.
    """
    y = np.asarray(classification).ravel()
    if y.size == 0:
        raise ValueError("'classification' must not be empty.")
    if pd.isna(y).any():
        raise ValueError("'classification' contains missing values.")

    sample_names = _class_sample_names(classification)
    levels = _factor_levels(classification)

    classes = _class_order(classification, y)
    if groups is None:
        groups = classes
    else:
        groups = list(groups)
        missing = [cls for cls in classes if cls not in groups]
        if missing:
            raise ValueError(
                f"groups incompatible with classification: {missing!r} not in groups"
            )

    if noise is not None:
        if noise not in groups:
            raise ValueError(
                f"noise incompatible with classification: {noise!r} not in groups"
            )
        groups = [group for group in groups if group != noise] + [noise]

    group_names = list(groups)
    if noise is not None:
        group_names[-1] = "noise"

    indicator = np.zeros((y.size, len(groups)), dtype=float)
    for row, cls in enumerate(y.tolist()):
        indicator[row, groups.index(cls)] = 1.0

    return ClassIndicator(
        indicator,
        levels=levels if levels else classes,
        sample_names=sample_names,
    )


def map_classes(Y):
    """Return the 1-based column index of the maximum of each row."""
    values = np.asarray(Y, dtype=float)
    if values.ndim != 2:
        raise ValueError("'Y' must be a numeric matrix.")
    return np.argmax(values, axis=1) + 1


def near_zero_var(x, freq_cut=95 / 5, unique_cut=10):
    """Identify predictors with zero or near-zero variance."""
    values = _as_numeric_matrix(x, "x")
    n_samples, n_features = values.shape

    freq_ratio = np.ones(n_features, dtype=float)
    percent_unique = np.full(n_features, 100.0, dtype=float)
    zero_var = np.zeros(n_features, dtype=bool)

    for column in range(n_features):
        data = values[:, column]
        observed = data[~np.isnan(data)]
        n_unique = np.unique(observed).size
        n_observed = observed.size

        if n_unique == n_observed:
            freq_ratio[column] = 1.0
        elif n_unique == 1:
            freq_ratio[column] = 0.0
        elif n_observed > 0:
            counts = np.sort(np.unique(observed, return_counts=True)[1])[::-1]
            freq_ratio[column] = counts[0] / counts[1]

        percent_unique[column] = 100.0 * n_unique / n_samples
        zero_var[column] = (n_unique == 1) or np.all(np.isnan(data))

    nzv = (freq_ratio > freq_cut) & (percent_unique <= unique_cut)
    nzv |= zero_var
    position = np.flatnonzero(nzv)
    metrics = pd.DataFrame(
        {
            "freqRatio": freq_ratio[position],
            "percentUnique": percent_unique[position],
        },
        index=position,
    )

    return NearZeroVarResult(
        position=position,
        metrics=metrics,
        freq_ratio=freq_ratio,
        percent_unique=percent_unique,
        zero_var=zero_var,
        nzv=nzv,
    )


def logratio_transfo(X, logratio="none", offset=0):
    """Apply a log-ratio transformation to a numeric matrix.

    Only ``"none"`` and ``"CLR"`` are supported. CLR follows mixOmics'
    ``clr.transfo`` (geometric mean computed row-wise after adding ``offset``).
    """
    values = _as_numeric_matrix(X, "X")
    if logratio not in ("none", "CLR"):
        raise ValueError(
            "Choose one of the two following logratio transformation: none or CLR"
        )
    if logratio == "none":
        return values.copy()

    if np.any(np.isnan(values) | (values < 0)):
        raise ValueError(
            "\nFor CLR transformation, data must be non-negative with no missing values\n"
        )
    if np.any(values == 0) and offset == 0:
        raise ValueError(
            "make sure you use pseudo counts before normalisation to avoid 0 values "
            "with log ratio transformation"
        )

    shifted = values + offset
    if shifted.shape[1] == 1:
        return np.log(shifted / shifted)
    geometric_mean = np.exp(np.mean(np.log(shifted), axis=1, keepdims=True))
    return np.log(shifted / geometric_mean)
