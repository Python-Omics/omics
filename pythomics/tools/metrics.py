# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Classification metrics ported from mixOmics.

The module provides the confusion table and the Balanced Error Rate of
``mixOmics::get.confusion_matrix`` and ``mixOmics::get.BER``, and the
one-versus-rest AUC and ROC curve of ``mixOmics::auroc``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DISTANCES = ("max.dist", "centroids.dist", "mahalanobis.dist")


def _as_labels(values) -> np.ndarray:
    """Return the values as an array of strings, keeping the missing ones."""
    if isinstance(values, pd.Series) and isinstance(
        values.dtype, pd.CategoricalDtype
    ):
        return np.asarray(values.astype(object), dtype=object)
    array = np.asarray(values, dtype=object)
    missing = pd.isna(array)
    labels = np.asarray(
        [str(value) if not pd.isna(value) else value for value in array],
        dtype=object,
    )
    labels[missing] = None
    return labels


def _levels(values) -> list[str]:
    """Return the levels of a factor-like vector."""
    if isinstance(values, pd.Series) and isinstance(
        values.dtype, pd.CategoricalDtype
    ):
        return [str(level) for level in values.cat.categories]
    unique = pd.unique(pd.Series(_as_labels(values)))
    return sorted(str(value) for value in unique)


def get_confusion_matrix(truth, all_levels=None, predicted=None) -> pd.DataFrame:
    """Build the confusion table between true and predicted classes.

    Python port of ``mixOmics::get.confusion_matrix``. The table has one row
    per true class and one column per predicted class; a last column collects
    the missing predictions and is dropped when there are none.

    Parameters
    ----------
    truth : array-like or pandas.Series
        The true classes of the samples.
    all_levels : sequence of str, optional
        Levels of the outcome; defaults to the levels of ``truth``.
    predicted : array-like, optional
        The predicted classes; missing values are allowed.

    Returns
    -------
    pandas.DataFrame
        The confusion table, with the true classes as rows.

    Raises
    ------
    ValueError
        If ``truth`` and ``predicted`` have different lengths.
    """
    truth_values = _as_labels(truth)
    if predicted is None:
        raise ValueError("'predicted' must be supplied.")
    predicted_values = _as_labels(predicted)
    if truth_values.size != predicted_values.size:
        raise ValueError("'truth' and 'predicted' must be of same length")
    if all_levels is None:
        all_levels = _levels(truth)
    all_levels = [str(level) for level in all_levels]

    rows = len(all_levels)
    table = np.zeros((rows, rows + 1), dtype=float)
    for row in range(rows):
        selected = truth_values == all_levels[row]
        for column in range(rows):
            matches = predicted_values[selected] == all_levels[column]
            table[row, column] = float(np.sum(matches[~pd.isna(matches)]))
        table[row, rows] = float(np.sum(pd.isna(predicted_values[selected])))
    if not pd.isna(predicted_values).any():
        table = table[:, :rows]
    frame = pd.DataFrame(
        table,
        index=pd.Index(all_levels, name="truth"),
        columns=[f"predicted.as.{level}" for level in all_levels]
        + (["predicted.as.NA"] if pd.isna(predicted_values).any() else []),
    )
    return frame


def get_BER(confusion) -> float:
    """Return the Balanced Error Rate of a confusion matrix.

    Python port of ``mixOmics::get.BER``: the average of the per-class
    proportions of misclassified samples.

    Parameters
    ----------
    confusion : pandas.DataFrame or array-like
        The confusion table returned by :func:`get_confusion_matrix`.

    Returns
    -------
    float
        The Balanced Error Rate.
    """
    table = np.asarray(
        confusion.to_numpy() if isinstance(confusion, pd.DataFrame) else confusion,
        dtype=float,
    )
    levels = table.shape[0]
    off_diagonal = table.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    row_totals = table.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = np.where(row_totals > 0, off_diagonal.sum(axis=1) / row_totals, 0.0)
    return float(np.nansum(rates) / levels)


@dataclass
class AUROCRoc:
    """ROC curve of one class against the others.

    Attributes
    ----------
    specificity : numpy.ndarray
        The false positive rate in percent, from 0 to 100.
    sensitivity : numpy.ndarray
        The true positive rate in percent, from 0 to 100.
    auc : float
        The area under the curve.
    p_value : float
        The normal-approximation p-value of the AUC.
    """

    specificity: np.ndarray
    sensitivity: np.ndarray
    auc: float
    p_value: float


@dataclass
class AUROCResult:
    """Result of :func:`auroc`.

    Attributes
    ----------
    comp : dict
        ``{"Comp1": {"<class>": AUROCRoc}}`` with one curve per class and
        component, mirroring the output of ``mixOmics::auroc``.
    roc : pandas.DataFrame
        The concatenated ROC curves with the columns ``Specificity``,
        ``Sensitivity`` and ``Outcome``.
    auc : pandas.DataFrame
        The AUC of every class (rows) and component (columns).
    """

    comp: dict = field(default_factory=dict)
    roc: pd.DataFrame = field(default_factory=pd.DataFrame)
    auc: pd.DataFrame = field(default_factory=pd.DataFrame)


def _roc_curve(scores: np.ndarray, positive: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the ROC curve of a binary outcome, as ``mixOmics`` does.

    The direction is fixed to ``">"``: the positive class is the control, so a
    score above the threshold predicts the negative class. The thresholds are
    the midpoints between the distinct observed scores, and the sensitivity
    and specificity are the cumulative proportions of the cases below and of
    the controls above each threshold.
    """
    scores = np.asarray(scores, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    controls = scores[positive]
    cases = scores[~positive]
    if controls.size == 0 or cases.size == 0:
        raise ValueError(
            "Each ROC curve needs at least one sample of the class and of the others."
        )
    ordered = np.sort(np.unique(np.concatenate([controls, cases])))
    thresholds = (
        np.concatenate([[-np.inf], ordered]) + np.concatenate([ordered, [np.inf]])
    ) / 2.0
    sensitivity = np.empty(thresholds.size, dtype=float)
    specificity = np.empty(thresholds.size, dtype=float)
    sensitivity[0] = 0.0
    specificity[0] = 1.0
    for index in range(1, thresholds.size):
        sensitivity[index] = np.sum(cases < thresholds[index]) / cases.size
        specificity[index] = np.sum(controls > thresholds[index]) / controls.size
    if np.any(np.diff(specificity) < 0):
        sensitivity = sensitivity[::-1]
        specificity = specificity[::-1]
        thresholds = thresholds[::-1]
    # mixOmics computes the AUC before it reorders the sensitivities.
    differences = specificity[1:] - specificity[:-1]
    means = (sensitivity[1:] + sensitivity[:-1]) / 2.0
    auc = float(np.sum(means * differences))
    # mixOmics then reverses the sensitivities that share a specificity.
    grouped: list[list[int]] = []
    for index, value in enumerate(specificity):
        if grouped and specificity[grouped[-1][0]] == value:
            grouped[-1].append(index)
        else:
            grouped.append([index])
    reversed_sensitivity = []
    for group in grouped:
        reversed_sensitivity.extend(group[::-1])
    sensitivity = sensitivity[reversed_sensitivity]
    return specificity, sensitivity, auc


def auroc(
    scores,
    outcome,
    components=None,
    plot: bool = False,
) -> AUROCResult:
    """Compute the one-versus-rest AUC and ROC curves of a classifier.

    Python port of ``mixOmics::auroc`` for the PLS discriminant models. The
    scores are the predicted dummy variables of the model, one column per
    class; each class is compared against the others. When the scores have a
    third dimension, every component is analysed separately, as in R.

    Parameters
    ----------
    scores : array-like of shape (n_samples, n_classes) or (n_samples, n_classes, n_components)
        Predicted scores, one column per class.
    outcome : array-like of shape (n_samples,)
        The true class of every sample.
    components : int or sequence of int, optional
        Components to report; every component is used by default.
    plot : bool, default=False
        Kept for API compatibility with mixOmics; the plotting is not
        implemented and the flag is ignored.

    Returns
    -------
    AUROCResult
        The ROC curve and AUC of every requested component.

    Raises
    ------
    ValueError
        If the shapes do not match or a class has no sample.
    """
    score_array = np.asarray(scores, dtype=float)
    if score_array.ndim == 1:
        score_array = score_array.reshape(-1, 1)
    if score_array.ndim == 2:
        score_array = score_array[:, :, None]
    if score_array.ndim != 3:
        raise ValueError(
            "'scores' must have the shape (n_samples, n_classes, n_components)."
        )
    outcome_values = _as_labels(outcome)
    if score_array.shape[0] != outcome_values.size:
        raise ValueError(
            f"Factor outcome.test must be a factor with {score_array.shape[0]} elements."
        )
    classes = _levels(outcome)
    if score_array.shape[1] != len(classes):
        raise ValueError(
            "The number of score columns must match the number of outcome levels."
        )
    if components is None:
        components = list(range(1, score_array.shape[2] + 1))
    components = [int(component) for component in np.atleast_1d(components)]
    for component in components:
        if component < 1 or component > score_array.shape[2]:
            raise ValueError("'components' must be within the number of components.")

    result = AUROCResult()
    frames = []
    auc_rows = []
    for component in components:
        curves = []
        result.comp[f"Comp{component}"] = {}
        for index, level in enumerate(classes):
            positive = outcome_values == level
            specificity, sensitivity, auc = _roc_curve(
                score_array[:, index, component - 1], positive
            )
            standard_error = np.sqrt(
                (0.25 + (positive.sum() + (~positive).sum() - 2) * 0.0833333333)
                / (positive.sum() * (~positive).sum())
            )
            z_value = (auc - 0.5) / standard_error
            z_value = abs(z_value)
            p_value = float(2 * (1 - _standard_normal_cdf(z_value)))
            label = (
                f"{level} vs Other(s): {auc:.4g}"
                if len(classes) > 2
                else f"{classes[0]} vs {classes[1]}: {auc:.4g}"
            )
            result.comp[f"Comp{component}"][str(level)] = AUROCRoc(
                specificity=100.0 - 100.0 * specificity,
                sensitivity=100.0 * sensitivity,
                auc=auc,
                p_value=p_value,
            )
            auc_rows.append(
                {"class": str(level), "comp": f"Comp{component}", "auc": auc}
            )
            curves.append(
                pd.DataFrame(
                    {
                        "Specificity": 100.0 - 100.0 * specificity,
                        "Sensitivity": 100.0 * sensitivity,
                        "Outcome": label,
                    }
                )
            )
        frames.append(pd.concat(curves, ignore_index=True))
    result.roc = pd.concat(frames, ignore_index=True)
    auc_frame = pd.DataFrame(auc_rows)
    result.auc = auc_frame.pivot(index="class", columns="comp", values="auc")
    return result


def _standard_normal_cdf(value: float) -> float:
    """Return the standard normal cumulative distribution function."""
    from math import erf, sqrt

    return 0.5 * (1.0 + erf(value / sqrt(2.0)))
