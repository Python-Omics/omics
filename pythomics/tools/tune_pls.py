# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tuning of the PLS family, ported from mixOmics.

The module implements ``tune.pls``, ``tune.spls``, ``tune.plsda`` and
``tune.splsda``: the number of components and the number of selected
variables are chosen with cross-validation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pythomics.models.pls import pls, plsda, spls, splsda
from pythomics.tools._cv import make_folds, match_arg
from pythomics.tools.metrics import DISTANCES, get_BER, get_confusion_matrix
from pythomics.tools.perf import (
    PerfPLSResult,
    _perf_pls_cv,
    _t_test_process,
    perf_pls,
    perf_plsda,
)

logger = logging.getLogger(__name__)


@dataclass
class TunePLSResult:
    """Result of a tuning run of the PLS family.

    Attributes
    ----------
    choice_keep_x : list of int or dict or None
        Number of X variables selected on every component; a dictionary per
        distance for the sparse models and ``None`` for the dense ones.
    choice_keep_y : list of int or None
        Number of Y variables selected on every component.
    choice_ncomp : int
        Number of components selected.
    error_rate : pandas.DataFrame
        Cross-validated error rate of every component and candidate.
    measures : pandas.DataFrame or None
        Performance measures of the selected model (regression).
    features : dict or None
        Stability of the selected variables.
    call : dict
        Arguments used for the tuning.
    """

    choice_keep_x: list | dict | None
    choice_keep_y: list | None
    choice_ncomp: int
    error_rate: pd.DataFrame | None = None
    measures: pd.DataFrame | None = None
    features: dict | None = None
    call: dict = field(default_factory=dict)

    def print(self):
        """Print and return a short report of the selection."""
        lines = [
            f"Selected number of components: {self.choice_ncomp}",
            f"Selected keepX: {self.choice_keep_x}",
        ]
        if self.choice_keep_y is not None:
            lines.append(f"Selected keepY: {self.choice_keep_y}")
        text = "\n".join(lines)
        print(text)
        return text

    def summary(self) -> dict:
        """Return the selection and the error rates as a dictionary."""
        return {
            "choice_keep_x": self.choice_keep_x,
            "choice_keep_y": self.choice_keep_y,
            "choice_ncomp": self.choice_ncomp,
            "error_rate": self.error_rate,
            "measures": self.measures,
            "call": dict(self.call),
        }


def _validated_matrix(values, name: str) -> np.ndarray:
    """Return the values as a two-dimensional float matrix."""
    if isinstance(values, (pd.DataFrame, pd.Series)):
        values = values.to_numpy()
    try:
        matrix = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be a numeric matrix.") from exc
    if matrix.ndim != 2:
        raise ValueError(f"'{name}' must be a numeric matrix.")
    return matrix


def _partitions(validation, folds, n, nrepeat, seed, folds_list):
    """Return the fold partitions of every repetition."""
    if validation == "loo" and nrepeat != 1:
        logger.warning(
            "Leave-One-Out validation does not need to be repeated: "
            "'nrepeat' is set to '1'."
        )
        nrepeat = 1
    partitions = []
    for repetition in range(nrepeat):
        repetition_seed = None if seed is None else seed + repetition
        partitions.append(
            make_folds(
                validation=validation,
                folds=folds,
                n=n,
                seed=repetition_seed,
                folds_list=folds_list,
            )
        )
    return partitions, nrepeat


def _da_error_rate(
    X: np.ndarray,
    truth: np.ndarray,
    classes: list,
    partitions,
    keep_x_candidates: list,
    distance: str,
    keep_x_previous: list,
    sparse: bool,
    component: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the error rate and the per-class error of every candidate.

    Parameters
    ----------
    X : numpy.ndarray
        The predictor matrix.
    truth : numpy.ndarray
        The true class of every sample.
    classes : list of str
        The levels of the outcome.
    partitions : list of list of numpy.ndarray
        The omitted indices of every fold and repetition.
    keep_x_candidates : list of int
        Number of X variables of every candidate.
    distance : str
        The distance used to classify the test rows.
    keep_x_previous : list of int
        Number of X variables of the previous components.
    sparse : bool
        Whether the sparse model is used; the dense model keeps every
        variable and only one candidate is evaluated.
    component : int
        Number of the component that is evaluated.

    Returns
    -------
    tuple of numpy.ndarray
        The error rate of every repetition and candidate, and the per-class
        error of every repetition and candidate.
    """
    n_samples = X.shape[0]
    n_repetitions = len(partitions)
    n_candidates = len(keep_x_candidates)
    error_rates = np.zeros((n_repetitions, n_candidates))
    class_errors = np.zeros((n_repetitions, n_candidates, len(classes)))
    for repetition, repetition_folds in enumerate(partitions):
        predicted = np.empty((n_samples, n_candidates), dtype=object)
        for fold in repetition_folds:
            omitted = np.asarray(fold, dtype=int)
            keep = np.setdiff1d(np.arange(n_samples), omitted)
            if sparse:
                for index, candidate in enumerate(keep_x_candidates):
                    keep_values = list(keep_x_previous) + [int(candidate)]
                    model = splsda(
                        X[keep],
                        truth[keep],
                        ncomp=len(keep_values),
                        keep_x=keep_values,
                    )
                    labels = model.predict(X[omitted], dist=distance)["class"][
                        distance
                    ]
                    predicted[omitted, index] = labels[:, len(keep_values) - 1]
            else:
                model = plsda(X[keep], truth[keep], ncomp=component)
                labels = model.predict(X[omitted], dist=distance)["class"][
                    distance
                ]
                predicted[omitted, 0] = labels[:, component - 1]
        for index in range(n_candidates):
            table = get_confusion_matrix(
                pd.Categorical(truth, categories=classes),
                predicted=predicted[:, index],
            )
            values = table.to_numpy()
            total = values.sum()
            error_rates[repetition, index] = (
                1.0 - np.trace(values) / total if total else np.nan
            )
            class_errors[repetition, index] = (
                (values.sum(axis=1) - np.diag(values)) / total
                if total
                else np.full(len(classes), np.nan)
            )
    return error_rates, class_errors


def _tune_da(
    X,
    Y,
    ncomp: int,
    dist: str,
    validation: str,
    folds: int | None,
    nrepeat: int,
    seed: int | None,
    folds_list,
    keep_x_grid,
    signif_threshold: float,
    sparse: bool,
) -> TunePLSResult:
    """Select the components and the variables of a discriminant PLS model."""
    distances = list(DISTANCES) if dist == "all" else [dist]
    X_values = _validated_matrix(X, "X")
    truth = np.asarray(Y, dtype=object)
    classes = sorted({str(value) for value in truth.tolist()})
    n_samples = X_values.shape[0]
    if keep_x_grid is None:
        keep_x_grid = [X_values.shape[1]]
    keep_x_grid = [int(value) for value in keep_x_grid]

    partitions, repetitions = _partitions(
        validation, folds, n_samples, nrepeat, seed, folds_list
    )

    chosen_keep_x = {distance: [] for distance in distances}
    error_rates = np.zeros((ncomp, len(distances), repetitions))
    for component in range(1, ncomp + 1):
        for distance_index, distance in enumerate(distances):
            rates, _ = _da_error_rate(
                X_values,
                truth,
                classes,
                partitions,
                keep_x_grid,
                distance,
                chosen_keep_x[distance],
                sparse,
                component,
            )
            means = rates.mean(axis=0)
            best = int(np.argmin(means))
            if sparse:
                chosen_keep_x[distance].append(keep_x_grid[best])
            error_rates[component - 1, distance_index, :] = rates[:, best]

    choice_ncomp = {}
    for distance_index, distance in enumerate(distances):
        rates = error_rates[:, distance_index, :]
        if repetitions > 2 and ncomp > 1:
            choice_ncomp[distance] = _t_test_process(
                rates, alpha=signif_threshold
            )
        else:
            choice_ncomp[distance] = int(np.argmin(rates.mean(axis=1))) + 1

    error_rate_frame = pd.DataFrame(
        error_rates.mean(axis=2),
        index=[f"comp{index + 1}" for index in range(ncomp)],
        columns=distances,
    )
    return TunePLSResult(
        choice_keep_x=chosen_keep_x if sparse else None,
        choice_keep_y=None,
        choice_ncomp=choice_ncomp[distances[0]],
        error_rate=error_rate_frame,
        call={
            "method": "splsda" if sparse else "plsda",
            "dist": distances,
            "validation": validation,
            "folds": folds if validation == "Mfold" and folds_list is None else None,
            "nrepeat": repetitions,
            "seed": seed,
            "keep_x_grid": keep_x_grid if sparse else None,
            "signif.threshold": signif_threshold,
            "n_obs": n_samples,
        },
    )


def tune_plsda(
    X,
    Y,
    ncomp: int = 2,
    dist: str = "all",
    validation: str = "Mfold",
    folds: int | None = 10,
    nrepeat: int = 1,
    seed: int | None = None,
    folds_list=None,
    signif_threshold: float = 0.01,
    **kwargs: Any,
) -> TunePLSResult:
    """Tune the number of components of a PLS-DA model.

    Python port of ``mixOmics::tune.plsda``. Every component is evaluated
    with the cross-validated error rate of the requested distance and the
    number of components is selected with the one-sided t-test of mixOmics.

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame
        Predictors and class vector.
    ncomp : int, default=2
        Maximum number of components to evaluate.
    dist : str, default="all"
        Distance used to classify the test rows.
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int, default=10
        Number of folds of the ``"Mfold"`` scheme.
    nrepeat : int, default=1
        Number of repetitions of the cross-validation.
    seed : int or None, default=None
        Seed of the fold generator.
    folds_list : sequence of index arrays, optional
        Explicit partitions of 0-based indices.
    signif_threshold : float, default=0.01
        Significance level of the t-test that selects the components.

    Returns
    -------
    TunePLSResult
        The selected components and the cross-validated error rates.
    """
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    return _tune_da(
        X,
        Y,
        ncomp=ncomp,
        dist=dist,
        validation=validation,
        folds=folds,
        nrepeat=nrepeat,
        seed=seed,
        folds_list=folds_list,
        keep_x_grid=None,
        signif_threshold=signif_threshold,
        sparse=False,
    )


def tune_splsda(
    X,
    Y,
    ncomp: int = 2,
    dist: str = "all",
    validation: str = "Mfold",
    folds: int | None = 10,
    nrepeat: int = 1,
    seed: int | None = None,
    folds_list=None,
    keep_x_grid=None,
    signif_threshold: float = 0.01,
    **kwargs: Any,
) -> TunePLSResult:
    """Tune the number of components and variables of an sPLS-DA model.

    Python port of ``mixOmics::tune.splsda``. The number of variables of
    every component is chosen with a grid search on the cross-validated
    error rate and the number of components is then selected with the
    one-sided t-test of mixOmics.

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame
        Predictors and class vector.
    ncomp : int, default=2
        Maximum number of components to evaluate.
    dist : str, default="all"
        Distance used to classify the test rows.
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int, default=10
        Number of folds of the ``"Mfold"`` scheme.
    nrepeat : int, default=1
        Number of repetitions of the cross-validation.
    seed : int or None, default=None
        Seed of the fold generator.
    folds_list : sequence of index arrays, optional
        Explicit partitions of 0-based indices.
    keep_x_grid : sequence of int, optional
        Numbers of X variables to try on every component.
    signif_threshold : float, default=0.01
        Significance level of the t-test that selects the components.

    Returns
    -------
    TunePLSResult
        The selected variables and components and the error rates.
    """
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    return _tune_da(
        X,
        Y,
        ncomp=ncomp,
        dist=dist,
        validation=validation,
        folds=folds,
        nrepeat=nrepeat,
        seed=seed,
        folds_list=folds_list,
        keep_x_grid=keep_x_grid,
        signif_threshold=signif_threshold,
        sparse=True,
    )


def tune_pls(
    X,
    Y,
    ncomp: int = 2,
    validation: str = "Mfold",
    folds: int | None = 10,
    nrepeat: int = 1,
    seed: int | None = None,
    folds_list=None,
    mode: str = "regression",
    scale: bool = True,
    **kwargs: Any,
) -> PerfPLSResult:
    """Tune a regression PLS model by cross-validating it.

    Python port of ``mixOmics::tune.pls``, which fits the model and returns
    its cross-validated performance measures.

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame
        Predictors and responses.
    ncomp : int, default=2
        Number of components of the model.
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int, default=10
        Number of folds of the ``"Mfold"`` scheme.
    nrepeat : int, default=1
        Number of repetitions of the cross-validation.
    seed : int or None, default=None
        Seed of the fold generator.
    folds_list : sequence of index arrays, optional
        Explicit partitions of 0-based indices.
    mode : str, default="regression"
        Deflation mode of the model.
    scale : bool, default=True
        Whether the columns are scaled.

    Returns
    -------
    PerfPLSResult
        The cross-validated performance measures of the model.
    """
    model = pls(
        X,
        Y,
        ncomp=ncomp,
        mode=mode,
        scale=scale,
        **kwargs,
    )
    return perf_pls(
        model,
        validation=validation,
        folds=folds,
        nrepeat=nrepeat,
        seed=seed,
        folds_list=folds_list,
    )


def tune_spls(
    X,
    Y,
    ncomp: int = 2,
    validation: str = "Mfold",
    folds: int | None = 10,
    nrepeat: int = 1,
    seed: int | None = None,
    folds_list=None,
    keep_x_grid=None,
    keep_y_grid=None,
    mode: str = "regression",
    scale: bool = True,
    **kwargs: Any,
) -> TunePLSResult:
    """Tune the number of components and variables of an sPLS model.

    Python port of ``mixOmics::tune.spls``. Every candidate of the
    ``keep_x_grid`` is cross-validated and the candidate with the best
    criterion is kept; the number of components is then selected with the
    one-sided t-test of mixOmics.

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame
        Predictors and responses.
    ncomp : int, default=2
        Maximum number of components to evaluate.
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int, default=10
        Number of folds of the ``"Mfold"`` scheme.
    nrepeat : int, default=1
        Number of repetitions of the cross-validation.
    seed : int or None, default=None
        Seed of the fold generator.
    folds_list : sequence of index arrays, optional
        Explicit partitions of 0-based indices.
    keep_x_grid : sequence of int, optional
        Numbers of X variables to try on every component.
    keep_y_grid : sequence of int, optional
        Numbers of Y variables to try on every component.
    mode : str, default="regression"
        Deflation mode of the model.
    scale : bool, default=True
        Whether the columns are scaled.

    Returns
    -------
    TunePLSResult
        The selected variables and components.
    """
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    X_values = _validated_matrix(X, "X")
    Y_values = _validated_matrix(Y, "Y")
    n_samples = X_values.shape[0]
    if keep_x_grid is None:
        keep_x_grid = [X_values.shape[1]]
    if keep_y_grid is None:
        keep_y_grid = [Y_values.shape[1]]
    keep_x_grid = [int(value) for value in keep_x_grid]
    keep_y_grid = [int(value) for value in keep_y_grid]

    partitions, repetitions = _partitions(
        validation, folds, n_samples, nrepeat, seed, folds_list
    )
    chosen_keep_x = []
    chosen_keep_y = []
    criterion = np.zeros((ncomp, len(keep_x_grid)))
    for component in range(1, ncomp + 1):
        for index, candidate in enumerate(keep_x_grid):
            keep_values = list(chosen_keep_x) + [candidate]
            model = spls(
                X_values,
                Y_values,
                ncomp=component,
                keep_x=keep_values,
                keep_y=list(chosen_keep_y) + [keep_y_grid[0]],
                mode=mode,
                scale=scale,
            )
            totals = []
            for repetition_folds in partitions:
                outcome = _perf_pls_cv(model, X_values, Y_values, repetition_folds)
                rss = outcome["rss"]
                press = outcome["press"]
                totals.append(
                    float(
                        np.mean(
                            1.0
                            - press.sum(axis=1) / rss[:component].sum(axis=1)
                        )
                    )
                )
            criterion[component - 1, index] = float(np.mean(totals))
        best = int(np.argmax(criterion[component - 1]))
        chosen_keep_x.append(keep_x_grid[best])
        chosen_keep_y.append(keep_y_grid[0])

    choice_ncomp = int(np.argmax(criterion.mean(axis=1))) + 1
    return TunePLSResult(
        choice_keep_x=chosen_keep_x,
        choice_keep_y=chosen_keep_y,
        choice_ncomp=choice_ncomp,
        error_rate=pd.DataFrame(
            criterion,
            index=[f"comp{index + 1}" for index in range(ncomp)],
            columns=[str(value) for value in keep_x_grid],
        ),
        call={
            "method": "spls",
            "validation": validation,
            "folds": folds if validation == "Mfold" and folds_list is None else None,
            "nrepeat": repetitions,
            "seed": seed,
            "keep_x_grid": keep_x_grid,
            "keep_y_grid": keep_y_grid,
            "n_obs": n_samples,
        },
    )
