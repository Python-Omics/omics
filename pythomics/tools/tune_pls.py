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

The selection of the variables follows the algorithm of mixOmics: the
components are tuned one after the other and every component reuses the
variables that were already selected.  The candidates of the grid are
cross-validated together and the candidate with the best criterion is kept.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pythomics.models.pls import pls, plsda, spls, splsda
from pythomics.tools._cv import make_folds, match_arg, resolve_folds
from pythomics.tools.metrics import DISTANCES, get_BER, get_confusion_matrix
from pythomics.tools.perf import (
    PerfPLSResult,
    PerfPLSDAResult,
    _column_correlations,
    _perf_pls_cv,
    _t_test_process,
    perf_pls,
    perf_plsda,
)

logger = logging.getLogger(__name__)

LIM_Q2 = 0.0975


@dataclass
class TunePLSResult:
    """Result of the tuning of a sparse discriminant PLS model.

    Attributes
    ----------
    choice_keep_x : list of int or dict
        Number of X variables selected on every component; a dictionary per
        distance for the discriminant models.
    choice_keep_y : list of int or None
        Number of Y variables selected on every component.
    choice_ncomp : int or dict or None
        Number of components selected; ``None`` when mixOmics does not select
        it, that is when fewer than three repetitions are used.
    error_rate : pandas.DataFrame
        Mean error rate of every candidate (rows) and component (columns).
    error_rate_sd : pandas.DataFrame
        Standard deviation of the error rate of every candidate.
    error_rate_all : dict
        Error rate of every candidate, component and repetition.
    error_rate_class : pandas.DataFrame
        Per-class error rate of the selected candidate.
    error_rate_class_all : dict
        Per-class error rate of every component and repetition.
    call : dict
        Arguments used for the tuning.
    """

    choice_keep_x: list
    choice_keep_y: list | None = None
    choice_ncomp: int | None = None
    error_rate: pd.DataFrame | None = None
    error_rate_sd: pd.DataFrame | None = None
    error_rate_all: dict | None = None
    error_rate_class: pd.DataFrame | None = None
    error_rate_class_all: dict | None = None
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
            "error_rate_all": self.error_rate_all,
            "error_rate_class": self.error_rate_class,
            "call": dict(self.call),
        }

    def plot(self, **kwargs):
        """Draw the error rates of the candidates, as ``plot`` does in mixOmics."""
        from pythomics.visualizations.plot_tune import plot_tune

        return plot_tune(self, **kwargs)


@dataclass
class TuneSPLSResult:
    """Result of the tuning of a sparse regression PLS model.

    Attributes
    ----------
    choice_keep_x : list of int
        Number of X variables selected on every component.
    choice_keep_y : list of int
        Number of Y variables selected on every component.
    choice_ncomp : int
        Number of components selected.
    measure_pred : pandas.DataFrame
        Criterion of every candidate, component and block.
    call : dict
        Arguments used for the tuning.
    """

    choice_keep_x: list
    choice_keep_y: list
    choice_ncomp: int
    measure_pred: pd.DataFrame
    call: dict = field(default_factory=dict)

    def print(self):
        """Print and return a short report of the selection."""
        text = "\n".join(
            [
                f"Selected number of components: {self.choice_ncomp}",
                f"Selected keepX: {self.choice_keep_x}",
                f"Selected keepY: {self.choice_keep_y}",
            ]
        )
        print(text)
        return text

    def summary(self) -> dict:
        """Return the selection and the criterion as a dictionary."""
        return {
            "choice_keep_x": self.choice_keep_x,
            "choice_keep_y": self.choice_keep_y,
            "choice_ncomp": self.choice_ncomp,
            "measure_pred": self.measure_pred,
            "call": dict(self.call),
        }

    def plot(self, **kwargs):
        """Draw the criterion of the candidates, as ``plot`` does in mixOmics."""
        from pythomics.visualizations.plot_tune import plot_tune

        return plot_tune(self, **kwargs)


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


def _partitions(
    validation: str,
    folds,
    n: int,
    nrepeat: int,
    seed: int | None,
    folds_list,
    labels=None,
) -> tuple[list, int]:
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
                labels=labels,
            )
        )
    return partitions, nrepeat


def _variable_mask(matrix: np.ndarray) -> np.ndarray:
    """Return the mask of the columns with a non-zero variance."""
    if matrix.shape[0] < 2:
        return np.ones(matrix.shape[1], dtype=bool)
    return np.asarray(np.var(matrix, axis=0, ddof=1) > 0)


def _da_error_rate(
    X: np.ndarray,
    truth: np.ndarray,
    classes: list,
    partitions,
    distance: str,
    component: int,
    keep_x: list,
    measure: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the error rate of every repetition for one candidate.

    The model is fitted on the training rows of every fold, the test rows are
    classified and the confusion matrix is computed over every sample, as in
    the internal ``MCVfold.spls`` routine of mixOmics.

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
    distance : str
        The distance used to classify the test rows.
    component : int
        Number of the component that is evaluated.
    keep_x : list of int
        Number of X variables of every component.
    measure : {"overall", "BER"}
        The measure used to summarise the errors.

    Returns
    -------
    tuple of numpy.ndarray
        The error rate of every repetition and the per-class error of every
        repetition.
    """
    n_samples = X.shape[0]
    n_repetitions = len(partitions)
    error_rates = np.zeros(n_repetitions)
    class_errors = np.zeros((n_repetitions, len(classes)))
    for repetition, repetition_folds in enumerate(partitions):
        predicted = np.empty(n_samples, dtype=object)
        for fold in repetition_folds:
            omitted = np.asarray(fold, dtype=int)
            keep = np.setdiff1d(np.arange(n_samples), omitted)
            variable = _variable_mask(X[keep])
            train_x = X[keep][:, variable]
            values = [min(int(value), int(variable.sum())) for value in keep_x]
            model = splsda(
                train_x,
                truth[keep],
                ncomp=len(values),
                keep_x=values,
            )
            labels = model.predict(X[omitted][:, variable], dist=distance)["class"][
                distance
            ]
            predicted[omitted] = labels[:, len(values) - 1]
        table = get_confusion_matrix(
            pd.Categorical(truth, categories=classes), predicted=predicted
        )
        values = table.to_numpy()
        total = values.sum()
        if measure == "BER":
            error_rates[repetition] = get_BER(table)
        else:
            error_rates[repetition] = (
                1.0 - np.trace(values) / total if total else np.nan
            )
        class_totals = values.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            class_errors[repetition] = np.where(
                class_totals > 0,
                (class_totals - np.diag(values)) / class_totals,
                np.nan,
            )
    return error_rates, class_errors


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


def tune_plsda(
    X,
    Y,
    ncomp: int = 2,
    dist="all",
    validation: str = "Mfold",
    folds: int | None = 10,
    nrepeat: int = 1,
    seed: int | None = None,
    folds_list=None,
    signif_threshold: float = 0.01,
    auc: bool = False,
    **kwargs: Any,
) -> PerfPLSDAResult:
    """Tune the number of components of a PLS-DA model.

    Python port of ``mixOmics::tune.plsda``, which returns the result of the
    performance assessment of the model.

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame
        Predictors and class vector.
    ncomp : int, default=2
        Maximum number of components to evaluate.
    dist : str or sequence of str, default="all"
        Distances used to classify the test rows.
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
    auc : bool, default=False
        Whether the mean AUC of every component is reported.

    Returns
    -------
    PerfPLSDAResult
        The cross-validated error rates of the model.
    """
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    model = plsda(X, Y, ncomp=ncomp, **kwargs)
    return perf_plsda(
        model,
        dist=dist,
        validation=validation,
        folds=folds,
        nrepeat=nrepeat,
        auc=auc,
        seed=seed,
        folds_list=folds_list,
        signif_threshold=signif_threshold,
    )


def tune_splsda(
    X,
    Y,
    ncomp: int = 2,
    dist="all",
    validation: str = "Mfold",
    folds: int | None = 10,
    nrepeat: int = 1,
    seed: int | None = None,
    folds_list=None,
    keep_x_grid=None,
    measure: str = "BER",
    signif_threshold: float = 0.01,
    **kwargs: Any,
) -> TunePLSResult:
    """Tune the number of components and variables of an sPLS-DA model.

    Python port of ``mixOmics::tune.splsda``.  The components are tuned one
    after the other: every component reuses the variables that were already
    selected and the candidates of ``keep_x_grid`` are cross-validated
    together.  The candidate with the lowest mean error rate is selected and
    the number of components is then chosen with the one-sided t-test of
    mixOmics.

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame
        Predictors and class vector.
    ncomp : int, default=2
        Maximum number of components to evaluate.
    dist : str or sequence of str, default="all"
        Distances used to classify the test rows.
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int, default=10
        Number of folds of the ``"Mfold"`` scheme.
    nrepeat : int, default=1
        Number of repetitions of the cross-validation.
    seed : int or None, default=None
        Seed of the fold generator.
    folds_list : sequence of index arrays, optional
        Explicit partitions of 0-based indices.  A nested sequence supplies
        one partition per component, as mixOmics draws new folds for every
        component.
    keep_x_grid : sequence of int, optional
        Numbers of X variables to try on every component.
    measure : {"BER", "overall"}, default="BER"
        The measure used to select the variables.
    signif_threshold : float, default=0.01
        Significance level of the t-test that selects the components.

    Returns
    -------
    TunePLSResult
        The selected variables and components and the error rates.
    """
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    measure = match_arg(measure, ("BER", "overall"), "measure")
    distances = list(DISTANCES) if dist == "all" else [dist]
    X_values = _validated_matrix(X, "X")
    truth = np.asarray(Y, dtype=object)
    classes = sorted({str(value) for value in truth.tolist()})
    n_samples = X_values.shape[0]
    if keep_x_grid is None:
        keep_x_grid = [X_values.shape[1]]
    grid = sorted({int(value) for value in keep_x_grid})

    component_folds = resolve_folds(
        folds_list,
        n_samples,
        shape=("component", "repetition"),
        counts={"component": ncomp, "repetition": nrepeat},
    )
    partitions = []
    for component in range(1, ncomp + 1):
        if component_folds is None:
            component_partitions, repetitions = _partitions(
                validation,
                folds,
                n_samples,
                nrepeat,
                seed,
                None,
                labels=truth,
            )
        else:
            component_partitions = component_folds[component - 1]
            repetitions = len(component_partitions)
        partitions.append(component_partitions)

    chosen = {distance: [] for distance in distances}
    error_rate = {
        distance: np.zeros((len(grid), ncomp)) for distance in distances
    }
    error_rate_sd = {
        distance: np.zeros((len(grid), ncomp)) for distance in distances
    }
    error_rate_all = {
        distance: np.zeros((len(grid), ncomp, repetitions))
        for distance in distances
    }
    class_error = {
        distance: np.zeros((len(classes), ncomp)) for distance in distances
    }
    class_error_all = {
        distance: np.zeros((len(classes), ncomp, repetitions))
        for distance in distances
    }

    for component in range(1, ncomp + 1):
        for distance_index, distance in enumerate(distances):
            for index, candidate in enumerate(grid):
                values = list(chosen[distance]) + [candidate]
                rates, classes_rates = _da_error_rate(
                    X_values,
                    truth,
                    classes,
                    partitions[component - 1],
                    distance,
                    component,
                    values,
                    measure,
                )
                error_rate_all[distance][index, component - 1, :] = rates
            means = error_rate_all[distance][:, component - 1, :].mean(axis=1)
            best = int(np.argmin(means))
            chosen[distance].append(grid[best])
            error_rate[distance][:, component - 1] = means
            if repetitions > 1:
                error_rate_sd[distance][:, component - 1] = error_rate_all[distance][
                    :, component - 1, :
                ].std(axis=1, ddof=1)
            rates, classes_rates = _da_error_rate(
                X_values,
                truth,
                classes,
                partitions[component - 1],
                distance,
                component,
                list(chosen[distance]),
                measure,
            )
            class_error_all[distance][:, component - 1, :] = classes_rates.T
            class_error[distance][:, component - 1] = classes_rates.mean(axis=0)

    choice_ncomp = {}
    if repetitions > 2 and ncomp > 1:
        for distance in distances:
            values = error_rate_all[distance]
            selected = np.asarray(
                [
                    values[grid.index(chosen[distance][component]), component, :]
                    for component in range(ncomp)
                ]
            )
            choice_ncomp[distance] = _t_test_process(
                selected.T, alpha=signif_threshold
            )
    else:
        for distance in distances:
            choice_ncomp[distance] = None

    error_rate_frame = pd.DataFrame(
        error_rate[distances[0]],
        index=[str(value) for value in grid],
        columns=[f"comp{index + 1}" for index in range(ncomp)],
    )
    error_rate_sd_frame = pd.DataFrame(
        error_rate_sd[distances[0]],
        index=[str(value) for value in grid],
        columns=[f"comp{index + 1}" for index in range(ncomp)],
    )
    error_rate_all_frames = {
        distance: {
            f"comp{component + 1}": pd.DataFrame(
                error_rate_all[distance][:, component, :],
                index=[str(value) for value in grid],
                columns=[f"nrep{repetition + 1}" for repetition in range(repetitions)],
            )
            for component in range(ncomp)
        }
        for distance in distances
    }
    class_error_frame = pd.DataFrame(
        class_error[distances[0]],
        index=classes,
        columns=[f"comp{index + 1}" for index in range(ncomp)],
    )
    class_error_all_frames = {
        distance: {
            f"comp{component + 1}": pd.DataFrame(
                class_error_all[distance][:, component, :],
                index=classes,
                columns=[f"nrep{repetition + 1}" for repetition in range(repetitions)],
            )
            for component in range(ncomp)
        }
        for distance in distances
    }
    return TunePLSResult(
        choice_keep_x=chosen,
        choice_keep_y=None,
        choice_ncomp=choice_ncomp,
        error_rate=error_rate_frame,
        error_rate_sd=error_rate_sd_frame,
        error_rate_all=error_rate_all_frames,
        error_rate_class=class_error_frame,
        error_rate_class_all=class_error_all_frames,
        call={
            "method": "splsda",
            "dist": distances,
            "validation": validation,
            "folds": folds if validation == "Mfold" and folds_list is None else None,
            "nrepeat": repetitions,
            "seed": seed,
            "keep_x_grid": grid,
            "measure": measure,
            "signif.threshold": signif_threshold,
            "n_obs": n_samples,
        },
    )


def _criterion_values(model, X, Y, folds, component) -> dict:
    """Return the criterion of one candidate of the regression tuning.

    The values are the correlations and the residual sums of squares of the
    training and the test predictions, as well as the total Q2, exactly the
    measures that ``tune.spls`` reads from the result of ``perf``.  The
    cross-validation uses the scaled data of the model, as the internal
    routine of mixOmics does.
    """
    outcome = _perf_pls_cv(
        model,
        np.asarray(model.X, dtype=float),
        np.asarray(model.Y, dtype=float),
        folds,
    )
    observed_x = np.asarray(model.variates["X"], dtype=float)
    observed_y = np.asarray(model.variates["Y"], dtype=float)
    n_samples = X.shape[0]
    index = component - 1
    t_predicted = outcome["t_predicted"][:, index]
    u_predicted = outcome["u_predicted"][:, index]
    rss = outcome["rss"]
    press = outcome["press"]
    total = 1.0 - press.sum(axis=1) / rss[: component].sum(axis=1)
    return {
        "cor.tpred": float(
            abs(_column_correlations(t_predicted[:, None], observed_x[:, index][:, None])[0])
        ),
        "cor.upred": float(
            abs(_column_correlations(u_predicted[:, None], observed_y[:, index][:, None])[0])
        ),
        "RSS.tpred": float(
            np.sum((t_predicted - observed_x[:, index]) ** 2) / (n_samples - 1)
        ),
        "RSS.upred": float(
            np.sum((u_predicted - observed_y[:, index]) ** 2) / (n_samples - 1)
        ),
        # The total Q2 of every component of the model, as mixOmics stores
        # it in the table of the candidates.
        "Q2.total": np.asarray(total, dtype=float),
    }


def _improved(optimum: np.ndarray, value: np.ndarray, measure: str, nrepeat: int) -> bool:
    """Return whether the candidate improves the current optimum.

    The test of mixOmics compares the candidate with the current optimum
    with a one-sided t-test when more than two repetitions are available and
    with the means otherwise.
    """
    if nrepeat > 2:
        from scipy import stats

        alternative = "less" if measure == "cor" else "greater"
        with np.errstate(invalid="ignore", divide="ignore"):
            try:
                p_value = stats.ttest_ind(
                    optimum,
                    value,
                    equal_var=False,
                    alternative=alternative,
                ).pvalue
            except ValueError:
                p_value = np.nan
        if not np.isfinite(p_value):
            improved = (
                np.mean(value) < np.mean(optimum)
                if measure == "cor"
                else np.mean(value) > np.mean(optimum)
            )
            return bool(improved)
        return bool(p_value < 0.05)
    if measure == "cor":
        return bool(np.mean(optimum) < np.mean(value))
    return bool(np.mean(optimum) > np.mean(value))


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
    measure: str = "cor",
    mode: str = "regression",
    scale: bool = True,
    tol: float = 1e-9,
    max_iter: int = 100,
    **kwargs: Any,
) -> TuneSPLSResult:
    """Tune the number of variables and components of an sPLS model.

    Python port of ``mixOmics::tune.spls``.  Every candidate of the joint
    grid of ``keep_x_grid`` and ``keep_y_grid`` is cross-validated and the
    criterion is compared with the current optimum with the one-sided t-test
    of mixOmics.  The components are tuned one after the other and every
    component reuses the variables that were already selected.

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
        Explicit partitions of 0-based indices.  A nested sequence supplies
        one partition per component and candidate.
    keep_x_grid : sequence of int, optional
        Numbers of X variables to try on every component.
    keep_y_grid : sequence of int, optional
        Numbers of Y variables to try on every component.
    measure : {"cor", "RSS"}, default="cor"
        The criterion used to select the variables.
    mode : str, default="regression"
        Deflation mode of the model.
    scale : bool, default=True
        Whether the columns are scaled.
    tol : float, default=1e-9
        Convergence tolerance of the sparse models, as in
        ``mixOmics::tune.spls``.
    max_iter : int, default=100
        Maximum number of iterations of the sparse models.

    Returns
    -------
    TuneSPLSResult
        The selected variables and components and the criterion of every
        candidate.
    """
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    measure = match_arg(measure, ("cor", "RSS"), "measure")
    X_values = _validated_matrix(X, "X")
    Y_values = _validated_matrix(Y, "Y")
    n_samples = X_values.shape[0]
    if keep_x_grid is None:
        keep_x_grid = [X_values.shape[1]]
    if keep_y_grid is None:
        keep_y_grid = [Y_values.shape[1]]
    grid_x = sorted({int(value) for value in keep_x_grid})
    grid_y = sorted({int(value) for value in keep_y_grid})

    n_candidates = len(grid_x) * len(grid_y)
    component_folds = resolve_folds(
        folds_list,
        n_samples,
        shape=("component", "candidate", "repetition"),
        counts={
            "component": ncomp,
            "candidate": n_candidates,
            "repetition": nrepeat,
        },
    )
    chosen_x: list[int] = []
    chosen_y: list[int] = []
    optimum = None
    records = []
    repetitions = nrepeat

    for component in range(1, ncomp + 1):
        candidates = []
        optimum = None
        for keep_x in grid_x:
            for keep_y in grid_y:
                if component_folds is None:
                    partitions, repetitions = _partitions(
                        validation,
                        folds,
                        n_samples,
                        nrepeat,
                        seed,
                        None,
                    )
                else:
                    index = (grid_x.index(keep_x) * len(grid_y)) + grid_y.index(keep_y)
                    partitions = component_folds[component - 1][index]
                    repetitions = len(partitions)
                values_x = list(chosen_x) + [keep_x]
                values_y = list(chosen_y) + [keep_y]
                model = spls(
                    X_values,
                    Y_values,
                    ncomp=component,
                    keep_x=values_x,
                    keep_y=values_y,
                    mode=mode,
                    scale=scale,
                    tol=tol,
                    max_iter=max_iter,
                )
                collected = {key: [] for key in (
                    "cor.tpred",
                    "cor.upred",
                    "RSS.tpred",
                    "RSS.upred",
                    "Q2.total",
                )}
                for repetition_folds in partitions:
                    outcome = _criterion_values(
                        model, X_values, Y_values, repetition_folds, component
                    )
                    for key, value in outcome.items():
                        collected[key].append(value)
                candidates.append(
                    {
                        "keep_x": keep_x,
                        "keep_y": keep_y,
                        "values": {
                            key: np.asarray(values, dtype=float)
                            for key, values in collected.items()
                        },
                    }
                )
        selected = _select_candidates(
            candidates, measure, repetitions, mode, component, optimum
        )
        optimum = selected
        chosen_x.append(selected["keep_x"])
        chosen_y.append(selected["keep_y"])
        for candidate in candidates:
            # In mixOmics the 'u' block holds the responses and the 't'
            # block the predictors, so 'u' reads the measures of the
            # responses and 't' the measures of the predictors.
            for block, key in (("u", "upred"), ("t", "tpred")):
                for criterion in ("cor", "RSS"):
                    values = candidate["values"][f"{criterion}.{key}"]
                    records.append(
                        {
                            "comp": component,
                            "keepX": candidate["keep_x"],
                            "keepY": candidate["keep_y"],
                            "V": block,
                            "measure": criterion,
                            "optimum.keepA": candidate is selected,
                            "value.v": values,
                            "value.Q2.total": candidate["values"]["Q2.total"],
                        }
                    )

    choice_ncomp = _choice_ncomp_q2(records, ncomp, grid_x, grid_y)
    measure_pred = pd.DataFrame(
        [
            {
                "comp": record["comp"],
                "keepX": record["keepX"],
                "keepY": record["keepY"],
                "V": record["V"],
                "measure": record["measure"],
                "optimum.keepA": record["optimum.keepA"],
                "mean": float(np.mean(record["value.v"])),
                "sd": float(np.std(record["value.v"], ddof=1))
                if record["value.v"].size > 1
                else float("nan"),
                "value.Q2.total": float(np.mean(record["value.Q2.total"])),
            }
            for record in records
        ]
    )
    return TuneSPLSResult(
        choice_keep_x=chosen_x,
        choice_keep_y=chosen_y,
        choice_ncomp=choice_ncomp,
        measure_pred=measure_pred,
        call={
            "method": "spls",
            "validation": validation,
            "folds": folds if validation == "Mfold" and folds_list is None else None,
            "nrepeat": repetitions,
            "seed": seed,
            "keep_x_grid": grid_x,
            "keep_y_grid": grid_y,
            "measure": measure,
            "mode": mode,
            "n_obs": n_samples,
        },
    )


def _select_candidates(candidates, measure, repetitions, mode, component, optimum):
    """Select the best candidate of one component.

    The candidates are visited in the order of the grid, the one that
    improves the current optimum becomes the new optimum and the comparison
    uses the one-sided t-test of mixOmics.
    """
    if optimum is None:
        return candidates[0]
    current = optimum
    for candidate in candidates:
        offset = np.linspace(1, 2, repetitions) / 1e6
        values_u = candidate["values"][f"{measure}.upred"] + offset
        values_t = candidate["values"][f"{measure}.tpred"] + offset
        optimum_u = current["values"][f"{measure}.upred"] + offset
        optimum_t = current["values"][f"{measure}.tpred"] + offset
        improved_u = _improved(optimum_u, values_u, measure, repetitions)
        improved_t = _improved(optimum_t, values_t, measure, repetitions)
        improved = improved_u and improved_t if mode == "canonical" else improved_u
        if improved:
            current = candidate
    return current


def _choice_ncomp_q2(records, ncomp, grid_x, grid_y) -> int:
    """Select the number of components with the Q2 criterion of mixOmics.

    The rule of ``tune.spls`` compares the total Q2 of every component with
    the threshold 0.0975 and keeps the first component that drops below it.
    """
    keep_x = grid_x[-1]
    keep_y = grid_y[-1]
    choice = 1
    for component in range(1, ncomp + 1):
        values = [
            float(np.mean(record["value.Q2.total"]))
            for record in records
            if record["comp"] == component
            and record["keepX"] == keep_x
            and record["keepY"] == keep_y
            and record["V"] == "u"
        ]
        if not values:
            continue
        if float(np.mean(values)) >= LIM_Q2:
            choice = component + 1
    return choice
