# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Performance assessment of the PLS family, ported from mixOmics.

The module implements the cross-validated performance measures of
``mixOmics::perf`` for the regression models (``pls``/``spls``) and for the
discriminant models (``plsda``/``splsda``).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pythomics.models.pls import spls, splsda
from pythomics.tools._cv import make_folds, match_arg, resolve_folds
from pythomics.tools.metrics import DISTANCES, get_BER, get_confusion_matrix

logger = logging.getLogger(__name__)

MEASURES = ("overall", "BER")


@dataclass
class PerfPLSResult:
    """Cross-validated performance of a regression PLS model.

    Attributes
    ----------
    measures : pandas.DataFrame
        Long table with the columns ``measure``, ``feature``, ``comp``,
        ``value`` and ``nrep``.
    features : dict or None
        Feature stability per block and component, for sparse models.
    call : dict
        Arguments used for the assessment.
    """

    measures: pd.DataFrame
    features: dict | None = None
    call: dict = field(default_factory=dict)

    def print(self):
        """Print and return a short report of the measures."""
        text = "\n".join(
            [
                "Performance measures:",
                self.measures.to_string(index=False),
            ]
        )
        print(text)
        return text

    def summary(self) -> dict:
        """Return the measures and the feature stability as a dictionary."""
        return {
            "measures": self.measures,
            "features": self.features,
            "call": dict(self.call),
        }

    def plot(self, **kwargs):
        """Draw the performance measures, as ``plot`` does in mixOmics."""
        from pythomics.visualizations.plot_perf import plot_perf

        return plot_perf(self, **kwargs)


@dataclass
class PerfPLSDAResult:
    """Cross-validated performance of a discriminant PLS model.

    Attributes
    ----------
    error_rate : pandas.DataFrame
        Mean overall error rate per component (rows) and distance (columns).
    error_rate_ber : pandas.DataFrame
        Mean Balanced Error Rate per component and distance.
    error_rate_sd : pandas.DataFrame
        Standard deviation of the error rate per component and distance.
    error_rate_ber_sd : pandas.DataFrame
        Standard deviation of the balanced error rate per component and
        distance.
    error_rate_all : pandas.DataFrame
        Error rate of every repetition.
    error_rate_class : dict
        Mean per-class error rate for the ``"overall"`` measure, per
        distance.
    error_rate_class_all : dict
        Per-class error rate of every repetition and distance.
    predict : dict
        Predicted scores per component.
    classes : dict
        Predicted classes per distance.
    choice_ncomp : pandas.DataFrame
        Selected number of components per measure and distance.
    auc : pandas.DataFrame or None
        Mean AUC per component, when ``auc=True``.
    features : dict or None
        Feature stability per component, for sparse models.
    call : dict
        Arguments used for the assessment.
    """

    error_rate: pd.DataFrame
    error_rate_ber: pd.DataFrame
    error_rate_sd: pd.DataFrame
    error_rate_ber_sd: pd.DataFrame
    error_rate_all: pd.DataFrame
    error_rate_ber_all: dict
    error_rate_class: dict
    error_rate_class_all: dict
    predict: dict
    classes: dict
    choice_ncomp: pd.DataFrame
    auc: pd.DataFrame | None = None
    features: dict | None = None
    call: dict = field(default_factory=dict)

    def print(self):
        """Print and return a short report of the error rates."""
        text = "\n".join(
            [
                "Error rate (overall):",
                self.error_rate.to_string(),
                "Error rate (BER):",
                self.error_rate_ber.to_string(),
                "Selected number of components:",
                self.choice_ncomp.to_string(),
            ]
        )
        print(text)
        return text

    def summary(self) -> dict:
        """Return the error rates and the selected components."""
        return {
            "error_rate": self.error_rate,
            "error_rate_ber": self.error_rate_ber,
            "error_rate_sd": self.error_rate_sd,
            "error_rate_all": self.error_rate_all,
            "error_rate_class": self.error_rate_class,
            "choice_ncomp": self.choice_ncomp,
            "call": dict(self.call),
        }

    def plot(self, **kwargs):
        """Draw the error rates, as ``plot`` does in mixOmics."""
        from pythomics.visualizations.plot_perf import plot_perf

        return plot_perf(self, **kwargs)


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


def _variable_mask(matrix: np.ndarray) -> np.ndarray:
    """Return the mask of the columns with a non-zero variance.

    The internal ``MCVfold`` routine of mixOmics removes the columns whose
    variance is exactly zero on the training rows of every fold.  The variance
    ignores the missing values, as ``matrixStats::colVars`` does.
    """
    if matrix.shape[0] < 2:
        return np.ones(matrix.shape[1], dtype=bool)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
        variance = np.nanvar(matrix, axis=0, ddof=1)
    return np.asarray(variance > 0)


def _nzv_mask(matrix: np.ndarray) -> np.ndarray:
    """Return the mask of the columns that are kept by the regression CV.

    The cross-validation of the regression models removes the columns whose
    variance on the training rows is not larger than the machine epsilon, as
    the internal ``.perf.mixo_pls_cv`` routine of mixOmics does.  A column
    with missing values has no variance in R and is therefore kept.
    """
    if matrix.shape[0] < 2:
        return np.ones(matrix.shape[1], dtype=bool)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
        variance = np.nanvar(matrix, axis=0)
    keep = variance > np.finfo(float).eps
    return np.asarray(np.where(np.isnan(variance), True, keep))


def _column_correlations(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return the correlation of every column of ``left`` and ``right``.

    R's ``cor`` always treats the columns as variables, while
    ``numpy.corrcoef`` treats the rows of a two-dimensional input as
    variables, so the correlation is computed explicitly here.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left_centered = left - left.mean(axis=0)
    right_centered = right - right.mean(axis=0)
    numerator = np.sum(left_centered * right_centered, axis=0)
    denominator = np.sqrt(
        np.sum(left_centered ** 2, axis=0) * np.sum(right_centered ** 2, axis=0)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def _regression_scores(matrix: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Return the regression coefficients of ``matrix`` on ``scores``."""
    denominator = float(scores @ scores)
    if denominator == 0:
        return np.zeros(matrix.shape[1], dtype=float)
    return (matrix.T @ scores) / denominator


def _rss_profile(result, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Return the residual sum of squares after each component."""
    n_samples = X.shape[0]
    n_components = int(result.ncomp)
    mode = result.mode
    canonical = mode == "canonical"
    width = X.shape[1] if canonical else Y.shape[1]
    rss = np.zeros((n_components + 1, width), dtype=float)
    rss[0] = n_samples - 1.0

    global_x = X.copy()
    global_y = Y.copy()
    for component in range(n_components):
        scores_x = np.asarray(result.variates["X"], dtype=float)[:, component]
        scores_y = np.asarray(result.variates["Y"], dtype=float)[:, component]
        loadings_y = np.asarray(result.loadings["Y"], dtype=float)[:, component]
        coefficients_x = _regression_scores(global_x, scores_x)
        global_x = global_x - np.outer(scores_x, coefficients_x)
        if mode == "classic":
            global_y = global_y - np.outer(scores_x, loadings_y)
        elif mode == "regression":
            global_y = global_y - np.outer(
                scores_x, _regression_scores(global_y, scores_x)
            )
        elif mode == "canonical":
            global_y = global_y - np.outer(
                scores_y, _regression_scores(global_y, scores_y)
            )
        rss[component + 1] = (
            np.sum(global_x ** 2, axis=0)
            if canonical
            else np.sum(global_y ** 2, axis=0)
        )
    return rss


def _perf_pls_cv(result, X: np.ndarray, Y: np.ndarray, folds) -> dict:
    """Run one cross-validation pass for a regression PLS model.

    Python counterpart of the internal ``.perf.mixo_pls_cv`` of mixOmics:
    every fold refits a one-component sparse PLS model on the training rows,
    predicts the test rows and deflates the blocks component after component.
    """
    n_samples, n_features = X.shape
    n_targets = Y.shape[1]
    n_components = int(result.ncomp)
    mode = result.mode
    canonical = mode == "canonical"
    sparse = "keep_x" in result.call

    if sparse:
        keep_x = np.asarray(result.keep_x, dtype=int)
        keep_y = np.asarray(result.keep_y, dtype=int)
    else:
        keep_x = np.repeat(n_features, n_components)
        keep_y = np.repeat(n_targets, n_components)

    squared_error = np.zeros((n_samples, n_targets, n_components))
    predicted = np.zeros((n_samples, n_targets, n_components))
    press = [
        np.full((n_samples, n_features if canonical else n_targets), np.nan)
        for _ in range(n_components)
    ]
    t_predicted = np.zeros((n_samples, n_components))
    u_predicted = np.zeros((n_samples, n_components))
    stability_x = np.zeros((n_features, n_components))
    stability_y = np.zeros((n_targets, n_components))

    for fold in folds:
        omitted = np.asarray(fold, dtype=int)
        keep = np.setdiff1d(np.arange(n_samples), omitted)
        train_x = X[keep].copy()
        train_y = Y[keep].copy()
        test_x = X[omitted].copy()
        test_y = Y[omitted].copy()

        for component in range(n_components):
            variable_x = _nzv_mask(train_x)
            variable_y = _nzv_mask(train_y)
            keep_x_component = int(keep_x[component])
            keep_y_component = int(keep_y[component])
            if keep_x_component > int(variable_x.sum()):
                keep_x_component = int(variable_x.sum())
            if keep_y_component > int(variable_y.sum()):
                keep_y_component = int(variable_y.sum())

            model = spls(
                train_x[:, variable_x],
                train_y[:, variable_y],
                ncomp=1,
                mode=mode,
                keep_x=[keep_x_component],
                keep_y=[keep_y_component],
                near_zero_var=False,
                scale=bool(result.scale),
                max_iter=int(result.max_iter),
                tol=float(result.tol),
            )
            prediction = model.predict(test_x[:, variable_x])["predict"][:, :, 0]
            if np.isnan(prediction).any():
                raise ValueError("Predicted Y values include NA")
            squared_error[np.ix_(omitted, variable_y, [component])] = (
                (test_y[:, variable_y] - prediction) ** 2
            )[:, :, None]
            predicted[np.ix_(omitted, variable_y, [component])] = prediction[:, :, None]

            scores_cv = np.asarray(model.variates["X"], dtype=float)[:, 0]
            scores_cv_y = np.asarray(model.variates["Y"], dtype=float)[:, 0]
            loadings_cv = np.asarray(model.loadings["X"], dtype=float)[:, 0]
            loadings_cv_y = np.asarray(model.loadings["Y"], dtype=float)[:, 0]

            coefficients_cv = _regression_scores(train_x, scores_cv_y)
            coefficients_cv_y = _regression_scores(train_y, scores_cv)
            coefficients_cv_e = _regression_scores(train_y, scores_cv_y)

            t_pred = test_x @ loadings_cv
            t_predicted[omitted, component] = t_pred
            b_pred = test_y.T @ t_pred
            u_predicted[omitted, component] = test_y[:, variable_y] @ loadings_cv_y

            train_x = train_x - np.outer(scores_cv, coefficients_cv)
            test_x = test_x - np.outer(t_pred, coefficients_cv)
            if mode == "classic":
                train_y[:, variable_y] -= np.outer(scores_cv, loadings_cv_y)
                test_y[:, variable_y] -= np.outer(t_pred, loadings_cv_y)
            elif mode == "regression":
                train_y -= np.outer(scores_cv, coefficients_cv_y)
                test_y[:, variable_y] -= prediction
            elif mode == "canonical":
                train_y -= np.outer(scores_cv_y, coefficients_cv_e)
                test_y -= np.outer(test_y[:, variable_y] @ loadings_cv_y, coefficients_cv_e)

            if canonical:
                press[component][omitted] = test_x
            else:
                press[component][omitted] = test_y

            if sparse:
                selected = model.select_var(comp=1)
                selected_x = selected["X"]["name"]
                selected_y = selected["Y"]["name"]
                stability_x[:, component] += np.isin(
                    np.asarray(model.names["colnames"]["X"])[variable_x], selected_x
                ) / len(folds)
                stability_y[:, component] += np.isin(
                    np.asarray(model.names["colnames"]["Y"])[variable_y], selected_y
                ) / len(folds)

    rss = _rss_profile(result, X, Y)
    press_inside = np.array(
        [np.sum(press[component] ** 2, axis=0) for component in range(n_components)]
    )
    return {
        "squared_error": squared_error,
        "predicted": predicted,
        "press": press_inside,
        "rss": rss,
        "t_predicted": t_predicted,
        "u_predicted": u_predicted,
        "stability_x": stability_x,
        "stability_y": stability_y,
    }


def _measure_rows(
    measure: str,
    values: np.ndarray,
    features: np.ndarray,
    components,
    repetition: int,
) -> list[dict]:
    """Return the long-format rows of one measure.

    Parameters
    ----------
    measure : str
        Name of the measure.
    values : numpy.ndarray
        The value of every row.
    features : numpy.ndarray
        The feature of every row.
    components : int or numpy.ndarray
        The component label of every row.
    repetition : int
        Index of the repetition, starting at one.
    """
    labels = np.atleast_1d(np.asarray(components, dtype=object))
    if labels.size == 1 and len(features) > 1:
        labels = np.repeat(labels, len(features))
    rendered = [
        str(int(label) + 1) if isinstance(label, (int, np.integer)) else str(label)
        for label in labels
    ]
    return [
        {
            "measure": measure,
            "feature": str(features[index]),
            "comp": rendered[index],
            "value": float(values[index]),
            "nrep": repetition + 1,
        }
        for index in range(len(features))
    ]


def _sorted_stability(values: np.ndarray, names: np.ndarray) -> pd.Series:
    """Return the stability of the variables sorted as mixOmics sorts them.

    The internal routines of mixOmics group the stability by variable name,
    which sorts the variables alphabetically, and then sort the values in
    decreasing order with ``sort(..., decreasing = TRUE)``, which keeps the
    alphabetical order of the variables that are tied.
    """
    values = np.asarray(values, dtype=float)
    names = np.asarray(names)
    alphabetical = np.argsort(names, kind="stable")
    order = alphabetical[np.argsort(-values[alphabetical], kind="stable")]
    return pd.Series(values[order], index=names[order])


def perf_pls(
    result,
    validation: str = "Mfold",
    folds: int | None = 10,
    nrepeat: int = 1,
    seed: int | None = None,
    folds_list=None,
    n_jobs: int = 1,
) -> PerfPLSResult:
    """Assess the cross-validated performance of a regression PLS model.

    Python port of ``mixOmics::perf.mixo_pls``. The measures are the mean
    squared error of prediction (MSEP), its root, the squared correlation
    between the observations and the predictions (R2), the prediction error
    sum of squares (PRESS), the residual sum of squares (RSS), the Q2
    criterion and its total, and the correlations between the predicted and
    the observed components.

    Parameters
    ----------
    result : PLSResult
        The fitted regression model.
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int, default=10
        Number of folds of the ``"Mfold"`` scheme.
    nrepeat : int, default=1
        Number of repetitions of the cross-validation.
    seed : int or None, default=None
        Seed of the fold generator.
    folds_list : sequence of index arrays, optional
        Explicit partitions of 0-based indices, reused by every repetition.
    n_jobs : int, default=1
        Number of parallel jobs.

    Returns
    -------
    PerfPLSResult
        The performance measures and, for sparse models, the feature
        stability.

    Raises
    ------
    ValueError
        If the model cannot be assessed, for example in ``"invariant"`` mode
        or with missing values.
    """
    if result.mode == "invariant":
        raise ValueError(
            "'perf' is only available for (s)pls with modes: 'regression', "
            "'canonical' or 'classic'.  Object has mode 'invariant'"
        )
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    X = _validated_matrix(result.X, "X")
    Y = _validated_matrix(result.Y, "Y")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("unequal number of rows in 'X' and 'Y'.")
    if np.isnan(X).any() or np.isnan(Y).any():
        raise ValueError(
            "missing data in 'X' and/or 'Y'. Use 'nipals' for dealing with NAs."
        )

    n_samples = X.shape[0]
    n_components = int(result.ncomp)
    target_names = np.asarray(result.names["colnames"]["Y"])
    partitions = []
    repetitions = nrepeat
    if validation == "loo" and repetitions != 1:
        logger.warning(
            "Leave-One-Out validation does not need to be repeated: "
            "'nrepeat' is set to '1'."
        )
        repetitions = 1
    explicit = resolve_folds(
        folds_list,
        n_samples,
        shape=("repetition",),
        counts={"repetition": repetitions},
    )
    for repetition in range(repetitions):
        if explicit is not None:
            partitions.append(explicit[repetition])
            continue
        repetition_seed = None if seed is None else seed + repetition
        partitions.append(
            make_folds(
                validation=validation,
                folds=folds,
                n=n_samples,
                seed=repetition_seed,
                folds_list=None,
            )
        )
    if validation == "loo":
        partitions = partitions[:1]
        repetitions = 1

    rows = []
    stability_x = []
    stability_y = []
    for repetition, repetition_folds in enumerate(partitions):
        outcome = _perf_pls_cv(result, X, Y, repetition_folds)
        rss = outcome["rss"]
        press = outcome["press"]
        if result.mode != "canonical":
            for component in range(n_components):
                mse = np.mean(outcome["squared_error"][:, :, component], axis=0)
                correlation = _column_correlations(
                    np.asarray(result.Y, dtype=float),
                    outcome["predicted"][:, :, component],
                )
                rows.extend(
                    _measure_rows(
                        "MSEP", mse, target_names, component, repetition
                    )
                )
                rows.extend(
                    _measure_rows(
                        "RMSEP",
                        np.sqrt(mse),
                        target_names,
                        component,
                        repetition,
                    )
                )
                rows.extend(
                    _measure_rows(
                        "R2",
                        np.asarray(correlation, dtype=float) ** 2,
                        target_names,
                        component,
                        repetition,
                    )
                )
        for component in range(n_components):
            if result.mode != "canonical":
                rows.extend(
                    _measure_rows(
                        "Q2",
                        1.0 - press[component] / rss[component],
                        target_names,
                        component,
                        repetition,
                    )
                )
        total = 1.0 - press.sum(axis=1) / rss[:n_components].sum(axis=1)
        rows.extend(
            _measure_rows(
                "Q2.total",
                total,
                np.asarray(["Y"] * n_components),
                np.asarray([str(index + 1) for index in range(n_components)]),
                repetition,
            )
        )
        for component in range(n_components):
            rows.extend(
                _measure_rows(
                    "RSS",
                    rss[component + 1],
                    np.asarray([str(index + 1) for index in range(Y.shape[1])]),
                    component,
                    repetition,
                )
            )
            rows.extend(
                _measure_rows(
                    "PRESS",
                    press[component],
                    np.asarray([str(index + 1) for index in range(Y.shape[1])]),
                    component,
                    repetition,
                )
            )
        if result.mode != "canonical" and Y.shape[1] > 1:
            observed_x = np.asarray(result.variates["X"], dtype=float)
            observed_y = np.asarray(result.variates["Y"], dtype=float)
            for component in range(n_components):
                correlation_x = np.abs(
                    np.corrcoef(
                        outcome["t_predicted"][:, component], observed_x[:, component]
                    )[0, 1]
                )
                correlation_y = np.abs(
                    np.corrcoef(
                        outcome["u_predicted"][:, component], observed_y[:, component]
                    )[0, 1]
                )
                rows.extend(
                    _measure_rows(
                        "cor.tpred",
                        np.asarray([correlation_x]),
                        np.asarray(["Y"]),
                        np.asarray([str(component + 1)]),
                        repetition,
                    )
                )
                rows.extend(
                    _measure_rows(
                        "cor.upred",
                        np.asarray([correlation_y]),
                        np.asarray(["Y"]),
                        np.asarray([str(component + 1)]),
                        repetition,
                    )
                )
                rows.extend(
                    _measure_rows(
                        "RSS.tpred",
                        np.asarray(
                            [
                                np.sum(
                                    (
                                        outcome["t_predicted"][:, component]
                                        - observed_x[:, component]
                                    )
                                    ** 2
                                )
                                / (n_samples - 1)
                            ]
                        ),
                        np.asarray(["Y"]),
                        np.asarray([str(component + 1)]),
                        repetition,
                    )
                )
                rows.extend(
                    _measure_rows(
                        "RSS.upred",
                        np.asarray(
                            [
                                np.sum(
                                    (
                                        outcome["u_predicted"][:, component]
                                        - observed_y[:, component]
                                    )
                                    ** 2
                                )
                                / (n_samples - 1)
                            ]
                        ),
                        np.asarray(["Y"]),
                        np.asarray([str(component + 1)]),
                        repetition,
                    )
                )
        if "keep_x" in result.call:
            stability_x.append(outcome["stability_x"])
            stability_y.append(outcome["stability_y"])

    measures = pd.DataFrame(rows)
    features = None
    if stability_x:
        stacked_x = np.mean(np.stack(stability_x, axis=0), axis=0)
        stacked_y = np.mean(np.stack(stability_y, axis=0), axis=0)
        features = {
            "stability.X": {
                f"comp{index + 1}": _sorted_stability(
                    stacked_x[:, index], np.asarray(result.names["colnames"]["X"])
                )
                for index in range(stacked_x.shape[1])
            },
            "stability.Y": {
                f"comp{index + 1}": _sorted_stability(
                    stacked_y[:, index], np.asarray(result.names["colnames"]["Y"])
                )
                for index in range(stacked_y.shape[1])
            },
        }
    return PerfPLSResult(
        measures=measures,
        features=features,
        call={
            "validation": validation,
            "folds": folds if validation == "Mfold" and folds_list is None else None,
            "nrepeat": repetitions,
            "seed": seed,
            "n_jobs": n_jobs,
            "n_obs": n_samples,
        },
    )


def _error_rates(truth, predicted, levels) -> tuple[float, float, np.ndarray]:
    """Return the overall error rate, the BER and the per-class error rates.

    The per-class error follows mixOmics: the number of samples of a class
    that were misclassified divided by the number of samples of the class.
    """
    table = get_confusion_matrix(
        pd.Categorical(truth, categories=levels), predicted=predicted
    )
    values = table.to_numpy()
    total = values.sum()
    overall = float(1.0 - np.trace(values) / total) if total else float("nan")
    ber = get_BER(table)
    class_totals = values.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_class = np.where(
            class_totals > 0,
            (class_totals - np.diag(values)) / class_totals,
            np.nan,
        )
    return overall, ber, per_class


def perf_plsda(
    result,
    dist="all",
    validation: str = "Mfold",
    folds: int | None = 10,
    nrepeat: int = 1,
    auc: bool = False,
    seed: int | None = None,
    folds_list=None,
    signif_threshold: float = 0.01,
) -> PerfPLSDAResult:
    """Assess the cross-validated performance of a discriminant PLS model.

    Python port of ``mixOmics::perf.mixo_plsda``. For every component the model
    is refitted on the training rows of each fold and the test rows are
    classified with each requested distance. The reported measures are the
    overall error rate, the Balanced Error Rate, the per-class error rates and
    the number of components selected by the one-sided t-test of mixOmics.

    Parameters
    ----------
    result : PLSResult
        The fitted discriminant model.
    dist : str or sequence of str, default="all"
        Distances used to classify the test rows.
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int, default=10
        Number of folds of the ``"Mfold"`` scheme.
    nrepeat : int, default=1
        Number of repetitions of the cross-validation.
    auc : bool, default=False
        Whether the mean AUC of every component is reported.
    seed : int or None, default=None
        Seed of the fold generator.
    folds_list : sequence of index arrays, optional
        Explicit partitions of 0-based indices, reused by every repetition.
    signif_threshold : float, default=0.01
        Significance level of the one-sided t-test that selects the number of
        components.

    Returns
    -------
    PerfPLSDAResult
        The error rates, the predictions and the selected components.

    Raises
    ------
    ValueError
        If the model cannot be assessed, for example when a class has a single
        sample.
    """
    if not result.is_da:
        raise ValueError("'perf' for classification requires a plsda or splsda model.")
    distances = list(DISTANCES) if dist == "all" else [dist]
    for distance in distances:
        if distance not in DISTANCES:
            raise ValueError(
                "'dist' must be one of 'all', 'max.dist', 'centroids.dist' or "
                "'mahalanobis.dist'."
            )
    validation = match_arg(validation, ("Mfold", "loo"), "validation")

    X = _validated_matrix(result.input_X, "X")
    truth = np.asarray(result.classes, dtype=object)
    classes = [str(level) for level in result.names["colnames"]["Y"]]
    n_samples = X.shape[0]
    counts = pd.Series([str(value) for value in truth]).value_counts()
    if counts.min() <= 1:
        single = counts.index[counts.argmin()]
        raise ValueError(
            "Cannot evaluate performance when a class level ('"
            f"{single}') has only a single associated sample."
        )

    n_components = int(result.ncomp)
    sparse = "keep_x" in result.call
    if sparse:
        keep_x = np.asarray(result.keep_x, dtype=int)
    else:
        keep_x = np.repeat(X.shape[1], n_components)

    partitions = []
    repetitions = nrepeat
    if validation == "loo" and repetitions != 1:
        logger.warning(
            "Leave-One-Out validation does not need to be repeated: "
            "'nrepeat' is set to '1'."
        )
        repetitions = 1
    explicit = resolve_folds(
        folds_list,
        n_samples,
        shape=("repetition",),
        counts={"repetition": repetitions},
    )
    for repetition in range(repetitions):
        if explicit is not None:
            partitions.append(explicit[repetition])
            continue
        repetition_seed = None if seed is None else seed + repetition
        partitions.append(
            make_folds(
                validation=validation,
                folds=folds,
                n=n_samples,
                seed=repetition_seed,
                folds_list=None,
            )
        )
    if validation == "loo":
        partitions = partitions[:1]
        repetitions = 1

    error_rate_all = np.zeros((n_components, len(distances), repetitions))
    error_rate_ber_all = np.zeros((n_components, len(distances), repetitions))
    error_rate_sd = np.zeros((n_components, len(distances)))
    error_rate_ber_sd = np.zeros((n_components, len(distances)))
    error_rate_class_all = {
        distance: np.zeros((len(classes), n_components, repetitions))
        for distance in distances
    }
    predicted_classes = {
        distance: np.empty((n_samples, repetitions, n_components), dtype=object)
        for distance in distances
    }
    predicted_scores = {
        component: np.zeros((n_samples, len(classes), repetitions))
        for component in range(1, n_components + 1)
    }
    stability = np.zeros((X.shape[1], n_components))

    for repetition, repetition_folds in enumerate(partitions):
        for fold in repetition_folds:
            omitted = np.asarray(fold, dtype=int)
            keep = np.setdiff1d(np.arange(n_samples), omitted)
            variable = _variable_mask(X[keep])
            train_x = X[keep][:, variable]
            for component in range(1, n_components + 1):
                values = [
                    min(int(value), int(variable.sum()))
                    for value in keep_x[:component]
                ]
                model = splsda(
                    train_x,
                    truth[keep],
                    ncomp=component,
                    keep_x=values,
                    scale=bool(result.scale),
                    tol=float(result.tol),
                    max_iter=int(result.max_iter),
                )
                predicted = model.predict(X[omitted][:, variable], dist="all")
                for index, distance in enumerate(distances):
                    labels = predicted["class"][distance]
                    predicted_classes[distance][omitted, repetition, component - 1] = (
                        labels[:, component - 1]
                    )
                predicted_scores[component][omitted, :, repetition] = predicted[
                    "predict"
                ][:, :, component - 1]
                if sparse:
                    selected = model.select_var(comp=component)
                    names = np.asarray(model.names["colnames"]["X"])
                    if "X" in selected:
                        chosen_names = selected["X"]["name"]
                    else:
                        chosen_names = selected["name"]
                    stability[:, component - 1] += np.isin(
                        names, chosen_names
                    ) / (len(repetition_folds) * repetitions)

        for index, distance in enumerate(distances):
            for component in range(1, n_components + 1):
                overall, ber, per_class = _error_rates(
                    truth,
                    predicted_classes[distance][:, repetition, component - 1],
                    classes,
                )
                error_rate_all[component - 1, index, repetition] = overall
                error_rate_ber_all[component - 1, index, repetition] = ber
                error_rate_class_all[distance][:, component - 1, repetition] = per_class

    error_rate = error_rate_all.mean(axis=2)
    error_rate_ber = error_rate_ber_all.mean(axis=2)
    error_rate_sd = error_rate_all.std(axis=2, ddof=1) if repetitions > 1 else np.zeros(
        (n_components, len(distances))
    )
    error_rate_ber_sd = (
        error_rate_ber_all.std(axis=2, ddof=1)
        if repetitions > 1
        else np.zeros((n_components, len(distances)))
    )
    error_rate_class = {
        distance: error_rate_class_all[distance].mean(axis=2)
        for distance in distances
    }

    choice_ncomp = {}
    for measure, values in (("overall", error_rate_all), ("BER", error_rate_ber_all)):
        for distance_index, distance in enumerate(distances):
            rates = values[:, distance_index, :]
            if repetitions > 2 and n_components > 1:
                choice_ncomp[(measure, distance)] = _t_test_process(
                    rates.T, alpha=signif_threshold
                )
            else:
                means = rates.mean(axis=1)
                choice_ncomp[(measure, distance)] = int(np.argmin(means)) + 1

    auc_frame = None
    if auc:
        from pythomics.tools.metrics import auroc as auroc_function

        rows = []
        for component in range(1, n_components + 1):
            per_class = {class_name: [] for class_name in classes}
            for repetition in range(repetitions):
                values = auroc_function(
                    predicted_scores[component][:, :, repetition], truth
                )
                for class_name in classes:
                    per_class[class_name].append(
                        float(values.comp["Comp1"][class_name].auc)
                    )
            for class_name in classes:
                values = np.asarray(per_class[class_name], dtype=float)
                rows.append(
                    {
                        "comp": component,
                        "class": class_name,
                        "auc": float(values.mean()),
                        "auc_sd": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
                    }
                )
        auc_frame = pd.DataFrame(rows)

    features = None
    if sparse:
        features = {
            "stable": {
                f"comp{component + 1}": _sorted_stability(
                    stability[stability[:, component] > 0, component],
                    np.asarray(result.names["colnames"]["X"])[
                        stability[:, component] > 0
                    ],
                )
                for component in range(n_components)
            }
        }

    error_rate_frame = pd.DataFrame(
        error_rate,
        index=[f"comp{index + 1}" for index in range(n_components)],
        columns=distances,
    )
    error_rate_ber_frame = pd.DataFrame(
        error_rate_ber,
        index=[f"comp{index + 1}" for index in range(n_components)],
        columns=distances,
    )
    error_rate_sd_frame = pd.DataFrame(
        error_rate_sd,
        index=[f"comp{index + 1}" for index in range(n_components)],
        columns=distances,
    )
    error_rate_ber_sd_frame = pd.DataFrame(
        error_rate_ber_sd,
        index=[f"comp{index + 1}" for index in range(n_components)],
        columns=distances,
    )
    error_rate_all_frame = {
        distance: pd.DataFrame(
            error_rate_all[:, index, :],
            index=[f"comp{component + 1}" for component in range(n_components)],
            columns=[f"nrep{repetition + 1}" for repetition in range(repetitions)],
        )
        for index, distance in enumerate(distances)
    }
    error_rate_class_frame = {
        distance: pd.DataFrame(
            error_rate_class[distance],
            index=classes,
            columns=[f"comp{index + 1}" for index in range(n_components)],
        )
        for distance in distances
    }
    choice_ncomp_frame = pd.DataFrame(
        [
            [choice_ncomp[(measure, distance)] for distance in distances]
            for measure in ("overall", "BER")
        ],
        index=["overall", "BER"],
        columns=distances,
    )
    return PerfPLSDAResult(
        error_rate=error_rate_frame,
        error_rate_ber=error_rate_ber_frame,
        error_rate_sd=error_rate_sd_frame,
        error_rate_ber_sd=error_rate_ber_sd_frame,
        error_rate_all=error_rate_all_frame,
        error_rate_ber_all={
            distance: pd.DataFrame(
                error_rate_ber_all[:, index, :],
                index=[f"comp{component + 1}" for component in range(n_components)],
                columns=[f"nrep{repetition + 1}" for repetition in range(repetitions)],
            )
            for index, distance in enumerate(distances)
        },
        error_rate_class=error_rate_class_frame,
        error_rate_class_all={
            distance: error_rate_class_all[distance]
            for distance in distances
        },
        predict={
            f"comp{component + 1}": predicted_scores[component + 1]
            for component in range(n_components)
        },
        classes={
            distance: predicted_classes[distance]
            for distance in distances
        },
        choice_ncomp=choice_ncomp_frame,
        auc=auc_frame,
        features=features,
        call={
            "dist": distances,
            "validation": validation,
            "folds": folds if validation == "Mfold" and folds_list is None else None,
            "nrepeat": repetitions,
            "auc": auc,
            "seed": seed,
            "signif.threshold": signif_threshold,
            "n_obs": n_samples,
        },
    )


def _t_test_process(
    error_rates: np.ndarray, alpha: float = 0.01, alternative: str = "greater"
) -> int:
    """Select the number of components with the one-sided t-test of mixOmics.

    The test compares the error rate of the current best component with the
    error rate of the next one and keeps the next component when the
    improvement is significant.

    Parameters
    ----------
    error_rates : numpy.ndarray of shape (n_repetitions, n_components)
        Error rate of every repetition and component.
    alpha : float, default=0.01
        Significance level of the test.
    alternative : {"greater", "less"}, default="greater"
        The alternative hypothesis of the test.

    Returns
    -------
    int
        The selected number of components.
    """
    from scipy import stats

    if error_rates.shape[0] < 3:
        return 1
    optimum = 1
    candidate = 2
    while optimum < error_rates.shape[1] and candidate <= error_rates.shape[1]:
        first = error_rates[:, optimum - 1]
        second = error_rates[:, candidate - 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            p_value = stats.ttest_ind(
                first, second, equal_var=False, alternative=alternative
            ).pvalue
        if not np.isfinite(p_value):
            if np.mean(second) / (np.mean(first) + 0.01) < 0.95:
                p_value = 0.0
            else:
                p_value = 1.0
        if p_value < alpha:
            optimum = candidate
        candidate += 1
    return optimum
