# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Performance assessment and model selection of the block models.

The module ports ``mixOmics::perf.diablo`` (the ``perf.sgccda`` method) and
``mixOmics::tune.block.plsda`` and ``mixOmics::tune.block.splsda``.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..tools._cv import match_arg, stratified_folds, t_test_process
from ..tools.metrics import get_BER, get_confusion_matrix
from .block import BlockResult, _check_blocks, _resolve_ind_y, block_splsda

logger = logging.getLogger(__name__)

DISTANCES = ("max.dist", "centroids.dist", "mahalanobis.dist")
MEASURES = ("overall", "BER")


@dataclass
class BlockPerfResult:
    """Result of the performance assessment of a block model.

    Attributes
    ----------
    error_rate : dict
        The error rate of every block, one data frame per block with the
        components as rows and the distances as columns.
    error_rate_sd : dict
        The deviation of the error rate of every repetition.
    error_rate_per_class : dict
        The error rate of every class, one data frame per block and distance
        with the classes as rows and the components as columns.
    error_rate_per_class_sd : dict
        The deviation of the error rate of every class.
    error_rate_all : dict
        The error rate of every repetition, one array per block and distance
        with the repetitions as rows and the components as columns.
    error_rate_class_all : dict
        The error rate of every class of every repetition.
    classes : dict
        The predicted class of every sample, one list per block, distance and
        component, in the order of the folds.  The first repetition is
        reported.
    averaged_predict_error_rate : pandas.DataFrame
        The error rate of the averaged prediction, with one row per class and
        the overall error rate and the balanced error rate.
    averaged_predict_error_rate_sd : pandas.DataFrame or None
        The deviation of the error rate of the averaged prediction.
    weighted_predict_error_rate : pandas.DataFrame
        The error rate of the weighted prediction.
    weighted_predict_error_rate_sd : pandas.DataFrame or None
        The deviation of the error rate of the weighted prediction.
    majority_vote_error_rate : dict
        The error rate of the majority vote, one data frame per distance.
    majority_vote_error_rate_sd : dict
        The deviation of the error rate of the majority vote.
    weighted_vote_error_rate : dict
        The error rate of the weighted vote, one data frame per distance.
    weighted_vote_error_rate_sd : dict
        The deviation of the error rate of the weighted vote.
    weights : pandas.DataFrame
        The weights of the blocks of every fold.
    features : dict
        The stability of the variables of every block and component.
    final_features : dict
        The variables of the model with a non-zero loading.
    choice_ncomp : dict
        The number of components that is selected, one data frame per
        prediction framework; the frames are empty when the cross-validation
        has less than three repetitions.
    crit : list
        The convergence criterion of every fold.
    call : dict
        The arguments of the assessment.
    """

    error_rate: dict = field(default_factory=dict)
    error_rate_sd: dict = field(default_factory=dict)
    error_rate_per_class: dict = field(default_factory=dict)
    error_rate_per_class_sd: dict = field(default_factory=dict)
    error_rate_all: dict = field(default_factory=dict)
    error_rate_class_all: dict = field(default_factory=dict)
    classes: dict = field(default_factory=dict)
    averaged_predict_error_rate: pd.DataFrame | None = None
    averaged_predict_error_rate_sd: pd.DataFrame | None = None
    weighted_predict_error_rate: pd.DataFrame | None = None
    weighted_predict_error_rate_sd: pd.DataFrame | None = None
    majority_vote_error_rate: dict = field(default_factory=dict)
    majority_vote_error_rate_sd: dict = field(default_factory=dict)
    weighted_vote_error_rate: dict = field(default_factory=dict)
    weighted_vote_error_rate_sd: dict = field(default_factory=dict)
    weights: pd.DataFrame | None = None
    features: dict = field(default_factory=dict)
    final_features: dict = field(default_factory=dict)
    choice_ncomp: dict = field(default_factory=dict)
    crit: list = field(default_factory=list)
    call: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return f"BlockPerfResult(blocks={list(self.error_rate)})"

    def plot(self, **kwargs):
        """Draw the performance of the assessment, as ``perf`` does."""
        from ..visualizations.plot_perf import plot_perf

        return plot_perf(self, **kwargs)

    def print(self):
        """Print a short report of the error rates."""
        text = "Error rate of the blocks:\n"
        for name, frame in self.error_rate.items():
            text += f"{name}:\n{frame.to_string()}\n"
        print(text)
        return text


@dataclass
class BlockTuneResult:
    """Result of the model selection of a block model.

    Attributes
    ----------
    error_rate : pandas.DataFrame
        The mean error rate of every candidate and component.
    error_rate_sd : pandas.DataFrame
        The deviation of the error rate of every candidate and component.
    error_rate_all : dict
        The error rate of every candidate, component and repetition.
    error_rate_class : dict
        The error rate of every class of the selected candidate, one data frame
        per component with the classes as rows and the repetitions as columns.
    error_rate_class_mean : dict
        The mean error rate of every class of the selected candidate.
    choice_keep_x : dict
        The number of variables that is selected in every block.
    choice_ncomp : dict
        The number of components that is selected and the error rate of the
        selected candidate; the number of components needs more than two
        repetitions.
    measure : str
        The measure of the selection, ``"overall"`` or ``"BER"``.
    call : dict
        The arguments of the selection.
    """

    error_rate: pd.DataFrame | None = None
    error_rate_sd: pd.DataFrame | None = None
    error_rate_all: dict = field(default_factory=dict)
    error_rate_class: dict = field(default_factory=dict)
    error_rate_class_mean: dict = field(default_factory=dict)
    choice_keep_x: dict = field(default_factory=dict)
    choice_ncomp: dict = field(default_factory=dict)
    measure: str = "overall"
    call: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return f"BlockTuneResult(measure={self.measure!r})"

    def plot(self, **kwargs):
        """Draw the result of the selection, as ``tune`` does."""
        from ..visualizations.plot_tune import plot_tune

        return plot_tune(self, **kwargs)

    def print(self):
        """Print a short report of the error rates of the candidates."""
        text = "Error rate of the candidates:\n"
        text += f"{self.error_rate.to_string()}\n"
        print(text)
        return text


def _distances(dist) -> list[str]:
    """Return the distances of the assessment, in the canonical order.

    ``mixOmics`` always computes the distances in the canonical order, even
    when the argument holds another one; only the names of the outputs follow
    the order of the argument.
    """
    if dist is None or "all" in dist:
        return list(DISTANCES)
    values = [value for value in dist if value in DISTANCES]
    if not values:
        raise ValueError(
            "the distances must be among 'max.dist', 'centroids.dist' and "
            "'mahalanobis.dist'"
        )
    return [value for value in DISTANCES if value in values]


def _distance_labels(dist) -> list[str]:
    """Return the names that ``mixOmics`` gives to the distances.

    The internal routine of ``mixOmics`` computes the distances in the
    canonical order and names them with the order of the argument, so the
    names of a non canonical order do not match the distances they name.
    """
    if dist is None or "all" in dist:
        return list(DISTANCES)
    return [str(value) for value in dist if value in DISTANCES]


def _vote_labels(values) -> np.ndarray:
    """Return the classes of a vote, keeping the samples without a consensus.

    The samples without a consensus of the blocks are missing, as the ``NA``
    of the tables of ``mixOmics``.
    """
    return np.asarray(
        [None if value is None else str(value) for value in values], dtype=object
    )


def _error_rates(
    truth: np.ndarray, predicted: np.ndarray, levels=None
) -> tuple[float, np.ndarray]:
    """Return the error rate and the error rate of every class.

    The formula is the one of ``mixOmics::perf.diablo``: the number of
    samples that are misclassified, divided by the number of samples.  A
    prediction that is not one of the levels of the outcome counts as an
    error, as the table of R does.

    Parameters
    ----------
    truth : numpy.ndarray
        The true class of every sample.
    predicted : numpy.ndarray
        The predicted class of every sample.
    levels : sequence of str, optional
        The levels of the outcome; the levels of the truth are used when they
        are not given.

    Returns
    -------
    tuple
        The error rate and the error rate of every class.
    """
    truth = np.asarray(truth, dtype=object)
    predicted = np.asarray(predicted, dtype=object)
    if levels is None:
        levels = sorted({str(value) for value in truth})
    levels = [str(level) for level in levels]
    counts = np.zeros(len(levels), dtype=float)
    wrong = np.zeros(len(levels), dtype=float)
    for index, level in enumerate(levels):
        selected = truth == level
        count = int(np.count_nonzero(selected))
        counts[index] = count
        if not count:
            continue
        right = np.count_nonzero(
            [value == level for value in predicted[selected]]
        )
        wrong[index] = count - right
    size = truth.size
    error = float(wrong.sum() / size) if size else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        per_class = np.where(counts > 0, wrong / counts, np.nan)
    return error, per_class


def _balanced_error_rate(truth: np.ndarray, predicted: np.ndarray) -> float:
    """Return the balanced error rate of a prediction."""
    confusion = get_confusion_matrix(truth=pd.Series(truth), predicted=pd.Series(predicted))
    return get_BER(confusion)


def _rates_by_class(
    truth: np.ndarray, predicted: np.ndarray, levels: list[str]
) -> tuple[np.ndarray, float, float]:
    """Return the error rate of every class, the overall rate and the BER.

    The three values follow ``mixOmics::perf.diablo``: the number of samples
    of a class that are misclassified, divided by the number of samples of the
    class, the number of misclassified samples divided by the number of
    samples, and the mean of the error rates of the classes.
    """
    error, per_class = _error_rates(truth, predicted, levels)
    valid = per_class[~np.isnan(per_class)]
    ber = float(np.mean(valid)) if valid.size else float("nan")
    return per_class, error, ber


def _rate_frame(
    rows: list, levels: list[str], components: list[str]
) -> pd.DataFrame:
    """Build the frame of the error rates, as the matrices of ``mixOmics``.

    The rows are the classes of the outcome, followed by the overall error
    rate and the balanced error rate; the columns are the components.  The
    rows that are given hold one component each.
    """
    index = list(levels) + ["Overall.ER", "Overall.BER"]
    if not rows:
        return pd.DataFrame(
            np.nan, index=index, columns=components, dtype=float
        )
    return pd.DataFrame(
        np.asarray(rows, dtype=float).T, index=index, columns=components
    )


def _class_frame(
    rows: list, levels: list[str], components: list[str]
) -> pd.DataFrame:
    """Build the frame of the error rates of every class.

    The rows are the classes of the outcome and the columns are the
    components, as the matrices of ``mixOmics``.
    """
    if not rows:
        return pd.DataFrame(np.nan, index=list(levels), columns=components, dtype=float)
    return pd.DataFrame(
        np.asarray(rows, dtype=float), index=list(levels), columns=components
    )


def _rate_frame_values(
    values: np.ndarray, levels: list[str], components: list[str]
) -> pd.DataFrame:
    """Build the frame of the error rates from the values of every component.

    The values have the shape (classes and overall rates, components); the
    rows are the classes of the outcome, followed by the overall error rate
    and the balanced error rate, and the columns are the components.
    """
    index = list(levels) + ["Overall.ER", "Overall.BER"]
    return pd.DataFrame(
        np.asarray(values, dtype=float), index=index, columns=components
    )


def _choice_ncomp(
    averaged: np.ndarray,
    weighted: np.ndarray,
    majority: dict,
    weighted_vote: dict,
    labels: list[str],
    levels: list[str],
    components: list[str],
    ncomp: int,
    nrepeat: int,
    min_ncomp: int,
    alpha: float,
) -> dict:
    """Return the number of optimal components of every prediction framework.

    The number of components follows the one-sided t-test of mixOmics: the
    component is kept when the error rate of the next one is significantly
    lower than the error rate of the current one.  The test needs more than
    two repetitions and more than one component, as in mixOmics.

    Parameters
    ----------
    averaged : numpy.ndarray
        The error rates of the averaged prediction, with the shape
        (repetitions, classes and overall rates, components).
    weighted : numpy.ndarray
        The error rates of the weighted prediction, with the same shape.
    majority : dict
        The error rates of the majority vote, per distance, with the same
        shape.
    weighted_vote : dict
        The error rates of the weighted vote, per distance, with the same
        shape.
    labels : list of str
        The names of the distances.
    levels : list of str
        The classes of the outcome.
    components : list of str
        The names of the components.
    ncomp : int
        The number of components.
    nrepeat : int
        The number of repetitions.
    min_ncomp : int
        The smallest number of components of the blocks.
    alpha : float
        The significance level of the test.

    Returns
    -------
    dict
        The number of optimal components of every prediction framework.
    """
    frameworks = (
        "AveragedPredict",
        "WeightedPredict",
        "MajorityVote",
        "WeightedVote",
    )
    result = {name: None for name in frameworks}
    if nrepeat <= 2 or min_ncomp <= 1:
        return result
    measures = ("Overall.ER", "Overall.BER")
    for framework, values in (
        ("AveragedPredict", averaged),
        ("WeightedPredict", weighted),
    ):
        frame = pd.DataFrame(
            np.zeros((len(measures), 1)), index=list(measures), columns=["value"]
        )
        for index, measure in enumerate(measures):
            rates = values[:, index + len(levels), :]
            frame.loc[measure, "value"] = t_test_process(rates, alpha=alpha)
        result[framework] = frame
    for framework, per_distance in (
        ("MajorityVote", majority),
        ("WeightedVote", weighted_vote),
    ):
        frame = pd.DataFrame(
            np.zeros((len(measures), len(labels))), index=list(measures), columns=labels
        )
        for column, label in enumerate(labels):
            for index, measure in enumerate(measures):
                rates = per_distance[label][:, index + len(levels), :]
                frame.loc[measure, label] = t_test_process(rates, alpha=alpha)
        result[framework] = frame
    return result


def _class_of_predict(values: np.ndarray, levels: list[str]) -> np.ndarray:
    """Return the class of every sample of a prediction, as ``mixOmics`` does.

    The values have the shape (samples, classes, components).  The class of a
    sample is the one whose predicted value is the largest; the classes that
    share the largest value are joined with a slash, and a sample whose
    prediction is missing has no class, as in R.
    """
    samples, size, components = values.shape
    out = np.empty((samples, components), dtype=object)
    for component in range(components):
        for row in range(samples):
            values_row = values[row, :, component]
            best = np.max(values_row)
            if best != best:
                out[row, component] = ""
                continue
            winners = [
                levels[index]
                for index in range(size)
                if values_row[index] == best
            ]
            out[row, component] = "/".join(winners)
    return out


def _fold_sets(
    classes: np.ndarray,
    folds: int,
    nrepeat: int,
    rng: np.random.Generator,
    folds_list,
    n_samples: int,
) -> list[list[np.ndarray]]:
    """Return the omitted indices of every fold and repetition."""
    if folds_list is not None:
        return [
            [np.asarray(fold, dtype=int) for fold in repetition]
            for repetition in folds_list
        ]
    result = []
    for _ in range(nrepeat):
        result.append(stratified_folds(classes, folds, rng))
    return result


def perf_block(
    result: BlockResult,
    validation: str = "Mfold",
    folds: int = 10,
    nrepeat: int = 1,
    dist=("all",),
    seed: int | None = None,
    folds_list=None,
    n_jobs: int = 1,
    initialisations=None,
    signif_threshold: float = 0.01,
) -> BlockPerfResult:
    """Assess the cross-validated performance of a block model.

    Port of ``mixOmics::perf.diablo``: every fold fits a block PLS-DA model
    on the training rows and predicts the test rows, and the error rates of
    the predictions and of the votes are computed.

    Parameters
    ----------
    result : BlockResult
        The fitted block model.
    validation : {"Mfold", "loo"}, default="Mfold"
        The cross-validation scheme.
    folds : int, default=10
        The number of folds.
    nrepeat : int, default=1
        The number of repetitions.
    dist : sequence of str, default=("all",)
        The distances of the prediction.  The distances are computed in the
        canonical order of mixOmics and named with the order of the argument,
        as the internal routine of mixOmics does.
    seed : int, optional
        The seed of the generator of the folds.
    folds_list : sequence, optional
        The explicit folds of every repetition, as a list of index arrays with
        0-based indices. It makes the comparison against R exact; the number
        of repetitions is the number of partitions that it holds.
    n_jobs : int, default=1
        The number of parallel jobs.
    initialisations : sequence, optional
        The initialisation of the loadings of every component, repetition and
        fold, as the ones that mixOmics uses.
    signif_threshold : float, default=0.01
        The significance level of the one-sided t-test that selects the number
        of components.

    Returns
    -------
    BlockPerfResult
        The error rates of the assessment.

    Raises
    ------
    ValueError
        If any argument is invalid, with the mixOmics message.
    """
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    if result.classes is None:
        raise ValueError(
            "'perf_block' requires a discriminant model, as 'perf.diablo' does."
        )
    distances = _distances(dist)
    labels = _distance_labels(dist)
    blocks = list(result.X)
    # The classes keep their levels: the indicator matrix of a fold has one
    # column per class of the model, as in mixOmics.
    classes = result.classes
    levels = [str(level) for level in classes.cat.categories]
    n_samples = classes.size
    if validation == "loo":
        nrepeat = 1
        fold_sets = [[np.asarray([index]) for index in range(n_samples)]]
    else:
        if folds_list is not None:
            # The explicit folds hold one partition per repetition, as the
            # folds that mixOmics draws are captured.
            if nrepeat != len(folds_list):
                warnings.warn(
                    "the explicit folds define the repetitions of the "
                    f"cross-validation: 'nrepeat' is set to '{len(folds_list)}'.",
                    stacklevel=2,
                )
                nrepeat = len(folds_list)
        rng = np.random.default_rng(seed)
        fold_sets = _fold_sets(
            np.asarray(classes.astype(str), dtype=object),
            int(folds),
            nrepeat,
            rng,
            folds_list,
            n_samples,
        )
    predictors = [name for name in blocks if name != result.response_name]
    ncomp = max(result.ncomp[name] for name in predictors)
    components = [f"comp{index + 1}" for index in range(ncomp)]

    # The predictions of every block, distance and component are gathered for
    # every repetition, as mixOmics does before the error rates are computed.
    predictions: list = [
        {
            name: {
                distance: [[] for _ in range(ncomp)] for distance in distances
            }
            for name in predictors
        }
        for _ in range(nrepeat)
    ]
    truths: list = [[] for _ in range(nrepeat)]
    orders: list = [[] for _ in range(nrepeat)]
    votes = {distance: [[] for _ in range(nrepeat)] for distance in distances}
    averaged: list = [[[] for _ in range(ncomp)] for _ in range(nrepeat)]
    weighted: list = [[[] for _ in range(ncomp)] for _ in range(nrepeat)]
    weights_rows = []
    crit_values = []
    features = {
        name: {component: [] for component in range(1, ncomp + 1)}
        for name in predictors
    }

    for repetition, fold_set in enumerate(fold_sets):
        truth_parts = []
        order_parts = []
        for fold_index, omitted in enumerate(fold_set):
            train = np.setdiff1d(np.arange(n_samples), omitted)
            model = _fit_fold(
                result,
                train,
                classes.iloc[train],
                initialisations,
                repetition,
                fold_index,
            )
            prediction = model.predict(
                {
                    name: result.X[name].iloc[omitted]
                    for name in predictors
                },
                dist=distances,
            )
            truth_parts.append(
                np.asarray(
                    [str(value) for value in classes.iloc[omitted]], dtype=object
                )
            )
            order_parts.append(np.asarray(omitted, dtype=int))
            for name in predictors:
                for distance in distances:
                    values = prediction["class"][distance][name]
                    for component in range(ncomp):
                        predictions[repetition][name][distance][component].append(
                            np.asarray(
                                [str(value) for value in values[:, component]],
                                dtype=object,
                            )
                        )
            for distance in distances:
                majority = prediction["MajorityVote"][distance]
                weighted_vote = prediction["WeightedVote"][distance]
                votes[distance][repetition].append(
                    (
                        np.asarray(omitted, dtype=int),
                        {
                            component: _vote_labels(
                                majority[f"comp{component + 1}"]
                            )
                            for component in range(ncomp)
                        },
                        {
                            component: _vote_labels(
                                weighted_vote[f"comp{component + 1}"]
                            )
                            for component in range(ncomp)
                        },
                    )
                )
            levels_of_model = list(model.classes.cat.categories)
            for component in range(ncomp):
                averaged[repetition][component].append(
                    (
                        np.asarray(omitted, dtype=int),
                        _class_of_predict(
                            prediction["AveragedPredict"], levels_of_model
                        )[:, component],
                    )
                )
                weighted[repetition][component].append(
                    (
                        np.asarray(omitted, dtype=int),
                        _class_of_predict(
                            prediction["WeightedPredict"], levels_of_model
                        )[:, component],
                    )
                )
            weights_rows.append(
                model.weights.rename_axis("block")
                .reset_index()
                .assign(fold=fold_index + 1, rep=repetition + 1)
            )
            crit_values.append(list(model.call.get("crit", [])))
            for name in predictors:
                loadings = model.loadings[name]
                for component in range(1, ncomp + 1):
                    column = loadings.iloc[:, component - 1]
                    features[name][component].append(
                        [
                            str(value)
                            for value in column.index[column.to_numpy() != 0]
                        ]
                    )
        truths[repetition] = np.concatenate(truth_parts)
        orders[repetition] = np.concatenate(order_parts)

    # The truth of the votes and of the averaged and weighted predictions is
    # the one of the samples in their own order, as in mixOmics: the classes
    # of the folds are put back in their place before the error rates are
    # computed.
    truths_ordered = []
    for repetition in range(nrepeat):
        ordered = np.empty(n_samples, dtype=object)
        ordered[orders[repetition]] = truths[repetition]
        truths_ordered.append(ordered)

    error_rate = {}
    error_rate_sd = {}
    error_rate_class = {}
    error_rate_class_sd = {}
    error_rate_all = {}
    error_rate_class_all = {}
    for name in predictors:
        values = {}
        values_sd = {}
        values_class = {}
        values_class_sd = {}
        repetitions = {}
        repetitions_class = {}
        for distance in distances:
            per_repetition = []
            per_class = []
            for repetition in range(nrepeat):
                truth = truths[repetition]
                errors = []
                classes_error = []
                for component in range(ncomp):
                    predicted = np.concatenate(
                        predictions[repetition][name][distance][component]
                    )
                    error, per_class_values = _error_rates(truth, predicted, levels)
                    errors.append(error)
                    classes_error.append(per_class_values)
                per_repetition.append(errors)
                per_class.append(classes_error)
            repetitions[distance] = np.asarray(per_repetition, dtype=float)
            repetitions_class[distance] = np.asarray(per_class, dtype=float)
            values[distance] = repetitions[distance].mean(axis=0)
            if nrepeat > 1:
                values_sd[distance] = repetitions[distance].std(axis=0, ddof=1)
            values_class[distance] = repetitions_class[distance].mean(axis=0)
            if nrepeat > 1:
                values_class_sd[distance] = repetitions_class[distance].std(
                    axis=0, ddof=1
                )
        frame = pd.DataFrame(
            values, index=[f"comp{index + 1}" for index in range(ncomp)]
        )
        # The names of the distances follow the order of the argument, as in
        # mixOmics, and the values keep the canonical order.
        frame.columns = labels
        error_rate[name] = frame
        if nrepeat > 1:
            frame_sd = pd.DataFrame(
                values_sd, index=[f"comp{index + 1}" for index in range(ncomp)]
            )
            frame_sd.columns = labels
            error_rate_sd[name] = frame_sd
        # The error rate of every class holds the classes as rows and the
        # components as columns, as the matrices of mixOmics.
        error_rate_class[name] = {
            labels[index]: _class_frame(
                [
                    list(per_class)
                    for per_class in values_class[distances[index]].T
                ],
                levels,
                components,
            )
            for index in range(len(labels))
        }
        if nrepeat > 1:
            error_rate_class_sd[name] = {
                labels[index]: _class_frame(
                    [
                        list(per_class)
                        for per_class in values_class_sd[distances[index]].T
                    ],
                    levels,
                    components,
                )
                for index in range(len(labels))
            }
        # The error rate of every repetition, as the lists of mixOmics.
        error_rate_all[name] = {
            labels[index]: repetitions[distances[index]]
            for index in range(len(labels))
        }
        error_rate_class_all[name] = {
            labels[index]: repetitions_class[distances[index]]
            for index in range(len(labels))
        }

    majority_errors = {}
    weighted_errors = {}
    majority_errors_sd = {}
    weighted_errors_sd = {}
    majority_all = {}
    weighted_all = {}
    for index, distance in enumerate(distances):
        label = labels[index]
        majority_values = np.zeros(
            (nrepeat, len(levels) + 2, ncomp), dtype=float
        )
        weighted_values = np.zeros(
            (nrepeat, len(levels) + 2, ncomp), dtype=float
        )
        for repetition in range(nrepeat):
            truth = truths_ordered[repetition]
            for component in range(ncomp):
                majority_values[repetition, :, component] = _vote_rates_by_class(
                    truth,
                    _repetition_vote(votes[distance][repetition], 1, component),
                    levels,
                )
                weighted_values[repetition, :, component] = _vote_rates_by_class(
                    truth,
                    _repetition_vote(votes[distance][repetition], 2, component),
                    levels,
                )
        majority_all[label] = majority_values
        weighted_all[label] = weighted_values
        majority_errors[label] = _rate_frame_values(
            majority_values.mean(axis=0), levels, components
        )
        weighted_errors[label] = _rate_frame_values(
            weighted_values.mean(axis=0), levels, components
        )
        if nrepeat > 1:
            majority_errors_sd[label] = _rate_frame_values(
                majority_values.std(axis=0, ddof=1), levels, components
            )
            weighted_errors_sd[label] = _rate_frame_values(
                weighted_values.std(axis=0, ddof=1), levels, components
            )

    averaged_values = _prediction_values(truths_ordered, averaged, levels)
    weighted_values = _prediction_values(truths_ordered, weighted, levels)
    averaged_rates = _rate_frame_values(
        averaged_values.mean(axis=0), levels, components
    )
    weighted_rates = _rate_frame_values(
        weighted_values.mean(axis=0), levels, components
    )
    if nrepeat > 1:
        averaged_rates_sd = _rate_frame_values(
            averaged_values.std(axis=0, ddof=1), levels, components
        )
        weighted_rates_sd = _rate_frame_values(
            weighted_values.std(axis=0, ddof=1), levels, components
        )
    else:
        averaged_rates_sd = None
        weighted_rates_sd = None

    choice_ncomp = _choice_ncomp(
        averaged_values,
        weighted_values,
        majority_all,
        weighted_all,
        labels,
        levels,
        components,
        ncomp,
        nrepeat,
        min(result.ncomp.values()),
        signif_threshold,
    )

    # The predicted classes of every block and distance, in the order of the
    # folds, as the matrices of mixOmics.  The first repetition is reported.
    classes = {
        name: {
            distance: [
                np.concatenate(
                    predictions[0][name][distance][component], dtype=object
                ).tolist()
                for component in range(ncomp)
            ]
            for distance in distances
        }
        for name in predictors
    }

    return BlockPerfResult(
        error_rate=error_rate,
        error_rate_sd=error_rate_sd,
        error_rate_per_class=error_rate_class,
        error_rate_per_class_sd=error_rate_class_sd,
        error_rate_all=error_rate_all,
        error_rate_class_all=error_rate_class_all,
        classes=classes,
        averaged_predict_error_rate=averaged_rates,
        averaged_predict_error_rate_sd=averaged_rates_sd,
        weighted_predict_error_rate=weighted_rates,
        weighted_predict_error_rate_sd=weighted_rates_sd,
        majority_vote_error_rate=majority_errors,
        majority_vote_error_rate_sd=majority_errors_sd,
        weighted_vote_error_rate=weighted_errors,
        weighted_vote_error_rate_sd=weighted_errors_sd,
        weights=pd.concat(weights_rows, ignore_index=True) if weights_rows else None,
        features=features,
        final_features=result.loadings,
        choice_ncomp=choice_ncomp,
        crit=crit_values,
        call={
            "method": "perf.diablo",
            "validation": validation,
            "folds": int(folds) if folds_list is None else len(fold_sets[0]),
            "nrepeat": int(nrepeat),
            "dist": list(distances),
            "seed": seed,
            "signif.threshold": float(signif_threshold),
        },
    )


def _fit_fold(
    result: BlockResult,
    train: np.ndarray,
    classes: np.ndarray,
    initialisations,
    repetition: int,
    fold_index: int,
    component: int = 1,
) -> BlockResult:
    """Fit the block model of one fold of the assessment."""
    blocks = {
        name: values.iloc[train]
        for name, values in result.X.items()
        if name != result.response_name
    }
    keep = result.keep_x
    initialisation = None
    if initialisations is not None:
        # The initialisation holds one entry per component, and every entry
        # holds the loadings of every block.
        initialisation = initialisations[repetition][fold_index]
    return block_splsda(
        blocks,
        Y=pd.Series(classes, dtype="category"),
        ncomp=max(result.ncomp[name] for name in blocks),
        keepX=keep,
        design=result.design,
        initialisation=initialisation,
    )


def _repetition_vote(entries: list, column: int, component: int) -> np.ndarray:
    """Return the votes of one repetition and component, in the sample order.

    The entries hold the indices of the samples of every fold, the majority
    vote and the weighted vote; ``column`` selects the vote.  The samples of
    the folds are put back in their place, as ``mixOmics`` does before it
    computes the error rates of the votes.
    """
    order = np.argsort(
        np.concatenate([indices for indices, _, _ in entries]), kind="stable"
    )
    return np.concatenate([row[column][component] for row in entries])[order]


def _vote_rates_by_class(
    truth: np.ndarray, predicted: np.ndarray, levels: list[str]
) -> list:
    """Return the error rates of a vote, as the matrix of ``mixOmics``.

    The rows are the classes of the outcome, the overall error rate and the
    balanced error rate.  A sample without a consensus counts as an error,
    as the table of R does.
    """
    per_class, error, ber = _rates_by_class(truth, predicted, levels)
    return list(per_class) + [error, ber]


def _prediction_values(
    truths: list, predictions: list, levels: list[str]
) -> np.ndarray:
    """Return the error rates of the averaged and of the weighted prediction.

    The truth and the predictions are given per repetition, and the samples of
    every fold are put back in their place before the error is computed, as
    ``mixOmics`` does.  The values have the shape (repetitions, classes and
    overall rates, components).
    """
    ncomp = len(predictions[0]) if predictions else 0
    values = np.zeros((len(truths), len(levels) + 2, ncomp), dtype=float)
    for repetition, truth in enumerate(truths):
        for component in range(ncomp):
            entries = predictions[repetition][component]
            if not entries:
                continue
            order = np.argsort(
                np.concatenate([indices for indices, _ in entries]), kind="stable"
            )
            predicted = np.concatenate([value for _, value in entries])[order]
            values[repetition, :, component] = _vote_rates_by_class(
                truth, predicted, levels
            )
    return values


def _prediction_rates(
    truths: list, predictions: list, levels: list[str], components: list[str]
) -> pd.DataFrame:
    """Return the error rates of the averaged and of the weighted prediction.

    The truth and the predictions are given per repetition, and the samples of
    every fold are put back in their place before the error is computed, as
    ``mixOmics`` does.
    """
    values = _prediction_values(truths, predictions, levels)
    return _rate_frame_values(values.mean(axis=0), levels, components)


def _vote_error(truth: np.ndarray, predicted: np.ndarray) -> float:
    """Return the error rate of a vote, ignoring the missing classes."""
    valid = np.array([value is not None and value == value for value in predicted])
    if not np.any(valid):
        return 1.0
    return float(np.sum(truth[valid] != predicted[valid])) / truth.size


def _candidates(test_keep_x: dict, blocks: dict) -> list[dict]:
    """Return the combinations of the candidates of the variables.

    The combinations follow the ``expand.grid`` of R: the first block varies
    the fastest.  The candidates of every block are sorted, as the internal
    routine of mixOmics does before it builds the grid.
    """
    names = list(test_keep_x)
    grids = [np.sort(np.asarray(test_keep_x[name], dtype=int)) for name in names]
    total = int(np.prod([grid.size for grid in grids]))
    candidates = []
    for index in range(total):
        values = {}
        remainder = index
        for position in range(len(names)):
            size = grids[position].size
            values[names[position]] = int(grids[position][remainder % size])
            remainder //= size
        candidates.append(values)
    return candidates


def _select_candidate(
    candidates: list[dict],
    errors: np.ndarray,
    blocks: dict,
) -> int:
    """Return the candidate with the smallest error rate.

    The ties are broken with the proportion of the variables that are kept,
    as in R.
    """
    best = float(np.min(errors))
    ties = np.flatnonzero(np.isclose(errors, best, rtol=0, atol=1e-12))
    sizes = np.asarray([block.shape[1] for block in blocks.values()], dtype=float)
    percentages = []
    for index in ties:
        values = np.asarray(
            [candidates[index][name] for name in candidates[index]], dtype=float
        )
        percentages.append(float(np.sum(values / sizes)))
    return int(ties[int(np.argmin(percentages))])


def _tune_error(
    truth: np.ndarray,
    predicted: np.ndarray,
    levels: list[str],
    measure: str,
) -> float:
    """Return the error rate of a set of predictions, as ``MCVfold`` does.

    The overall error rate is the number of misclassified samples divided by
    the number of samples; the balanced error rate is the mean of the error
    rates of the classes.  A prediction that is not one of the classes of the
    outcome counts as an error.
    """
    if measure == "overall":
        correct = np.count_nonzero(
            [value is not None and value == truth_value
             for truth_value, value in zip(truth, predicted)]
        )
        return float(truth.size - correct) / truth.size
    return _balanced_error_rate(truth, predicted)


def _tune_class_errors(
    truth: np.ndarray, predicted: np.ndarray, levels: list[str]
) -> np.ndarray:
    """Return the error rate of every class of a set of predictions.

    The formula is the one of ``MCVfold.block.splsda``: the number of
    misclassified samples of the class divided by the number of samples of the
    class.
    """
    errors = np.zeros(len(levels), dtype=float)
    for index, level in enumerate(levels):
        selected = truth == level
        count = int(np.count_nonzero(selected))
        if not count:
            continue
        right = np.count_nonzero(
            [value == level for value in predicted[selected]]
        )
        errors[index] = (count - right) / count
    return errors


def tune_block_plsda(
    X,
    Y=None,
    indY=None,
    ncomp: int = 2,
    test_keepX=None,
    already_tested_X=None,
    design=None,
    scale: bool = True,
    validation: str = "Mfold",
    folds: int = 10,
    nrepeat: int = 1,
    dist=("max.dist",),
    measure: str = "BER",
    weighted: bool = True,
    seed: int | None = None,
    folds_list=None,
    n_jobs: int = 1,
    initialisations=None,
    signif_threshold: float = 0.01,
) -> BlockTuneResult:
    """Select the number of variables of every block of a block model.

    Port of ``mixOmics::tune.block.plsda`` and
    ``mixOmics::tune.block.splsda``: the components are tuned one after the
    other, and the candidates of every component are cross-validated.

    The candidates of every component are the combinations of
    ``test_keepX``, as the ``expand.grid`` of R; the error rate of a
    candidate is computed over all the samples, as in ``MCVfold``: the
    predictions of the folds are put back in their place before the error
    rate is computed.

    Parameters
    ----------
    X : dict
        The blocks of the model, keyed by their name.
    Y : array-like, optional
        The classes of the samples.
    indY : int or str, optional
        The index or the name of the block of ``X`` that holds the classes.
    ncomp : int, default=2
        The number of components.
    test_keepX : dict, optional
        The candidates of the number of variables of every block.
    already_tested_X : dict, optional
        The number of variables that is already selected in every block.
    design : array-like, float or {"full", "null"}, optional
        The design of the model.
    scale : bool, default=True
        Whether the blocks are scaled.
    validation : {"Mfold", "loo"}, default="Mfold"
        The cross-validation scheme.
    folds : int, default=10
        The number of folds.
    nrepeat : int, default=1
        The number of repetitions.
    dist : sequence of str, default=("max.dist",)
        The distances of the prediction; the first one is used, as in R.
    measure : {"overall", "BER"}, default="BER"
        The measure of the selection.
    weighted : bool, default=True
        Whether the weighted vote is used instead of the majority vote.
    seed : int, optional
        The seed of the generator of the folds.
    folds_list : sequence, optional
        The explicit folds of every component and repetition, as a list of
        index arrays with 0-based indices; the number of repetitions is the
        number of partitions that it holds.
    n_jobs : int, default=1
        The number of parallel jobs.
    initialisations : sequence, optional
        The initialisation of the loadings of every component, repetition and
        fold, as the ones that mixOmics uses.  The first level is the
        component that is tuned.
    signif_threshold : float, default=0.01
        The significance level of the one-sided t-test that selects the number
        of components.

    Returns
    -------
    BlockTuneResult
        The selected number of variables and the error rates.

    Raises
    ------
    ValueError
        If any argument is invalid, with the mixOmics message.
    """
    validation = match_arg(validation, ("Mfold", "loo"), "validation")
    if measure not in MEASURES:
        raise ValueError("'measure' must be 'overall' or 'BER'")
    distances = _distances(dist)
    blocks, frames, features, samples = _check_blocks(X)
    if Y is not None:
        classes = pd.Series(
            [str(value) for value in np.asarray(Y).ravel()], dtype="category"
        )
        if classes.nunique() < 2:
            raise ValueError("'Y' should be a factor with more than one level")
    else:
        if indY is None:
            raise ValueError("Either 'Y' or 'indY' is needed")
        index = _resolve_ind_y(blocks, indY)
        labels = blocks[names_of(blocks)[index]]
        classes = pd.Series(
            [str(value) for value in np.asarray(labels).ravel()], dtype="category"
        )
        if classes.nunique() < 2:
            raise ValueError("'X[[indY]]' should be a factor with more than one level")
    values = np.asarray(classes.astype(str), dtype=object)
    levels = [str(level) for level in classes.cat.categories]
    n_samples = values.size
    rng = np.random.default_rng(seed)
    if validation == "loo":
        nrepeat = 1
        fold_sets = [
            [[np.asarray([index]) for index in range(n_samples)]]
            for _ in range(ncomp)
        ]
    elif folds_list is not None:
        # The explicit folds hold one partition per component and repetition,
        # as the folds that mixOmics draws are captured.
        if nrepeat != len(folds_list[0]):
            warnings.warn(
                "the explicit folds define the repetitions of the "
                f"cross-validation: 'nrepeat' is set to "
                f"'{len(folds_list[0])}'.",
                stacklevel=2,
            )
            nrepeat = len(folds_list[0])
        fold_sets = [
            [[np.asarray(fold, dtype=int) for fold in repetition]
             for repetition in component]
            for component in folds_list
        ]
    else:
        fold_sets = [
            _fold_sets(values, int(folds), nrepeat, rng, None, n_samples)
            for _ in range(ncomp)
        ]

    if test_keepX is None:
        test_keepX = {
            name: list(range(1, min(30, block.shape[1]) + 1))
            for name, block in blocks.items()
        }
    if len(test_keepX) != len(blocks):
        raise ValueError(
            f"test_keepX should be a list of length {len(blocks)}, corresponding "
            "to the blocks: " + ", ".join(blocks)
        )
    chosen = {name: [] for name in blocks}
    if already_tested_X is not None:
        for name, values in already_tested_X.items():
            chosen[name] = list(values)

    candidates = _candidates(test_keepX, blocks)
    component_names = [f"comp{index + 1}" for index in range(ncomp)]
    error_rate = pd.DataFrame(
        np.nan,
        index=[_candidate_name(item, blocks) for item in candidates],
        columns=component_names,
    )
    error_rate_sd = pd.DataFrame(
        np.nan, index=error_rate.index, columns=error_rate.columns
    )
    error_rate_all: dict = {}
    error_rate_class: dict = {}
    error_rate_class_mean: dict = {}
    error_opt: list = []
    key = "WeightedVote" if weighted else "MajorityVote"

    for component in range(1, ncomp + 1):
        # The error rate of every candidate and repetition, computed over all
        # the samples, as in MCVfold.
        repetitions = np.zeros((nrepeat, len(candidates)), dtype=float)
        repetitions_class = np.zeros(
            (nrepeat, len(candidates), len(levels)), dtype=float
        )
        predictions = [
            np.full(n_samples, None, dtype=object) for _ in candidates
        ]
        for repetition, fold_set in enumerate(fold_sets[component - 1]):
            for fold_index, omitted in enumerate(fold_set):
                train = np.setdiff1d(np.arange(n_samples), omitted)
                initialisation = None
                if initialisations is not None:
                    initialisation = initialisations[component - 1][repetition][
                        fold_index
                    ]
                for index, candidate in enumerate(candidates):
                    keep = {
                        name: chosen[name] + [candidate[name]] for name in blocks
                    }
                    model = block_splsda(
                        {
                            name: frames[name].iloc[train] for name in blocks
                        },
                        Y=classes.iloc[train],
                        ncomp=component,
                        keepX=keep,
                        design=design,
                        initialisation=initialisation,
                    )
                    prediction = model.predict(
                        {
                            name: frames[name].iloc[omitted] for name in blocks
                        },
                        dist=distances,
                    )
                    votes = _vote_labels(
                        prediction[key][distances[0]][f"comp{component}"]
                    )
                    predictions[index][omitted] = votes
            for index in range(len(candidates)):
                repetitions[repetition, index] = _tune_error(
                    values, predictions[index], levels, measure
                )
                repetitions_class[repetition, index] = _tune_class_errors(
                    values, predictions[index], levels
                )
        means = repetitions.mean(axis=0)
        error_rate.iloc[:, component - 1] = means
        if nrepeat > 1:
            error_rate_sd.iloc[:, component - 1] = repetitions.std(axis=0, ddof=1)
        error_rate_all[f"comp{component}"] = repetitions.T
        selected = _select_candidate(candidates, means, blocks)
        for name in blocks:
            chosen[name] = chosen[name] + [candidates[selected][name]]
        error_rate_class[f"comp{component}"] = pd.DataFrame(
            repetitions_class[:, selected, :].T,
            index=levels,
            columns=[f"nrep.{index + 1}" for index in range(nrepeat)],
        )
        error_rate_class_mean[f"comp{component}"] = repetitions_class[
            :, selected, :
        ].mean(axis=0)
        error_opt.append(repetitions[:, selected])

    # The number of optimal components follows the one-sided t-test of
    # mixOmics; it needs more than two repetitions and more than one
    # component.
    if nrepeat > 2 and ncomp > 1:
        optimum = t_test_process(
            np.asarray(error_opt, dtype=float).T, alpha=signif_threshold
        )
        choice_ncomp = {
            "ncomp": int(optimum),
            "values": np.asarray(error_opt, dtype=float).T,
        }
    else:
        choice_ncomp = {"ncomp": None, "values": None}

    return BlockTuneResult(
        error_rate=error_rate,
        error_rate_sd=error_rate_sd,
        error_rate_all=error_rate_all,
        error_rate_class=error_rate_class,
        error_rate_class_mean=error_rate_class_mean,
        choice_keep_x={name: list(values) for name, values in chosen.items()},
        choice_ncomp=choice_ncomp,
        measure=measure,
        call={
            "method": "tune.block.splsda",
            "ncomp": ncomp,
            "test_keepX": test_keepX,
            "already_tested_X": already_tested_X,
            "design": design,
            "scale": scale,
            "validation": validation,
            "folds": int(folds) if folds_list is None else len(fold_sets[0]),
            "nrepeat": int(nrepeat),
            "dist": list(distances),
            "measure": measure,
            "weighted": weighted,
            "seed": seed,
        },
    )


def names_of(blocks: dict) -> list[str]:
    """Return the names of the blocks."""
    return list(blocks)


def _candidate_name(candidate: dict, blocks: dict) -> str:
    """Return the name of a combination of candidates, as in R."""
    return "_".join(str(candidate[name]) for name in blocks)


def tune_block_splsda(
    X,
    Y=None,
    indY=None,
    ncomp: int = 2,
    test_keepX=None,
    already_tested_X=None,
    design=None,
    scale: bool = True,
    validation: str = "Mfold",
    folds: int = 10,
    nrepeat: int = 1,
    dist=("max.dist",),
    measure: str = "BER",
    weighted: bool = True,
    seed: int | None = None,
    folds_list=None,
    n_jobs: int = 1,
    initialisations=None,
) -> BlockTuneResult:
    """Select the number of variables of every block of a sparse block model.

    Port of ``mixOmics::tune.block.splsda``; see
    :func:`tune_block_plsda` for the arguments.

    Returns
    -------
    BlockTuneResult
        The selected number of variables and the error rates.
    """
    return tune_block_plsda(
        X,
        Y=Y,
        indY=indY,
        ncomp=ncomp,
        test_keepX=test_keepX,
        already_tested_X=already_tested_X,
        design=design,
        scale=scale,
        validation=validation,
        folds=folds,
        nrepeat=nrepeat,
        dist=dist,
        measure=measure,
        weighted=weighted,
        seed=seed,
        folds_list=folds_list,
        n_jobs=n_jobs,
        initialisations=initialisations,
    )
