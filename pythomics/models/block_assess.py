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

from ..tools._cv import match_arg, stratified_folds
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
        The error rate of every class, one data frame per block and distance.
    averaged_predict_error_rate : pandas.DataFrame
        The error rate of the averaged prediction, with one row per class and
        the overall error rate and the balanced error rate.
    weighted_predict_error_rate : pandas.DataFrame
        The error rate of the weighted prediction.
    majority_vote_error_rate : pandas.DataFrame
        The error rate of the majority vote.
    weighted_vote_error_rate : pandas.DataFrame
        The error rate of the weighted vote.
    weights : pandas.DataFrame
        The weights of the blocks of every fold.
    features : dict
        The stability of the variables of every block and component.
    final_features : dict
        The variables of the model with a non-zero loading.
    choice_ncomp : pandas.DataFrame
        The number of components that is selected per distance.
    crit : list
        The convergence criterion of every fold.
    call : dict
        The arguments of the assessment.
    """

    error_rate: dict = field(default_factory=dict)
    error_rate_sd: dict = field(default_factory=dict)
    error_rate_per_class: dict = field(default_factory=dict)
    averaged_predict_error_rate: pd.DataFrame | None = None
    weighted_predict_error_rate: pd.DataFrame | None = None
    majority_vote_error_rate: pd.DataFrame | None = None
    weighted_vote_error_rate: pd.DataFrame | None = None
    weights: pd.DataFrame | None = None
    features: dict = field(default_factory=dict)
    final_features: dict = field(default_factory=dict)
    choice_ncomp: pd.DataFrame | None = None
    crit: list = field(default_factory=list)
    call: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return f"BlockPerfResult(blocks={list(self.error_rate)})"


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
        The error rate of every candidate, component and distance.
    error_rate_class : dict
        The error rate of every class, per component.
    choice_keep_x : dict
        The number of variables that is selected in every block.
    choice_ncomp : dict
        The number of components that is selected.
    measure : str
        The measure of the selection, ``"overall"`` or ``"BER"``.
    call : dict
        The arguments of the selection.
    """

    error_rate: pd.DataFrame | None = None
    error_rate_sd: pd.DataFrame | None = None
    error_rate_all: dict = field(default_factory=dict)
    error_rate_class: dict = field(default_factory=dict)
    choice_keep_x: dict = field(default_factory=dict)
    choice_ncomp: dict = field(default_factory=dict)
    measure: str = "overall"
    call: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return f"BlockTuneResult(measure={self.measure!r})"


def _distances(dist) -> list[str]:
    """Return the distances of the assessment."""
    if dist is None or "all" in dist:
        return list(DISTANCES)
    values = [value for value in dist if value in DISTANCES]
    if not values:
        raise ValueError(
            "the distances must be among 'max.dist', 'centroids.dist' and "
            "'mahalanobis.dist'"
        )
    return values


def _error_rates(truth: np.ndarray, predicted: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the error rate and the error rate of every class."""
    confusion = get_confusion_matrix(truth=pd.Series(truth), predicted=pd.Series(predicted))
    values = np.asarray(confusion.to_numpy(), dtype=float)
    total = float(values.sum())
    if not total:
        return 0.0, np.zeros(values.shape[0], dtype=float)
    error = 1.0 - float(np.trace(values)) / total
    per_class = (values.sum(axis=1) - np.diag(values)) / (total / len(truth))
    return error, per_class


def _balanced_error_rate(truth: np.ndarray, predicted: np.ndarray) -> float:
    """Return the balanced error rate of a prediction."""
    confusion = get_confusion_matrix(truth=pd.Series(truth), predicted=pd.Series(predicted))
    return get_BER(confusion)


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
        The distances of the prediction.
    seed : int, optional
        The seed of the generator of the folds.
    folds_list : sequence, optional
        The explicit folds of every repetition, as a list of index arrays with
        0-based indices. It makes the comparison against R exact.
    n_jobs : int, default=1
        The number of parallel jobs.
    initialisations : sequence, optional
        The initialisation of the loadings of every component, repetition and
        fold, as the ones that mixOmics uses.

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
    distances = _distances(dist)
    blocks = list(result.X)
    # The classes keep their levels: the indicator matrix of a fold has one
    # column per class of the model, as in mixOmics.
    classes = result.classes
    n_samples = classes.size
    if validation == "loo":
        nrepeat = 1
        fold_sets = [[np.asarray([index]) for index in range(n_samples)]]
    else:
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
                majority = np.asarray(
                    [
                        str(value)
                        for value in prediction["MajorityVote"][distance]["comp1"]
                    ],
                    dtype=object,
                )
                weighted_vote = np.asarray(
                    [
                        str(value)
                        for value in prediction["WeightedVote"][distance]["comp1"]
                    ],
                    dtype=object,
                )
                votes[distance][repetition].append((omitted, majority, weighted_vote))
            levels = list(model.classes.cat.categories)
            for component in range(ncomp):
                averaged[repetition][component].append(
                    (
                        omitted,
                        np.asarray(
                            [
                                levels[index]
                                for index in prediction["AveragedPredict"][
                                    :, :, component
                                ].argmax(axis=1)
                            ],
                            dtype=object,
                        ),
                    )
                )
                weighted[repetition][component].append(
                    (
                        omitted,
                        np.asarray(
                            [
                                levels[index]
                                for index in prediction["WeightedPredict"][
                                    :, :, component
                                ].argmax(axis=1)
                            ],
                            dtype=object,
                        ),
                    )
                )
            weights_rows.append(
                model.weights.assign(fold=fold_index + 1, rep=repetition + 1)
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

    error_rate = {}
    error_rate_sd = {}
    error_rate_class = {}
    for name in predictors:
        values = {}
        values_sd = {}
        values_class = {}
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
                    error, per_class_values = _error_rates(truth, predicted)
                    errors.append(error)
                    classes_error.append(per_class_values)
                per_repetition.append(errors)
                per_class.append(classes_error)
            values[distance] = np.asarray(per_repetition, dtype=float).mean(axis=0)
            if nrepeat > 1:
                values_sd[distance] = np.asarray(
                    per_repetition, dtype=float
                ).std(axis=0, ddof=1)
            values_class[distance] = np.asarray(per_class, dtype=float).mean(axis=0)
        error_rate[name] = pd.DataFrame(
            values, index=[f"comp{index + 1}" for index in range(ncomp)]
        )
        if nrepeat > 1:
            error_rate_sd[name] = pd.DataFrame(
                values_sd, index=[f"comp{index + 1}" for index in range(ncomp)]
            )
        error_rate_class[name] = values_class

    majority_errors = {}
    weighted_errors = {}
    for distance in distances:
        majority_errors[distance] = np.asarray(
            [
                _vote_error(
                    truths[repetition],
                    _repetition_votes(votes[distance][repetition], 1),
                )
                for repetition in range(nrepeat)
            ],
            dtype=float,
        )
        weighted_errors[distance] = np.asarray(
            [
                _vote_error(
                    truths[repetition],
                    _repetition_votes(votes[distance][repetition], 2),
                )
                for repetition in range(nrepeat)
            ],
            dtype=float,
        )

    return BlockPerfResult(
        error_rate=error_rate,
        error_rate_sd=error_rate_sd,
        error_rate_per_class=error_rate_class,
        averaged_predict_error_rate=_vote_rates(truths, averaged),
        weighted_predict_error_rate=_vote_rates(truths, weighted),
        majority_vote_error_rate=pd.DataFrame(majority_errors).T,
        weighted_vote_error_rate=pd.DataFrame(weighted_errors).T,
        weights=pd.concat(weights_rows, ignore_index=True) if weights_rows else None,
        features=features,
        final_features=result.loadings,
        choice_ncomp=None,
        crit=crit_values,
        call={
            "method": "perf.diablo",
            "validation": validation,
            "folds": int(folds),
            "nrepeat": int(nrepeat),
            "dist": list(distances),
            "seed": seed,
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


def _repetition_votes(entries: list, column: int) -> np.ndarray:
    """Return the votes of one repetition, in the order of the samples.

    The entries hold the indices of the samples of every fold, the majority
    vote and the weighted vote.
    """
    order = np.argsort(
        np.concatenate([indices for indices, _, _ in entries]), kind="stable"
    )
    return np.concatenate([row[column] for row in entries])[order]


def _vote_error(truth: np.ndarray, predicted: np.ndarray) -> float:
    """Return the error rate of a vote, ignoring the missing classes."""
    valid = np.array([value is not None and value == value for value in predicted])
    if not np.any(valid):
        return 1.0
    return float(np.sum(truth[valid] != predicted[valid])) / truth.size


def _vote_rates(truths: list, predictions: list) -> pd.DataFrame:
    """Return the error rate of every class of a set of predictions.

    The truth and the predictions are given per repetition, and the samples of
    every fold are put back in their place before the error is computed.
    """
    levels = sorted(
        set(str(value) for truth in truths for value in np.asarray(truth))
    )
    rows = []
    ncomp = len(predictions[0]) if predictions else 0
    for component in range(ncomp):
        component_rows = []
        for repetition, truth in enumerate(truths):
            entries = predictions[repetition][component]
            if not entries:
                continue
            order = np.argsort(
                np.concatenate([indices for indices, _ in entries]), kind="stable"
            )
            values = np.concatenate([value for _, value in entries])[order]
            error, per_class = _error_rates(truth, values)
            sizes = {
                level: int(np.sum(truth == level)) for level in levels
            }
            component_rows.append(
                [
                    per_class[index] / sizes[level]
                    for index, level in enumerate(levels)
                ]
                + [error, _balanced_error_rate(truth, values)]
            )
        if component_rows:
            rows.append(np.asarray(component_rows, dtype=float).mean(axis=0))
    if not rows:
        return pd.DataFrame(columns=levels + ["Overall.ER", "Overall.BER"])
    frame = pd.DataFrame(
        rows,
        columns=levels + ["Overall.ER", "Overall.BER"],
        index=[f"comp{index + 1}" for index in range(len(rows))],
    )
    return frame


def _candidates(test_keep_x: dict, blocks: dict) -> list[dict]:
    """Return the combinations of the candidates of the variables.

    The combinations follow the ``expand.grid`` of R: the first block varies
    the fastest.
    """
    names = list(test_keep_x)
    grids = [np.asarray(test_keep_x[name], dtype=int) for name in names]
    total = int(np.prod([grid.size for grid in grids]))
    candidates = []
    for index in range(total):
        values = {}
        remainder = index
        for position in range(len(names) - 1, -1, -1):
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
) -> BlockTuneResult:
    """Select the number of variables of every block of a block model.

    Port of ``mixOmics::tune.block.plsda`` and
    ``mixOmics::tune.block.splsda``: the components are tuned one after the
    other, and the candidates of every component are cross-validated.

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
        The distances of the prediction.
    measure : {"overall", "BER"}, default="BER"
        The measure of the selection.
    weighted : bool, default=True
        Whether the weighted vote is used instead of the majority vote.
    seed : int, optional
        The seed of the generator of the folds.
    folds_list : sequence, optional
        The explicit folds of every repetition.
    n_jobs : int, default=1
        The number of parallel jobs.
    initialisations : sequence, optional
        The initialisation of the loadings of every component, repetition and
        fold, as the ones that mixOmics uses.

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
    n_samples = values.size
    if validation == "loo":
        nrepeat = 1
        fold_sets = [[np.asarray([index]) for index in range(n_samples)]]
    else:
        rng = np.random.default_rng(seed)
        fold_sets = _fold_sets(values, int(folds), nrepeat, rng, folds_list, n_samples)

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
    error_rate = pd.DataFrame(
        np.nan, index=[_candidate_name(item, blocks) for item in candidates],
        columns=[f"comp{index + 1}" for index in range(ncomp)],
    )
    error_rate_sd = pd.DataFrame(
        np.nan, index=error_rate.index, columns=error_rate.columns
    )
    error_rate_all: dict = {}
    error_rate_class: dict = {}

    for component in range(1, ncomp + 1):
        component_errors = []
        component_classes = []
        for repetition, fold_set in enumerate(fold_sets):
            fold_errors = np.zeros(len(candidates), dtype=float)
            fold_classes = []
            for fold_index, omitted in enumerate(fold_set):
                train = np.setdiff1d(np.arange(n_samples), omitted)
                initialisation = None
                if initialisations is not None:
                    initialisation = initialisations[repetition][fold_index]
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
                    truth = values[omitted]
                    for distance in distances:
                        key = "WeightedVote" if weighted else "MajorityVote"
                        votes = np.asarray(
                            [
                                str(value)
                                for value in prediction[key][distance][
                                    f"comp{component}"
                                ]
                            ],
                            dtype=object,
                        )
                        if measure == "overall":
                            error = _vote_error(truth, votes)
                        else:
                            error = _balanced_error_rate(truth, votes)
                        fold_errors[index] += error / len(fold_set)
                        if component == 1:
                            fold_classes.append(votes)
            component_errors.append(fold_errors)
            component_classes.append(fold_classes)
        values_component = np.asarray(component_errors, dtype=float)
        error_rate.iloc[:, component - 1] = values_component.mean(axis=0)
        if nrepeat > 1:
            error_rate_sd.iloc[:, component - 1] = values_component.std(
                axis=0, ddof=1
            )
        error_rate_all[f"comp{component}"] = values_component
        selected = _select_candidate(candidates, values_component.mean(axis=0), blocks)
        for name in blocks:
            chosen[name] = chosen[name] + [candidates[selected][name]]
        error_rate_class[f"comp{component}"] = component_classes

    return BlockTuneResult(
        error_rate=error_rate,
        error_rate_sd=error_rate_sd,
        error_rate_all=error_rate_all,
        error_rate_class=error_rate_class,
        choice_keep_x={name: list(values) for name, values in chosen.items()},
        choice_ncomp={"ncomp": None, "values": None},
        measure=measure,
        call={
            "method": "tune.block.splsda",
            "ncomp": ncomp,
            "test_keepX": test_keepX,
            "already_tested_X": already_tested_X,
            "design": design,
            "scale": scale,
            "validation": validation,
            "folds": int(folds),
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
