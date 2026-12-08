# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Model selection for the principal component analysis.

The module ports ``mixOmics::tune.pca`` and ``mixOmics::tune.spca``: the
first one returns the explained variance of every component of a PCA, and the
second one selects the number of variables of a sparse PCA with a
cross-validation.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .pca import PCAResult, _scale_matrix, pca
from .perf import _t_test_process
from .spca import spca

logger = logging.getLogger(__name__)


@dataclass
class TunePCAResult(PCAResult):
    """Result of the tuning of a principal component analysis.

    The attributes of :class:`pythomics.tools.pca.PCAResult` are used, and the
    class of the R object is kept.
    """

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return (
            f"TunePCAResult(ncomp={self.ncomp}, "
            f"n_samples={self.X.shape[0]}, n_features={self.X.shape[1]})"
        )

    def __str__(self) -> str:
        """Return the mixOmics-style report of the result."""
        return format_tune_pca(self)

    def print(self):
        """Print and return the mixOmics-style report of the result."""
        return print_tune_pca(self)


@dataclass
class TuneSPCAResult:
    """Result of the tuning of a sparse principal component analysis.

    Attributes
    ----------
    choice_keep_x : list of int or str
        The number of variables that is selected on every component; the
        string ``"not computable with 'nrepeat < 3'"`` is returned when the
        tuning was repeated fewer than three times, as in R.
    cor_comp : dict
        The correlation of every candidate, one data frame per component with
        the columns ``keepX``, ``cor.mean``, ``cor.sd`` and ``opt.keepX``.
    call : dict
        Arguments used for the tuning.
    """

    choice_keep_x: Any
    cor_comp: dict = field(default_factory=dict)
    call: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return f"TuneSPCAResult(choice_keep_x={self.choice_keep_x})"

    def __str__(self) -> str:
        """Return the mixOmics-style report of the result."""
        return format_tune_spca(self)

    def print(self):
        """Print and return the mixOmics-style report of the result."""
        return print_tune_spca(self)

    def plot(self, **kwargs):
        """Draw the correlation of the candidates, as ``plot.tune.spca`` does."""
        from pythomics.visualizations.plot_tune import plot_tune_spca

        return plot_tune_spca(self, **kwargs)


def format_tune_pca(result: TunePCAResult) -> str:
    """Return the mixOmics ``print.tune.pca`` report without printing it.

    Parameters
    ----------
    result : TunePCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    return (
        "\n for all principal components, see object$sdev, object$prop_expl_var "
        "and object$cum.var\n"
    )


def print_tune_pca(result: TunePCAResult):
    """Print the mixOmics ``print.tune.pca`` report.

    Parameters
    ----------
    result : TunePCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    text = format_tune_pca(result)
    print(text)
    return text


def format_tune_spca(result: TuneSPCAResult) -> str:
    """Return the mixOmics ``print.tune.spca`` report without printing it.

    Parameters
    ----------
    result : TuneSPCAResult
        The tuning result.

    Returns
    -------
    str
        The report text.
    """
    return (
        "\n Optimal keepX for each component, see object$choice.keepX \n\n"
        " Visualisation functions: \n"
        "-------------------- \n"
        " plot \n"
    )


def print_tune_spca(result: TuneSPCAResult):
    """Print the mixOmics ``print.tune.spca`` report.

    Parameters
    ----------
    result : TuneSPCAResult
        The tuning result.

    Returns
    -------
    str
        The report text.
    """
    text = format_tune_spca(result)
    print(text)
    return text


def tune_pca(
    X,
    ncomp: int | None = None,
    center: bool | np.ndarray = True,
    scale: bool | np.ndarray = True,
    max_iter: int = 100,
    tol: float = 1e-9,
    logratio: str = "none",
    V=None,
    multilevel=None,
) -> TunePCAResult:
    """Fit a PCA and return the explained variance of every component.

    Port of ``mixOmics::tune.pca``: the function fits the model of
    :func:`pythomics.tools.pca.pca` and returns it with the class of the R
    object, so that the scree plot of the explained variance can be drawn.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix.
    ncomp : int or None, default=None
        Number of components; ``None`` uses ``min(n_samples, n_features)``.
    center : bool or array-like of shape (n_features,), default=True
        Centering specification.
    scale : bool or array-like of shape (n_features,), default=True
        Scaling specification.
    max_iter : int, default=100
        Maximum number of NIPALS iterations.
    tol : float, default=1e-9
        NIPALS tolerance.
    logratio : {"none", "CLR", "ILR"}, default="none"
        Log-ratio transformation applied before the decomposition.
    V : array-like, optional
        Optional CLR back-transformation basis for the ILR branch.
    multilevel : array-like of shape (n_samples,), optional
        Repeated-measurement design for the within-variation decomposition.

    Returns
    -------
    TunePCAResult
        The fitted model.
    """
    result = pca(
        X,
        ncomp=ncomp,
        center=center,
        scale=scale,
        max_iter=max_iter,
        tol=tol,
        logratio=logratio,
        V=V,
        multilevel=multilevel,
    )
    values = {field.name: getattr(result, field.name) for field in result.__dataclass_fields__.values()}
    values["call"] = dict(result.call)
    values["call"]["method"] = "tune_pca"
    return TunePCAResult(**values)


def _split_folds(
    n_samples: int, folds: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Return the test folds of a repetition, as R's ``split`` does."""
    permutation = rng.permutation(np.arange(n_samples))
    groups = np.array_split(permutation, folds)
    return [np.sort(group) for group in groups]


def _pairwise_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Return the correlation of two vectors with the complete pairs."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    keep = np.isfinite(left) & np.isfinite(right)
    if int(keep.sum()) < 2:
        return np.nan
    first = left[keep]
    second = right[keep]
    first = first - first.mean()
    second = second - second.mean()
    denominator = np.sqrt(float(first @ first) * float(second @ second))
    if denominator == 0:
        return np.nan
    return float(first @ second / denominator)


def _candidate_scores(
    scaled: np.ndarray,
    component: int,
    keep: list[int],
    center,
    scale,
    test_folds: list[list[np.ndarray]],
) -> np.ndarray:
    """Return the correlation of every repetition of one candidate.

    The candidate is fitted on the full data, and the component that is
    predicted for the test rows of every fold is compared with the component
    of the full model.
    """
    n_samples = scaled.shape[0]
    full = spca(
        scaled, ncomp=component, keepX=keep, center=center, scale=False
    )
    scores = np.zeros(len(test_folds), dtype=float)
    for repetition, folds_of_repetition in enumerate(test_folds):
        correlations = []
        for test_indices in folds_of_repetition:
            train = np.setdiff1d(np.arange(n_samples), test_indices)
            actual = full.variates["X"].to_numpy()[test_indices, component - 1]
            train_model = spca(
                scaled[train],
                ncomp=component,
                keepX=keep,
                center=center,
                scale=False,
            )
            test_data = scaled[test_indices].copy()
            prediction = None
            for step in range(1, component + 1):
                if step != 1:
                    coefficient = (test_data.T @ prediction) / float(
                        prediction @ prediction
                    )
                    test_data = test_data - np.outer(prediction, coefficient)
                prediction = test_data @ train_model.loadings["X"].to_numpy()[
                    :, step - 1
                ]
            correlations.append(abs(_pairwise_correlation(prediction, actual)))
        scores[repetition] = float(np.nanmean(np.asarray(correlations, dtype=float)))
    return scores


def _repetition_folds(
    n_samples: int,
    folds: int,
    nrepeat: int,
    candidates: int,
    rng: np.random.Generator,
    folds_list,
    component: int,
) -> list[list[list[np.ndarray]]]:
    """Return the test folds of every candidate and repetition."""
    result = []
    for index in range(candidates):
        repetitions = []
        for repetition in range(nrepeat):
            if folds_list is None:
                repetitions.append(_split_folds(n_samples, folds, rng))
            else:
                repetitions.append(
                    [
                        np.asarray(fold, dtype=int)
                        for fold in folds_list[component - 1][index][repetition]
                    ]
                )
        result.append(repetitions)
    return result


def tune_spca(
    X,
    ncomp: int = 2,
    nrepeat: int = 1,
    folds: int = 5,
    test_keepX=None,
    center: bool | np.ndarray = True,
    scale: bool | np.ndarray = True,
    seed: int | None = None,
    folds_list=None,
    n_jobs: int = 1,
) -> TuneSPCAResult:
    """Select the number of variables of a sparse principal component analysis.

    Port of ``mixOmics::tune.spca``. Every candidate is cross-validated: the
    model is fitted on the training rows of every fold, and the correlation
    between the component that is predicted for the test rows and the
    component of the full model is measured.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix; the missing values are set to zero.
    ncomp : int, default=2
        Number of components.
    nrepeat : int, default=1
        Number of repetitions of the cross-validation.
    folds : int, default=5
        Number of folds; it must be greater than two and not greater than
        ``n_samples // 3``.
    test_keepX : sequence of int, optional
        The candidates of the number of variables.
    center : bool or array-like of shape (n_features,), default=True
        Centering specification.
    scale : bool or array-like of shape (n_features,), default=True
        Scaling specification.
    seed : int, optional
        Seed of the generator of the folds.
    folds_list : sequence, optional
        The test folds of every component, candidate and repetition, as a list
        of lists of lists of index arrays. It makes the comparison against R
        exact, because the random streams of R and of NumPy differ.
    n_jobs : int, default=1
        Number of parallel jobs.

    Returns
    -------
    TuneSPCAResult
        The selected number of variables and the correlation of every
        candidate.

    Raises
    ------
    ValueError
        If any argument is invalid, with the mixOmics message.
    """
    if isinstance(X, pd.DataFrame):
        values = X.to_numpy(dtype=float)
    else:
        values = np.asarray(X, dtype=float)
    if values.ndim != 2:
        raise ValueError("'X' must be a numeric matrix.")
    n_samples, n_features = values.shape

    if ncomp is None or int(ncomp) < 1 or int(ncomp) > min(values.shape):
        raise ValueError(
            "'ncomp' must be a positive integer smaller than or equal to the "
            f"smallest dimenion in X: {min(values.shape)}\n"
        )
    ncomp = int(ncomp)

    if test_keepX is None:
        test_keepX = list(range(1, min(n_features, 10) + 1))
    candidates = [int(value) for value in np.asarray(test_keepX).ravel()]
    if not candidates or any(
        value < 1 or value > n_features for value in candidates
    ):
        raise ValueError(
            "'test.keepX' values should be positive whole numbers < ncol(X) = "
            f"{n_features}"
        )

    if not isinstance(folds, (int, np.integer)) or not 2 < folds <= n_samples // 3:
        raise ValueError(
            "'folds' must be an integer > 2 and <= floor(nrow(X)/3)="
            f"{n_samples // 3}"
        )
    if nrepeat <= 0:
        raise ValueError("'nrepeat' must be a positive integer")

    scaled, _, _ = _scale_matrix(values, center=center, scale=scale)
    if np.any(np.isnan(scaled)):
        warnings.warn(
            "There were NAs present in the input dataframe. These were "
            "converted to 0 values. If you don't want these as 0, handle "
            "missing values prior to tuning."
        )
        scaled = np.nan_to_num(scaled, nan=0.0)

    rng = np.random.default_rng(seed)
    correlations: dict = {}
    choice: list[int] = []
    for component in range(1, ncomp + 1):
        keep_so_far = list(choice)
        test_folds = _repetition_folds(
            n_samples,
            int(folds),
            nrepeat,
            len(candidates),
            rng,
            folds_list,
            component,
        )
        computed = Parallel(n_jobs=int(n_jobs))(
            delayed(_candidate_scores)(
                scaled,
                component,
                keep_so_far + [candidates[index]],
                center,
                scale,
                test_folds[index],
            )
            for index in range(len(candidates))
        )
        scores = np.column_stack(computed)
        means = scores.mean(axis=0)
        if nrepeat > 2:
            selected = _t_test_process(scores, alpha=0.1, alternative="less") - 1
        else:
            selected = int(np.argmax(means))
        choice.append(candidates[selected])
        frame = pd.DataFrame(
            {
                "keepX": candidates,
                "cor.mean": means,
                "cor.sd": scores.std(axis=0, ddof=1) if nrepeat > 1 else np.nan,
                "opt.keepX": [
                    True if (nrepeat > 2 and value == candidates[selected]) else np.nan
                    for value in candidates
                ],
            }
        )
        correlations[f"comp{component}"] = frame

    if nrepeat > 2:
        choice_keep_x = list(choice)
    else:
        choice_keep_x = "not computable with 'nrepeat < 3'"

    return TuneSPCAResult(
        choice_keep_x=choice_keep_x,
        cor_comp=correlations,
        call={
            "method": "tune_spca",
            "ncomp": ncomp,
            "nrepeat": nrepeat,
            "folds": int(folds),
            "test_keepX": candidates,
            "center": center,
            "scale": scale,
            "seed": seed,
            "n_jobs": n_jobs,
        },
    )
