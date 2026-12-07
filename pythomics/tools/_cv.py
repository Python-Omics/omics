# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared cross-validation and parallel helpers.

The helpers build the fold partitions used by the ``tune`` and ``perf``
routines of the PLS family and run the fold-level work with ``joblib``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)

VALIDATIONS = ("loo", "Mfold")


def match_arg(value, choices: Sequence[str], name: str) -> str:
    """Match ``value`` against ``choices`` like R's ``match.arg``.

    Parameters
    ----------
    value : str
        The requested value; unique prefixes are accepted.
    choices : sequence of str
        The accepted values.
    name : str
        Name of the argument, used in the error message.

    Returns
    -------
    str
        The matched value.

    Raises
    ------
    ValueError
        If the value matches none or several choices.
    """
    matches = [choice for choice in choices if str(choice).startswith(str(value))]
    if len(matches) != 1:
        raise ValueError(
            f"ARGUMENTS must be one of {{{', '.join(repr(c) for c in choices)}}}."
        )
    return matches[0]


def validate_folds_list(folds_list: Iterable[Any], n: int) -> list[np.ndarray]:
    """Validate an explicit list of folds and return them as index arrays.

    Parameters
    ----------
    folds_list : iterable of array-like
        One entry per fold with the 0-based indices of the omitted samples.
    n : int
        Number of observations; every index must be smaller than it.

    Returns
    -------
    list of numpy.ndarray
        The validated folds.

    Raises
    ------
    ValueError
        If a fold is empty, holds non-integer or out-of-range indices, or if
        two folds share an index.
    """
    if folds_list is None or len(folds_list) == 0:
        raise ValueError("'folds_list' must contain at least one fold.")
    folds = []
    seen: set[int] = set()
    for fold in folds_list:
        indices = np.asarray(fold)
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError("Every element of 'folds_list' must be a 1D index array.")
        if not np.issubdtype(indices.dtype, np.integer):
            if not np.all(np.isfinite(indices)) or not np.all(
                indices == np.round(indices)
            ):
                raise ValueError("'folds_list' indices must be integers (0-based).")
            indices = indices.astype(int)
        indices = indices.astype(int, copy=False)
        if np.any(indices < 0) or np.any(indices >= n):
            raise ValueError("'folds_list' indices must be in [0, n_obs).")
        current = set(indices.tolist())
        if len(current) != len(indices) or seen & current:
            raise ValueError(
                "'folds_list' folds must be disjoint and have no duplicates."
            )
        seen.update(current)
        folds.append(indices)
    return folds


def make_folds(
    validation: str = "Mfold",
    folds: int | Sequence[Any] | None = 10,
    n: int = 0,
    seed: int | None = None,
    folds_list: Iterable[Any] | None = None,
    labels: Any = None,
) -> list[np.ndarray]:
    """Build the omitted-index partitions of a cross-validation scheme.

    Parameters
    ----------
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int or sequence, default=10
        Number of folds for ``"Mfold"``; ignored for ``"loo"``.
    n : int
        Number of observations.
    seed : int or None, default=None
        Seed of the random permutation used by ``"Mfold"``.
    folds_list : iterable of array-like, optional
        Explicit partitions of 0-based indices; they take priority over
        ``folds`` and over the random generator.
    labels : array-like, optional
        Class labels used to stratify the folds. mixOmics does not stratify
        its M-fold partitions, so this is an extension that is off by
        default.

    Returns
    -------
    list of numpy.ndarray
        One array of omitted indices per fold.

    Raises
    ------
    ValueError
        If the arguments are invalid.
    """
    validation = match_arg(validation, VALIDATIONS, "validation")
    if validation == "loo":
        if folds_list is not None:
            raise ValueError("'folds_list' is only valid with validation='Mfold'.")
        return [np.array([index]) for index in range(n)]

    if folds_list is not None:
        return validate_folds_list(folds_list, n)

    number = len(folds) if isinstance(folds, (list, tuple, np.ndarray)) else folds
    if number is None or not np.isscalar(number) or not np.isfinite(number):
        raise ValueError("Invalid number of folds.")
    number = int(round(number))
    if number < 2 or number > n:
        raise ValueError("Invalid number of folds.")

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    if labels is None:
        # R: split(sample(1:nr), rep(1:M, length=nr)) -> perm[i::M].
        return [permutation[index::number] for index in range(number)]

    classes = np.asarray(labels)
    folds_out = []
    for index in range(number):
        selected = []
        for level in np.unique(classes):
            candidates = np.flatnonzero(classes == level)
            selected.append(candidates[index % candidates.size])
        folds_out.append(np.asarray(selected, dtype=int))
    return folds_out


def make_repeated_folds(
    validation: str = "Mfold",
    folds: int | Sequence[Any] | None = 10,
    n: int = 0,
    nrepeat: int = 1,
    seed: int | None = None,
    folds_list: Iterable[Any] | None = None,
    labels: Any = None,
) -> list[list[np.ndarray]]:
    """Build one partition per repetition.

    Parameters
    ----------
    validation : {"Mfold", "loo"}, default="Mfold"
        Cross-validation scheme.
    folds : int or sequence, default=10
        Number of folds for ``"Mfold"``.
    n : int
        Number of observations.
    nrepeat : int, default=1
        Number of repetitions.
    seed : int or None, default=None
        Seed of the random generator.
    folds_list : iterable of array-like, optional
        Explicit partitions reused for every repetition.
    labels : array-like, optional
        Class labels used to stratify the folds.

    Returns
    -------
    list of list of numpy.ndarray
        The partitions of each repetition.
    """
    if nrepeat < 1:
        raise ValueError("'nrepeat' must be a positive integer.")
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
    return partitions


def run_parallel(
    function: Callable[..., Any],
    items: Sequence[Any],
    n_jobs: int = 1,
    **kwargs: Any,
) -> list[Any]:
    """Run ``function`` over ``items`` with ``joblib``.

    Parameters
    ----------
    function : callable
        The function applied to every item.
    items : sequence
        The items to process.
    n_jobs : int, default=1
        Number of parallel jobs; ``-1`` uses every CPU.
    **kwargs : dict
        Extra keyword arguments forwarded to ``function``.

    Returns
    -------
    list
        The results, in the order of ``items``.
    """
    results = Parallel(n_jobs=n_jobs)(
        delayed(function)(item, **kwargs) for item in items
    )
    return list(results)
