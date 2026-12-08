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


def stratified_folds(labels: Any, folds: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Build stratified folds with the algorithm of mixOmics.

    The internal ``stratified.subsampling`` routine of mixOmics permutes the
    samples of every level, splits them into groups and shuffles the order of
    the groups; the folds are then the union of the group of every level. The
    sizes of the folds therefore differ from the sizes of a plain round-robin
    stratification.

    Parameters
    ----------
    labels : array-like
        The class of every sample.
    folds : int
        Number of folds.
    rng : numpy.random.Generator
        The random generator used to permute the samples and the groups.

    Returns
    -------
    list of numpy.ndarray
        One array of omitted indices per fold.
    """
    classes = np.asarray(labels)
    groups = []
    for level in np.unique(classes):
        members = np.flatnonzero(classes == level)
        permutation = rng.permutation(members)
        n_groups = min(folds, members.size)
        parts = np.array_split(permutation, n_groups)
        order = rng.permutation(n_groups)
        groups.append([parts[index] for index in order])
    result = []
    for fold in range(folds):
        indices = []
        for level_groups in groups:
            if fold < len(level_groups):
                indices.extend(level_groups[fold].tolist())
        result.append(np.asarray(indices, dtype=int))
    return result


def _is_partition(value: Any) -> bool:
    """Return whether the value is a single partition of indices."""
    if isinstance(value, np.ndarray):
        return value.ndim == 1
    if isinstance(value, (list, tuple)):
        return len(value) > 0 and all(
            isinstance(item, (int, np.integer)) for item in value
        )
    return False


def _partition_depth(spec: Any) -> int:
    """Return the number of list levels above the partitions."""
    if _is_partition(spec):
        return 0
    items = list(spec)
    if len(items) == 0:
        return 0
    return 1 + _partition_depth(items[0])


def resolve_folds(
    spec: Any,
    n: int,
    shape: Sequence[str] = ("repetition",),
    counts: dict | None = None,
) -> dict | None:
    """Resolve a nested fold specification.

    The specification is a nested sequence whose innermost level holds the
    partitions of one fold group.  It provides the last levels of ``shape``;
    the missing outer levels are broadcast.

    Parameters
    ----------
    spec : sequence or None
        The nested specification of the folds.
    n : int
        Number of observations.
    shape : sequence of str, default=("repetition",)
        The levels of the specification, from the outer to the inner one.
    counts : dict, optional
        The number of groups of every level; the levels that are not given
        default to one.

    Returns
    -------
    list or None
        The nested folds of every level of ``shape``, or ``None`` when no
        explicit folds were given.
    """
    if spec is None:
        return None
    counts = dict(counts or {})
    depth = _partition_depth(spec)
    if depth > len(shape) + 1:
        raise ValueError(
            f"'folds_list' is nested {depth} levels deep but only "
            f"{len(shape) + 1} levels are expected."
        )
    provided = set(shape[len(shape) - (depth - 1) :]) if depth else set()

    def walk(node: Any, level: int):
        if level == len(shape):
            return validate_folds_list(node, n)
        name = shape[level]
        if name in provided:
            return [walk(item, level + 1) for item in node]
        size = int(counts.get(name, 1))
        return [walk(node, level + 1) for _ in range(size)]

    return walk(spec, 0)


def normalize_folds_list(
    folds_list: Iterable[Any] | None,
    n: int,
    n_components: int = 1,
) -> list[list[np.ndarray]] | None:
    """Return the explicit folds of every component.

    The explicit folds can be given in two ways: a flat list of partitions,
    which is reused by every component, or a nested list with one entry per
    component, which is the structure used by mixOmics when it draws new
    folds for every component.

    Parameters
    ----------
    folds_list : iterable or None
        The explicit partitions.
    n : int
        Number of observations.
    n_components : int, default=1
        Number of components that need folds.

    Returns
    -------
    list of list of numpy.ndarray or None
        The partitions of every component, or ``None`` when no explicit folds
        were given.
    """
    if folds_list is None:
        return None
    entries = list(folds_list)
    if len(entries) == 0:
        raise ValueError("'folds_list' must contain at least one fold.")
    if _is_partition_list(entries[0]):
        if len(entries) != n_components:
            raise ValueError(
                "'folds_list' must contain one entry per component: expected "
                f"{n_components}, got {len(entries)}."
            )
        return [validate_folds_list(entry, n) for entry in entries]
    shared = validate_folds_list(entries, n)
    return [shared for _ in range(n_components)]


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
        Class labels used to stratify the folds with the algorithm of
        ``stratified.subsampling`` of mixOmics.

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
    if labels is None:
        # R: split(sample(seq_len(nr)), rep(seq_len(M), length=nr)) -> perm[i::M].
        permutation = rng.permutation(n)
        return [permutation[index::number] for index in range(number)]
    return stratified_folds(labels, number, rng)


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


def t_test_process(
    error_rates, alpha: float = 0.01, alternative: str = "greater"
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
    import numpy as np
    from scipy import stats

    error_rates = np.asarray(error_rates, dtype=float)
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
            # The t-test of R fails when the two samples are constant; the
            # internal routine of mixOmics then compares their means.
            if np.mean(second) / (np.mean(first) + 0.01) < 0.95:
                p_value = 0.0
            else:
                p_value = 1.0
        if p_value < alpha:
            optimum = candidate
        candidate += 1
    return optimum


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
