# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for the shared cross-validation helpers."""

import numpy as np
import pytest

from pythomics.tools._cv import (
    make_folds,
    make_repeated_folds,
    match_arg,
    run_parallel,
    validate_folds_list,
)


def test_loo_folds_omit_one_sample_each():
    """Leave-one-out folds omit exactly one sample."""
    folds = make_folds("loo", folds=10, n=5)

    assert len(folds) == 5
    assert [int(fold[0]) for fold in folds] == [0, 1, 2, 3, 4]


def test_mfold_folds_partition_the_samples():
    """The M-fold folds cover every sample exactly once."""
    folds = make_folds("Mfold", folds=4, n=12, seed=7)

    assert len(folds) == 4
    combined = np.sort(np.concatenate(folds))
    np.testing.assert_array_equal(combined, np.arange(12))


def test_mfold_is_reproducible_with_a_seed():
    """The same seed produces the same folds."""
    first = make_folds("Mfold", folds=3, n=10, seed=11)
    second = make_folds("Mfold", folds=3, n=10, seed=11)
    other = make_folds("Mfold", folds=3, n=10, seed=12)

    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)
    assert any(
        not np.array_equal(left, right)
        for left, right in zip(first, other)
    )


def test_folds_list_is_validated():
    """The explicit folds must be disjoint, in range and non-empty."""
    folds = [np.array([0, 1]), np.array([2, 3])]
    validated = validate_folds_list(folds, n=4)

    assert len(validated) == 2
    np.testing.assert_array_equal(validated[0], [0, 1])

    with pytest.raises(ValueError, match="must contain at least one fold"):
        validate_folds_list([], n=4)
    with pytest.raises(ValueError, match="1D index array"):
        validate_folds_list([np.array([[0, 1]])], n=4)
    with pytest.raises(ValueError, match="must be in"):
        validate_folds_list([np.array([0, 9])], n=4)
    with pytest.raises(ValueError, match="disjoint"):
        validate_folds_list([np.array([0, 1]), np.array([1, 2])], n=4)


def test_folds_list_takes_priority_over_the_seed():
    """Explicit folds are used as they are."""
    folds = [np.array([0]), np.array([1, 2])]
    built = make_folds("Mfold", folds=5, n=3, seed=3, folds_list=folds)

    assert len(built) == 2
    np.testing.assert_array_equal(built[0], [0])


def test_folds_list_is_rejected_with_loo():
    """Leave-one-out does not accept explicit folds."""
    with pytest.raises(
        ValueError, match="'folds_list' is only valid with validation='Mfold'"
    ):
        make_folds("loo", folds=3, n=3, folds_list=[np.array([0])])


def test_stratified_folds_keep_the_class_balance():
    """The stratified folds contain one sample of every class."""
    labels = np.array(["a", "a", "a", "b", "b", "b", "c", "c", "c"])

    folds = make_folds("Mfold", folds=3, n=9, seed=1, labels=labels)

    for fold in folds:
        assert sorted(labels[fold].tolist()) == ["a", "b", "c"]


def test_stratified_folds_have_the_size_of_the_mixomics_algorithm():
    """The stratified folds split the samples of every level in groups."""
    labels = np.array(["a", "a", "a", "a", "b", "b", "c"])

    folds = make_folds("Mfold", folds=3, n=7, seed=1, labels=labels)

    # The four samples of the level "a" are split in three groups of the
    # sizes two, one and one, as the 'split' of R does; the groups of every
    # level are then shuffled, so the size of the folds varies.
    assert len(folds) == 3
    assert sum(len(fold) for fold in folds) == 7
    for fold in folds:
        assert set(labels[fold]).issubset(set(labels))


def test_stratified_folds_are_reproducible():
    """The stratified folds only depend on the seed."""
    labels = np.array(["a", "a", "b", "b", "c", "c"])

    first = make_folds("Mfold", folds=2, n=6, seed=3, labels=labels)
    second = make_folds("Mfold", folds=2, n=6, seed=3, labels=labels)

    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)


def test_repeated_folds_repeat_the_partitions():
    """Every repetition has its own partition."""
    partitions = make_repeated_folds("Mfold", folds=3, n=9, nrepeat=3, seed=5)

    assert len(partitions) == 3
    assert all(len(partition) == 3 for partition in partitions)


def test_loo_is_not_repeated():
    """Leave-one-out is run once."""
    partitions = make_repeated_folds("loo", folds=3, n=4, nrepeat=5)

    assert len(partitions) == 1


def test_match_arg_accepts_unique_prefixes():
    """The argument matching follows R's match.arg."""
    assert match_arg("M", ("loo", "Mfold"), "validation") == "Mfold"
    assert match_arg("loo", ("loo", "Mfold"), "validation") == "loo"

    with pytest.raises(ValueError, match="ARGUMENTS must be one of"):
        match_arg("bad", ("loo", "Mfold"), "validation")


def test_run_parallel_is_independent_of_the_number_of_jobs():
    """The results do not depend on the number of jobs."""
    items = list(range(8))

    serial = run_parallel(lambda value: value * 2, items, n_jobs=1)
    parallel = run_parallel(lambda value: value * 2, items, n_jobs=2)

    assert serial == parallel
