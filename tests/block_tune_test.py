# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the model selection of the block models."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_nutrimouse
from pythomics.models.block_assess import (
    _candidates,
    _select_candidate,
    tune_block_plsda,
    tune_block_splsda,
)

ATOL = 1e-10


@pytest.fixture(scope="module")
def dataset():
    """Return the blocks and the classes of the nutrimouse data."""
    data = load_nutrimouse()
    blocks = {
        "gene": data.gene.iloc[:, :40],
        "lipid": data.lipid.iloc[:, :20],
    }
    return blocks, data.diet


def test_the_candidates_follow_the_grid_of_r():
    """The combinations of the candidates vary the first block the fastest."""
    candidates = _candidates(
        {"gene": [5, 10], "lipid": [3, 5]}, {"gene": np.zeros((1, 40)), "lipid": np.zeros((1, 20))}
    )

    assert candidates == [
        {"gene": 5, "lipid": 3},
        {"gene": 5, "lipid": 5},
        {"gene": 10, "lipid": 3},
        {"gene": 10, "lipid": 5},
    ]


def test_the_candidate_with_the_smallest_error_is_selected():
    """The candidate with the smallest error rate is selected."""
    candidates = [
        {"gene": 5, "lipid": 3},
        {"gene": 5, "lipid": 5},
    ]
    blocks = {"gene": np.zeros((1, 40)), "lipid": np.zeros((1, 20))}

    selected = _select_candidate(candidates, np.asarray([0.4, 0.2]), blocks)

    assert selected == 1


def test_the_ties_are_broken_with_the_number_of_variables():
    """The ties are broken with the proportion of the variables that are kept."""
    candidates = [
        {"gene": 5, "lipid": 3},
        {"gene": 10, "lipid": 3},
    ]
    blocks = {"gene": np.zeros((1, 40)), "lipid": np.zeros((1, 20))}

    selected = _select_candidate(candidates, np.asarray([0.2, 0.2]), blocks)

    assert selected == 0


def test_the_error_rate_of_every_candidate_is_computed(dataset):
    """The tuning returns the error rate of every candidate and component."""
    blocks, diet = dataset

    outcome = tune_block_plsda(
        blocks,
        Y=diet,
        ncomp=2,
        test_keepX={"gene": [5, 10], "lipid": [3, 5]},
        design=1,
        folds=3,
        nrepeat=1,
        seed=42,
    )

    assert list(outcome.error_rate.index) == ["5_3", "5_5", "10_3", "10_5"]
    assert list(outcome.error_rate.columns) == ["comp1", "comp2"]
    assert np.all(outcome.error_rate.to_numpy() >= 0)
    assert np.all(outcome.error_rate.to_numpy() <= 1)


def test_the_selected_variables_are_kept_in_every_block(dataset):
    """The selection keeps one value per block and component."""
    blocks, diet = dataset

    outcome = tune_block_plsda(
        blocks,
        Y=diet,
        ncomp=2,
        test_keepX={"gene": [5, 10], "lipid": [3, 5]},
        design=1,
        folds=3,
        nrepeat=1,
        seed=42,
    )

    assert set(outcome.choice_keep_x) == {"gene", "lipid"}
    for values in outcome.choice_keep_x.values():
        assert len(values) == 2
        assert all(value in (5, 10) or value in (3, 5) for value in values)


def test_the_same_seed_gives_the_same_result(dataset):
    """The seed of the folds makes the tuning reproducible."""
    blocks, diet = dataset
    arguments = dict(
        Y=diet,
        ncomp=2,
        test_keepX={"gene": [5, 10], "lipid": [3, 5]},
        design=1,
        folds=3,
        nrepeat=1,
        seed=42,
    )

    first = tune_block_plsda(blocks, **arguments)
    second = tune_block_plsda(blocks, **arguments)

    pd.testing.assert_frame_equal(first.error_rate, second.error_rate)


def test_the_measure_is_validated(dataset):
    """The measure of the tuning is checked."""
    blocks, diet = dataset

    with pytest.raises(ValueError, match="measure"):
        tune_block_plsda(blocks, Y=diet, ncomp=1, measure="unknown")


def test_the_number_of_candidates_is_checked(dataset):
    """The candidates must give one value per block."""
    blocks, diet = dataset

    with pytest.raises(ValueError, match="test_keepX"):
        tune_block_plsda(
            blocks, Y=diet, ncomp=1, test_keepX={"gene": [5, 10]}
        )


def test_the_sparse_tuning_is_the_same_function(dataset):
    """The sparse tuning shares the algorithm of the dense one."""
    blocks, diet = dataset

    outcome = tune_block_splsda(
        blocks,
        Y=diet,
        ncomp=1,
        test_keepX={"gene": [5], "lipid": [3]},
        design=1,
        folds=3,
        nrepeat=1,
        seed=42,
    )

    assert outcome.measure == "BER"
    assert outcome.error_rate.shape == (1, 1)
