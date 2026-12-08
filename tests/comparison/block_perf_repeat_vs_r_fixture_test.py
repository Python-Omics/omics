# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the repeated performance assessment of the block models with mixOmics.

The fixtures are produced by
``tests/comparison/r_reference/generate_block_perf_tune_fixtures.R``, which
calls the real functions of mixOmics with a number of folds and several
repetitions.  The folds that mixOmics draws are captured with a trace of the
internal routine that stratifies the samples, and the initialisation of every
model that is fitted inside the cross-validation is captured with a trace of
``initialisation_by_svd``.  The tests do not need R.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pythomics.datasets import load_breast_tcga, load_nutrimouse
from pythomics.models.block import block_splsda
from pythomics.models.block_assess import perf_block

REFERENCE = Path(__file__).parent / "r_reference"
ATOL = 1e-6
DATASETS = ("nutrimouse", "breast.TCGA")
FIXTURES = {"nutrimouse": "nutrimouse", "breast.TCGA": "breastTCGA"}
NCOMP = 2


def _fixture(name: str) -> dict:
    """Return the fixture of the repeated assessment of one dataset."""
    return json.loads(
        (REFERENCE / f"block_perf_repeat_{FIXTURES[name]}.json").read_text(
            encoding="utf-8"
        )
    )


def _blocks(dataset: str):
    """Return the blocks and the classes of one dataset."""
    if dataset == "nutrimouse":
        data = load_nutrimouse()
        blocks = {
            "gene": data.gene.iloc[:, :40],
            "lipid": data.lipid.iloc[:, :20],
        }
        return blocks, data.diet, {"gene": [10, 5], "lipid": [5, 3]}, 1.0
    data = load_breast_tcga()
    return (
        data.train_blocks,
        data.train_subtype,
        {"mrna": [10, 5], "mirna": [5, 3], "protein": [2, 2]},
        0.1,
    )


def _initialisations(fixture: dict, n_folds: int, nrepeat: int) -> list:
    """Return the initialisation of every repetition, fold and component.

    The initialisations are captured in the order of the fits of mixOmics: the
    repetitions, the folds of every repetition and the components of every
    fold.
    """
    values = fixture["repetition"]["initialisation"]
    return [
        [
            [
                [np.asarray(vector, dtype=float) for vector in item]
                for item in values[
                    (repetition * n_folds + fold) * NCOMP : (repetition * n_folds + fold + 1)
                    * NCOMP
                ]
            ]
            for fold in range(n_folds)
        ]
        for repetition in range(nrepeat)
    ]


def _assessment(fixture: dict, dataset: str):
    """Return the repeated assessment of the model of one dataset."""
    blocks, classes, keep, design = _blocks(dataset)
    model = block_splsda(
        blocks, Y=classes, ncomp=NCOMP, keepX=keep, design=design
    )
    repetition = fixture["repetition"]
    folds = [
        [np.asarray(fold, dtype=int) for fold in group]
        for group in repetition["folds"]
    ]
    nrepeat = len(folds)
    n_folds = len(folds[0])
    return perf_block(
        model,
        folds_list=folds,
        nrepeat=nrepeat,
        dist=("all",),
        initialisations=_initialisations(fixture, n_folds, nrepeat),
    )


def _check(expected, actual, label):
    """Check that two arrays of values agree."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    assert expected.shape == actual.shape, label
    assert np.max(np.abs(expected - actual)) <= ATOL, label


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rate_of_the_blocks_matches_r(dataset):
    """The mean and the deviation of the error rate match the ones of R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    reference = fixture["repetition"]
    for name, rows in reference["error_rate"].items():
        _check(rows, outcome.error_rate[name].to_numpy(), f"{dataset} {name}")
    for name, rows in reference["error_rate_sd"].items():
        _check(
            rows,
            outcome.error_rate_sd[name].to_numpy(),
            f"{dataset} {name} sd",
        )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rate_of_every_class_matches_r(dataset):
    """The mean and the deviation of the error rate of every class match R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    reference = fixture["repetition"]
    for name, per_distance in reference["error_rate_per_class"].items():
        for distance, rows in per_distance.items():
            _check(
                rows,
                outcome.error_rate_per_class[name][distance].to_numpy(),
                f"{dataset} {name} {distance}",
            )
    for name, per_distance in reference["error_rate_per_class_sd"].items():
        for distance, rows in per_distance.items():
            _check(
                rows,
                outcome.error_rate_per_class_sd[name][distance].to_numpy(),
                f"{dataset} {name} {distance} sd",
            )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rate_of_the_votes_matches_r(dataset):
    """The mean and the deviation of the error rate of the votes match R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    reference = fixture["repetition"]
    for distance, rows in reference["majority_vote_error_rate"].items():
        _check(
            rows,
            outcome.majority_vote_error_rate[distance].to_numpy(),
            f"{dataset} majority {distance}",
        )
    for distance, rows in reference["majority_vote_error_rate_sd"].items():
        _check(
            rows,
            outcome.majority_vote_error_rate_sd[distance].to_numpy(),
            f"{dataset} majority sd {distance}",
        )
    for distance, rows in reference["weighted_vote_error_rate"].items():
        _check(
            rows,
            outcome.weighted_vote_error_rate[distance].to_numpy(),
            f"{dataset} weighted {distance}",
        )
    for distance, rows in reference["weighted_vote_error_rate_sd"].items():
        _check(
            rows,
            outcome.weighted_vote_error_rate_sd[distance].to_numpy(),
            f"{dataset} weighted sd {distance}",
        )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rate_of_the_predictions_matches_r(dataset):
    """The mean and the deviation of the error rate of the predictions match R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    reference = fixture["repetition"]
    _check(
        reference["averaged_predict_error_rate"],
        outcome.averaged_predict_error_rate.to_numpy(),
        f"{dataset} averaged",
    )
    _check(
        reference["averaged_predict_error_rate_sd"],
        outcome.averaged_predict_error_rate_sd.to_numpy(),
        f"{dataset} averaged sd",
    )
    _check(
        reference["weighted_predict_error_rate"],
        outcome.weighted_predict_error_rate.to_numpy(),
        f"{dataset} weighted",
    )
    _check(
        reference["weighted_predict_error_rate_sd"],
        outcome.weighted_predict_error_rate_sd.to_numpy(),
        f"{dataset} weighted sd",
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_number_of_components_matches_r(dataset):
    """The number of optimal components matches the one of R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    for framework, rows in fixture["repetition"]["choice_ncomp"].items():
        computed = outcome.choice_ncomp[framework]
        assert computed is not None, (dataset, framework)
        _check(
            np.asarray(rows, dtype=float).reshape(computed.shape),
            computed.to_numpy(),
            f"{dataset} {framework}",
        )
