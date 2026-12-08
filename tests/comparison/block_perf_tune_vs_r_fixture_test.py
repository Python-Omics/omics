# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the performance assessment of the block models with mixOmics.

The fixtures are produced by
``tests/comparison/r_reference/generate_block_perf_tune_fixtures.R``, which
calls the real functions of mixOmics and captures the initialisation of every
model that is fitted inside the cross-validation.  The tests do not need R.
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
# The name of the fixture of every dataset.
FIXTURES = {"nutrimouse": "nutrimouse", "breast.TCGA": "breastTCGA"}


def _fixture(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads(
        (REFERENCE / f"block_perf_tune_{FIXTURES[name]}.json").read_text(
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


def _initialisations(fixture: dict, ncomp: int) -> list:
    """Return the initialisation of every fold and component.

    The initialisations are captured in the order of the fits of mixOmics: the
    folds of every repetition, and the components of every fold.
    """
    values = fixture["initialisation"]
    folds = len(fixture["folds"][0])
    return [
        [
            [
                [np.asarray(vector, dtype=float) for vector in item]
                for item in values[fold * ncomp : (fold + 1) * ncomp]
            ]
            for fold in range(folds)
        ]
        for _ in fixture["folds"]
    ]


def _assessment(fixture: dict, dataset: str):
    """Return the assessment of the model of one dataset."""
    blocks, classes, keep, design = _blocks(dataset)
    ncomp = 2
    model = block_splsda(
        blocks, Y=classes, ncomp=ncomp, keepX=keep, design=design
    )
    folds = [
        [np.asarray(fold, dtype=int) for fold in repetition]
        for repetition in fixture["folds"]
    ]
    outcome = model.perf(
        folds_list=folds,
        nrepeat=len(folds),
        dist=("all",),
        initialisations=_initialisations(fixture, ncomp),
    )
    return outcome


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_weights_of_the_folds_match_r(dataset):
    """The weights of the folds of the assessment match the ones of R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    reference = fixture["perf"]["weights"]
    expected = np.asarray(reference["values"], dtype=float)
    order = np.lexsort(
        (
            np.asarray(reference["block"], dtype=object),
            np.asarray(reference["rep"], dtype=int),
            np.asarray(reference["fold"], dtype=int),
        )
    )
    expected = expected[order]
    computed = outcome.weights.sort_values(
        ["fold", "rep", "block"], kind="stable"
    )
    computed = computed[["comp1", "comp2"]].to_numpy()
    assert expected.shape == computed.shape, dataset
    assert np.max(np.abs(expected - computed)) <= ATOL, dataset


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_features_of_the_blocks_match_r(dataset):
    """The stability of the variables of the blocks matches the one of R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    names = list(fixture["perf"]["feature_names"])
    for name, components in zip(names, fixture["perf"]["features"].values()):
        for component, values in enumerate(components.values(), start=1):
            selected = [str(value) for value in values["name"]]
            computed = outcome.features[name][int(component)]
            n_folds = len(computed)
            stable = _counts(computed)
            reference = dict(zip(selected, values["count"]))
            # The stability of a variable is the proportion of the folds that
            # select it.
            for value, count in stable.items():
                assert count / n_folds == pytest.approx(
                    reference.get(value, 0), abs=ATOL
                ), (dataset, name, component, value)
            for value, count in reference.items():
                assert stable.get(value, 0) / n_folds == pytest.approx(
                    count, abs=ATOL
                ), (dataset, name, component, value)


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rate_of_the_blocks_matches_r(dataset):
    """The error rate of every block and distance matches the one of R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    names = list(fixture["perf"]["error_rate_names"])
    for name, rows in zip(names, fixture["perf"]["error_rate"].values()):
        expected = np.asarray(rows, dtype=float)
        computed = outcome.error_rate[name].to_numpy()
        assert expected.shape == computed.shape, (dataset, name)
        assert np.max(np.abs(expected - computed)) <= ATOL, (dataset, name)


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rate_of_every_class_matches_r(dataset):
    """The error rate of every class matches the one of R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    names = list(fixture["perf"]["error_rate_per_class_names"])
    for name, per_distance in zip(
        names, fixture["perf"]["error_rate_per_class"].values()
    ):
        for distance, rows in per_distance.items():
            expected = np.asarray(rows, dtype=float)
            computed = outcome.error_rate_per_class[name][distance].to_numpy()
            assert expected.shape == computed.shape, (dataset, name, distance)
            assert np.max(np.abs(expected - computed)) <= ATOL, (
                dataset,
                name,
                distance,
            )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rate_of_the_votes_matches_r(dataset):
    """The error rate of the majority and of the weighted vote matches R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    majority = fixture["perf"]["majority_vote_error_rate"]
    for distance, rows in majority.items():
        expected = np.asarray(rows, dtype=float)
        computed = outcome.majority_vote_error_rate[distance].to_numpy()
        assert expected.shape == computed.shape, (dataset, distance)
        assert np.max(np.abs(expected - computed)) <= ATOL, (dataset, distance)
    weighted = fixture["perf"]["weighted_vote_error_rate"]
    for distance, rows in weighted.items():
        expected = np.asarray(rows, dtype=float)
        computed = outcome.weighted_vote_error_rate[distance].to_numpy()
        assert expected.shape == computed.shape, (dataset, distance)
        assert np.max(np.abs(expected - computed)) <= ATOL, (dataset, distance)


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rate_of_the_predictions_matches_r(dataset):
    """The error rate of the averaged and of the weighted prediction matches R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    expected = np.asarray(
        fixture["perf"]["averaged_predict_error_rate"], dtype=float
    )
    computed = outcome.averaged_predict_error_rate.to_numpy()
    assert expected.shape == computed.shape, dataset
    assert np.max(np.abs(expected - computed)) <= ATOL, dataset
    expected = np.asarray(
        fixture["perf"]["weighted_predict_error_rate"], dtype=float
    )
    computed = outcome.weighted_predict_error_rate.to_numpy()
    assert expected.shape == computed.shape, dataset
    assert np.max(np.abs(expected - computed)) <= ATOL, dataset


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_predicted_classes_match_r(dataset):
    """The predicted classes of every block and distance match the ones of R."""
    fixture = _fixture(dataset)

    outcome = _assessment(fixture, dataset)

    for name, per_distance in fixture["perf"]["classes"].items():
        for distance, components in per_distance.items():
            for component, values in enumerate(components):
                expected = [str(value) for value in values]
                computed = outcome.classes[name][distance][component]
                assert expected == computed, (dataset, name, distance, component)


def _counts(values) -> dict:
    """Return how many times every variable is selected by the folds."""
    counts: dict = {}
    for entry in values:
        for value in entry:
            counts[str(value)] = counts.get(str(value), 0) + 1
    return counts
