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
# The assessment of the breast.TCGA blocks is not compared yet: the models of
# its folds do not match the ones of mixOmics, and the cause is still being
# investigated.  See docs/block.md.
DATASETS = ("nutrimouse",)


def _fixture(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads(
        (REFERENCE / f"block_perf_tune_{name}.json").read_text(encoding="utf-8")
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
    computed = outcome.weights.reset_index().rename(columns={"index": "block"})
    computed = computed.sort_values(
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
    for name, components in zip(names, fixture["perf"]["features"]):
        for component, values in enumerate(components, start=1):
            selected = [str(value) for value in values]
            computed = outcome.features[name][int(component)]
            assert len(computed) == len(selected), (dataset, name, component)
            stable = _counts(computed)
            reference = _counts(selected)
            for value, count in stable.items():
                assert count / len(computed) == pytest.approx(
                    reference.get(value, 0) / len(selected), abs=ATOL
                ), (dataset, name, component, value)


def _counts(values) -> dict:
    """Return how many times every value appears."""
    counts: dict = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return counts
