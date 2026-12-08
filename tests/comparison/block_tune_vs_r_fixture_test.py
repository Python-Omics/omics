# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the selection of the number of variables of the block models.

The fixtures are produced by
``tests/comparison/r_reference/generate_block_perf_tune_fixtures.R``, which
calls the real ``tune.block.splsda`` of mixOmics.  The folds that mixOmics
draws are captured with a trace of the internal routine that stratifies the
samples, and the initialisation of every model that is fitted inside the
cross-validation is captured with a trace of ``initialisation_by_svd``.  The
tests do not need R.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pythomics.datasets import load_breast_tcga, load_nutrimouse
from pythomics.models.block_assess import tune_block_plsda, tune_block_splsda

REFERENCE = Path(__file__).parent / "r_reference"
ATOL = 1e-6
DATASETS = ("nutrimouse", "breast.TCGA")
FIXTURES = {"nutrimouse": "nutrimouse", "breast.TCGA": "breastTCGA"}
VARIANTS = (
    "BER_weighted",
    "BER_majority",
    "overall_weighted",
    "overall_majority",
)


def _fixture(name: str) -> dict:
    """Return the fixture of the selection of one dataset."""
    return json.loads(
        (REFERENCE / f"block_tune_{FIXTURES[name]}.json").read_text(encoding="utf-8")
    )


def _blocks(dataset: str):
    """Return the blocks and the classes of one dataset."""
    if dataset == "nutrimouse":
        data = load_nutrimouse()
        blocks = {
            "gene": data.gene.iloc[:, :40],
            "lipid": data.lipid.iloc[:, :20],
        }
        return blocks, data.diet
    data = load_breast_tcga()
    return (
        {
            name: data.train_blocks[name].iloc[:, :60]
            for name in ("mrna", "mirna", "protein")
        },
        data.train_subtype,
    )


def _initialisations(variant: dict, n_folds: int, nrepeat: int, ncomp: int) -> list:
    """Return the initialisation of every component, repetition and fold.

    The initialisations are captured in the order of the fits of mixOmics: the
    components, the repetitions, the folds of every repetition and the
    components of every fold.
    """
    values = variant["initialisation"]
    initialisations = []
    base = 0
    for component in range(1, ncomp + 1):
        level = []
        for repetition in range(nrepeat):
            folds = []
            for fold in range(n_folds):
                start = base + (repetition * n_folds + fold) * component
                folds.append(
                    [
                        [np.asarray(vector, dtype=float) for vector in item]
                        for item in values[start : start + component]
                    ]
                )
            level.append(folds)
        initialisations.append(level)
        base += nrepeat * n_folds * component
    return initialisations


def _folds(variant: dict, nrepeat: int, ncomp: int) -> list:
    """Return the folds of every component and repetition."""
    return [
        [
            [
                np.asarray(fold, dtype=int)
                for fold in variant["folds"][component * nrepeat + repetition]
            ]
            for repetition in range(nrepeat)
        ]
        for component in range(ncomp)
    ]


def _selection(fixture: dict, dataset: str, variant: str):
    """Return the selection of the number of variables of one dataset."""
    blocks, classes = _blocks(dataset)
    ncomp = fixture["ncomp"]
    nrepeat = fixture["nrepeat"]
    data = fixture["variants"][variant]
    n_folds = len(data["folds"][0])
    return tune_block_plsda(
        blocks,
        Y=classes,
        ncomp=ncomp,
        test_keepX=fixture["test_keepX"],
        design=fixture["design"],
        validation="Mfold",
        nrepeat=nrepeat,
        dist=("max.dist",),
        measure="BER" if variant.startswith("BER") else "overall",
        weighted=variant.endswith("weighted"),
        folds_list=_folds(data, nrepeat, ncomp),
        initialisations=_initialisations(data, n_folds, nrepeat, ncomp),
    )


def _check(expected, actual, label):
    """Check that two arrays of values agree."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    assert expected.shape == actual.shape, label
    assert np.max(np.abs(expected - actual)) <= ATOL, label


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_error_rate_of_the_candidates_matches_r(dataset, variant):
    """The error rate of every candidate matches the one of R."""
    fixture = _fixture(dataset)

    outcome = _selection(fixture, dataset, variant)

    reference = fixture["variants"][variant]
    _check(
        reference["error_rate"],
        outcome.error_rate.to_numpy(),
        f"{dataset} {variant}",
    )
    _check(
        reference["error_rate_sd"],
        outcome.error_rate_sd.to_numpy(),
        f"{dataset} {variant} sd",
    )
    for component, rows in reference["error_rate_all"].items():
        _check(
            rows,
            outcome.error_rate_all[component],
            f"{dataset} {variant} {component}",
        )
    for component, rows in reference["error_rate_class"].items():
        _check(
            rows,
            outcome.error_rate_class[component].to_numpy(),
            f"{dataset} {variant} {component} class",
        )


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_selected_variables_match_r(dataset, variant):
    """The selected number of variables and the number of components match R."""
    fixture = _fixture(dataset)

    outcome = _selection(fixture, dataset, variant)

    reference = fixture["variants"][variant]
    assert outcome.choice_keep_x == {
        name: [int(value) for value in values]
        for name, values in reference["choice_keepX"].items()
    }
    assert outcome.choice_ncomp["ncomp"] == reference["choice_ncomp"]["ncomp"]
    _check(
        reference["choice_ncomp"]["values"],
        outcome.choice_ncomp["values"],
        f"{dataset} {variant} choice.ncomp",
    )


def test_the_sparse_selection_is_the_same():
    """The sparse selection returns the same result as the dense one."""
    fixture = _fixture("nutrimouse")
    blocks, classes = _blocks("nutrimouse")
    ncomp = fixture["ncomp"]
    nrepeat = fixture["nrepeat"]
    data = fixture["variants"]["BER_weighted"]
    n_folds = len(data["folds"][0])
    arguments = dict(
        Y=classes,
        ncomp=ncomp,
        test_keepX=fixture["test_keepX"],
        design=fixture["design"],
        validation="Mfold",
        nrepeat=nrepeat,
        dist=("max.dist",),
        measure="BER",
        weighted=True,
        folds_list=_folds(data, nrepeat, ncomp),
        initialisations=_initialisations(data, n_folds, nrepeat, ncomp),
    )
    dense = tune_block_plsda(blocks, **arguments)
    sparse = tune_block_splsda(blocks, **arguments)

    assert dense.choice_keep_x == sparse.choice_keep_x
    _check(dense.error_rate.to_numpy(), sparse.error_rate.to_numpy(), "error rate")
