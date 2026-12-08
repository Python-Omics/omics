# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the performance assessment of the block models.

The test regenerates the fixtures with the real functions of mixOmics and
compares the output of ``perf_block`` with the live R objects.  It is marked
with ``r_oracle`` and is skipped when R or mixOmics is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = (
    Path(__file__).parent / "r_reference" / "generate_block_perf_tune_fixtures.R"
)
FIXTURES = {"nutrimouse": "nutrimouse", "breast.TCGA": "breastTCGA"}
DATASETS = tuple(FIXTURES)
ATOL = 1e-6


def _r_has_mixomics() -> bool:
    if shutil.which("Rscript") is None:
        return False
    proc = subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            'suppressPackageStartupMessages(library(mixOmics)); cat("OK")',
        ],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and "OK" in proc.stdout


pytestmark = [
    pytest.mark.r_oracle,
    pytest.mark.skipif(
        not _r_has_mixomics(),
        reason="R + mixOmics are required for the R/Python parity tests",
    ),
]


@pytest.fixture(scope="module")
def live_fixtures(tmp_path_factory):
    """Regenerate the fixtures with the installed mixOmics."""
    output = tmp_path_factory.mktemp("block_perf_live")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(output)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    return {
        name: json.loads(
            (output / f"block_perf_tune_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


@pytest.fixture(scope="module")
def live_repeated_fixtures(tmp_path_factory):
    """Regenerate the fixtures of the repeated assessment."""
    output = tmp_path_factory.mktemp("block_perf_repeat_live")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(output)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    return {
        name: json.loads(
            (output / f"block_perf_repeat_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


@pytest.fixture(scope="module")
def live_tune_fixtures(tmp_path_factory):
    """Regenerate the fixtures of the selection of the number of variables."""
    output = tmp_path_factory.mktemp("block_tune_live")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(output)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    return {
        name: json.loads(
            (output / f"block_tune_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


def _assessment(fixture: dict, dataset: str):
    """Return the assessment of the model of one dataset."""
    from pythomics.datasets import load_breast_tcga, load_nutrimouse
    from pythomics.models.block import block_splsda

    if dataset == "nutrimouse":
        data = load_nutrimouse()
        blocks = {
            "gene": data.gene.iloc[:, :40],
            "lipid": data.lipid.iloc[:, :20],
        }
        classes = data.diet
        keep = {"gene": [10, 5], "lipid": [5, 3]}
        design = 1.0
    else:
        data = load_breast_tcga()
        blocks = data.train_blocks
        classes = data.train_subtype
        keep = {"mrna": [10, 5], "mirna": [5, 3], "protein": [2, 2]}
        design = 0.1
    ncomp = 2
    model = block_splsda(
        blocks, Y=classes, ncomp=ncomp, keepX=keep, design=design
    )
    values = fixture["initialisation"]
    folds = len(fixture["folds"][0])
    initialisations = [
        [
            [
                [np.asarray(vector, dtype=float) for vector in item]
                for item in values[fold * ncomp : (fold + 1) * ncomp]
            ]
            for fold in range(folds)
        ]
        for _ in fixture["folds"]
    ]
    fold_list = [
        [np.asarray(fold, dtype=int) for fold in repetition]
        for repetition in fixture["folds"]
    ]
    return model.perf(
        folds_list=fold_list,
        nrepeat=len(fold_list),
        dist=("all",),
        initialisations=initialisations,
    )


def _check(values, expected, label):
    """Check that two arrays of values agree."""
    expected = np.asarray(expected, dtype=float)
    values = np.asarray(values, dtype=float)
    assert expected.shape == values.shape, label
    assert np.max(np.abs(expected - values)) <= ATOL, label


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_error_rates_of_the_assessment_match_live_r(dataset, live_fixtures):
    """The error rates of the assessment match the live mixOmics object."""
    fixture = live_fixtures[dataset]

    outcome = _assessment(fixture, dataset)

    reference = fixture["perf"]
    for name, rows in zip(
        reference["error_rate_names"], reference["error_rate"].values()
    ):
        _check(outcome.error_rate[name].to_numpy(), rows, f"{dataset} {name}")
    for name, per_distance in zip(
        reference["error_rate_per_class_names"],
        reference["error_rate_per_class"].values(),
    ):
        for distance, rows in per_distance.items():
            _check(
                outcome.error_rate_per_class[name][distance].to_numpy(),
                rows,
                f"{dataset} {name} {distance}",
            )
    _check(
        outcome.averaged_predict_error_rate.to_numpy(),
        reference["averaged_predict_error_rate"],
        f"{dataset} averaged",
    )
    _check(
        outcome.weighted_predict_error_rate.to_numpy(),
        reference["weighted_predict_error_rate"],
        f"{dataset} weighted",
    )
    for distance, rows in reference["majority_vote_error_rate"].items():
        _check(
            outcome.majority_vote_error_rate[distance].to_numpy(),
            rows,
            f"{dataset} majority {distance}",
        )
    for distance, rows in reference["weighted_vote_error_rate"].items():
        _check(
            outcome.weighted_vote_error_rate[distance].to_numpy(),
            rows,
            f"{dataset} weighted vote {distance}",
        )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_predictions_of_the_assessment_match_live_r(dataset, live_fixtures):
    """The predicted classes of the assessment match the live mixOmics object."""
    fixture = live_fixtures[dataset]

    outcome = _assessment(fixture, dataset)

    for name, per_distance in fixture["perf"]["classes"].items():
        for distance, components in per_distance.items():
            for component, values in enumerate(components):
                assert [str(value) for value in values] == outcome.classes[name][
                    distance
                ][component], (dataset, name, distance, component)


def _repeated_assessment(fixture: dict, dataset: str):
    """Return the repeated assessment of the model of one dataset."""
    from pythomics.datasets import load_breast_tcga, load_nutrimouse
    from pythomics.models.block import block_splsda

    if dataset == "nutrimouse":
        data = load_nutrimouse()
        blocks = {
            "gene": data.gene.iloc[:, :40],
            "lipid": data.lipid.iloc[:, :20],
        }
        classes = data.diet
        keep = {"gene": [10, 5], "lipid": [5, 3]}
        design = 1.0
    else:
        data = load_breast_tcga()
        blocks = data.train_blocks
        classes = data.train_subtype
        keep = {"mrna": [10, 5], "mirna": [5, 3], "protein": [2, 2]}
        design = 0.1
    ncomp = 2
    model = block_splsda(
        blocks, Y=classes, ncomp=ncomp, keepX=keep, design=design
    )
    repetition = fixture["repetition"]
    folds = [
        [np.asarray(fold, dtype=int) for fold in group]
        for group in repetition["folds"]
    ]
    nrepeat = len(folds)
    n_folds = len(folds[0])
    values = repetition["initialisation"]
    initialisations = [
        [
            [
                [np.asarray(vector, dtype=float) for vector in item]
                for item in values[
                    (rep * n_folds + fold) * ncomp : (rep * n_folds + fold + 1) * ncomp
                ]
            ]
            for fold in range(n_folds)
        ]
        for rep in range(nrepeat)
    ]
    return model.perf(
        folds_list=folds,
        nrepeat=nrepeat,
        dist=("all",),
        initialisations=initialisations,
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_repeated_assessment_matches_live_r(dataset, live_repeated_fixtures):
    """The repeated assessment matches the live mixOmics object."""
    fixture = live_repeated_fixtures[dataset]

    outcome = _repeated_assessment(fixture, dataset)

    reference = fixture["repetition"]
    for name, rows in reference["error_rate"].items():
        _check(rows, outcome.error_rate[name].to_numpy(), f"{dataset} {name}")
    for name, rows in reference["error_rate_sd"].items():
        _check(
            rows, outcome.error_rate_sd[name].to_numpy(), f"{dataset} {name} sd"
        )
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
    for framework, rows in reference["choice_ncomp"].items():
        computed = outcome.choice_ncomp[framework]
        assert computed is not None, (dataset, framework)
        _check(
            np.asarray(rows, dtype=float).reshape(computed.shape),
            computed.to_numpy(),
            f"{dataset} {framework}",
        )


def _tune_selection(fixture: dict, dataset: str, variant: str):
    """Return the selection of the number of variables of one dataset."""
    from pythomics.datasets import load_breast_tcga, load_nutrimouse
    from pythomics.models.block_assess import tune_block_plsda

    if dataset == "nutrimouse":
        data = load_nutrimouse()
        blocks = {
            "gene": data.gene.iloc[:, :40],
            "lipid": data.lipid.iloc[:, :20],
        }
        classes = data.diet
    else:
        data = load_breast_tcga()
        blocks = {
            name: data.train_blocks[name].iloc[:, :60]
            for name in ("mrna", "mirna", "protein")
        }
        classes = data.train_subtype
    ncomp = fixture["ncomp"]
    nrepeat = fixture["nrepeat"]
    reference = fixture["variants"][variant]
    n_folds = len(reference["folds"][0])
    values = reference["initialisation"]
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
    folds_list = [
        [
            [
                np.asarray(fold, dtype=int)
                for fold in reference["folds"][component * nrepeat + repetition]
            ]
            for repetition in range(nrepeat)
        ]
        for component in range(ncomp)
    ]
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
        folds_list=folds_list,
        initialisations=initialisations,
    )


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize(
    "variant",
    ("BER_weighted", "BER_majority", "overall_weighted", "overall_majority"),
)
def test_the_selection_of_the_variables_matches_live_r(
    dataset, variant, live_tune_fixtures
):
    """The selection of the number of variables matches the live mixOmics."""
    fixture = live_tune_fixtures[dataset]

    outcome = _tune_selection(fixture, dataset, variant)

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
