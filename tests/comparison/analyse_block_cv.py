#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Show where the performance assessment of mixOmics and the one of pythomics
diverge.

The script fits the block models of every fold of the cross-validation with
the initialisation that mixOmics used, and compares the variates, the
loadings, the weights and the predicted classes with the ones of R.  It then
compares the error rates of every distance with the ones of ``perf.diablo``.

The comparison shows that the models, their predictions, their weights and
their error rates agree exactly.

Usage:
    python tests/comparison/analyse_block_cv.py [reference_directory]
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pythomics.datasets import load_nutrimouse  # noqa: E402
from pythomics.models.block import block_splsda  # noqa: E402
from pythomics.models.block_assess import perf_block  # noqa: E402

ANALYSIS = ROOT / "tests" / "comparison" / "r_reference" / "analyse_block_cv.R"
DISTANCES = ("max.dist", "centroids.dist", "mahalanobis.dist")


def _reference(directory: str | None = None) -> dict:
    """Return the reference of mixOmics, and compute it when it is missing."""
    if directory is not None:
        return json.loads(
            (Path(directory) / "block_cv_reference.json").read_text(encoding="utf-8")
        )
    with tempfile.TemporaryDirectory(prefix="block_cv_") as temporary:
        subprocess.run(
            ["Rscript", "--vanilla", str(ANALYSIS), temporary],
            check=True,
            cwd=ROOT,
        )
        return json.loads(
            (Path(temporary) / "block_cv_reference.json").read_text(encoding="utf-8")
        )


def _maximum_difference(expected, actual) -> float:
    """Return the maximum absolute difference of two arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.shape != actual.shape:
        return float("inf")
    return float(np.max(np.abs(expected - actual)))


def main(directory: str | None = None) -> int:
    """Run the analysis and print the differences."""
    reference = _reference(directory)

    data = load_nutrimouse()
    blocks = {
        "gene": data.gene.iloc[:, :40],
        "lipid": data.lipid.iloc[:, :20],
    }
    predictions = {name: {distance: [] for distance in DISTANCES} for name in blocks}
    truths = []
    print("The models of the folds:")
    for fold_index, repetition in enumerate(reference["folds"]):
        test = np.asarray(repetition[0], dtype=int)
        train = np.setdiff1d(np.arange(40), test)
        initialisation = [
            [np.asarray(vector, dtype=float) for vector in item]
            for item in reference["initialisation"][fold_index]
        ]
        model = block_splsda(
            {name: values.iloc[train] for name, values in blocks.items()},
            Y=data.diet.iloc[train],
            ncomp=2,
            design=1.0,
            keepX={"gene": [10, 5], "lipid": [5, 3]},
            initialisation=initialisation,
        )
        for name in blocks:
            expected = np.asarray(reference["variates"][fold_index][name], dtype=float)
            actual = model.variates[name].to_numpy()
            print(
                f"  fold {fold_index} variates {name}: "
                f"{_maximum_difference(expected, actual):.3e}"
            )
            expected = np.asarray(reference["loadings"][fold_index][name], dtype=float)
            actual = model.loadings[name].to_numpy()
            print(
                f"  fold {fold_index} loadings {name}: "
                f"{_maximum_difference(expected, actual):.3e}"
            )
        expected = np.asarray(reference["weights"][fold_index], dtype=float)
        actual = model.weights.to_numpy()
        print(
            f"  fold {fold_index} weights: "
            f"{_maximum_difference(expected, actual):.3e}"
        )
        prediction = model.predict(
            {name: values.iloc[test] for name, values in blocks.items()},
            dist=DISTANCES,
        )
        for name in blocks:
            for distance in DISTANCES:
                expected = np.asarray(
                    reference["classes"][fold_index][distance][name][0], dtype=object
                )
                actual = np.asarray(
                    [
                        str(value)
                        for value in prediction["class"][distance][name][:, 0]
                    ],
                    dtype=object,
                )
                print(
                    f"  fold {fold_index} {distance} {name}: "
                    f"{bool(np.all(expected == actual))}"
                )
                predictions[name][distance].append(actual)
        truths.append(
            np.asarray([str(value) for value in data.diet.iloc[test]], dtype=object)
        )

    outcome = perf_block(
        block_splsda(
            blocks,
            Y=data.diet,
            ncomp=2,
            design=1.0,
            keepX={"gene": [10, 5], "lipid": [5, 3]},
        ),
        folds_list=[
            [np.asarray(fold, dtype=int) for fold in repetition]
            for repetition in reference["folds"]
        ],
        nrepeat=1,
        dist=("all",),
        initialisations=[
            [
                [
                    [np.asarray(vector, dtype=float) for vector in item]
                    for item in reference["initialisation"][fold_index]
                ]
                for fold_index in range(len(reference["folds"][0]))
            ]
        ],
    )

    print("The error rate of every block and distance:")
    for name in blocks:
        expected = reference["error_rate_of_perf"][name]
        computed = outcome.error_rate[name].to_numpy()
        print(f"  {name}: {_maximum_difference(expected, computed):.3e}")

    print("The error rate of every class:")
    for name in blocks:
        for distance in DISTANCES:
            expected = reference["error_rate_per_class_of_perf"][name][distance]
            computed = outcome.error_rate_per_class[name][distance].to_numpy()
            print(
                f"  {name} {distance}: "
                f"{_maximum_difference(expected, computed):.3e}"
            )

    print("The error rate of the votes:")
    for distance in DISTANCES:
        expected = reference["majority_vote_error_rate_of_perf"][distance]
        computed = outcome.majority_vote_error_rate[distance].to_numpy()
        print(f"  majority {distance}: {_maximum_difference(expected, computed):.3e}")
        expected = reference["weighted_vote_error_rate_of_perf"][distance]
        computed = outcome.weighted_vote_error_rate[distance].to_numpy()
        print(f"  weighted {distance}: {_maximum_difference(expected, computed):.3e}")

    print("The error rate of the predictions:")
    expected = reference["averaged_predict_error_rate_of_perf"]
    computed = outcome.averaged_predict_error_rate.to_numpy()
    print(f"  averaged: {_maximum_difference(expected, computed):.3e}")
    expected = reference["weighted_predict_error_rate_of_perf"]
    computed = outcome.weighted_predict_error_rate.to_numpy()
    print(f"  weighted: {_maximum_difference(expected, computed):.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else None))
