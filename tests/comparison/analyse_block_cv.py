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
loadings, the weights and the predicted classes with the ones of R.

The comparison shows that the models, their predictions and their weights
agree exactly, and that the error rates of ``perf.diablo`` do not: the
internal routine of mixOmics regroups the predicted classes of the folds with
an index swap, so the error rate of every distance is computed with the classes
of the first distance.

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
from pythomics.models.block_assess import _error_rates  # noqa: E402

ANALYSIS = ROOT / "tests" / "comparison" / "r_reference" / "analyse_block_cv.R"
DISTANCES = ("max.dist", "centroids.dist", "mahalanobis.dist")


def main(directory: str | None = None) -> int:
    """Run the analysis and print the differences."""
    with tempfile.TemporaryDirectory(prefix="block_cv_") as temporary:
        if directory is None:
            subprocess.run(
                ["Rscript", "--vanilla", str(ANALYSIS), temporary],
                check=True,
                cwd=ROOT,
            )
            directory = temporary
        reference = json.loads(
            (Path(directory) / "block_cv_reference.json").read_text(encoding="utf-8")
        )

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
                f"{np.max(np.abs(expected - actual)):.3e}"
            )
            expected = np.asarray(reference["loadings"][fold_index][name], dtype=float)
            actual = model.loadings[name].to_numpy()
            print(
                f"  fold {fold_index} loadings {name}: "
                f"{np.max(np.abs(expected - actual)):.3e}"
            )
        expected = np.asarray(reference["weights"][fold_index], dtype=float)
        actual = model.weights.to_numpy()
        print(
            f"  fold {fold_index} weights: "
            f"{np.max(np.abs(expected - actual)):.3e}"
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

    truth = np.concatenate(truths)
    print("The error rate of the classes and the one of perf.diablo:")
    for name in blocks:
        for index, distance in enumerate(DISTANCES):
            error, _ = _error_rates(
                truth, np.concatenate(predictions[name][distance])
            )
            reference_value = reference["error_rate_of_perf"][name][index]
            print(
                f"  {name} {distance}: the classes give {error:.4f}, "
                f"perf.diablo gives {reference_value:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else None))
