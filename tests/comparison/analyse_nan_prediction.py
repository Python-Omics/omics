#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the prediction of the discriminant models with missing values.

The script fits the model on the training rows of the first fold of the
fixture ``perf_tune_nutrimouse.json``, predicts the test rows and compares
the internals with the ones that mixOmics recorded.

Usage:
    python tests/comparison/analyse_nan_prediction.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pythomics.datasets import load_nutrimouse
from pythomics.models import plsda, splsda

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "tests" / "comparison" / "r_reference"


def _fixture() -> dict:
    """Return the fixture of the nutrimouse case."""
    return json.loads(
        (REFERENCE / "perf_tune_nutrimouse.json").read_text(encoding="utf-8")
    )


def _analysis() -> dict:
    """Return the analysis of mixOmics."""
    path = REFERENCE / "nan_prediction_analysis.json"
    if not path.exists():
        raise SystemExit(
            "Run 'Rscript tests/comparison/r_reference/analyse_nan_prediction.R' first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _report(name: str, expected, actual) -> float:
    """Print the maximum difference of two arrays and return it."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.shape != actual.shape:
        print(f"{name}: shapes differ, {expected.shape} against {actual.shape}")
        return float("nan")
    difference = np.max(np.abs(expected - actual))
    print(f"{name}: max |R - Python| = {difference:.3e}")
    return float(difference)


def main() -> int:
    """Compare the internals of the prediction with the ones of mixOmics."""
    fixture = _fixture()
    analysis = _analysis()

    mouse = load_nutrimouse()
    X = mouse.lipid.to_numpy(dtype=float)
    y = np.asarray(mouse.diet.astype(str), dtype=object)
    missing = fixture["perf_plsda_nan"]["missing"]
    for row, column in zip(missing["row"], missing["column"]):
        X[row - 1, column - 1] = np.nan

    omit = np.asarray(analysis["omit"], dtype=int) - 1
    keep = np.setdiff1d(np.arange(X.shape[0]), omit)
    model = plsda(X[keep], y[keep], ncomp=2)
    prediction = model.predict(X[omit], dist="all")

    _report("variates of the training data", analysis["variates"], model.variates["X"])
    _report("loadings of X", analysis["loadings"], model.loadings["X"])
    _report("centroids", analysis["centroids"], prediction["centroids"])
    _report("predicted variates", analysis["t_pred"], prediction["variates"])
    _report("predicted scores", analysis["predict"], prediction["predict"])
    sparse = splsda(X[keep], y[keep], ncomp=2, keep_x=[3, 8])
    sparse_prediction = sparse.predict(X[omit], dist="all")
    _report(
        "variates of the sparse model",
        analysis["sparse_variates"],
        sparse.variates["X"],
    )
    _report(
        "loadings of the sparse model",
        analysis["sparse_loadings"],
        sparse.loadings["X"],
    )
    _report(
        "centroids of the sparse model",
        analysis["sparse_centroids"],
        sparse_prediction["centroids"],
    )
    _report(
        "predicted variates of the sparse model",
        analysis["sparse_t_pred"],
        sparse_prediction["variates"],
    )
    for distance in ("max.dist", "centroids.dist", "mahalanobis.dist"):
        expected = np.asarray(analysis["sparse_classes"][distance], dtype=object)
        actual = np.asarray(sparse_prediction["class"][distance], dtype=object)
        same = expected.shape == actual.shape and bool(
            np.all(expected == actual)
        )
        print(f"classes of {distance}: {'identical' if same else 'different'}")
        if not same:
            for row in range(expected.shape[0]):
                if expected[row, 0] != actual[row, 0] or (
                    expected.shape[1] > 1
                    and expected[row, 1] != actual[row, 1]
                ):
                    print(
                        f"   sample {omit[row] + 1}: R = {list(expected[row])},"
                        f" Python = {list(actual[row])}"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
