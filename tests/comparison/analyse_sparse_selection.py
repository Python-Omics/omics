#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Analyse the variables that the sparse models select in every fold.

The script fits the sparse models of ``pythomics`` on the training rows of
the folds that mixOmics used, compares the selected variables with the ones
that mixOmics selected and reports the magnitude of the loadings of the
variables that are at the boundary of the selection.

Usage:
    python tests/comparison/analyse_sparse_selection.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pythomics.datasets import load_liver_toxicity
from pythomics.models import spls

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "tests" / "comparison" / "r_reference"


def _fixture() -> dict:
    """Return the fixture of the liver toxicity case."""
    return json.loads(
        (REFERENCE / "perf_tune_liver.json").read_text(encoding="utf-8")
    )


def _analysis() -> dict:
    """Return the analysis of mixOmics."""
    path = REFERENCE / "sparse_selection_analysis.json"
    if not path.exists():
        raise SystemExit(
            "Run 'Rscript tests/comparison/r_reference/analyse_sparse_selection.R' first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    """Compare the selected variables and report the ties."""
    fixture = _fixture()
    analysis = _analysis()
    dataset = load_liver_toxicity()
    genes = [int(value) for value in fixture["genes"]]
    X = dataset.gene.iloc[:, genes]
    Y = dataset.clinic[["BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L."]]
    columns = np.asarray(X.columns, dtype=object)

    differences = 0
    total = 0
    for key, entries in analysis.items():
        component, keep_x, keep_y = key.split("_")
        component = int(component.replace("comp", ""))
        keep_x = int(keep_x.replace("keepX", ""))
        keep_y = int(keep_y.replace("keepY", ""))
        for entry in entries:
            total += 1
            omit = np.asarray(entry["fold"], dtype=int)
            keep = np.setdiff1d(np.arange(X.shape[0]), omit)
            model = spls(
                X.to_numpy(dtype=float)[keep],
                Y.to_numpy(dtype=float)[keep],
                ncomp=component,
                keep_x=[keep_x] * component,
                keep_y=[keep_y] * component,
                mode="regression",
                near_zero_var=False,
                scale=True,
            )
            selected = model.select_var(comp=component)["X"]["name"]
            positions = [int(str(name).replace("X", "")) - 1 for name in selected]
            actual = [str(columns[position]) for position in positions]
            expected = [
                str(columns[int(np.flatnonzero(columns == str(name))[0])])
                for name in entry["selected"]
            ]
            if actual == expected:
                continue
            differences += 1
            magnitudes = np.asarray(entry["loadings"], dtype=float)
            order = np.argsort(-np.abs(magnitudes))
            boundary = int(min(keep_x, len(order)))
            only_r = [name for name in expected if name not in actual]
            only_python = [name for name in actual if name not in expected]
            print(f"{key} repetition {entry['repetition']} fold {entry['fold']}")
            print(f"  only in mixOmics: {only_r}")
            print(f"  only in pythomics: {only_python}")
            for name in only_r + only_python:
                position = int(np.flatnonzero(columns == name)[0])
                print(
                    f"  {name}: |loading| = {abs(magnitudes[position]):.16e}, "
                    f"rank = {int(np.flatnonzero(order == position)[0]) + 1}"
                )
            print(
                "  gap between the selected and the rejected magnitudes: "
                f"{abs(abs(magnitudes[order[boundary - 1]]) - abs(magnitudes[order[boundary]])):.3e}"
            )
    print(f"\n{differences} folds out of {total} select a different variable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
