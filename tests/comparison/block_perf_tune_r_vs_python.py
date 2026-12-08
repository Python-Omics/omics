#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Performance assessment of the block models: R (mixOmics) vs Python (pythomics)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ATOL = 1e-6
DATASETS = ("nutrimouse", "breast.TCGA")
FIXTURES = {"nutrimouse": "nutrimouse", "breast.TCGA": "breastTCGA"}


def _find_project_root() -> Path:
    """Find the repository root containing the ``pythomics`` package."""
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (candidate / "pythomics").is_dir():
            return candidate
    raise RuntimeError("Could not find the repository root (pythomics/).")


ROOT = _find_project_root()
COMPARISON_DIR = ROOT / "tests" / "comparison"
for _path in (ROOT, COMPARISON_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

GENERATOR = (
    COMPARISON_DIR / "r_reference" / "generate_block_perf_tune_fixtures.R"
)


def _run_r(output_dir: Path) -> dict:
    """Generate the reference fixtures with the installed mixOmics."""
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(output_dir)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    return {
        name: json.loads(
            (output_dir / f"block_perf_tune_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


def _blocks(dataset: str):
    """Return the blocks, the classes and the arguments of one dataset."""
    from pythomics.datasets import load_breast_tcga, load_nutrimouse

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
    """Return the initialisation of every fold and component."""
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


def _difference(expected, actual) -> float:
    """Return the maximum absolute difference of two arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.shape != actual.shape:
        return float("inf")
    return float(np.max(np.abs(expected - actual)))


def _assessment(fixture: dict, dataset: str):
    """Return the assessment of the model of one dataset."""
    from pythomics.models.block import block_splsda

    blocks, classes, keep, design = _blocks(dataset)
    ncomp = 2
    model = block_splsda(
        blocks, Y=classes, ncomp=ncomp, keepX=keep, design=design
    )
    folds = [
        [np.asarray(fold, dtype=int) for fold in repetition]
        for repetition in fixture["folds"]
    ]
    return model.perf(
        folds_list=folds,
        nrepeat=len(folds),
        dist=("all",),
        initialisations=_initialisations(fixture, ncomp),
    )


def compare(reference: dict) -> pd.DataFrame:
    """Compare the assessment of every dataset with the reference fixtures."""
    rows = []
    for dataset in DATASETS:
        fixture = reference[dataset]
        outcome = _assessment(fixture, dataset)
        perf = fixture["perf"]

        expected = np.asarray(perf["weights"]["values"], dtype=float)
        order = np.lexsort(
            (
                np.asarray(perf["weights"]["block"], dtype=object),
                np.asarray(perf["weights"]["rep"], dtype=int),
                np.asarray(perf["weights"]["fold"], dtype=int),
            )
        )
        computed = outcome.weights.sort_values(
            ["fold", "rep", "block"], kind="stable"
        )
        rows.append(
            {
                "dataset": dataset,
                "output": "weights",
                "max_abs_diff": _difference(expected[order], computed[
                    ["comp1", "comp2"]
                ].to_numpy()),
            }
        )

        for name, values in zip(perf["error_rate_names"], perf["error_rate"].values()):
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"error_rate[{name}]",
                    "max_abs_diff": _difference(values, outcome.error_rate[name].to_numpy()),
                }
            )
        for name, per_distance in zip(
            perf["error_rate_per_class_names"],
            perf["error_rate_per_class"].values(),
        ):
            for distance, values in per_distance.items():
                rows.append(
                    {
                        "dataset": dataset,
                        "output": f"error_rate_per_class[{name}][{distance}]",
                        "max_abs_diff": _difference(
                            values,
                            outcome.error_rate_per_class[name][distance].to_numpy(),
                        ),
                    }
                )
        for distance, values in perf["majority_vote_error_rate"].items():
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"majority_vote[{distance}]",
                    "max_abs_diff": _difference(
                        values, outcome.majority_vote_error_rate[distance].to_numpy()
                    ),
                }
            )
        for distance, values in perf["weighted_vote_error_rate"].items():
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"weighted_vote[{distance}]",
                    "max_abs_diff": _difference(
                        values, outcome.weighted_vote_error_rate[distance].to_numpy()
                    ),
                }
            )
        rows.append(
            {
                "dataset": dataset,
                "output": "averaged_predict",
                "max_abs_diff": _difference(
                    perf["averaged_predict_error_rate"],
                    outcome.averaged_predict_error_rate.to_numpy(),
                ),
            }
        )
        rows.append(
            {
                "dataset": dataset,
                "output": "weighted_predict",
                "max_abs_diff": _difference(
                    perf["weighted_predict_error_rate"],
                    outcome.weighted_predict_error_rate.to_numpy(),
                ),
            }
        )
        mismatches = 0
        total = 0
        for name, per_distance in perf["classes"].items():
            for distance, components in per_distance.items():
                for component, values in enumerate(components):
                    computed = outcome.classes[name][distance][component]
                    mismatches += int(
                        sum(
                            1
                            for left, right in zip(values, computed)
                            if str(left) != str(right)
                        )
                    )
                    total += len(values)
        rows.append(
            {
                "dataset": dataset,
                "output": "classes",
                "max_abs_diff": mismatches / total if total else 0.0,
            }
        )
    frame = pd.DataFrame(rows)
    frame["within_tolerance"] = frame["max_abs_diff"] <= ATOL
    return frame


def save_results(metrics: pd.DataFrame, out_dir: Path, make_plots: bool = True) -> list[Path]:
    """Store the comparison metrics and their diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "block_perf_metrics.csv"]
    metrics.to_csv(paths[0], index=False)
    if not make_plots:
        return paths
    labels = (metrics["dataset"] + "/" + metrics["output"]).tolist()
    values = np.clip(metrics["max_abs_diff"].to_numpy(dtype=float), 1e-18, None)
    figure, axes = plt.subplots(figsize=(max(10, 0.3 * len(metrics)), 7))
    axes.bar(np.arange(len(metrics)), values, color="#4C72B0")
    axes.set_yscale("log")
    axes.set_xticks(np.arange(len(metrics)), labels, rotation=80, ha="right")
    axes.set_ylabel("max |R - Python| (log scale)")
    axes.set_title("Block assessment: maximum differences per output")
    axes.axhline(ATOL, color="crimson", ls="--", lw=1.2, label=f"tolerance = {ATOL:g}")
    axes.legend()
    figure.tight_layout()
    path = out_dir / "block_perf_max_abs_differences.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    paths.append(path)
    return paths


def run_comparison(out_dir: Path, make_plots: bool = True) -> dict:
    """Run the full comparison and store its artifacts."""
    with tempfile.TemporaryDirectory(prefix="block_perf_r_vs_python_") as temporary:
        reference = _run_r(Path(temporary))
        metrics = compare(reference)
    paths = save_results(metrics, out_dir, make_plots)
    return {"metrics": metrics, "plot_paths": paths}


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "block_perf_r_vs_python"),
        help="Output directory.",
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv=None) -> int:
    """Run the comparison command-line entry point."""
    args = build_parser().parse_args(argv)
    result = run_comparison(Path(args.output_dir), make_plots=not args.no_plots)
    print(result["metrics"].to_string(index=False))
    print("\nSaved to:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
