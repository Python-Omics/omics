#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Native block models: R (mixOmics) vs Python (pythomics)."""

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

from block_reference import (  # noqa: E402
    DATASETS,
    build_models,
    difference,
    missing_newdata_blocks,
    newdata_blocks,
    reordered_newdata_blocks,
)

GENERATOR = COMPARISON_DIR / "r_reference" / "generate_block_fixtures.R"
FIXTURES = {
    "nutrimouse": "nutrimouse",
    "linnerud": "linnerud",
    "breast.TCGA": "breastTCGA",
}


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
            (output_dir / f"block_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


def compare(reference: dict) -> pd.DataFrame:
    """Compare every block model with the reference fixtures."""
    rows = []
    for dataset in DATASETS:
        fixture = reference[dataset]
        models = build_models(dataset, fixture)
        for name, model in models.items():
            values = {}
            for block in fixture[name]["blocks"]:
                expected = np.asarray(
                    fixture[name]["variates"][block], dtype=float
                )
                actual = model.variates[block].to_numpy()
                flips = [
                    index
                    for index in range(expected.shape[1])
                    if difference(expected[:, index], -actual[:, index]) <= ATOL
                    and difference(expected[:, index], actual[:, index]) > ATOL
                ]
                aligned = actual.copy()
                for index in flips:
                    aligned[:, index] = -aligned[:, index]
                values[f"variates_{block}"] = difference(expected, aligned)
                expected = np.asarray(
                    fixture[name]["loadings"][block], dtype=float
                )
                actual = model.loadings[block].to_numpy()
                aligned = actual.copy()
                for index in flips:
                    aligned[:, index] = -aligned[:, index]
                values[f"loadings_{block}"] = difference(expected, aligned)
            values["weights"] = difference(
                fixture[name]["weights"], model.weights.to_numpy()
            )
            values["ave_outer"] = difference(
                fixture[name]["ave_outer"], model.ave["AVE_outer"]
            )
            for output, value in values.items():
                rows.append(
                    {
                        "dataset": dataset,
                        "model": name,
                        "output": output,
                        "max_abs_diff": value,
                    }
                )
    frame = pd.DataFrame(rows)
    frame["within_tolerance"] = frame["max_abs_diff"] <= ATOL
    return frame


def compare_predictions(reference: dict) -> pd.DataFrame:
    """Compare the predictions of the block models with the reference."""
    rows = []
    for dataset in DATASETS:
        fixture = reference[dataset]
        models = build_models(dataset, fixture)
        newdata = newdata_blocks(dataset)
        missing = missing_newdata_blocks(dataset)
        reordered = reordered_newdata_blocks(dataset)
        for key, values in fixture.items():
            if not key.startswith("predict_"):
                continue
            name = key[len("predict_") :]
            if name.endswith("_missing"):
                model_name = name[: -len("_missing")]
                new = missing
            elif name.endswith("_reordered"):
                model_name = name[: -len("_reordered")]
                new = reordered
            else:
                model_name = name
                new = newdata
            if model_name not in models:
                continue
            prediction = models[model_name].predict(new)
            block = list(values["predict"])[0]
            expected = np.asarray(values["predict"][block][0], dtype=float)
            actual = prediction["predict"][block][:, :, 0]
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"predict_{name}_{block}",
                    "max_abs_diff": difference(expected, actual),
                }
            )
    frame = pd.DataFrame(rows)
    frame["within_tolerance"] = frame["max_abs_diff"] <= ATOL
    return frame



def save_results(metrics: pd.DataFrame, out_dir: Path, make_plots: bool = True) -> list[Path]:
    """Store the comparison metrics and their diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "block_metrics.csv"]
    metrics.to_csv(paths[0], index=False)
    if not make_plots:
        return paths
    labels = (
        metrics["dataset"] + "/" + metrics["model"] + "/" + metrics["output"]
    ).tolist()
    values = np.clip(metrics["max_abs_diff"].to_numpy(dtype=float), 1e-18, None)
    figure, axes = plt.subplots(figsize=(max(10, 0.3 * len(metrics)), 7))
    axes.bar(np.arange(len(metrics)), values, color="#4C72B0")
    axes.set_yscale("log")
    axes.set_xticks(np.arange(len(metrics)), labels, rotation=80, ha="right")
    axes.set_ylabel("max |R - Python| (log scale)")
    axes.set_title("Block models: maximum differences per output")
    axes.axhline(ATOL, color="crimson", ls="--", lw=1.2, label=f"tolerance = {ATOL:g}")
    axes.legend()
    figure.tight_layout()
    path = out_dir / "block_max_abs_differences.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    paths.append(path)
    return paths


def run_comparison(out_dir: Path, make_plots: bool = True) -> dict:
    """Run the full comparison and store its artifacts."""
    with tempfile.TemporaryDirectory(prefix="block_r_vs_python_") as temporary:
        reference = _run_r(Path(temporary))
        metrics = compare(reference)
        predictions = compare_predictions(reference)
    metrics = pd.concat([metrics, predictions], ignore_index=True)
    metrics["within_tolerance"] = metrics["max_abs_diff"] <= ATOL
    paths = save_results(metrics, out_dir, make_plots)
    return {"metrics": metrics, "plot_paths": paths}


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "block_r_vs_python"),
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
