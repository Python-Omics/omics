#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Performance and tuning comparison: R (mixOmics) vs Python (pythomics).

The script runs the reference script of mixOmics, which calls the real
functions of the package and records the cross-validation folds that they
used, and compares the output with the Python implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _find_project_root() -> Path:
    """Find the repository root containing the ``pythomics`` package."""
    here = Path(__file__).resolve().parent
    for candidate in [
        here,
        *here.parents,
        Path.cwd().resolve(),
        *Path.cwd().resolve().parents,
    ]:
        if (candidate / "pythomics").is_dir():
            return candidate
    raise RuntimeError("Could not find the repository root (pythomics/).")


ROOT = _find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pythomics.datasets import (  # noqa: E402
    load_linnerud,
    load_liver_toxicity,
    load_nutrimouse,
    load_srbct,
)
from pythomics.models import pls, plsda, spls, splsda  # noqa: E402
from pythomics.tools.perf import perf_pls, perf_plsda  # noqa: E402
from pythomics.tools.tune_pls import tune_spls, tune_splsda  # noqa: E402

ATOL = 1e-6
CRITERION_ATOL = 1e-6
REFERENCE = ROOT / "tests" / "comparison" / "r_reference"
GENERATOR = REFERENCE / "generate_perf_tune_fixtures.R"


def _run_r() -> None:
    """Run the reference script of mixOmics."""
    environment = dict(os.environ)
    process = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(REFERENCE)],
        capture_output=True,
        text=True,
        env=environment,
    )
    if process.returncode != 0:
        raise RuntimeError(f"R failed:\n{process.stdout}\n{process.stderr}")


def _load(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads((REFERENCE / f"{name}.json").read_text(encoding="utf-8"))


def _folds(entry) -> list[np.ndarray]:
    """Return the partitions of one fold set."""
    return [np.atleast_1d(np.asarray(fold, dtype=int)) for fold in entry]


def _fold_sets(entries) -> list[list[np.ndarray]]:
    """Return the partitions of every repetition."""
    return [_folds(entry) for entry in entries]


def _maximum(expected, actual) -> float:
    """Return the maximum absolute difference of two arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.shape != actual.shape:
        return float("nan")
    return float(np.max(np.abs(expected - actual)))


def _compare_measures(expected, actual) -> float:
    """Compare the long tables of the measures."""
    expected_frame = pd.DataFrame(expected)
    merged = pd.merge(
        expected_frame,
        actual,
        on=["measure", "feature", "comp", "nrep"],
        how="outer",
        suffixes=("_r", "_py"),
    )
    if len(merged) != len(expected_frame):
        return float("nan")
    return _maximum(merged["value_r"].to_numpy(), merged["value_py"].to_numpy())


def compare() -> pd.DataFrame:
    """Compare every case and return the per-output differences."""
    rows = []

    def add(case, output, difference, tolerance=ATOL):
        rows.append(
            {
                "case": case,
                "output": output,
                "max_abs_diff": difference,
                "tolerance": tolerance,
                "within_tolerance": bool(difference <= tolerance),
            }
        )

    linnerud = load_linnerud()
    nutrimouse = load_nutrimouse()
    srbct = load_srbct()
    liver = load_liver_toxicity()

    fixture = _load("perf_tune_linnerud")
    case = fixture["perf_pls"]
    outcome = perf_pls(
        pls(linnerud.exercise, linnerud.physiological, ncomp=2),
        folds_list=_fold_sets(case["folds"]),
        nrepeat=3,
    )
    add("linnerud/perf_pls", "measures", _compare_measures(case["measures"], outcome.measures))

    case = fixture["perf_spls"]
    outcome = perf_pls(
        spls(linnerud.exercise, linnerud.physiological, ncomp=2, keep_x=[2, 1], keep_y=[2, 1]),
        folds_list=_fold_sets(case["folds"]),
        nrepeat=3,
    )
    add("linnerud/perf_spls", "measures", _compare_measures(case["measures"], outcome.measures))

    fixture = _load("perf_tune_nutrimouse")
    case = fixture["perf_plsda"]
    outcome = perf_plsda(
        plsda(nutrimouse.lipid, nutrimouse.diet.astype(str), ncomp=2),
        folds_list=_fold_sets(case["folds"]),
        dist="all",
        nrepeat=3,
    )
    add("nutrimouse/perf_plsda", "error_rate", _maximum(case["error_rate"]["overall"], outcome.error_rate.to_numpy()))
    add("nutrimouse/perf_plsda", "error_rate_ber", _maximum(case["error_rate"]["BER"], outcome.error_rate_ber.to_numpy()))
    add("nutrimouse/perf_plsda", "choice_ncomp", _maximum(case["choice_ncomp"], outcome.choice_ncomp.to_numpy()))

    case = fixture["perf_splsda"]
    outcome = perf_plsda(
        splsda(nutrimouse.lipid, nutrimouse.diet.astype(str), ncomp=2, keep_x=[10, 5]),
        folds_list=_fold_sets(case["folds"]),
        dist="all",
        nrepeat=3,
    )
    add("nutrimouse/perf_splsda", "error_rate", _maximum(case["error_rate"]["overall"], outcome.error_rate.to_numpy()))
    add("nutrimouse/perf_splsda", "choice_ncomp", _maximum(case["choice_ncomp"], outcome.choice_ncomp.to_numpy()))

    case = fixture["perf_plsda_nan"]
    X_nan = nutrimouse.lipid.copy()
    for row, column in zip(case["missing"]["row"], case["missing"]["column"]):
        X_nan.iloc[row - 1, column - 1] = np.nan
    outcome = perf_plsda(
        plsda(X_nan, nutrimouse.diet.astype(str), ncomp=2),
        folds_list=_fold_sets(case["folds"]),
        dist="all",
        nrepeat=3,
    )
    add(
        "nutrimouse/perf_plsda_nan",
        "error_rate",
        _maximum(case["error_rate"]["overall"], outcome.error_rate.to_numpy()),
    )

    case = fixture["perf_splsda_nan"]
    X_nan = nutrimouse.lipid.copy()
    for row, column in zip(case["missing"]["row"], case["missing"]["column"]):
        X_nan.iloc[row - 1, column - 1] = np.nan
    outcome = perf_plsda(
        splsda(X_nan, nutrimouse.diet.astype(str), ncomp=2, keep_x=[10, 5]),
        folds_list=_fold_sets(case["folds"]),
        dist="all",
        nrepeat=3,
    )
    add(
        "nutrimouse/perf_splsda_nan",
        "error_rate",
        _maximum(case["error_rate"]["overall"], outcome.error_rate.to_numpy()),
    )

    case = fixture["tune_splsda"]
    folds = [[_folds(entry) for entry in component] for component in case["folds"]]
    outcome = tune_splsda(
        nutrimouse.lipid,
        nutrimouse.diet.astype(str),
        ncomp=2,
        folds_list=folds,
        keep_x_grid=[int(value) for value in case["keep_x_grid"]],
        measure="BER",
        dist="max.dist",
    )
    add("nutrimouse/tune_splsda", "choice_keep_x", _maximum(case["choice_keep_x"], outcome.choice_keep_x["max.dist"]))
    add("nutrimouse/tune_splsda", "error_rate", _maximum(case["error_rate"], outcome.error_rate.to_numpy()))
    add("nutrimouse/tune_splsda", "error_rate_class", _maximum(case["error_rate_class"], outcome.error_rate_class.to_numpy()))

    fixture = _load("perf_tune_srbct")
    case = fixture["perf_plsda"]
    genes = [int(value) for value in fixture["genes"]]
    outcome = perf_plsda(
        plsda(srbct.gene.iloc[:, genes], np.asarray(srbct.label.astype(str), dtype=object), ncomp=2),
        folds_list=_fold_sets(case["folds"]),
        dist="all",
        nrepeat=3,
    )
    add("srbct/perf_plsda", "error_rate", _maximum(case["error_rate"]["overall"], outcome.error_rate.to_numpy()))

    fixture = _load("perf_tune_liver")
    case = fixture["perf_pls"]
    genes = [int(value) for value in fixture["genes"]]
    clinical = liver.clinic[["BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L."]]
    outcome = perf_pls(
        pls(liver.gene.iloc[:, genes], clinical, ncomp=2),
        folds_list=_fold_sets(case["folds"]),
        nrepeat=3,
    )
    add("liver/perf_pls", "measures", _compare_measures(case["measures"], outcome.measures))

    case = fixture["tune_spls"]
    folds = [
        [[_folds(entry) for entry in candidate] for candidate in component]
        for component in case["folds"]
    ]
    outcome = tune_spls(
        liver.gene.iloc[:, genes],
        clinical,
        ncomp=2,
        folds_list=folds,
        keep_x_grid=[int(value) for value in case["keep_x_grid"]],
        keep_y_grid=[int(value) for value in case["keep_y_grid"]],
    )
    add(
        "liver/tune_spls",
        "choice_keep_x",
        _maximum(case["choice_keep_x"], outcome.choice_keep_x),
    )
    add(
        "liver/tune_spls",
        "choice_keep_y",
        _maximum(case["choice_keep_y"], outcome.choice_keep_y),
    )
    reference = pd.DataFrame(case["measure_pred_values"])
    merged = pd.merge(
        reference,
        outcome.measure_pred,
        on=["comp", "keepX", "keepY", "V", "measure"],
        how="outer",
        suffixes=("_r", "_py"),
    )
    difference = _maximum(
        merged["mean_r"].to_numpy(), merged["mean_py"].to_numpy()
    )
    add("liver/tune_spls", "measure_pred", difference, tolerance=CRITERION_ATOL)

    return pd.DataFrame(rows)


def save_results(metrics: pd.DataFrame, out_dir: Path, make_plots: bool = True) -> list[Path]:
    """Write the comparison table, the configuration and the plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "perf_tune_comparison.csv", index=False)
    config = {
        "tolerance": {"atol": ATOL, "rtol": 0, "criterion": CRITERION_ATOL},
        "mixomics_version": "6.39.0",
        "mixomics_commit": "b46a71a431d95435da6578ea4652b5e7dec69132",
        "python": sys.version,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8", newline="\n"
    )
    if not make_plots:
        return []
    return [_save_metric_plot(metrics, out_dir / "perf_tune_max_abs_differences.png")]


def _save_metric_plot(metrics: pd.DataFrame, path: Path) -> Path:
    """Plot the maximum absolute difference per output."""
    labels = [
        f"{case}\n{output}"
        for case, output in metrics[["case", "output"]].itertuples(index=False)
    ]
    values = np.clip(metrics["max_abs_diff"].to_numpy(), 1e-18, None)
    figure, axes = plt.subplots(figsize=(max(10, 0.6 * len(metrics)), 7))
    axes.bar(np.arange(len(metrics)), values, color="#4C72B0")
    axes.set_yscale("log")
    axes.set_xticks(np.arange(len(metrics)), labels, rotation=70, ha="right")
    axes.set_ylabel("max |R - Python| (log scale)")
    axes.set_title("Performance and tuning: maximum differences per output")
    axes.axhline(ATOL, color="crimson", ls="--", lw=1.2, label=f"tolerance = {ATOL:g}")
    axes.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def run_comparison(out_dir: Path, make_plots: bool = True, run_reference: bool = True) -> dict:
    """Run the full comparison and store its artifacts."""
    if run_reference:
        _run_r()
    metrics = compare()
    paths = save_results(metrics, out_dir, make_plots)
    return {"metrics": metrics, "plot_paths": paths}


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "perf_tune_r_vs_python"),
        help="Output directory.",
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="Use the fixtures that are already stored in the repository.",
    )
    return parser


def main(argv=None) -> int:
    """Run the comparison command-line entry point."""
    args = build_parser().parse_args(argv)
    result = run_comparison(
        Path(args.output_dir),
        make_plots=not args.no_plots,
        run_reference=not args.no_reference,
    )
    print(result["metrics"].to_string(index=False))
    print("\nSaved to:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
