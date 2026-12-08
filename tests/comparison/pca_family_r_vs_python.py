#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""PCA family: R (mixOmics) vs Python (pythomics)."""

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

from plots_r_vs_python import side_by_side  # noqa: E402
from pca_family_reference import (  # noqa: E402
    DATASETS,
    build_models,
    difference,
    fold_sets,
    sign_flips,
)

from pythomics.tools.tune_pca import tune_spca  # noqa: E402
from pythomics.visualizations import (  # noqa: E402
    plot_indiv,
    plot_loadings,
    plot_var,
)

GENERATOR = COMPARISON_DIR / "r_reference" / "generate_pca_family_fixtures.R"
RENDERER = COMPARISON_DIR / "r_reference" / "render_pca_family_figures.R"
FIXTURES = {
    "multidrug": "multidrug",
    "liver": "liver_toxicity",
    "srbct": "srbct",
    "nutrimouse": "nutrimouse",
    "diverse16S": "diverse16S",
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
            (output_dir / f"pca_family_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


def _model_differences(model, reference: dict) -> dict:
    """Return the maximum difference of every output of a decomposition."""
    values = {
        "prop_expl_var": difference(
            reference["prop_expl_var"],
            np.asarray(model.prop_expl_var["X"], dtype=float),
        ),
        "loadings": difference(
            np.asarray(reference["loadings"], dtype=float).T,
            np.asarray(model.loadings["X"].to_numpy(), dtype=float),
        ),
        "variates": difference(
            np.asarray(reference["variates"], dtype=float).T,
            np.asarray(model.variates["X"].to_numpy(), dtype=float),
        ),
    }
    if reference.get("cum_var"):
        values["cum_var"] = difference(
            reference["cum_var"], np.asarray(model.cum_var, dtype=float)
        )
    if reference.get("kurtosis"):
        values["kurtosis"] = difference(
            reference["kurtosis"], np.asarray(model.kurtosis, dtype=float)
        )
    return values


def compare(reference: dict) -> pd.DataFrame:
    """Compare every model of the PCA family with the reference fixtures."""
    rows = []
    for dataset in DATASETS:
        fixture = reference[dataset]
        models = build_models(dataset)
        for name, (model, _) in models.items():
            if name == "tune_pca":
                values = {
                    "prop_expl_var": difference(
                        fixture["tune_pca"]["prop_expl_var"],
                        np.asarray(model.prop_expl_var["X"], dtype=float),
                    ),
                    "cum_var": difference(
                        fixture["tune_pca"]["cum_var"],
                        np.asarray(model.cum_var, dtype=float),
                    ),
                    "sdev": difference(
                        fixture["tune_pca"]["sdev"],
                        np.asarray(model.sdev, dtype=float),
                    ),
                }
            else:
                values = _model_differences(model, fixture[name])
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


def compare_tuning(reference: dict) -> pd.DataFrame:
    """Compare the tuning of the sparse model with the reference fixtures."""
    from pca_family_reference import liver_block

    fixture = reference["liver"]["tune_spca"]
    block, _ = liver_block()
    tuning = tune_spca(
        block,
        ncomp=fixture["ncomp"],
        nrepeat=fixture["nrepeat"],
        folds=fixture["folds_number"],
        test_keepX=fixture["keep_x_grid"],
        center=True,
        scale=True,
        folds_list=fold_sets(fixture),
    )
    rows = []
    for index, (name, frame) in enumerate(tuning.cor_comp.items()):
        expected = fixture["cor_comp"][index]
        rows.append(
            {
                "dataset": "liver",
                "model": "tune_spca",
                "output": f"{name}_cor.mean",
                "max_abs_diff": difference(
                    expected["cor_mean"], frame["cor.mean"].to_numpy()
                ),
            }
        )
        rows.append(
            {
                "dataset": "liver",
                "model": "tune_spca",
                "output": f"{name}_cor.sd",
                "max_abs_diff": difference(
                    expected["cor_sd"], frame["cor.sd"].to_numpy()
                ),
            }
        )
    return pd.DataFrame(rows)


def measure_sign_flips(reference: dict) -> pd.DataFrame:
    """Measure the sign differences of the components of every model."""
    rows = []
    for dataset in DATASETS:
        fixture = reference[dataset]
        models = build_models(dataset)
        for name, (model, _) in models.items():
            if name == "tune_pca" or name not in fixture:
                continue
            expected = np.asarray(fixture[name]["loadings"], dtype=float).T
            computed = np.asarray(model.loadings["X"].to_numpy(), dtype=float)
            for column in sign_flips(expected, computed):
                rows.append(
                    {
                        "dataset": dataset,
                        "model": name,
                        "component": column + 1,
                    }
                )
    return pd.DataFrame(rows)


def render_r_figures(out_dir: Path) -> list[Path]:
    """Render the figures of mixOmics and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(RENDERER), str(out_dir)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    return sorted(out_dir.glob("r_*.png"))


def render_python_figures(out_dir: Path) -> list[Path]:
    """Render the figures of pythomics and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    models = build_models("liver")
    figures = {}
    for name in ("spca", "ipca", "sipca"):
        model, group = models[name]
        figures[f"py_{name}_indiv.png"] = plot_indiv(
            model, group=group, comp=(1, 2), ellipse=True, centroid=True
        )
        figures[f"py_{name}_var.png"] = plot_var(model, comp=(1, 2))
        figures[f"py_{name}_loadings.png"] = plot_loadings(model, comp=(1, 2))
    paths = []
    for name, outcome in figures.items():
        path = out_dir / name
        outcome.fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(outcome.fig)
        paths.append(path)
    return sorted(paths)


def compare_figures(out_dir: Path) -> list[Path]:
    """Render the figures of both sides and save them side by side."""
    r_dir = out_dir / "r"
    py_dir = out_dir / "python"
    r_paths = render_r_figures(r_dir)
    py_paths = render_python_figures(py_dir)
    combined = []
    for r_path in r_paths:
        py_path = py_dir / r_path.name.replace("r_", "py_")
        if not py_path.exists():
            continue
        target = out_dir / f"{r_path.stem.replace('r_', '')}_side_by_side.png"
        combined.append(side_by_side(r_path, py_path, target))
    return combined


def save_results(metrics: pd.DataFrame, out_dir: Path, make_plots: bool = True) -> list[Path]:
    """Store the comparison metrics and their diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "pca_family_metrics.csv"]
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
    axes.set_title("PCA family: maximum differences per output")
    axes.axhline(ATOL, color="crimson", ls="--", lw=1.2, label=f"tolerance = {ATOL:g}")
    axes.legend()
    figure.tight_layout()
    path = out_dir / "pca_family_max_abs_differences.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    paths.append(path)
    return paths


def run_comparison(out_dir: Path, make_plots: bool = True) -> dict:
    """Run the full comparison and store its artifacts."""
    with tempfile.TemporaryDirectory(prefix="pca_family_r_vs_python_") as temporary:
        reference = _run_r(Path(temporary))
        metrics = compare(reference)
        tuning = compare_tuning(reference)
        flips = measure_sign_flips(reference)
    metrics = pd.concat([metrics, tuning], ignore_index=True)
    metrics["within_tolerance"] = metrics["max_abs_diff"] <= ATOL
    paths = save_results(metrics, out_dir, make_plots)
    if make_plots:
        paths = paths + compare_figures(out_dir)
    return {"metrics": metrics, "sign_flips": flips, "plot_paths": paths}


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "pca_family_r_vs_python"),
        help="Output directory.",
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv=None) -> int:
    """Run the comparison command-line entry point."""
    args = build_parser().parse_args(argv)
    result = run_comparison(Path(args.output_dir), make_plots=not args.no_plots)
    print(result["metrics"].to_string(index=False))
    print()
    print("Measured sign flips:")
    print(result["sign_flips"].to_string(index=False))
    print("\nSaved to:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
