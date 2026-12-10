#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Plots of the block models: R (mixOmics) vs Python (pythomics)."""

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
CUTOFF = 0.3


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

from block_plots_vs_r_fixture_test import _column_key, _model  # noqa: E402

GENERATOR = COMPARISON_DIR / "r_reference" / "generate_block_plot_fixtures.R"
CIRCOS_FIGURES = COMPARISON_DIR / "r_reference" / "draw_block_circos.R"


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
            (output_dir / f"block_plots_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


def _difference(expected, actual) -> float:
    """Return the maximum absolute difference of two arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.shape != actual.shape:
        return float("inf")
    return float(np.max(np.abs(expected - actual)))


def compare(reference: dict) -> pd.DataFrame:
    """Compare the data of the plots of the block models with the reference."""
    from pythomics.visualizations.cim import cim_data
    from pythomics.visualizations.circos import circos_data
    from pythomics.visualizations.network import network_matrices
    from pythomics.visualizations.plot_diablo import diablo_data
    from pythomics.visualizations.plot_indiv import plot_indiv
    from pythomics.visualizations.plot_loadings import plot_loadings
    from pythomics.visualizations.plot_var import plot_var

    rows = []
    for dataset in DATASETS:
        fixture = reference[dataset]
        model = _model(dataset, fixture)
        plots = fixture["plots"]

        result = plot_indiv(model)
        average = plot_indiv(model, blocks=["average", "weighted.average"])
        for block, values in plots["indiv"].items():
            expected = np.asarray(values, dtype=float)
            frame = (
                average.coordinates[block]
                if block in ("average", "weighted.average")
                else result.coordinates[block]
            )
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"plot_indiv[{block}].x",
                    "max_abs_diff": _difference(expected[: len(frame)], frame["x"].to_numpy()),
                }
            )
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"plot_indiv[{block}].y",
                    "max_abs_diff": _difference(expected[len(frame) :], frame["y"].to_numpy()),
                }
            )

        result = plot_var(model)
        for block, values in plots["var_cor"].items():
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"plot_var[{block}]",
                    "max_abs_diff": _difference(
                        values, result.data["correlations"][block].to_numpy()
                    ),
                }
            )

        result = plot_loadings(model)
        for block, values in plots["loadings"].items():
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"plot_loadings[{block}]",
                    "max_abs_diff": _difference(
                        values, result.data["loadings"][block]["comp1"].to_numpy()
                    ),
                }
            )

        matrices = network_matrices(model)
        for key, values in plots["network"].items():
            found = None
            for matrix, names_x, names_y in matrices:
                if list(names_x) == list(values["row_names"]) and list(
                    names_y
                ) == list(values["col_names"]):
                    found = matrix
                    break
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"network[{key}]",
                    "max_abs_diff": _difference(values["matrix"], found),
                }
            )

        data = circos_data(model, cutoff=CUTOFF)
        rows.append(
            {
                "dataset": dataset,
                "output": "circos.matrix",
                "max_abs_diff": _difference(plots["circos"]["matrix"], data["M"].to_numpy()),
            }
        )
        rows.append(
            {
                "dataset": dataset,
                "output": "circos.links",
                "max_abs_diff": _difference(
                    plots["circos"]["links"]["value"], data["links"]["value"].to_numpy()
                ),
            }
        )
        for block, expected in plots["circos"]["order"].items():
            same = list(data["order"][block]) == list(expected)
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"circos.order[{block}]",
                    "max_abs_diff": 0.0 if same else 1.0,
                }
            )
        for block, profile in plots["circos"]["band_means"].items():
            for level, values in profile.items():
                rows.append(
                    {
                        "dataset": dataset,
                        "output": f"circos.band_means[{block}][{level}]",
                        "max_abs_diff": _difference(
                            values, data["band_profiles"][block][level]
                        ),
                    }
                )
        for block, angles in plots["circos"]["band_angles"].items():
            drawn = [
                band for band in data["layout"]["bands"] if band["block"] == block
            ]
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"circos.band_angles[{block}]",
                    "max_abs_diff": _difference(
                        angles["mid"], [band["angle_mid"] for band in drawn]
                    ),
                }
            )

        data = cim_data(model)
        rows.append(
            {
                "dataset": dataset,
                "output": "cim.matrix",
                "max_abs_diff": _difference(plots["cim"]["mat"], data["mat"].to_numpy()),
            }
        )
        raw = np.asarray(plots["cim"]["raw"], dtype=float)
        keys = {}
        for index in range(raw.shape[1]):
            keys.setdefault(_column_key(raw[:, index]), []).append(index)
        unique = [
            index for members in keys.values() if len(members) == 1 for index in members
        ]
        expected_order = [value - 1 for value in plots["cim"]["colInd"]]
        computed_order = list(data["colInd"])
        same_order = [index for index in expected_order if index in unique] == [
            index for index in computed_order if index in unique
        ]
        rows.append(
            {
                "dataset": dataset,
                "output": "cim.order",
                "max_abs_diff": 0.0 if same_order else 1.0,
            }
        )

        data = diablo_data(model, ncomp=1)
        for block, values in plots["diablo"]["variates"].items():
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"plot_diablo[{block}]",
                    "max_abs_diff": _difference(values, data["variates"][block]),
                }
            )
        for key, values in plots["diablo"]["correlations"].items():
            first, second = (int(part) for part in key.split("|"))
            rows.append(
                {
                    "dataset": dataset,
                    "output": f"plot_diablo.cor[{key}]",
                    "max_abs_diff": _difference(
                        [values], [data["correlations"][(first - 1, second - 1)]]
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    frame["within_tolerance"] = frame["max_abs_diff"] <= ATOL
    return frame


def draw_figures(reference: dict, out_dir: Path) -> list[Path]:
    """Draw the figures of the plots of the block models."""
    from pythomics.visualizations.cim import plot_cim
    from pythomics.visualizations.circos import plot_circos
    from pythomics.visualizations.network import network
    from pythomics.visualizations.plot_diablo import plot_diablo
    from pythomics.visualizations.plot_indiv import plot_indiv
    from pythomics.visualizations.plot_loadings import plot_loadings
    from pythomics.visualizations.plot_var import plot_var

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dataset in DATASETS:
        fixture = reference[dataset]
        model = _model(dataset, fixture)
        figures = {
            "plot_indiv": plot_indiv(model),
            "plot_var": plot_var(model),
            "plot_loadings": plot_loadings(model),
            "network": network(model, cutoff=CUTOFF),
            "circos": plot_circos(model, cutoff=CUTOFF),
            "cim": plot_cim(model),
            "plot_diablo": plot_diablo(model, ncomp=1),
        }
        for name, result in figures.items():
            path = out_dir / f"{dataset}_{name}.png"
            result.fig.savefig(path, dpi=140, bbox_inches="tight")
            plt.close(result.fig)
            paths.append(path)
    return paths


def _side_by_side(r_path: Path, python_path: Path, out_path: Path) -> Path:
    """Put the figure of R and the figure of Python side by side."""
    import matplotlib.image as mpimg

    r_image = mpimg.imread(r_path)
    python_image = mpimg.imread(python_path)
    figure, axes = plt.subplots(1, 2, figsize=(14, 7))
    for axis, image, label in zip(
        axes, (r_image, python_image), ("mixOmics::circosPlot", "pythomics::plot_circos")
    ):
        axis.imshow(image)
        axis.set_title(label)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(out_path, dpi=120)
    plt.close(figure)
    return out_path


def draw_circos_figures(reference: dict, out_dir: Path) -> list[Path]:
    """Draw the circular plot of mixOmics and of pythomics, side by side."""
    from pythomics.visualizations.circos import plot_circos

    r_dir = out_dir / "r"
    r_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(CIRCOS_FIGURES), str(r_dir)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    paths = []
    for dataset in DATASETS:
        fixture = reference[dataset]
        model = _model(dataset, fixture)
        result = plot_circos(model, cutoff=CUTOFF, line=True)
        python_path = out_dir / f"python_{dataset}_circos_line_true.png"
        result.fig.savefig(python_path, dpi=110, bbox_inches="tight")
        plt.close(result.fig)
        r_path = r_dir / f"r_{FIXTURES[dataset]}_circos_line_true.png"
        paths.append(_side_by_side(r_path, python_path, out_dir / f"{dataset}_circos.png"))
    return paths


def save_results(metrics: pd.DataFrame, out_dir: Path, make_plots: bool = True) -> list[Path]:
    """Store the comparison metrics and their diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "block_plots_metrics.csv"]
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
    axes.set_title("Block plots: maximum differences per output")
    axes.axhline(ATOL, color="crimson", ls="--", lw=1.2, label=f"tolerance = {ATOL:g}")
    axes.legend()
    figure.tight_layout()
    path = out_dir / "block_plots_max_abs_differences.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    paths.append(path)
    return paths


def run_comparison(out_dir: Path, make_plots: bool = True) -> dict:
    """Run the full comparison and store its artifacts."""
    with tempfile.TemporaryDirectory(prefix="block_plots_r_vs_python_") as temporary:
        reference = _run_r(Path(temporary))
        metrics = compare(reference)
        figures = draw_figures(reference, out_dir) if make_plots else []
        circos = draw_circos_figures(reference, out_dir) if make_plots else []
    paths = save_results(metrics, out_dir, make_plots)
    return {
        "metrics": metrics,
        "plot_paths": paths,
        "figures": figures,
        "circos_figures": circos,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "block_plots_r_vs_python"),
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
