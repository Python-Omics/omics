#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Sample, variable and loading plots: R (mixOmics) vs Python (pythomics)."""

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

from plots_reference import (  # noqa: E402
    DATASETS,
    build_models,
    difference,
    groups,
    normalise_selection,
)
from pythomics.visualizations import (  # noqa: E402
    background_predict,
    plot_indiv,
    plot_loadings,
    plot_var,
)

GENERATOR = COMPARISON_DIR / "r_reference" / "generate_plot_fixtures.R"
RENDERER = COMPARISON_DIR / "r_reference" / "render_plot_figures.R"
FIXTURES = {
    "linnerud": "linnerud",
    "nutrimouse": "nutrimouse",
    "srbct": "srbct",
    "liver": "liver_toxicity",
    "multidrug": "multidrug",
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
        name: json.loads((output_dir / f"plots_{file}.json").read_text(encoding="utf-8"))
        for name, file in FIXTURES.items()
    }


def _panel_label(outcome, panel: str) -> str:
    """Return the block label that mixOmics uses for a panel."""
    if panel == "XY-variate" or len(outcome.data["coordinates"]) == 1:
        return "PlotIndiv"
    return f"Block: {panel}"


def _indiv_difference(outcome, reference: dict) -> float:
    """Return the maximum difference of a sample plot and a fixture."""
    differences = []
    for panel in outcome.data["coordinates"]:
        label = _panel_label(outcome, panel)
        rows = [index for index, block in enumerate(reference["df_block"]) if block == label]
        names = [str(reference["df_names"][index]) for index in rows]
        frame = outcome.data["coordinates"][panel].loc[names]
        differences.append(
            difference([reference["df"]["x"][index] for index in rows], frame["x"])
        )
        differences.append(
            difference([reference["df"]["y"][index] for index in rows], frame["y"])
        )
        sample_groups = outcome.data["group"]
        colors = dict(zip(sample_groups.index, outcome.data["colors"]))
        if [str(reference["df_group"][index]) for index in rows] != [
            str(sample_groups.loc[name]) for name in names
        ]:
            return np.inf
        if [str(reference["df_col"][index]) for index in rows] != [
            str(colors[name]) for name in names
        ]:
            return np.inf
        centroids = outcome.data["centroid"].get(panel, {})
        ellipses = outcome.data["ellipse"].get(panel, {})
        ellipse_rows = [
            index
            for index, block in enumerate(reference["df_ellipse_block"])
            if block == label
        ]
        for index, level in enumerate(str(value) for value in reference["levels"]):
            level_rows = [row for row in rows if str(reference["df_group"][row]) == level]
            if level_rows and level in centroids:
                expected = [
                    reference["df_x0"][level_rows[0]],
                    reference["df_y0"][level_rows[0]],
                ]
                differences.append(difference(expected, centroids[level]))
            if ellipse_rows and level in ellipses:
                expected = np.column_stack(
                    (
                        [
                            reference["df_ellipse"][f"Col{2 * index + 1}"][row]
                            for row in ellipse_rows
                        ],
                        [
                            reference["df_ellipse"][f"Col{2 * index + 2}"][row]
                            for row in ellipse_rows
                        ],
                    )
                )
                differences.append(difference(expected, ellipses[level]))
    return max(differences) if differences else 0.0


def _var_difference(outcome, reference: dict) -> float:
    """Return the maximum difference of a variable plot and a fixture."""
    differences = []
    blocks = reference["block"]
    variables = reference["variables"]
    for block in dict.fromkeys(blocks):
        rows = [index for index, value in enumerate(blocks) if value == block]
        frame = outcome.data["correlations"][block]
        if list(frame.index) != [str(variables[index]) for index in rows]:
            return np.inf
        differences.append(
            difference([reference["df"]["x"][index] for index in rows], frame.iloc[:, 0])
        )
        differences.append(
            difference([reference["df"]["y"][index] for index in rows], frame.iloc[:, 1])
        )
        if outcome.data["colors"][block] != [
            str(reference["col"][index]) for index in rows
        ]:
            return np.inf
    return max(differences) if differences else 0.0


def _loadings_difference(outcome, reference: dict, block: str | None) -> float:
    """Return the maximum difference of a loading plot and a fixture."""
    if reference["kind"] == "data.frame":
        if outcome.data["variables"] != [
            str(value) for value in reference["variables"][0]
        ]:
            return np.inf
        return difference(
            reference["df"][0]["importance"], outcome.data["loadings"].iloc[:, 0]
        )
    index = reference["blocks"].index(block)
    return difference(
        reference["df"][index]["importance"], outcome.data["loadings"].iloc[:, 0]
    )


def _contributions_difference(outcome, reference: dict) -> float:
    """Return the maximum difference of a contribution plot and a fixture."""
    index = 0
    if outcome.data["variables"] != [
        str(value) for value in reference["variables"][index]
    ]:
        return np.inf
    differences = [
        difference(
            reference["df"][index]["importance"],
            outcome.data["loadings"].iloc[:, 0],
        )
    ]
    for level in outcome.data["contributions"].columns:
        differences.append(
            difference(
                reference["df"][index][level],
                outcome.data["contributions"][level],
            )
        )
    if list(outcome.data["groups"]) != [
        str(value) for value in reference["group"][index]
    ]:
        return np.inf
    if list(outcome.data["contribution_colors"]) != [
        str(value) for value in reference["col"][index]
    ]:
        return np.inf
    return max(differences)


def _select_difference(selected: dict, reference: dict) -> float:
    """Return the maximum difference of a variable selection and a fixture."""
    selected = normalise_selection(selected)
    flat = not isinstance(reference["names"][0], list)
    blocks = ["X"] if flat else reference["blocks"]
    differences = []
    for index, block in enumerate(blocks):
        expected_names = reference["names"] if flat else reference["names"][index]
        expected_values = reference["values"] if flat else reference["values"][index]
        computed = selected[block]
        if [str(value) for value in computed["name"]] != [
            str(value) for value in expected_names
        ]:
            return np.inf
        differences.append(
            difference(
                expected_values,
                np.asarray(computed["value"]["value.var"], dtype=float).ravel(),
            )
        )
    return max(differences) if differences else 0.0


def compare(reference: dict) -> pd.DataFrame:
    """Compare every model with the reference fixtures."""
    rows = []

    def add(dataset, model, name, outcome, difference_function, *args):
        rows.append(
            _row(dataset, model, name, difference_function(outcome, *args))
        )
        plt.close("all")

    for dataset in DATASETS:
        for key, (model, group) in build_models(dataset).items():
            fixture = reference[dataset][key]
            for rep_space, name in (("multi", "indiv"), ("XY-variate", "indiv_xy")):
                outcome = plot_indiv(
                    model,
                    group=group,
                    comp=(1, 2),
                    rep_space=rep_space,
                    ellipse=True,
                    centroid=True,
                    star=True,
                )
                add(dataset, key, name, outcome, _indiv_difference, fixture[name])
            outcome = plot_var(model, comp=(1, 2))
            add(dataset, key, "var", outcome, _var_difference, fixture["var"])
            if key == "rcc":
                continue
            loadings = fixture["loadings"]
            if loadings["kind"] == "data.frame":
                outcome = plot_loadings(model, comp=(1, 2))
                add(dataset, key, "loadings", outcome, _loadings_difference, loadings, "X")
            else:
                for block in loadings["blocks"]:
                    outcome = plot_loadings(model, comp=(1, 2), block=block)
                    add(
                        dataset,
                        key,
                        f"loadings_{block}",
                        outcome,
                        _loadings_difference,
                        loadings,
                        block,
                    )
            if getattr(model, "is_da", False):
                for name, options in (
                    ("loadings_contrib", {"contrib": "max", "method": "mean"}),
                    ("loadings_min", {"contrib": "min", "method": "median"}),
                ):
                    outcome = plot_loadings(model, comp=(1, 2), **options)
                    add(
                        dataset,
                        key,
                        name,
                        outcome,
                        _contributions_difference,
                        fixture[name],
                    )
            for name, comp in (("selectvar", 1), ("selectvar2", 2)):
                rows.append(
                    _row(
                        dataset,
                        key,
                        name,
                        _select_difference(model.select_var(comp=comp), fixture[name]),
                    )
                )
    frame = pd.DataFrame(rows)
    frame["within_tolerance"] = frame["max_abs_diff"] <= ATOL
    return frame


def _row(dataset: str, model: str, output: str, value: float) -> dict:
    """Return one row of the metrics table."""
    return {
        "dataset": dataset,
        "model": model,
        "output": output,
        "max_abs_diff": value,
    }


def save_results(metrics: pd.DataFrame, out_dir: Path, make_plots: bool = True) -> list[Path]:
    """Store the comparison metrics and their diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "plots_metrics.csv"]
    metrics.to_csv(paths[0], index=False)
    if not make_plots:
        return paths
    labels = (
        metrics["dataset"]
        + "/"
        + metrics["model"]
        + "/"
        + metrics["output"]
    ).tolist()
    values = np.clip(metrics["max_abs_diff"].to_numpy(dtype=float), 1e-18, None)
    figure, axes = plt.subplots(figsize=(max(10, 0.25 * len(metrics)), 7))
    axes.bar(np.arange(len(metrics)), values, color="#4C72B0")
    axes.set_yscale("log")
    axes.set_xticks(np.arange(len(metrics)), labels, rotation=80, ha="right")
    axes.set_ylabel("max |R - Python| (log scale)")
    axes.set_title("Plots: maximum differences per output")
    axes.axhline(ATOL, color="crimson", ls="--", lw=1.2, label=f"tolerance = {ATOL:g}")
    axes.legend()
    figure.tight_layout()
    path = out_dir / "plots_max_abs_differences.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    paths.append(path)
    return paths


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
    models = build_models("nutrimouse")
    model = models["plsda"][0]
    background = background_predict(model, comp_predicted=2, resolution=20)
    figures = {
        "r_plot_indiv.png": plot_indiv(
            model,
            comp=(1, 2),
            rep_space="X-variate",
            ellipse=True,
            centroid=True,
            star=True,
        ),
        "r_plot_var.png": plot_var(model, comp=(1, 2)),
        "r_plot_loadings.png": plot_loadings(
            model, comp=(1, 2), contrib="max", method="mean"
        ),
        "r_plot_indiv_background.png": plot_indiv(
            model,
            comp=(1, 2),
            rep_space="X-variate",
            ellipse=True,
            centroid=True,
            background=background,
        ),
    }
    paths = []
    for name, outcome in figures.items():
        path = out_dir / name.replace("r_", "py_")
        outcome.fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(outcome.fig)
        paths.append(path)
    return sorted(paths)


def side_by_side(r_path: Path, py_path: Path, out_path: Path) -> Path:
    """Save the figure of R and the one of Python next to each other."""
    import matplotlib.image as mpimg

    r_image = mpimg.imread(r_path)
    py_image = mpimg.imread(py_path)
    height = 6.0
    r_ratio = r_image.shape[1] / r_image.shape[0]
    py_ratio = py_image.shape[1] / py_image.shape[0]
    figure, axes = plt.subplots(
        1, 2, figsize=(height * (r_ratio + py_ratio), height)
    )
    axes[0].imshow(r_image)
    axes[0].set_title("R (mixOmics)", fontsize=11)
    axes[1].imshow(py_image)
    axes[1].set_title("Python (pythomics)", fontsize=11)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return out_path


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


def run_comparison(out_dir: Path, make_plots: bool = True) -> dict:
    """Run the full comparison and store its artifacts."""
    with tempfile.TemporaryDirectory(prefix="plots_r_vs_python_") as temporary:
        reference = _run_r(Path(temporary))
        metrics = compare(reference)
    paths = save_results(metrics, out_dir, make_plots)
    if make_plots:
        paths = paths + compare_figures(out_dir)
    return {"metrics": metrics, "plot_paths": paths}


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "plots_r_vs_python"),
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
