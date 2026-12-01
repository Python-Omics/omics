#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Comparación RCC y tune.rcc: R (mixOmics) vs Python (pythomics)."""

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


def _find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (candidate / "pythomics").is_dir():
            return candidate
    raise RuntimeError("No se encontró la raíz del repo (pythomics/).")


ROOT = _find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pythomics.models import rcc  # noqa: E402
from pythomics.tools import tune_rcc  # noqa: E402

DEFAULT_DATASETS = ("linnerud", "nutrimouse")
DEFAULT_GRID = np.array([0.001, 0.25075, 0.5005, 0.75025, 1.0])
RCC_TOL = 1e-6
TUNE_TOL = 1e-6
RCC_CASES = (
    ("linnerud", "ridge_0", "ridge", 0.0, 0.0, 3),
    ("linnerud", "ridge_0.1", "ridge", 0.1, 0.1, 3),
    ("linnerud", "ridge_1", "ridge", 1.0, 1.0, 3),
    ("linnerud", "shrinkage", "shrinkage", 0.0, 0.0, 3),
    ("nutrimouse", "ridge_0.001", "ridge", 0.001, 0.001, 3),
    ("nutrimouse", "ridge_0.1", "ridge", 0.1, 0.1, 3),
    ("nutrimouse", "ridge_1", "ridge", 1.0, 1.0, 3),
    ("nutrimouse", "shrinkage", "shrinkage", 0.0, 0.0, 3),
)


def r_mixomics_version() -> str:
    try:
        proc = subprocess.run(
            ["Rscript", "--vanilla", "-e", 'cat(as.character(packageVersion("mixOmics")))'],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception as exc:
        return f"no disponible ({exc})"


def _run_r(code: str, workdir: Path, name: str) -> None:
    script = workdir / f"{name}.R"
    script.write_text(code, encoding="utf-8")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(script)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"R falló en {name}:\n{proc.stdout}\n{proc.stderr}")


def _as_matrix(path: Path) -> np.ndarray:
    return pd.read_csv(path).to_numpy(dtype=float)


def _as_vector(path: Path) -> np.ndarray:
    return pd.read_csv(path).to_numpy(dtype=float).ravel()


def load_datasets(names=DEFAULT_DATASETS) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with tempfile.TemporaryDirectory(prefix="rcc_data_") as tmp:
        workdir = Path(tmp)
        data_dir = workdir / "data"
        data_dir.mkdir()
        code = f"""
        suppressPackageStartupMessages(library(mixOmics))
        data(linnerud)
        data(nutrimouse)
        write.csv(as.matrix(linnerud$exercise),
                  {json.dumps(str(data_dir / "linnerud_X.csv"))}, row.names = FALSE)
        write.csv(as.matrix(linnerud$physiological),
                  {json.dumps(str(data_dir / "linnerud_Y.csv"))}, row.names = FALSE)
        write.csv(as.matrix(nutrimouse$lipid),
                  {json.dumps(str(data_dir / "nutrimouse_X.csv"))}, row.names = FALSE)
        write.csv(as.matrix(nutrimouse$gene),
                  {json.dumps(str(data_dir / "nutrimouse_Y.csv"))}, row.names = FALSE)
        """
        _run_r(code, workdir, "export_datasets")
        datasets = {}
        for name in names:
            if name not in {"linnerud", "nutrimouse"}:
                raise ValueError(f"Dataset no soportado: {name}")
            datasets[name] = (
                _as_matrix(data_dir / f"{name}_X.csv"),
                _as_matrix(data_dir / f"{name}_Y.csv"),
            )
        return datasets


def _write_datasets(datasets, data_dir: Path) -> None:
    for name, (X, Y) in datasets.items():
        pd.DataFrame(X).to_csv(data_dir / f"{name}_X.csv", index=False)
        pd.DataFrame(Y).to_csv(data_dir / f"{name}_Y.csv", index=False)


def _rcc_case_in_r(
    data_dir: Path,
    name: str,
    method: str,
    lambda1: float,
    lambda2: float,
    ncomp: int,
    workdir: Path,
) -> dict[str, np.ndarray]:
    out = workdir / "rcc" / f"{name}_{method}_{lambda1}_{lambda2}"
    out.mkdir(parents=True, exist_ok=True)
    x_path = data_dir / f"{name}_X.csv"
    y_path = data_dir / f"{name}_Y.csv"
    code = f"""
    suppressPackageStartupMessages(library(mixOmics))
    X <- as.matrix(read.csv({json.dumps(str(x_path))}, check.names = FALSE))
    Y <- as.matrix(read.csv({json.dumps(str(y_path))}, check.names = FALSE))
    fit <- rcc(X, Y, ncomp = {ncomp}, method = "{method}",
               lambda1 = {lambda1!r}, lambda2 = {lambda2!r})
    write.csv(fit$cor, {json.dumps(str(out / "cor.csv"))}, row.names = FALSE)
    write.csv(fit$loadings$X, {json.dumps(str(out / "xcoef.csv"))}, row.names = FALSE)
    write.csv(fit$loadings$Y, {json.dumps(str(out / "ycoef.csv"))}, row.names = FALSE)
    write.csv(fit$variates$X, {json.dumps(str(out / "variates_x.csv"))}, row.names = FALSE)
    write.csv(fit$variates$Y, {json.dumps(str(out / "variates_y.csv"))}, row.names = FALSE)
    write.csv(fit$prop_expl_var$X, {json.dumps(str(out / "prop_x.csv"))}, row.names = FALSE)
    write.csv(fit$prop_expl_var$Y, {json.dumps(str(out / "prop_y.csv"))}, row.names = FALSE)
    write.csv(fit$lambda, {json.dumps(str(out / "lambda.csv"))}, row.names = FALSE)
    """
    _run_r(code, workdir, f"rcc_{name}_{method}_{lambda1}_{lambda2}")
    return {
        "cor": _as_vector(out / "cor.csv"),
        "xcoef": _as_matrix(out / "xcoef.csv"),
        "ycoef": _as_matrix(out / "ycoef.csv"),
        "variates_x": _as_matrix(out / "variates_x.csv"),
        "variates_y": _as_matrix(out / "variates_y.csv"),
        "prop_expl_var_x": _as_vector(out / "prop_x.csv"),
        "prop_expl_var_y": _as_vector(out / "prop_y.csv"),
        "lambda": _as_vector(out / "lambda.csv"),
    }


def _rcc_case_in_python(
    X: np.ndarray,
    Y: np.ndarray,
    method: str,
    lambda1: float,
    lambda2: float,
    ncomp: int,
) -> dict[str, np.ndarray]:
    fit = rcc(X, Y, ncomp=ncomp, method=method, lambda1=lambda1, lambda2=lambda2)
    return {
        "cor": np.asarray(fit.cor, dtype=float),
        "xcoef": np.asarray(fit.xcoef, dtype=float),
        "ycoef": np.asarray(fit.ycoef, dtype=float),
        "variates_x": np.asarray(fit.variates_x, dtype=float),
        "variates_y": np.asarray(fit.variates_y, dtype=float),
        "prop_expl_var_x": fit.prop_expl_var_x.to_numpy(dtype=float),
        "prop_expl_var_y": fit.prop_expl_var_y.to_numpy(dtype=float),
        "lambda": np.array([fit.lambda1, fit.lambda2], dtype=float),
    }


def _align_sign(reference: np.ndarray, candidate: np.ndarray):
    reference = np.asarray(reference, dtype=float).copy()
    candidate = np.asarray(candidate, dtype=float).copy()
    for j in range(reference.shape[1]):
        if float(np.dot(reference[:, j], candidate[:, j])) < 0:
            candidate[:, j] *= -1
    return reference, candidate


def _min_cosine_abs(reference: np.ndarray, candidate: np.ndarray) -> float:
    values = []
    for j in range(reference.shape[1]):
        denom = np.linalg.norm(reference[:, j]) * np.linalg.norm(candidate[:, j])
        if denom == 0:
            values.append(np.nan)
        else:
            values.append(abs(float(np.dot(reference[:, j], candidate[:, j]))) / denom)
    return float(np.nanmin(values))


def _min_variate_corr(reference: np.ndarray, candidate: np.ndarray) -> float:
    values = []
    for j in range(reference.shape[1]):
        if np.std(reference[:, j]) == 0 or np.std(candidate[:, j]) == 0:
            values.append(np.nan)
        else:
            values.append(abs(float(np.corrcoef(reference[:, j], candidate[:, j])[0, 1])))
    return float(np.nanmin(values))


def compare_rcc(datasets, data_dir: Path, workdir: Path):
    rows = []
    details = {}
    for name, label, method, lambda1, lambda2, ncomp in RCC_CASES:
        if name not in datasets:
            continue
        X, Y = datasets[name]
        r = _rcc_case_in_r(data_dir, name, method, lambda1, lambda2, ncomp, workdir)
        p = _rcc_case_in_python(X, Y, method, lambda1, lambda2, ncomp)
        details[f"{name}:{label}"] = {"r": r, "p": p, "dataset": name, "case": label}

        rx, px = _align_sign(r["xcoef"], p["xcoef"])
        ry, py = _align_sign(r["ycoef"], p["ycoef"])
        vx_r, vx_p = _align_sign(r["variates_x"], p["variates_x"])
        vy_r, vy_p = _align_sign(r["variates_y"], p["variates_y"])
        rows.append(
            {
                "dataset": name,
                "case": label,
                "method": method,
                "lambda1": lambda1,
                "lambda2": lambda2,
                "ncomp": ncomp,
                "cor_max_abs_diff": float(np.max(np.abs(r["cor"] - p["cor"]))),
                "loading_cos_min": min(
                    _min_cosine_abs(r["xcoef"], p["xcoef"]),
                    _min_cosine_abs(r["ycoef"], p["ycoef"]),
                ),
                "loading_max_abs_diff": max(
                    float(np.max(np.abs(rx - px))),
                    float(np.max(np.abs(ry - py))),
                ),
                "variate_corr_min": min(
                    _min_variate_corr(r["variates_x"], p["variates_x"]),
                    _min_variate_corr(r["variates_y"], p["variates_y"]),
                ),
                "variate_max_abs_diff": max(
                    float(np.max(np.abs(vx_r - vx_p))),
                    float(np.max(np.abs(vy_r - vy_p))),
                ),
                "prop_expl_var_max_abs_diff": max(
                    float(np.max(np.abs(r["prop_expl_var_x"] - p["prop_expl_var_x"]))),
                    float(np.max(np.abs(r["prop_expl_var_y"] - p["prop_expl_var_y"]))),
                ),
                "lambda_max_abs_diff": float(np.max(np.abs(r["lambda"] - p["lambda"]))),
            }
        )
    metrics = pd.DataFrame(rows)
    metrics["loading_cos_error"] = 1.0 - metrics["loading_cos_min"]
    metrics["variate_corr_error"] = 1.0 - metrics["variate_corr_min"]
    return metrics, details


def _tune_in_r(data_dir: Path, name: str, workdir: Path):
    out = workdir / "tune" / name
    out.mkdir(parents=True, exist_ok=True)
    x_path = data_dir / f"{name}_X.csv"
    y_path = data_dir / f"{name}_Y.csv"
    grid = ", ".join(f"{float(value)!r}" for value in DEFAULT_GRID)
    code = f"""
    suppressPackageStartupMessages(library(mixOmics))
    X <- as.matrix(read.csv({json.dumps(str(x_path))}, check.names = FALSE))
    Y <- as.matrix(read.csv({json.dumps(str(y_path))}, check.names = FALSE))
    g <- c({grid})
    tuned <- tune.rcc(X, Y, validation = "loo", grid1 = g, grid2 = g, seed = 20)
    write.csv(tuned$mat, {json.dumps(str(out / "mat.csv"))}, row.names = FALSE)
    write.csv(data.frame(
        opt_lambda1 = as.numeric(tuned$opt.lambda1)[1],
        opt_lambda2 = as.numeric(tuned$opt.lambda2)[1],
        opt_score = as.numeric(tuned$opt.score)[1]
    ), {json.dumps(str(out / "opt.csv"))}, row.names = FALSE)
    """
    _run_r(code, workdir, f"tune_{name}")
    opt = pd.read_csv(out / "opt.csv").iloc[0]
    return {
        "mat": _as_matrix(out / "mat.csv"),
        "opt_lambda1": float(opt["opt_lambda1"]),
        "opt_lambda2": float(opt["opt_lambda2"]),
        "opt_score": float(opt["opt_score"]),
    }


def compare_tune(datasets, data_dir: Path, workdir: Path):
    cells = []
    summaries = []
    for name, (X, Y) in datasets.items():
        r = _tune_in_r(data_dir, name, workdir)
        p = tune_rcc(X, Y, validation="loo", grid1=DEFAULT_GRID, grid2=DEFAULT_GRID)
        diff = np.asarray(p.mat, dtype=float) - r["mat"]
        for i, lambda1 in enumerate(DEFAULT_GRID):
            for j, lambda2 in enumerate(DEFAULT_GRID):
                cells.append(
                    {
                        "dataset": name,
                        "lambda1": float(lambda1),
                        "lambda2": float(lambda2),
                        "r_score": float(r["mat"][i, j]),
                        "py_score": float(p.mat[i, j]),
                        "diff": float(diff[i, j]),
                        "abs_diff": float(abs(diff[i, j])),
                        "known_sign_cell": bool(name == "nutrimouse" and i == 0 and j == 0),
                    }
                )
        summaries.append(
            {
                "dataset": name,
                "max_abs_diff": float(np.max(np.abs(diff))),
                "rms_diff": float(np.sqrt(np.mean(diff**2))),
                "n_cells_gt_1e-6": int(np.sum(np.abs(diff) > 1e-6)),
                "opt_lambda1_r": r["opt_lambda1"],
                "opt_lambda1_py": float(p.opt_lambda1),
                "opt_lambda2_r": r["opt_lambda2"],
                "opt_lambda2_py": float(p.opt_lambda2),
                "opt_score_r": r["opt_score"],
                "opt_score_py": float(p.opt_score),
                "opt_same": bool(
                    abs(r["opt_lambda1"] - p.opt_lambda1) < 1e-12
                    and abs(r["opt_lambda2"] - p.opt_lambda2) < 1e-12
                ),
            }
        )
    return pd.DataFrame(cells), pd.DataFrame(summaries)


def save_results(rcc_metrics, tune_cells, tune_summary, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rcc_metrics.to_csv(out_dir / "rcc_comparison.csv", index=False)
    tune_cells.to_csv(out_dir / "tune_comparison.csv", index=False)
    tune_summary.to_csv(out_dir / "tune_summary.csv", index=False)
    config = {
        "datasets": list(rcc_metrics["dataset"].unique()),
        "grid": DEFAULT_GRID.tolist(),
        "rcc_cases": [list(case) for case in RCC_CASES],
        "tolerance": {"rcc": RCC_TOL, "tune": TUNE_TOL},
        "r_mixomics": r_mixomics_version(),
        "python": sys.version,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def _save_rcc_metric_plot(metrics: pd.DataFrame, out_dir: Path) -> Path:
    labels = metrics["dataset"] + " " + metrics["case"]
    columns = [
        "cor_max_abs_diff",
        "loading_max_abs_diff",
        "variate_max_abs_diff",
        "prop_expl_var_max_abs_diff",
        "lambda_max_abs_diff",
    ]
    x = np.arange(len(metrics))
    width = 0.15
    fig, ax = plt.subplots(figsize=(13, 5))
    for k, column in enumerate(columns):
        values = np.clip(metrics[column].to_numpy(dtype=float), 1e-18, None)
        ax.bar(x + (k - 2) * width, values, width, label=column)
    ax.set_yscale("log")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("máx |R - Python| (escala log)")
    ax.set_title("RCC: diferencias máximas por caso")
    ax.axhline(
        RCC_TOL,
        color="crimson",
        ls="--",
        lw=1.2,
        label=f"tolerancia = {RCC_TOL:g}",
    )
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    path = out_dir / "rcc_metrics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _save_rcc_variate_plot(metrics: pd.DataFrame, details, out_dir: Path) -> Path:
    selected = {}
    for dataset in metrics["dataset"].unique():
        rows = metrics[
            (metrics["dataset"] == dataset)
            & (metrics["method"] == "ridge")
            & (metrics["lambda1"] > 0)
        ]
        row = rows.iloc[0] if not rows.empty else metrics[metrics["dataset"] == dataset].iloc[0]
        selected[dataset] = f"{dataset}:{row['case']}"

    fig, axes = plt.subplots(len(selected), 2, figsize=(10, 4 * len(selected)))
    for row, (dataset, key) in enumerate(selected.items()):
        detail = details[key]
        for col, (block, rkey, pkey) in enumerate(
            (("X", "variates_x", "variates_x"), ("Y", "variates_y", "variates_y"))
        ):
            ax = axes[row, col]
            reference, candidate = _align_sign(detail["r"][rkey], detail["p"][pkey])
            for comp in range(reference.shape[1]):
                ax.scatter(
                    reference[:, comp],
                    candidate[:, comp],
                    s=24,
                    alpha=0.8,
                    label=f"comp {comp + 1}",
                )
            low = min(reference.min(), candidate.min())
            high = max(reference.max(), candidate.max())
            ax.plot([low, high], [low, high], color="gray", ls="--", lw=1)
            ax.set_title(f"{dataset} {detail['case']} — variates {block}")
            ax.set_xlabel("R (signo alineado)")
            ax.set_ylabel("Python")
            ax.legend()
    fig.tight_layout()
    path = out_dir / "rcc_variates.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _save_tune_heatmaps(tune_cells: pd.DataFrame, out_dir: Path) -> Path:
    datasets = list(tune_cells["dataset"].unique())
    fig, axes = plt.subplots(len(datasets), 3, figsize=(15, 4.5 * len(datasets)))
    for row, dataset in enumerate(datasets):
        data = tune_cells[tune_cells["dataset"] == dataset]
        grid = np.sort(data["lambda1"].unique())
        r_mat = data.pivot(index="lambda1", columns="lambda2", values="r_score").reindex(
            index=grid, columns=grid
        )
        p_mat = data.pivot(index="lambda1", columns="lambda2", values="py_score").reindex(
            index=grid, columns=grid
        )
        diff_mat = data.pivot(index="lambda1", columns="lambda2", values="diff").reindex(
            index=grid, columns=grid
        )
        vmin = min(r_mat.min().min(), p_mat.min().min())
        vmax = max(r_mat.max().max(), p_mat.max().max())
        max_diff = float(np.nanmax(np.abs(diff_mat.to_numpy())))
        for col, (matrix, title, cmap, limit) in enumerate(
            (
                (r_mat.to_numpy(), "R", "viridis", (vmin, vmax)),
                (p_mat.to_numpy(), "Python", "viridis", (vmin, vmax)),
                (diff_mat.to_numpy(), "Python - R",
                 "RdBu_r", (-max_diff, max_diff)),
            )
        ):
            ax = axes[row, col]
            image = ax.imshow(
                matrix, origin="lower", aspect="auto", cmap=cmap,
                vmin=limit[0], vmax=limit[1],
            )
            ax.set_xticks(np.arange(len(grid)), [f"{g:g}" for g in grid], rotation=45)
            ax.set_yticks(np.arange(len(grid)), [f"{g:g}" for g in grid])
            ax.set_xlabel("lambda2")
            ax.set_ylabel("lambda1")
            suffix = f" (tol={TUNE_TOL:g})" if title == "Python - R" else ""
            ax.set_title(f"{dataset} — {title}{suffix}")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            if title == "Python - R":
                for i in range(len(grid)):
                    for j in range(len(grid)):
                        value = matrix[i, j]
                        ax.text(
                            j, i, f"{value:.1e}", ha="center", va="center",
                            fontsize=6,
                            color="white" if abs(value) > 0.5 * max_diff else "black",
                        )
    fig.tight_layout()
    path = out_dir / "tune_heatmaps.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _save_tune_scatter(tune_cells: pd.DataFrame, out_dir: Path) -> Path:
    datasets = list(tune_cells["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 5))
    if len(datasets) == 1:
        axes = [axes]
    for ax, dataset in zip(axes, datasets):
        data = tune_cells[tune_cells["dataset"] == dataset]
        ax.scatter(data["r_score"], data["py_score"], s=40, alpha=0.8)
        low = min(data["r_score"].min(), data["py_score"].min())
        high = max(data["r_score"].max(), data["py_score"].max())
        ax.plot([low, high], [low, high], color="gray", ls="--", lw=1)
        ax.fill_between(
            [low, high],
            [low - TUNE_TOL, high - TUNE_TOL],
            [low + TUNE_TOL, high + TUNE_TOL],
            color="gray",
            alpha=0.25,
            label=f"tolerancia ±{TUNE_TOL:g}",
        )
        ax.text(
            0.03,
            0.97,
            f"tol = {TUNE_TOL:g}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.8},
        )
        worst = data.loc[data["abs_diff"].idxmax()]
        ax.scatter(
            [worst["r_score"]], [worst["py_score"]], marker="x", s=180,
            color="crimson", linewidths=2, label=f"máx |diff|={worst['abs_diff']:.1e}",
        )
        ax.set_title(f"tune.rcc — {dataset}")
        ax.set_xlabel("score R")
        ax.set_ylabel("score Python")
        ax.legend()
    fig.tight_layout()
    path = out_dir / "tune_scores_scatter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_plots(rcc_metrics, details, tune_cells, out_dir: Path) -> list[Path]:
    return [
        _save_rcc_metric_plot(rcc_metrics, out_dir),
        _save_rcc_variate_plot(rcc_metrics, details, out_dir),
        _save_tune_heatmaps(tune_cells, out_dir),
        _save_tune_scatter(tune_cells, out_dir),
    ]


def run_comparison(
    out_dir: Path,
    datasets=DEFAULT_DATASETS,
    make_plots: bool = True,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_datasets(tuple(datasets))
    with tempfile.TemporaryDirectory(prefix="rcc_r_vs_python_") as tmp:
        workdir = Path(tmp)
        data_dir = workdir / "data"
        data_dir.mkdir()
        _write_datasets(loaded, data_dir)
        rcc_metrics, rcc_details = compare_rcc(loaded, data_dir, workdir)
        tune_cells, tune_summary = compare_tune(loaded, data_dir, workdir)
    save_results(rcc_metrics, tune_cells, tune_summary, out_dir)
    plot_paths = save_plots(rcc_metrics, rcc_details, tune_cells, out_dir) if make_plots else []
    return {
        "rcc_metrics": rcc_metrics,
        "rcc_details": rcc_details,
        "tune_cells": tune_cells,
        "tune_summary": tune_summary,
        "plot_paths": plot_paths,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "rcc_r_vs_python"),
        help="Directorio de salida.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DEFAULT_DATASETS,
        default=list(DEFAULT_DATASETS),
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    result = run_comparison(
        Path(args.output_dir),
        tuple(args.datasets),
        make_plots=not args.no_plots,
    )
    print("RCC:")
    print(result["rcc_metrics"].round(12).to_string(index=False))
    print("\nTune:")
    print(result["tune_summary"].round(12).to_string(index=False))
    print("\nGuardado en:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
