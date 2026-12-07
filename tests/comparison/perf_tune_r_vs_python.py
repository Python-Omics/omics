#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Performance and tuning comparison: R (mixOmics) vs Python (pythomics)."""

from __future__ import annotations

import argparse
import json
import os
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

from pythomics.datasets import load_linnerud, load_nutrimouse  # noqa: E402
from pythomics.models import pls, plsda  # noqa: E402
from pythomics.tools.perf import perf_pls, perf_plsda  # noqa: E402
from pythomics.tools.tune_pls import tune_plsda, tune_splsda  # noqa: E402

ATOL = 1e-6

REGRESSION_CASES = (
    ("linnerud", "2comp_4folds", 2, 4),
    ("linnerud", "3comp_5folds", 3, 5),
)

DA_FOLDS = [list(range(1, 11)), list(range(11, 21)), list(range(21, 31)), list(range(31, 41))]
KEEP_X_GRID = [3, 5, 8, 10]

_R_SCRIPT = """
suppressPackageStartupMessages(library(mixOmics))
data(linnerud)
data(nutrimouse)

out_dir <- Sys.getenv("PERF_TUNE_OUT_DIR")

measures_long <- function(measures) {
  rows <- list()
  for (name in names(measures)) {
    values <- measures[[name]]$values
    rows[[name]] <- data.frame(
      measure = name,
      feature = as.character(values$feature),
      comp = as.character(values$comp),
      value = as.numeric(values$value),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

## ------------------------------------------------------------------ ##
## Regression: perf with an explicit list of folds.
## ------------------------------------------------------------------ ##

X_lin <- as.matrix(linnerud$exercise)
Y_lin <- as.matrix(linnerud$physiological)

folds_4 <- list(1:5, 6:10, 11:15, 16:20)
folds_5 <- list(1:4, 5:8, 9:12, 13:16, 17:20)

perf_2 <- perf(pls(X_lin, Y_lin, ncomp = 2), validation = "Mfold", folds = folds_4)
perf_3 <- perf(pls(X_lin, Y_lin, ncomp = 3), validation = "Mfold", folds = folds_5)

writeLines(
  jsonlite::toJSON(
    list(
      linnerud_2comp_4folds = measures_long(perf_2$measures),
      linnerud_3comp_5folds = measures_long(perf_3$measures)
    ),
    auto_unbox = TRUE, digits = 16, na = "null"
  ),
  con = file.path(out_dir, "regression.json")
)

## ------------------------------------------------------------------ ##
## Discrimination: one model per fold, as in the internal MCVfold routine.
## ------------------------------------------------------------------ ##

y_nutri <- nutrimouse$diet
X_nutri <- as.matrix(nutrimouse$lipid)
folds_nutri <- list(1:10, 11:20, 21:30, 31:40)
classes <- levels(y_nutri)
distances <- c("max.dist", "centroids.dist", "mahalanobis.dist")

da_error_rate <- function(model_call) {
  error_rate <- matrix(0, nrow = 2, ncol = 3)
  for (index in 1:3) {
    distance <- distances[index]
    predictions <- matrix("", nrow(X_nutri), 2)
    for (fold in folds_nutri) {
      omit <- fold
      keep <- setdiff(seq_len(nrow(X_nutri)), omit)
      model <- model_call(keep)
      predicted <- predict(model, X_nutri[omit, ], dist = distance)
      for (component in 1:2) {
        predictions[omit, component] <- predicted$class[[distance]][, component]
      }
    }
    for (component in 1:2) {
      confusion <- get.confusion_matrix(
        truth = factor(y_nutri, levels = classes),
        predicted = predictions[, component]
      )
      values <- as.matrix(confusion)
      error_rate[component, index] <- 1 - sum(diag(values)) / sum(values)
    }
  }
  error_rate
}

dense_error_rate <- da_error_rate(function(keep) {
  plsda(X_nutri[keep, ], y_nutri[keep], ncomp = 2)
})

## ------------------------------------------------------------------ ##
## Tuning: grid search over the number of variables.
## ------------------------------------------------------------------ ##

keep_x_grid <- c(3, 5, 8, 10)
chosen <- list()
rates <- matrix(0, nrow = 2, ncol = 3)
for (distance in distances) {
  chosen[[distance]] <- integer(0)
}
for (component in 1:2) {
  for (index in 1:3) {
    distance <- distances[index]
    candidate_rates <- numeric(length(keep_x_grid))
    for (candidate in seq_along(keep_x_grid)) {
      predictions <- matrix("", nrow(X_nutri), 1)
      for (fold in folds_nutri) {
        omit <- fold
        keep <- setdiff(seq_len(nrow(X_nutri)), omit)
        model <- splsda(
          X_nutri[keep, ], y_nutri[keep], ncomp = component,
          keepX = c(chosen[[distance]], keep_x_grid[candidate])
        )
        predicted <- predict(model, X_nutri[omit, ], dist = distance)
        predictions[omit, 1] <- predicted$class[[distance]][, component]
      }
      confusion <- get.confusion_matrix(
        truth = factor(y_nutri, levels = classes),
        predicted = predictions[, 1]
      )
      values <- as.matrix(confusion)
      candidate_rates[candidate] <- 1 - sum(diag(values)) / sum(values)
    }
    best <- which.min(candidate_rates)
    chosen[[distance]] <- c(chosen[[distance]], keep_x_grid[best])
    rates[component, index] <- min(candidate_rates)
  }
}

writeLines(
  jsonlite::toJSON(
    list(
      dense_error_rate = dense_error_rate,
      sparse_choice_keep_x = lapply(chosen, as.integer),
      sparse_error_rate = rates
    ),
    auto_unbox = TRUE, digits = 16, na = "null"
  ),
  con = file.path(out_dir, "discrimination.json")
)
"""


def _run_r(workdir: Path) -> Path:
    """Run the R reference script and return the directory with its outputs."""
    script = workdir / "perf_tune_reference.R"
    script.write_text(_R_SCRIPT, encoding="utf-8", newline="\n")
    out_dir = workdir / "r_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PERF_TUNE_OUT_DIR"] = str(out_dir)
    process = subprocess.run(
        ["Rscript", "--vanilla", str(script)],
        capture_output=True,
        text=True,
        env=environment,
    )
    if process.returncode != 0:
        raise RuntimeError(f"R failed:\n{process.stdout}\n{process.stderr}")
    return out_dir


def _folds(n_folds: int, n_samples: int = 20) -> list[np.ndarray]:
    """Return the explicit 1-based folds used by the R reference."""
    return [
        np.arange(start, min(start + n_samples // n_folds, n_samples))
        for start in range(0, n_samples, n_samples // n_folds)
    ]


def compare(reference_dir: Path) -> pd.DataFrame:
    """Compare every case and return the per-output differences."""
    linnerud = load_linnerud()
    nutrimouse = load_nutrimouse()
    rows = []

    def add(case, output, expected, actual):
        expected = np.asarray(expected, dtype=float)
        actual = np.asarray(actual, dtype=float)
        rows.append(
            {
                "case": case,
                "output": output,
                "max_abs_diff": float(np.max(np.abs(expected - actual))),
            }
        )

    regression = json.loads(
        (reference_dir / "regression.json").read_text(encoding="utf-8")
    )
    for dataset, case, ncomp, n_folds in REGRESSION_CASES:
        expected = pd.DataFrame(regression[f"linnerud_{case}"])
        outcome = perf_pls(
            pls(linnerud.exercise, linnerud.physiological, ncomp=ncomp),
            folds_list=_folds(n_folds),
        )
        merged = pd.merge(
            expected,
            outcome.measures,
            on=["measure", "feature", "comp"],
            how="outer",
            suffixes=("_r", "_py"),
        )
        if len(merged) != len(expected):
            raise AssertionError(
                f"{case}: merged {len(merged)} rows, expected {len(expected)}"
            )
        for measure, group in merged.groupby("measure"):
            add(
                f"{dataset}/{case}",
                measure,
                group["value_r"].to_numpy(),
                group["value_py"].to_numpy(),
            )

    discrimination = json.loads(
        (reference_dir / "discrimination.json").read_text(encoding="utf-8")
    )
    folds = [np.asarray(fold, dtype=int) - 1 for fold in DA_FOLDS]
    dense = perf_plsda(
        plsda(nutrimouse.lipid, nutrimouse.diet.astype(str), ncomp=2),
        folds_list=folds,
    )
    add(
        "nutrimouse/dense",
        "error_rate",
        discrimination["dense_error_rate"],
        dense.error_rate.to_numpy(),
    )
    sparse = tune_splsda(
        nutrimouse.lipid,
        nutrimouse.diet.astype(str),
        ncomp=2,
        folds_list=folds,
        keep_x_grid=KEEP_X_GRID,
    )
    for distance, values in discrimination["sparse_choice_keep_x"].items():
        rows.append(
            {
                "case": "nutrimouse/sparse",
                "output": f"choice_keep_x[{distance}]",
                "max_abs_diff": float(
                    np.max(
                        np.abs(
                            np.asarray(values, dtype=float)
                            - np.asarray(sparse.choice_keep_x[distance], dtype=float)
                        )
                    )
                ),
            }
        )
    add(
        "nutrimouse/sparse",
        "error_rate",
        discrimination["sparse_error_rate"],
        sparse.error_rate.to_numpy(),
    )
    dense_tuning = tune_plsda(
        nutrimouse.lipid,
        nutrimouse.diet.astype(str),
        ncomp=2,
        folds_list=folds,
    )
    add(
        "nutrimouse/dense_tuning",
        "error_rate",
        discrimination["dense_error_rate"],
        dense_tuning.error_rate.to_numpy(),
    )
    return pd.DataFrame(rows)


def save_results(metrics: pd.DataFrame, out_dir: Path, make_plots: bool = True) -> list[Path]:
    """Write the comparison table, the configuration and the plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "perf_tune_comparison.csv", index=False)
    config = {
        "tolerance": {"atol": ATOL, "rtol": 0},
        "cases": [f"{dataset}/{case}" for dataset, case, _, _ in REGRESSION_CASES],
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
    figure, axes = plt.subplots(figsize=(max(10, 0.45 * len(metrics)), 7))
    axes.bar(np.arange(len(metrics)), values, color="#4C72B0")
    axes.set_yscale("log")
    axes.set_xticks(np.arange(len(metrics)), labels, rotation=70, ha="right")
    axes.set_ylabel("max |R - Python| (log scale)")
    axes.set_title("Performance and tuning: maximum differences per output")
    axes.axhline(
        ATOL, color="crimson", ls="--", lw=1.2, label=f"tolerance = {ATOL:g}"
    )
    axes.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def run_comparison(out_dir: Path, make_plots: bool = True) -> dict:
    """Run the full comparison and store its artifacts."""
    with tempfile.TemporaryDirectory(prefix="perf_tune_r_vs_python_") as temporary:
        reference_dir = _run_r(Path(temporary))
        metrics = compare(reference_dir)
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
