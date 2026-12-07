#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""PCA comparison: R (mixOmics) vs Python (pythomics)."""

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
    for candidate in [here, *here.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (candidate / "pythomics").is_dir():
            return candidate
    raise RuntimeError("Could not find the repository root (pythomics/).")


ROOT = _find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pythomics.datasets import (  # noqa: E402
    load_diverse_16S,
    load_linnerud,
    load_liver_toxicity,
    load_multidrug,
    load_nutrimouse,
)
from pythomics.tools import impute_nipals, pca  # noqa: E402

ATOL = 1e-6

CASES = (
    ("linnerud", "complete"),
    ("linnerud", "scaled"),
    ("linnerud", "uncentered"),
    ("linnerud", "vector_options"),
    ("multidrug", "nipals"),
    ("nutrimouse", "nipals"),
    ("nutrimouse", "imputed"),
    ("diverse16S", "clr"),
    ("diverse16S", "clr_multilevel"),
    ("small", "ilr"),
    ("liver_toxicity", "scaled"),
    ("liver_toxicity", "unscaled"),
)

EXPECTED_SIGN_FLIPS = {
    ("diverse16S", "clr_multilevel"): {"loadings": [2, 3], "variates": [2, 3]},
    ("liver_toxicity", "scaled"): {"loadings": [2], "variates": [2]},
}

_R_SCRIPT = """
suppressPackageStartupMessages(library(mixOmics))
data(linnerud)
data(multidrug)
data(nutrimouse)
data(diverse.16S)
data(liver.toxicity)

out_dir <- Sys.getenv("PCA_OUT_DIR")

set.seed(42)
nutri_lipid <- as.matrix(nutrimouse$lipid)
na_index <- sample(seq_along(nutri_lipid), size = 20)
nutri_lipid_missing <- nutri_lipid
nutri_lipid_missing[na_index] <- NA
nutri_imputed <- impute.nipals(nutri_lipid_missing, ncomp = 10)

ilr_input <- matrix(
  c(1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
    2.0, 3.0, 5.0, 7.0, 11.0, 13.0,
    4.0, 1.0, 9.0, 2.0, 6.0, 8.0,
    3.0, 8.0, 2.0, 5.0, 4.0, 7.0),
  nrow = 6, byrow = TRUE
)
multilevel_live <- diverse.16S$sample

m2list <- function(x) {
  x <- as.matrix(x)
  unname(split(x, row(x)))
}

dump_case <- function(name, expression, extra = NULL) {
  fit <- eval(parse(text = expression))
  payload <- list(
    sdev = as.numeric(fit$sdev),
    loadings = m2list(fit$loadings$X),
    variates = m2list(fit$variates$X),
    prop_expl_var = as.numeric(fit$prop_expl_var$X),
    cum_var = as.numeric(fit$cum.var),
    var_tot = as.numeric(fit$var.tot)
  )
  if (!is.null(extra)) {
    payload <- c(payload, extra)
  }
  writeLines(
    jsonlite::toJSON(payload, auto_unbox = TRUE, digits = 16, na = "null"),
    con = file.path(out_dir, paste0(name, ".json"))
  )
}

dump_case("linnerud_complete", "pca(linnerud$exercise, ncomp=3)")
dump_case("linnerud_scaled", "pca(linnerud$exercise, ncomp=3, scale=TRUE)")
dump_case("linnerud_uncentered", "pca(linnerud$exercise, ncomp=3, center=FALSE)")
dump_case(
  "linnerud_vector_options",
  "pca(linnerud$exercise, ncomp=2, center=c(0,0,0), scale=c(2,2,2))"
)
dump_case("multidrug_nipals", "pca(multidrug$ABC.trans, ncomp=4, scale=TRUE)")
dump_case(
  "nutrimouse_nipals",
  "pca(nutri_lipid_missing, ncomp=2, scale=TRUE)",
  extra = list(na_index = as.integer(na_index))
)
dump_case(
  "nutrimouse_imputed",
  "pca(nutri_imputed, ncomp=2, scale=TRUE)",
  extra = list(
    na_index = as.integer(na_index),
    imputed = m2list(nutri_imputed)
  )
)
dump_case("diverse16S_clr", "pca(diverse.16S$data.TSS, ncomp=3, logratio='CLR')")
dump_case(
  "diverse16S_clr_multilevel",
  "pca(diverse.16S$data.TSS, ncomp=3, logratio='CLR', multilevel=multilevel_live)"
)
dump_case(
  "small_ilr",
  "pca(ilr_input, ncomp=2, logratio='ILR')",
  extra = list(input = m2list(ilr_input))
)
dump_case("liver_toxicity_scaled", "pca(liver.toxicity$gene, ncomp=3, scale=TRUE)")
dump_case(
  "liver_toxicity_unscaled",
  "pca(liver.toxicity$gene, ncomp=3, scale=FALSE)"
)
"""


def _run_r(workdir: Path) -> Path:
    """Run the R reference script and return the directory with its outputs."""
    script = workdir / "pca_reference.R"
    script.write_text(_R_SCRIPT, encoding="utf-8", newline="\n")
    out_dir = workdir / "r_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PCA_OUT_DIR"] = str(out_dir)
    process = subprocess.run(
        ["Rscript", "--vanilla", str(script)],
        capture_output=True,
        text=True,
        env=environment,
    )
    if process.returncode != 0:
        raise RuntimeError(f"R failed:\n{process.stdout}\n{process.stderr}")
    return out_dir


def _matrix(value):
    """Convert a nested JSON list into a NumPy array."""
    return np.asarray(value, dtype=float)


def _case_inputs(reference_dir: Path):
    """Return the Python input matrix and arguments of every case."""
    linnerud = load_linnerud()
    multidrug = load_multidrug()
    nutrimouse = load_nutrimouse()
    diverse = load_diverse_16S()
    liver = load_liver_toxicity()

    missing_reference = json.loads(
        (reference_dir / "nutrimouse_nipals.json").read_text(encoding="utf-8")
    )
    na_index = np.asarray(missing_reference["na_index"], dtype=int) - 1
    lipid = nutrimouse.lipid.to_numpy(dtype=float)
    flat = lipid.ravel(order="F").copy()
    flat[na_index] = np.nan
    missing = flat.reshape(lipid.shape, order="F")
    missing_frame = pd.DataFrame(
        missing, index=nutrimouse.lipid.index, columns=nutrimouse.lipid.columns
    )

    imputed_reference = json.loads(
        (reference_dir / "nutrimouse_imputed.json").read_text(encoding="utf-8")
    )
    imputed = _matrix(imputed_reference["imputed"])
    imputed_frame = pd.DataFrame(
        imputed, index=nutrimouse.lipid.index, columns=nutrimouse.lipid.columns
    )

    ilr_reference = json.loads(
        (reference_dir / "small_ilr.json").read_text(encoding="utf-8")
    )
    ilr_input = _matrix(ilr_reference["input"])

    return {
        ("linnerud", "complete"): (linnerud.exercise, {"ncomp": 3}),
        ("linnerud", "scaled"): (linnerud.exercise, {"ncomp": 3, "scale": True}),
        ("linnerud", "uncentered"): (
            linnerud.exercise,
            {"ncomp": 3, "center": False},
        ),
        ("linnerud", "vector_options"): (
            linnerud.exercise,
            {
                "ncomp": 2,
                "center": [0.0, 0.0, 0.0],
                "scale": [2.0, 2.0, 2.0],
            },
        ),
        ("multidrug", "nipals"): (
            multidrug.ABC_trans,
            {"ncomp": 4, "scale": True},
        ),
        ("nutrimouse", "nipals"): (
            missing_frame,
            {"ncomp": 2, "scale": True},
        ),
        ("nutrimouse", "imputed"): (
            imputed_frame,
            {"ncomp": 2, "scale": True},
        ),
        ("diverse16S", "clr"): (
            diverse.data_TSS,
            {"ncomp": 3, "logratio": "CLR"},
        ),
        ("diverse16S", "clr_multilevel"): (
            diverse.data_TSS,
            {"ncomp": 3, "logratio": "CLR", "multilevel": diverse.sample.to_numpy()},
        ),
        ("small", "ilr"): (ilr_input, {"ncomp": 2, "logratio": "ILR"}),
        ("liver_toxicity", "scaled"): (
            liver.gene,
            {"ncomp": 3, "scale": True},
        ),
        ("liver_toxicity", "unscaled"): (
            liver.gene,
            {"ncomp": 3, "scale": False},
        ),
    }


def _sign_flips(result, reference):
    """Return the component columns whose sign differs from the reference."""
    flips = {}
    for block in ("loadings", "variates"):
        expected = _matrix(reference[block])
        actual = np.asarray(getattr(result, block)["X"], dtype=float)
        columns = np.flatnonzero(np.sum(expected * actual, axis=0) < 0)
        flips[block] = (columns + 1).tolist()
    return flips


def _apply_sign_flips(result, flips):
    """Flip the declared component columns of a result in place."""
    for block in ("loadings", "variates"):
        values = np.asarray(getattr(result, block)["X"], dtype=float)
        signs = np.ones(values.shape[1], dtype=float)
        signs[np.asarray(flips[block], dtype=int) - 1] = -1.0
        getattr(result, block)["X"] = values * signs
    result.rotation = result.loadings["X"]
    result.x = result.variates["X"]
    return result


def compare(reference_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare every case and return the per-output and per-case tables."""
    inputs = _case_inputs(reference_dir)
    rows = []
    sign_rows = []
    for dataset, case in CASES:
        values, arguments = inputs[(dataset, case)]
        result = pca(values, **arguments)
        reference = json.loads(
            (reference_dir / f"{dataset}_{case}.json").read_text(encoding="utf-8")
        )

        declared = EXPECTED_SIGN_FLIPS.get(
            (dataset, case), {"loadings": [], "variates": []}
        )
        measured = _sign_flips(result, reference)
        if measured != declared:
            raise AssertionError(
                f"{dataset}/{case}: measured sign flips {measured}, "
                f"expected {declared}"
            )
        result = _apply_sign_flips(result, declared)

        def add(output, expected, actual):
            rows.append(
                {
                    "dataset": dataset,
                    "case": case,
                    "output": output,
                    "max_abs_diff": float(
                        np.max(
                            np.abs(
                                np.asarray(expected, dtype=float)
                                - np.asarray(actual, dtype=float)
                            )
                        )
                    ),
                }
            )

        add("sdev", reference["sdev"], np.asarray(result.sdev, dtype=float))
        add(
            "loadings",
            _matrix(reference["loadings"]),
            np.asarray(result.loadings["X"], dtype=float),
        )
        add(
            "variates",
            _matrix(reference["variates"]),
            np.asarray(result.variates["X"], dtype=float),
        )
        add(
            "prop_expl_var",
            reference["prop_expl_var"],
            np.asarray(result.prop_expl_var["X"], dtype=float),
        )
        add("cum_var", reference["cum_var"], np.asarray(result.cum_var, dtype=float))
        add("var_tot", [reference["var_tot"]], [result.var_tot])
        sign_rows.append(
            {
                "dataset": dataset,
                "case": case,
                "loadings_sign_flips": ",".join(map(str, measured["loadings"])),
                "variates_sign_flips": ",".join(map(str, measured["variates"])),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(sign_rows)


def save_results(
    metrics: pd.DataFrame,
    signs: pd.DataFrame,
    out_dir: Path,
    make_plots: bool = True,
) -> list[Path]:
    """Write the comparison tables, the configuration and the plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "pca_comparison.csv", index=False)
    signs.to_csv(out_dir / "pca_sign_flips.csv", index=False)
    config = {
        "tolerance": {"atol": ATOL, "rtol": 0},
        "cases": [f"{dataset}/{case}" for dataset, case in CASES],
        "expected_sign_flips": {
            f"{dataset}/{case}": flips
            for (dataset, case), flips in EXPECTED_SIGN_FLIPS.items()
        },
        "python": sys.version,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8", newline="\n"
    )
    if not make_plots:
        return []
    return [
        _save_metric_plot(metrics, out_dir / "pca_max_abs_differences.png"),
        _save_sign_plot(signs, out_dir / "pca_sign_flip_columns.png"),
    ]


def _save_metric_plot(metrics: pd.DataFrame, path: Path) -> Path:
    """Plot the maximum absolute difference per output."""
    labels = [
        f"{dataset}/{case}"
        for dataset, case in metrics[["dataset", "case"]].itertuples(index=False)
    ]
    values = np.clip(metrics["max_abs_diff"].to_numpy(), 1e-18, None)
    figure, axes = plt.subplots(figsize=(max(10, 0.4 * len(metrics)), 6))
    axes.bar(np.arange(len(metrics)), values, color="#4C72B0")
    axes.set_yscale("log")
    axes.set_xticks(np.arange(len(metrics)), labels, rotation=70, ha="right")
    axes.set_ylabel("max |R - Python| (log scale)")
    axes.set_title("PCA: maximum differences per case")
    axes.axhline(
        ATOL, color="crimson", ls="--", lw=1.2, label=f"tolerance = {ATOL:g}"
    )
    axes.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _save_sign_plot(signs: pd.DataFrame, path: Path) -> Path:
    """Plot the component columns whose sign differs from R."""
    labels = signs["dataset"] + "/" + signs["case"]
    counts = [
        len([value for value in str(item).split(",") if value])
        for item in signs["loadings_sign_flips"]
    ]
    figure, axes = plt.subplots(figsize=(max(10, 0.5 * len(signs)), 5))
    axes.bar(np.arange(len(signs)), counts, color="#55A868")
    axes.set_xticks(np.arange(len(signs)), labels, rotation=70, ha="right")
    axes.set_ylabel("Number of sign-flipped components")
    axes.set_title("PCA: sign differences measured before alignment")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def run_comparison(out_dir: Path, make_plots: bool = True) -> dict:
    """Run the full comparison and store its artifacts."""
    with tempfile.TemporaryDirectory(prefix="pca_r_vs_python_") as temporary:
        reference_dir = _run_r(Path(temporary))
        metrics, signs = compare(reference_dir)
    paths = save_results(metrics, signs, out_dir, make_plots)
    return {"metrics": metrics, "signs": signs, "plot_paths": paths}


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "pca_r_vs_python"),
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
    print(result["signs"].to_string(index=False))
    print("\nSaved to:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
