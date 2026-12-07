#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare PLS-family fixtures from R/mixOmics with Python/pythomics."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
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
COMPARISON_DIR = ROOT / "tests" / "comparison"
for path in (ROOT, COMPARISON_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pls_vs_r_fixture_test as fixture_test  # noqa: E402
import pls_vs_r_nan_fixture_test as nan_fixture_test  # noqa: E402

ATOL = 1e-6


def _fixture_array(value, dtype=float) -> np.ndarray:
    """Convert a fixture array, including its stored dimensions, to NumPy."""
    return np.asarray(value["values"], dtype=dtype).reshape(
        tuple(value["dim"]), order="F"
    )


def _max_abs_diff(reference, candidate) -> float:
    """Return the maximum absolute difference between equal-shaped arrays."""
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if reference.shape != candidate.shape:
        return float("inf")
    if reference.size == 0:
        return 0.0
    reference_missing = np.isnan(reference)
    candidate_missing = np.isnan(candidate)
    if not np.array_equal(reference_missing, candidate_missing):
        return float("inf")
    observed = ~reference_missing
    if not observed.any():
        return 0.0
    return float(np.max(np.abs(reference[observed] - candidate[observed])))


def _case_outputs(dataset: str, key: str) -> tuple[list[dict], dict]:
    """Fit one fixture case and return per-output metrics and sign counts."""
    entry = fixture_test.FIXTURE[dataset][key]
    reference = entry["fit"]
    result = fixture_test._fit(dataset, key)
    expected_flips = fixture_test.expected_sign_flips[(dataset, key)]
    measured_flips = fixture_test._measure_sign_flips(result, reference)
    if measured_flips != expected_flips:
        raise AssertionError(
            f"{dataset}/{key}: measured sign flips {measured_flips}, "
            f"expected {expected_flips}"
        )
    result = fixture_test._apply_sign_flips(result, expected_flips)

    outputs = []

    def add(name: str, expected, actual) -> None:
        outputs.append(
            {
                "dataset": dataset,
                "case": key,
                "output": name,
                "max_abs_diff": _max_abs_diff(expected, actual),
            }
        )

    add("X", fixture_test._matrix(reference["X"]), result.X)
    if result.is_da:
        np.testing.assert_array_equal(
            np.asarray(result.classes, dtype=str),
            np.asarray(reference["Y"], dtype=str),
        )
        add("ind_mat", fixture_test._matrix(reference["ind_mat"]), result.ind_mat)
    else:
        add("Y", fixture_test._matrix(reference["Y"]), result.Y)

    for block in ("X", "Y"):
        add(
            f"variates_{block}",
            fixture_test._matrix(reference["variates"][block]),
            result.variates[block],
        )
        add(
            f"loadings_{block}",
            fixture_test._matrix(reference["loadings"][block]),
            result.loadings[block],
        )
        add(
            f"loadings_star_{block}",
            fixture_test._matrix(reference["loadings_star"][block]),
            result.loadings_star[block],
        )
        add(
            f"prop_expl_var_{block}",
            np.asarray(reference["prop_expl_var"][block], dtype=float),
            result.prop_expl_var[block],
        )

    add("mat_c", fixture_test._matrix(reference["mat_c"]), result.mat_c)
    sign_counts = {
        "dataset": dataset,
        "case": key,
        "X_sign_flip_components": ",".join(map(str, measured_flips["X"])),
        "Y_sign_flip_components": ",".join(map(str, measured_flips["Y"])),
        "X_sign_flip_count": len(measured_flips["X"]),
        "Y_sign_flip_count": len(measured_flips["Y"]),
    }

    if "prediction" in entry:
        new_values = fixture_test._matrix(entry["prediction"]["newdata"])
        prediction_columns = reference["names"]["colnames"]["X"]
        if new_values.shape[1] != len(prediction_columns):
            prediction_columns = (
                fixture_test.FIXTURE["linnerud"]["data"]["x_names"]
                + ["constant"]
            )
        predicted = result.predict(
            pd.DataFrame(
                new_values,
                columns=prediction_columns,
            )
        )
        expected = entry["prediction"]["result"]
        add("predict", _fixture_array(expected["predict"]), predicted["predict"])
        add("predict_B_hat", _fixture_array(expected["B.hat"]), predicted["B.hat"])
        add(
            "predict_variates",
            _fixture_array(expected["variates"]),
            predicted["variates"],
        )
        if "class" in expected:
            add(
                "predict_centroids",
                _fixture_array(expected["centroids"]),
                predicted["centroids"],
            )
            for distance, classes in expected["class"].items():
                np.testing.assert_array_equal(
                    predicted["class"][distance],
                    _fixture_array(classes, dtype=str),
                )

    return outputs, sign_counts


def compare_fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare every pinned R fixture case with its Python fit."""
    output_rows = []
    sign_rows = []
    for dataset, key in fixture_test.CASES:
        outputs, signs = _case_outputs(dataset, key)
        output_rows.extend(outputs)
        sign_rows.append(signs)
    return pd.DataFrame(output_rows), pd.DataFrame(sign_rows)


def compare_nan_fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare all deterministic NaN fixtures and declared signs."""
    output_rows = []
    sign_rows = []
    for key in sorted(nan_fixture_test.FIXTURE["cases"]):
        entry = nan_fixture_test.FIXTURE["cases"][key]
        reference = entry["fit"]
        result = nan_fixture_test._fit_case(key)
        expected_flips = nan_fixture_test.EXPECTED_SIGN_FLIPS[key]
        measured_flips = nan_fixture_test._measure_sign_flips(result, reference)
        if measured_flips != expected_flips:
            raise AssertionError(
                f"NaN case {key}: measured sign flips {measured_flips}, "
                f"expected {expected_flips}"
            )
        result = nan_fixture_test._apply_sign_flips(result, expected_flips)

        def add(output: str, expected, actual) -> None:
            output_rows.append(
                {
                    "dataset": "deterministic_nan",
                    "case": key,
                    "output": output,
                    "max_abs_diff": _max_abs_diff(expected, actual),
                }
            )

        add("X", nan_fixture_test._matrix(reference["X"]), result.X)
        add("input_X", nan_fixture_test._matrix(reference["input_X"]), result.input_X)
        if result.is_da:
            np.testing.assert_array_equal(
                np.asarray(result.classes, dtype=str),
                np.asarray(reference["Y"], dtype=str),
            )
            add("ind_mat", nan_fixture_test._matrix(reference["ind_mat"]), result.ind_mat)
        else:
            add("Y", nan_fixture_test._matrix(reference["Y"]), result.Y)
            add("input_Y", nan_fixture_test._matrix(entry["Y"]), result.input_Y)

        for block in ("X", "Y"):
            add(
                f"variates_{block}",
                nan_fixture_test._matrix(reference["variates"][block]),
                result.variates[block],
            )
            add(
                f"loadings_{block}",
                nan_fixture_test._matrix(reference["loadings"][block]),
                result.loadings[block],
            )
            add(
                f"loadings_star_{block}",
                nan_fixture_test._matrix(reference["loadings_star"][block]),
                result.loadings_star[block],
            )
            add(
                f"prop_expl_var_{block}",
                np.asarray(reference["prop_expl_var"][block], dtype=float),
                result.prop_expl_var[block],
            )
        if reference["mat_c"] is not None:
            add("mat_c", nan_fixture_test._matrix(reference["mat_c"]), result.mat_c)

        sign_rows.append(
            {
                "dataset": "deterministic_nan",
                "case": key,
                "X_sign_flip_components": ",".join(map(str, measured_flips["X"])),
                "Y_sign_flip_components": ",".join(map(str, measured_flips["Y"])),
                "X_sign_flip_count": len(measured_flips["X"]),
                "Y_sign_flip_count": len(measured_flips["Y"]),
            }
        )

        if "prediction" in entry:
            prediction = entry["prediction"]
            newdata = pd.DataFrame(
                nan_fixture_test._matrix(prediction["newdata"]),
                columns=nan_fixture_test.FIXTURE["data"]["x_names"],
            )
            actual = result.predict(newdata)
            add("predict", nan_fixture_test._array(prediction["predict"]), actual["predict"])
            add("predict_variates", nan_fixture_test._array(prediction["variates"]), actual["variates"])
            add("predict_B_hat", nan_fixture_test._array(prediction["B_hat"]), actual["B.hat"])
            if "class" in prediction:
                add("predict_centroids", nan_fixture_test._array(prediction["centroids"]), actual["centroids"])
                for distance, expected_class in prediction["class"].items():
                    np.testing.assert_array_equal(
                        actual["class"][distance],
                        nan_fixture_test._array(expected_class, dtype=str),
                    )

    nipals_reference = nan_fixture_test.FIXTURE["nipals"]
    for label, source in (("nipals_no_missing", "X"), ("nipals_with_missing", "X_missing")):
        decomposition = nan_fixture_test.nipals(
            nan_fixture_test._matrix(nipals_reference[source]), ncomp=2
        )
        expected = nipals_reference[
            "no_missing" if source == "X" else "with_missing"
        ]
        for output in ("eig", "t", "p"):
            if output == "eig":
                reference = np.asarray(expected[output], dtype=float)
            else:
                reference = nan_fixture_test._matrix(expected[output])
            output_rows.append(
                {
                    "dataset": "deterministic_nan",
                    "case": label,
                    "output": f"nipals_{output}",
                    "max_abs_diff": _max_abs_diff(reference, decomposition[output]),
                }
            )
        sign_rows.append(
            {
                "dataset": "deterministic_nan",
                "case": label,
                "X_sign_flip_components": "",
                "Y_sign_flip_components": "",
                "X_sign_flip_count": 0,
                "Y_sign_flip_count": 0,
            }
        )

    nipals_missing = nan_fixture_test._matrix(nipals_reference["X_missing"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imputed_n2 = nan_fixture_test.impute_nipals(nipals_missing, ncomp=2)
        imputed_n4 = nan_fixture_test.impute_nipals(nipals_missing, ncomp=4)
    for label, actual, reference_key in (
        ("impute_nipals_ncomp2", imputed_n2, "imputed_n2"),
        ("impute_nipals_ncomp4", imputed_n4, "imputed_n4"),
    ):
        output_rows.append(
            {
                "dataset": "deterministic_nan",
                "case": label,
                "output": "imputed_matrix",
                "max_abs_diff": _max_abs_diff(
                    nan_fixture_test._matrix(nipals_reference[reference_key]), actual
                ),
            }
        )
        sign_rows.append(
            {
                "dataset": "deterministic_nan",
                "case": label,
                "X_sign_flip_components": "",
                "Y_sign_flip_components": "",
                "X_sign_flip_count": 0,
                "Y_sign_flip_count": 0,
            }
        )

    return pd.DataFrame(output_rows), pd.DataFrame(sign_rows)


def load_full_dataset_dimensions() -> pd.DataFrame:
    """Load complete mixOmics datasets in R and return their matrix sizes."""
    import subprocess
    import tempfile

    code = r'''
    suppressPackageStartupMessages(library(mixOmics))
    data(linnerud)
    data(nutrimouse)
    data(srbct)
    data(diverse.16S)
    cat(sprintf("linnerud_X,%d,%d\n", nrow(linnerud$exercise), ncol(linnerud$exercise)))
    cat(sprintf("linnerud_Y,%d,%d\n", nrow(linnerud$physiological), ncol(linnerud$physiological)))
    cat(sprintf("nutrimouse_gene,%d,%d\n", nrow(nutrimouse$gene), ncol(nutrimouse$gene)))
    cat(sprintf("srbct_gene,%d,%d\n", nrow(srbct$gene), ncol(srbct$gene)))
    cat(sprintf("diverse16S_TSS,%d,%d\n", nrow(diverse.16S$data.TSS), ncol(diverse.16S$data.TSS)))
    '''
    with tempfile.TemporaryDirectory(prefix="pls_dimensions_") as temporary:
        script = Path(temporary) / "dimensions.R"
        script.write_text(code, encoding="utf-8", newline="\n")
        process = subprocess.run(
            ["Rscript", "--vanilla", str(script)],
            capture_output=True,
            text=True,
            check=True,
        )
    rows = []
    for line in process.stdout.splitlines():
        name, rows_count, columns_count = line.strip().split(",")
        rows.append(
            {"matrix": name, "samples": int(rows_count), "features": int(columns_count)}
        )
    return pd.DataFrame(rows)


def save_results(
    output_metrics: pd.DataFrame,
    sign_metrics: pd.DataFrame,
    out_dir: Path,
    make_plots: bool = True,
) -> list[Path]:
    """Save comparison tables, configuration, and diagnostic plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    output_metrics.to_csv(out_dir / "pls_comparison.csv", index=False)
    sign_metrics.to_csv(out_dir / "pls_sign_flips.csv", index=False)
    config = {
        "tolerance": {"atol": ATOL, "rtol": 0},
        "r_reference": fixture_test.FIXTURE["meta"],
        "cases": [list(case) for case in fixture_test.CASES],
        "expected_sign_flips": {
            f"{dataset}:{key}": flips
            for (dataset, key), flips in fixture_test.expected_sign_flips.items()
        },
        "nan_expected_sign_flips": {
            key: flips
            for key, flips in nan_fixture_test.EXPECTED_SIGN_FLIPS.items()
        },
        "python": sys.version,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8", newline="\n"
    )
    if not make_plots:
        return []

    plot_paths = []
    _save_error_heatmap(output_metrics, out_dir / "pls_max_abs_differences.png")
    plot_paths.append(out_dir / "pls_max_abs_differences.png")
    _save_sign_plot(sign_metrics, out_dir / "pls_sign_flip_columns.png")
    plot_paths.append(out_dir / "pls_sign_flip_columns.png")
    return plot_paths


def _save_error_heatmap(metrics: pd.DataFrame, path: Path) -> None:
    pivot = metrics.pivot_table(
        index=["dataset", "case"], columns="output", values="max_abs_diff"
    )
    values = np.maximum(pivot.to_numpy(dtype=float), 1e-18)
    fig, ax = plt.subplots(figsize=(max(12, 0.65 * len(pivot.columns)), 9))
    image = ax.imshow(np.log10(values), aspect="auto", cmap="magma")
    ax.set_xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    ax.set_yticks(
        np.arange(len(pivot.index)),
        [f"{dataset}/{case}" for dataset, case in pivot.index],
    )
    ax.set_title("PLS-family maximum absolute differences (log10 scale)")
    ax.set_xlabel("Output")
    ax.set_ylabel("Fixture case")
    fig.colorbar(image, ax=ax, label="log10(max |R - Python|)")
    ax.axvline(-0.5, color="white", lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_sign_plot(metrics: pd.DataFrame, path: Path) -> None:
    labels = metrics["dataset"] + "/" + metrics["case"]
    positions = np.arange(len(metrics))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(12, 0.5 * len(metrics)), 5))
    ax.bar(
        positions - width / 2,
        metrics["X_sign_flip_count"],
        width,
        label="X variates",
    )
    ax.bar(
        positions + width / 2,
        metrics["Y_sign_flip_count"],
        width,
        label="Y variates",
    )
    ax.set_xticks(positions, labels, rotation=70, ha="right")
    ax.set_ylabel("Number of sign-flipped components")
    ax.set_title("Measured column-wise sign differences before alignment")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_comparison(out_dir: Path, make_plots: bool = True) -> dict:
    """Run the fixture comparison and write its result artifacts."""
    output_metrics, sign_metrics = compare_fixtures()
    nan_output_metrics, nan_sign_metrics = compare_nan_fixtures()
    plot_paths = save_results(output_metrics, sign_metrics, out_dir, make_plots)
    out_dir = Path(out_dir)
    nan_output_metrics.to_csv(out_dir / "pls_nan_comparison.csv", index=False)
    nan_sign_metrics.to_csv(out_dir / "pls_nan_sign_flips.csv", index=False)
    if make_plots:
        _save_error_heatmap(
            nan_output_metrics, out_dir / "pls_nan_max_abs_differences.png"
        )
        _save_sign_plot(
            nan_sign_metrics, out_dir / "pls_nan_sign_flip_columns.png"
        )
        plot_paths.extend(
            [
                out_dir / "pls_nan_max_abs_differences.png",
                out_dir / "pls_nan_sign_flip_columns.png",
            ]
        )
    return {
        "output_metrics": output_metrics,
        "sign_metrics": sign_metrics,
        "nan_output_metrics": nan_output_metrics,
        "nan_sign_metrics": nan_sign_metrics,
        "full_dataset_dimensions": load_full_dataset_dimensions(),
        "plot_paths": plot_paths,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "pls_r_vs_python"),
        help="Output directory.",
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv=None) -> int:
    """Run the comparison command-line entry point."""
    args = build_parser().parse_args(argv)
    result = run_comparison(Path(args.output_dir), make_plots=not args.no_plots)
    print("Maximum differences:")
    print(
        result["output_metrics"]
        .groupby("output")["max_abs_diff"]
        .max()
        .sort_values(ascending=False)
        .to_string()
    )
    print("\nMeasured sign flips:")
    print(result["sign_metrics"].to_string(index=False))
    print("\nNaN comparison maximum differences:")
    print(
        result["nan_output_metrics"]
        .groupby("output")["max_abs_diff"]
        .max()
        .sort_values(ascending=False)
        .to_string()
    )
    print("\nNaN sign flips:")
    print(result["nan_sign_metrics"].to_string(index=False))
    print("\nFull R dataset dimensions:")
    print(result["full_dataset_dimensions"].to_string(index=False))
    print("\nSaved to:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
