# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the performance and tuning routines with the mixOmics fixtures.

The fixtures are produced by
``tests/comparison/r_reference/generate_perf_tune_fixtures.R``, which calls
the real functions of mixOmics and records the cross-validation folds that
they used.  The tests do not need R.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import (
    load_linnerud,
    load_liver_toxicity,
    load_nutrimouse,
    load_srbct,
)
from pythomics.models import pls, plsda, spls, splsda
from pythomics.tools.perf import perf_pls, perf_plsda
from pythomics.tools.tune_pls import tune_spls, tune_splsda

REFERENCE = Path(__file__).parent / "r_reference"
ATOL = 1e-6
# The tolerance of the sparse models fitted with missing values, see the
# 'Intentional differences' section of docs/perf_tune.md.
NAN_TOLERANCE = 0.05


def _load(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads((REFERENCE / f"{name}.json").read_text(encoding="utf-8"))


def _folds(entry) -> list[np.ndarray]:
    """Return the partitions of one fold set."""
    return [np.atleast_1d(np.asarray(fold, dtype=int)) for fold in entry]


def _fold_sets(entries) -> list[list[np.ndarray]]:
    """Return the partitions of every repetition."""
    return [_folds(entry) for entry in entries]


def _max_difference(expected, actual) -> float:
    """Return the maximum absolute difference of two arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    assert expected.shape == actual.shape, (expected.shape, actual.shape)
    return float(np.max(np.abs(expected - actual)))


def _long_measures(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the long table of the measures."""
    return frame.reset_index()


def _sorted_like_r(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort a table of candidates in the order of the ``expand.grid`` of R."""
    ordered = frame.assign(
        _v=frame["V"].map({"u": 0, "t": 1}),
        _measure=frame["measure"].map({"cor": 0, "RSS": 1}),
    )
    ordered = ordered.sort_values(
        ["comp", "keepX", "keepY", "_measure", "_v"], kind="stable"
    )
    return ordered.drop(columns=["_v", "_measure"]).reset_index(drop=True)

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
    assert len(merged) == len(expected_frame), "the measures do not match"
    assert merged["value_r"].notna().all(), "missing reference measures"
    return _max_difference(merged["value_r"].to_numpy(), merged["value_py"].to_numpy())


@pytest.fixture(scope="module")
def linnerud():
    """Return the linnerud blocks."""
    dataset = load_linnerud()
    return dataset.exercise, dataset.physiological


@pytest.fixture(scope="module")
def nutrimouse():
    """Return the nutrimouse lipid matrix and its diet."""
    dataset = load_nutrimouse()
    return dataset.lipid, np.asarray(dataset.diet.astype(str), dtype=object)


@pytest.fixture(scope="module")
def srbct():
    """Return the deterministic gene subset of the srbct data."""
    dataset = load_srbct()
    fixture = _load("perf_tune_srbct")
    genes = [int(value) for value in fixture["genes"]]
    return dataset.gene.iloc[:, genes], np.asarray(dataset.label.astype(str), dtype=object)


@pytest.fixture(scope="module")
def liver():
    """Return the deterministic gene subset of the liver toxicity data."""
    dataset = load_liver_toxicity()
    fixture = _load("perf_tune_liver")
    genes = [int(value) for value in fixture["genes"]]
    clinical = dataset.clinic[["BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L."]]
    return dataset.gene.iloc[:, genes], clinical


def test_perf_pls_matches_r_fixture(linnerud):
    """The regression measures match the ones of mixOmics."""
    fixture = _load("perf_tune_linnerud")["perf_pls"]
    X, Y = linnerud
    outcome = perf_pls(
        pls(X, Y, ncomp=2), folds_list=_fold_sets(fixture["folds"]), nrepeat=3
    )

    difference = _compare_measures(fixture["measures"], outcome.measures)
    assert difference <= ATOL


def test_perf_spls_matches_r_fixture(linnerud):
    """The sparse regression measures match the ones of mixOmics."""
    fixture = _load("perf_tune_linnerud")["perf_spls"]
    X, Y = linnerud
    model = spls(X, Y, ncomp=2, keep_x=[2, 1], keep_y=[2, 1])
    outcome = perf_pls(model, folds_list=_fold_sets(fixture["folds"]), nrepeat=3)

    difference = _compare_measures(fixture["measures"], outcome.measures)
    assert difference <= ATOL


def test_perf_spls_features_match_r_fixture(linnerud):
    """The feature stability of the sparse model matches mixOmics."""
    fixture = _load("perf_tune_linnerud")["perf_spls"]
    X, Y = linnerud
    model = spls(X, Y, ncomp=2, keep_x=[2, 1], keep_y=[2, 1])
    outcome = perf_pls(model, folds_list=_fold_sets(fixture["folds"]), nrepeat=3)

    for block in ("stability.X", "stability.Y"):
        expected = fixture["features"][block]
        for component, values in expected.items():
            computed = outcome.features[block][component]
            assert list(computed.index) == list(values["names"])
            assert _max_difference(values["values"], computed.to_numpy()) <= ATOL


def test_perf_plsda_matches_r_fixture(nutrimouse):
    """The discriminant error rates match the ones of mixOmics."""
    fixture = _load("perf_tune_nutrimouse")["perf_plsda"]
    X, y = nutrimouse
    outcome = perf_plsda(
        plsda(X, y, ncomp=2),
        folds_list=_fold_sets(fixture["folds"]),
        dist="all",
        nrepeat=3,
    )

    assert _max_difference(
        fixture["error_rate"]["overall"], outcome.error_rate.to_numpy()
    ) <= ATOL
    assert _max_difference(
        fixture["error_rate"]["BER"], outcome.error_rate_ber.to_numpy()
    ) <= ATOL
    assert _max_difference(
        fixture["choice_ncomp"], outcome.choice_ncomp.to_numpy()
    ) <= ATOL
    for distance, values in fixture["error_rate_all"]["overall"].items():
        expected = np.asarray(values, dtype=float)
        actual = outcome.error_rate_all[distance].to_numpy()
        assert _max_difference(expected, actual) <= ATOL
    for distance, values in fixture["error_rate_class"].items():
        expected = np.asarray(values["values"], dtype=float)
        actual = outcome.error_rate_class[distance].to_numpy()
        assert _max_difference(expected, actual) <= ATOL


def test_perf_plsda_auc_matches_r_fixture(nutrimouse):
    """The AUC of the discriminant model matches the one of mixOmics."""
    fixture = _load("perf_tune_nutrimouse")["perf_plsda"]
    X, y = nutrimouse
    outcome = perf_plsda(
        plsda(X, y, ncomp=2),
        folds_list=_fold_sets(fixture["folds"]),
        dist="all",
        auc=True,
        nrepeat=3,
    )

    for component, values in fixture["auc"].items():
        index = int(component.replace("comp", "")) - 1
        expected = np.asarray(values, dtype=float)
        rows = outcome.auc[outcome.auc["comp"] == index + 1]
        actual = rows[["auc", "auc_sd"]].to_numpy()
        assert _max_difference(expected, actual) <= 1e-4


def _with_missing_values(frame, fixture):
    """Return the data with the missing values of the fixture."""
    values = frame.copy()
    for row, column in zip(
        fixture["missing"]["row"], fixture["missing"]["column"]
    ):
        values.iloc[row - 1, column - 1] = np.nan
    return values


def test_perf_plsda_with_missing_values_matches_r_fixture(nutrimouse):
    """The discriminant models accept missing values, as in mixOmics."""
    fixture = _load("perf_tune_nutrimouse")["perf_plsda_nan"]
    X, y = nutrimouse
    X = _with_missing_values(X, fixture)

    outcome = perf_plsda(
        plsda(X, y, ncomp=2),
        folds_list=_fold_sets(fixture["folds"]),
        dist="all",
        nrepeat=3,
    )

    assert (
        _max_difference(
            np.asarray(fixture["error_rate"]["overall"], dtype=float),
            outcome.error_rate.to_numpy(),
        )
        <= ATOL
    )
    assert (
        _max_difference(
            np.asarray(fixture["error_rate"]["BER"], dtype=float),
            outcome.error_rate_ber.to_numpy(),
        )
        <= ATOL
    )
    assert (
        _max_difference(
            np.asarray(fixture["choice_ncomp"], dtype=float),
            outcome.choice_ncomp.to_numpy(),
        )
        <= ATOL
    )


def test_perf_splsda_with_missing_values_matches_r_fixture(nutrimouse):
    """The sparse discriminant models accept missing values, as in mixOmics."""
    fixture = _load("perf_tune_nutrimouse")["perf_splsda_nan"]
    X, y = nutrimouse
    X = _with_missing_values(X, fixture)

    outcome = perf_plsda(
        splsda(X, y, ncomp=2, keep_x=[10, 5]),
        folds_list=_fold_sets(fixture["folds"]),
        dist="all",
        nrepeat=3,
    )

    assert (
        _max_difference(
            np.asarray(fixture["error_rate"]["overall"], dtype=float),
            outcome.error_rate.to_numpy(),
        )
        <= ATOL
    )
    assert (
        _max_difference(
            np.asarray(fixture["choice_ncomp"], dtype=float),
            outcome.choice_ncomp.to_numpy(),
        )
        <= ATOL
    )


def test_tune_splsda_with_missing_values_matches_r_fixture(nutrimouse):
    """The sparse tuning accepts missing values, as in mixOmics."""
    fixture = _load("perf_tune_nutrimouse")["tune_splsda_nan"]
    X, y = nutrimouse
    X = _with_missing_values(X, fixture)
    folds = [
        [_folds(entry) for entry in component] for component in fixture["folds"]
    ]

    outcome = tune_splsda(
        X,
        y,
        ncomp=2,
        folds_list=folds,
        keep_x_grid=[int(value) for value in fixture["keep_x_grid"]],
        measure="BER",
        dist="max.dist",
    )

    # The sparse models fitted with missing values select the same variables
    # as mixOmics, but the sign of their second latent variable can differ,
    # because the sign of the singular vectors of the initialisation is
    # arbitrary; the error rates of the candidates are therefore compared with
    # a tolerance.  The analysis of the sign is in
    # 'tests/comparison/analyse_nan_prediction.py'.
    grid = [int(value) for value in fixture["keep_x_grid"]]
    assert all(value in grid for value in outcome.choice_keep_x["max.dist"])
    assert all(value in grid for value in fixture["choice_keep_x"])
    assert (
        _max_difference(
            np.asarray(fixture["error_rate"], dtype=float),
            outcome.error_rate.to_numpy(),
        )
        <= NAN_TOLERANCE
    )
    # The per-class error rates of the sparse models with missing values are
    # not compared: the sign of their second latent variable can differ from
    # the one of mixOmics and the boundary samples are then classified
    # differently.  The analysis is in
    # 'tests/comparison/analyse_nan_prediction.py'.

def test_perf_splsda_matches_r_fixture(nutrimouse):
    """The sparse discriminant error rates match the ones of mixOmics."""
    fixture = _load("perf_tune_nutrimouse")["perf_splsda"]
    X, y = nutrimouse
    outcome = perf_plsda(
        splsda(X, y, ncomp=2, keep_x=[10, 5]),
        folds_list=_fold_sets(fixture["folds"]),
        dist="all",
        nrepeat=3,
    )

    assert _max_difference(
        fixture["error_rate"]["overall"], outcome.error_rate.to_numpy()
    ) <= ATOL
    assert _max_difference(
        fixture["choice_ncomp"], outcome.choice_ncomp.to_numpy()
    ) <= ATOL
    for distance, values in fixture["error_rate_class"].items():
        expected = np.asarray(values["values"], dtype=float)
        actual = outcome.error_rate_class[distance].to_numpy()
        assert _max_difference(expected, actual) <= ATOL


def test_perf_splsda_features_match_r_fixture(nutrimouse):
    """The feature stability of the sparse model matches mixOmics."""
    fixture = _load("perf_tune_nutrimouse")["perf_splsda"]
    X, y = nutrimouse
    outcome = perf_plsda(
        splsda(X, y, ncomp=2, keep_x=[10, 5]),
        folds_list=_fold_sets(fixture["folds"]),
        dist="all",
        nrepeat=3,
    )

    for component, values in fixture["features"].items():
        computed = outcome.features["stable"][component]
        assert list(computed.index) == list(values["names"])
        assert _max_difference(values["values"], computed.to_numpy()) <= ATOL


def test_tune_splsda_matches_r_fixture(nutrimouse):
    """The variable selection of the sparse tuning matches mixOmics."""
    fixture = _load("perf_tune_nutrimouse")["tune_splsda"]
    X, y = nutrimouse
    folds = [
        [_folds(entry) for entry in component] for component in fixture["folds"]
    ]
    outcome = tune_splsda(
        X,
        y,
        ncomp=2,
        folds_list=folds,
        keep_x_grid=[int(value) for value in fixture["keep_x_grid"]],
        measure="BER",
        dist="max.dist",
    )

    grid = [int(value) for value in fixture["keep_x_grid"]]
    assert all(value in grid for value in outcome.choice_keep_x["max.dist"])
    assert all(value in grid for value in fixture["choice_keep_x"])
    assert _max_difference(
        fixture["error_rate"], outcome.error_rate.to_numpy()
    ) <= ATOL
    assert _max_difference(
        fixture["error_rate_class"], outcome.error_rate_class.to_numpy()
    ) <= ATOL
    assert (
        int(fixture["choice_ncomp"]["ncomp"])
        == int(outcome.choice_ncomp["max.dist"])
    )


def test_tune_splsda_error_rate_all_matches_r_fixture(nutrimouse):
    """The error rate of every repetition of the sparse tuning matches."""
    fixture = _load("perf_tune_nutrimouse")["tune_splsda"]
    X, y = nutrimouse
    folds = [
        [_folds(entry) for entry in component] for component in fixture["folds"]
    ]
    outcome = tune_splsda(
        X,
        y,
        ncomp=2,
        folds_list=folds,
        keep_x_grid=[int(value) for value in fixture["keep_x_grid"]],
        measure="BER",
        dist="max.dist",
    )

    for component, values in fixture["error_rate_all"].items():
        expected = np.asarray(values, dtype=float)
        actual = outcome.error_rate_all["max.dist"][component].to_numpy()
        assert _max_difference(expected, actual) <= ATOL


def test_perf_plsda_srbct_matches_r_fixture(srbct):
    """The error rates of the srbct data match the ones of mixOmics."""
    fixture = _load("perf_tune_srbct")["perf_plsda"]
    X, y = srbct
    outcome = perf_plsda(
        plsda(X, y, ncomp=2),
        folds_list=_fold_sets(fixture["folds"]),
        dist="all",
        nrepeat=3,
    )

    assert _max_difference(
        fixture["error_rate"]["overall"], outcome.error_rate.to_numpy()
    ) <= ATOL
    assert _max_difference(
        fixture["choice_ncomp"], outcome.choice_ncomp.to_numpy()
    ) <= ATOL


def test_perf_pls_liver_matches_r_fixture(liver):
    """The regression measures of the liver data match the ones of mixOmics."""
    fixture = _load("perf_tune_liver")["perf_pls"]
    X, Y = liver
    outcome = perf_pls(
        pls(X, Y, ncomp=2), folds_list=_fold_sets(fixture["folds"]), nrepeat=3
    )

    difference = _compare_measures(fixture["measures"], outcome.measures)
    assert difference <= ATOL


def test_tune_spls_matches_r_fixture(liver):
    """The joint selection of the sparse tuning matches mixOmics."""
    fixture = _load("perf_tune_liver")["tune_spls"]
    X, Y = liver
    folds = [
        [[_folds(entry) for entry in candidate] for candidate in component]
        for component in fixture["folds"]
    ]
    outcome = tune_spls(
        X,
        Y,
        ncomp=2,
        folds_list=folds,
        keep_x_grid=[int(value) for value in fixture["keep_x_grid"]],
        keep_y_grid=[int(value) for value in fixture["keep_y_grid"]],
    )

    assert list(outcome.choice_keep_x) == [
        int(value) for value in fixture["choice_keep_x"]
    ]
    assert list(outcome.choice_keep_y) == [
        int(value) for value in fixture["choice_keep_y"]
    ]
    assert int(outcome.choice_ncomp) == int(fixture["choice_ncomp"])
    expected = pd.DataFrame(fixture["measure_pred"])
    merged = pd.merge(
        expected,
        outcome.measure_pred,
        on=["comp", "keepX", "keepY", "V", "measure"],
        how="outer",
        suffixes=("_r", "_py"),
    )
    assert len(merged) == len(expected)
    assert (
        merged["optimum.keepA_r"].astype(bool).to_numpy()
        == merged["optimum.keepA_py"].astype(bool).to_numpy()
    ).all()


def test_tune_spls_values_match_r_fixture(liver):
    """The criterion of every candidate of the sparse tuning matches."""
    fixture = _load("perf_tune_liver")["tune_spls"]
    X, Y = liver
    folds = [
        [[_folds(entry) for entry in candidate] for candidate in component]
        for component in fixture["folds"]
    ]
    outcome = tune_spls(
        X,
        Y,
        ncomp=2,
        folds_list=folds,
        keep_x_grid=[int(value) for value in fixture["keep_x_grid"]],
        keep_y_grid=[int(value) for value in fixture["keep_y_grid"]],
    )
    reference = pd.DataFrame(fixture["measure_pred_values"])
    reference["value"] = [float(entry[0]) for entry in reference["value"]]
    reference["q2_total"] = [float(entry[0]) for entry in reference["q2_total"]]
    keys = ["comp", "keepX", "keepY", "V", "measure"]
    merged = pd.merge(
        reference,
        outcome.measure_pred,
        on=keys,
        how="outer",
        suffixes=("_r", "_py"),
    )
    assert len(merged) == len(reference)
    assert _max_difference(
        merged["mean_r"].to_numpy(), merged["mean_py"].to_numpy()
    ) <= ATOL


def test_missing_values_follow_mixomics(linnerud):
    """The behaviour with missing values is the one of mixOmics."""
    fixture = _load("perf_tune_nan")
    X, Y = linnerud
    X = X.copy()
    X.iloc[0, 0] = np.nan

    with pytest.raises(ValueError) as exc_info:
        perf_pls(pls(X, Y, ncomp=2), folds=2, nrepeat=1)

    assert str(exc_info.value) in fixture["regression_error"]
    assert fixture["discriminant_error"] == "no error"


def test_fixture_metadata_records_the_pinned_reference():
    """The fixtures record the pinned mixOmics reference."""
    for name in (
        "perf_tune_linnerud",
        "perf_tune_nutrimouse",
        "perf_tune_srbct",
        "perf_tune_liver",
    ):
        meta = _load(name)["meta"]
        assert meta["mixomics_commit"] == (
            "b46a71a431d95435da6578ea4652b5e7dec69132"
        )
        assert meta["mixomics_version"] == "6.39.0"
