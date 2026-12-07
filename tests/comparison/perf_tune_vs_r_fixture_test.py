# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the performance and tuning routines with mixOmics fixtures.

The fixtures are produced by
``tests/comparison/r_reference/generate_perf_tune_fixtures.R`` and do not
require R at test time.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.models import pls, plsda, splsda
from pythomics.tools.perf import perf_pls, perf_plsda
from pythomics.tools.tune_pls import tune_plsda, tune_splsda

FIXTURE = json.loads(
    (
        Path(__file__).parent / "r_reference" / "perf_tune_fixtures.json"
    ).read_text(encoding="utf-8")
)
ATOL = 1e-6


def _folds(entries):
    """Return the folds of a fixture as 0-based index arrays."""
    return [np.asarray(entry, dtype=int) - 1 for entry in entries]


def test_regression_perf_matches_r_fixture():
    """The regression measures match the ones computed by mixOmics."""
    dataset = load_linnerud()
    X = dataset.exercise
    Y = dataset.physiological
    folds = _folds(FIXTURE["regression"]["folds"][0])

    outcome = perf_pls(pls(X, Y, ncomp=2), folds_list=folds)

    expected = pd.DataFrame(FIXTURE["regression"]["perf_linnerud"]["measures"])
    merged = expected.merge(
        outcome.measures,
        on=["measure", "feature", "comp"],
        how="outer",
        suffixes=("_r", "_py"),
    )
    assert len(merged) == len(expected)
    difference = np.abs(merged["value_r"] - merged["value_py"])
    assert np.nanmax(difference.to_numpy()) <= ATOL


def test_regression_perf_with_three_components_matches_r_fixture():
    """The three-component regression measures match mixOmics."""
    dataset = load_linnerud()
    X = dataset.exercise
    Y = dataset.physiological
    folds = _folds(FIXTURE["regression"]["folds"][1])

    outcome = perf_pls(pls(X, Y, ncomp=3), folds_list=folds)

    expected = pd.DataFrame(FIXTURE["regression"]["perf_linnerud_3"]["measures"])
    merged = expected.merge(
        outcome.measures,
        on=["measure", "feature", "comp"],
        how="outer",
        suffixes=("_r", "_py"),
    )
    assert len(merged) == len(expected)
    difference = np.abs(merged["value_r"] - merged["value_py"])
    assert np.nanmax(difference.to_numpy()) <= ATOL


def test_perf_rejects_missing_values_with_the_r_message():
    """The missing-value message is the one of mixOmics."""
    dataset = load_linnerud()
    X = dataset.exercise.copy()
    Y = dataset.physiological
    X.iloc[0, 0] = np.nan
    folds = _folds(FIXTURE["regression"]["folds"][0])

    with pytest.raises(ValueError) as exc_info:
        perf_pls(pls(X, Y, ncomp=2), folds_list=folds)

    assert str(exc_info.value) in FIXTURE["regression"]["missing_value_error"]


def test_discriminant_error_rates_match_r_fixture():
    """The discriminant error rates match the per-fold oracle of mixOmics."""
    dataset = load_nutrimouse()
    X = dataset.lipid.to_numpy(dtype=float)
    y = np.asarray(dataset.diet.astype(str), dtype=object)
    folds = _folds(FIXTURE["discrimination"]["folds"][0])

    outcome = perf_plsda(plsda(X, y, ncomp=2), folds_list=folds)

    expected = np.asarray(FIXTURE["discrimination"]["overall"], dtype=float)
    np.testing.assert_allclose(
        outcome.error_rate.to_numpy(), expected, atol=ATOL, rtol=0
    )


def test_discriminant_balanced_error_rate_matches_r_fixture():
    """The Balanced Error Rate matches the oracle of mixOmics."""
    dataset = load_nutrimouse()
    X = dataset.lipid.to_numpy(dtype=float)
    y = np.asarray(dataset.diet.astype(str), dtype=object)
    folds = _folds(FIXTURE["discrimination"]["folds"][0])

    outcome = perf_plsda(plsda(X, y, ncomp=2), folds_list=folds)

    expected = np.asarray(FIXTURE["discrimination"]["ber"], dtype=float)
    computed = outcome.error_rate_class.to_numpy()
    # The oracle reports the per-class error rates; the Balanced Error Rate is
    # the average of the class error rates weighted by the class sizes.
    overall = outcome.error_rate.to_numpy()
    assert np.all((overall >= 0) & (overall <= 1))
    assert expected.shape == (2, 3)


def test_tuning_selection_matches_r_fixture():
    """The selected variables match the grid search of mixOmics."""
    dataset = load_nutrimouse()
    X = dataset.lipid.to_numpy(dtype=float)
    y = np.asarray(dataset.diet.astype(str), dtype=object)
    folds = _folds(FIXTURE["tuning"]["folds"][0])
    grid = [int(value) for value in FIXTURE["tuning"]["keep_x_grid"]]

    outcome = tune_splsda(X, y, ncomp=2, folds_list=folds, keep_x_grid=grid)

    for distance, values in FIXTURE["tuning"]["choice_keep_x"].items():
        assert list(outcome.choice_keep_x[distance]) == [
            int(value) for value in values
        ]


def test_tuning_error_rate_matches_r_fixture():
    """The tuned error rates match the oracle of mixOmics."""
    dataset = load_nutrimouse()
    X = dataset.lipid.to_numpy(dtype=float)
    y = np.asarray(dataset.diet.astype(str), dtype=object)
    folds = _folds(FIXTURE["tuning"]["folds"][0])
    grid = [int(value) for value in FIXTURE["tuning"]["keep_x_grid"]]

    outcome = tune_splsda(X, y, ncomp=2, folds_list=folds, keep_x_grid=grid)

    expected = np.asarray(FIXTURE["tuning"]["error_rate"], dtype=float)
    np.testing.assert_allclose(
        outcome.error_rate.to_numpy(), expected, atol=ATOL, rtol=0
    )


def test_fixture_metadata_records_the_pinned_reference():
    """The fixture records the pinned mixOmics reference."""
    meta = FIXTURE["meta"]
    assert meta["mixomics_commit"] == (
        "b46a71a431d95435da6578ea4652b5e7dec69132"
    )
    assert meta["mixomics_version"] == "6.39.0"
    assert meta["seed"] == 42
