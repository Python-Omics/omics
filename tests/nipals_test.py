# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for NIPALS decomposition and missing-value imputation."""

import logging

import numpy as np
import pytest

from pythomics.tools import impute_nipals, nipals


@pytest.fixture
def nipals_matrix():
    return np.array(
        [
            [2, 4, 1, 8],
            [3, 5, 6, 9],
            [7, 10, 4, 3],
            [8, 2, 6, 5],
            [1, 7, 9, 4],
        ],
        dtype=float,
    )


def test_nipals_is_deterministic_with_and_without_nan(nipals_matrix):
    with_nan = nipals_matrix.copy()
    with_nan[1, 2] = np.nan
    for data in (nipals_matrix, with_nan):
        first = nipals(data, ncomp=2)
        second = nipals(data, ncomp=2)
        for key in ("eig", "t", "p"):
            np.testing.assert_array_equal(first[key], second[key])
        assert all(np.isfinite(first[key]).all() for key in ("eig", "t", "p"))


@pytest.mark.parametrize("axis", [0, 1])
def test_nipals_rejects_entirely_missing_rows_or_columns(nipals_matrix, axis):
    values = nipals_matrix.copy()
    if axis == 0:
        values[0, :] = np.nan
    else:
        values[:, 0] = np.nan
    with pytest.raises(
        ValueError,
        match="some rows or columns are entirely missing. Remove those before running pca.",
    ):
        nipals(values, ncomp=2)


def test_nipals_rejects_ncomp_above_smallest_dimension(nipals_matrix):
    with pytest.raises(
        ValueError,
        match="'ncomp' must be a positive integer smaller than or equal to the smallest dimenion in X: 4",
    ):
        nipals(nipals_matrix, ncomp=5)


def test_impute_nipals_logs_and_returns_unchanged_data_without_nan(
    nipals_matrix, caplog
):
    with caplog.at_level(logging.INFO, logger="pythomics.tools.pca"):
        imputed = impute_nipals(nipals_matrix, ncomp=2)
    np.testing.assert_array_equal(imputed, nipals_matrix)
    assert "no missing values in 'X' to impute" in caplog.text


def test_impute_nipals_warns_on_low_ncomp_and_fills_missing_value(nipals_matrix):
    values = nipals_matrix.copy()
    values[1, 2] = np.nan
    with pytest.warns(UserWarning, match="consider high 'ncomp'"):
        imputed = impute_nipals(values, ncomp=2)
    assert not np.isnan(imputed).any()
    np.testing.assert_allclose(imputed[1, 2], 5.001201817206512, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(imputed[~np.isnan(values)], values[~np.isnan(values)])
