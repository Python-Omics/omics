# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for PLS helper functions."""

import numpy as np
import pandas as pd
import pytest

from pythomics.models import (
    ClassIndicator,
    logratio_transfo,
    map_classes,
    near_zero_var,
    unmap,
)


def test_unmap_preserves_metadata():
    classification = pd.Series(
        ["b", "a", "b"], index=["s1", "s2", "s3"], name="diet"
    )
    indicator = unmap(classification)
    assert isinstance(indicator, ClassIndicator)
    np.testing.assert_array_equal(
        indicator, [[0, 1], [1, 0], [0, 1]]
    )
    assert indicator.levels == ["a", "b"]
    assert indicator.sample_names == ["s1", "s2", "s3"]


def test_unmap_respects_categorical_level_order():
    classification = pd.Series(
        pd.Categorical(
            ["b", "a", "b"],
            categories=["b", "a"],
            ordered=True,
        )
    )
    indicator = unmap(classification)
    np.testing.assert_array_equal(
        indicator, [[1, 0], [0, 1], [1, 0]]
    )
    assert indicator.levels == ["b", "a"]


def test_unmap_moves_noise_to_last_column():
    indicator = unmap(
        np.array(["noise", "a", "b"]),
        groups=["a", "b", "noise"],
        noise="noise",
    )
    np.testing.assert_array_equal(
        indicator, [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    )


def test_unmap_rejects_incompatible_groups():
    with pytest.raises(ValueError, match="groups incompatible"):
        unmap(np.array(["a", "b"]), groups=["a"])


def test_map_classes_returns_first_maximum():
    values = np.array([[0.0, 1.0], [2.0, 2.0], [3.0, 1.0]])
    np.testing.assert_array_equal(map_classes(values), [2, 1, 1])


def test_near_zero_var_flags_constant_and_rare_values():
    values = np.ones((100, 4))
    values[:, 1] = 2.0
    values[0, 1] = 1.0
    values[:, 2] = np.repeat(np.arange(50), 2)
    values[:, 3] = np.repeat(np.arange(20), 5)

    result = near_zero_var(values)
    np.testing.assert_array_equal(result.position, [0, 1])
    np.testing.assert_array_equal(result.nzv, [True, True, False, False])
    np.testing.assert_allclose(result.freq_ratio, [0.0, 99.0, 1.0, 1.0])
    np.testing.assert_allclose(
        result.percent_unique, [1.0, 2.0, 50.0, 20.0]
    )
    np.testing.assert_allclose(
        result.metrics["freqRatio"].to_numpy(), [0.0, 99.0]
    )
    np.testing.assert_allclose(
        result.metrics["percentUnique"].to_numpy(), [1.0, 2.0]
    )


def test_near_zero_var_handles_equal_frequencies():
    values = np.repeat(np.arange(25), 4).reshape(100, 1)
    result = near_zero_var(values)
    assert result.position.size == 0
    np.testing.assert_allclose(result.freq_ratio, [1.0])


def test_logratio_none_returns_copy():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    transformed = logratio_transfo(values, logratio="none")
    np.testing.assert_array_equal(transformed, values)
    assert transformed is not values


def test_logratio_clr_rows_sum_to_zero():
    values = np.array([[1.0, 2.0, 4.0], [3.0, 3.0, 9.0]])
    transformed = logratio_transfo(values, logratio="CLR")
    np.testing.assert_allclose(transformed.sum(axis=1), 0.0, atol=1e-12)


def test_logratio_clr_uses_offset_for_zeros():
    values = np.array([[0.0, 1.0, 3.0]])
    transformed = logratio_transfo(values, logratio="CLR", offset=0.5)
    shifted = values + 0.5
    expected = np.log(shifted / np.exp(np.mean(np.log(shifted), axis=1,
                                               keepdims=True)))
    np.testing.assert_allclose(transformed, expected, atol=1e-12, rtol=0)


def test_logratio_clr_single_column_returns_zeros():
    transformed = logratio_transfo(
        np.array([[1.0], [2.0]]), logratio="CLR"
    )
    np.testing.assert_array_equal(transformed, np.zeros((2, 1)))


def test_logratio_clr_rejects_negative_values():
    with pytest.raises(ValueError, match="non-negative"):
        logratio_transfo(np.array([[1.0, -1.0]]), logratio="CLR")


def test_logratio_clr_rejects_zero_without_offset():
    with pytest.raises(ValueError, match="pseudo counts"):
        logratio_transfo(np.array([[0.0, 1.0]]), logratio="CLR")


def test_logratio_rejects_ilr():
    with pytest.raises(ValueError, match="none or CLR"):
        logratio_transfo(np.array([[1.0, 2.0]]), logratio="ILR")
