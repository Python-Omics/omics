# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for the PCA implementation.

Run with: ``python -m pytest tests/pca_test.py``
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from pythomics.tools import NipalsPCA, pca


def _data(n_samples=20, n_features=4, seed=42):
    """Return a reproducible centered dataset."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n_samples, n_features))
    values += np.linspace(-2, 2, n_features)
    return values


def test_pca_variance_matches_svd_reference():
    """The explained variance must match a pure SVD reference."""
    values = _data()
    scaled = StandardScaler().fit_transform(values)

    result = NipalsPCA(n_components=2).fit(scaled)

    _, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    scores = singular[:2] ** 2 / (scaled.shape[0] - 1)
    total = np.sum(np.var(scaled, ddof=1, axis=0))
    np.testing.assert_allclose(
        result.explained_variance_, scores, rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        result.explained_variance_ratio_,
        scores / total,
        rtol=1e-6,
        atol=1e-8,
    )


def test_pca_variance_matches_sklearn():
    """Cross-check the explained variance against scikit-learn."""
    values = _data(n_samples=30, n_features=6, seed=0)
    scaled = StandardScaler().fit_transform(values)

    ours = NipalsPCA(n_components=3).fit(scaled)
    theirs = PCA(n_components=3).fit(scaled)

    np.testing.assert_allclose(
        ours.explained_variance_, theirs.explained_variance_, rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        ours.explained_variance_ratio_,
        theirs.explained_variance_ratio_,
        rtol=1e-6,
        atol=1e-8,
    )


def test_loadings_are_orthonormal_for_complete_data():
    """The loadings of a complete-data PCA form an orthonormal basis."""
    values = _data(n_samples=25, n_features=6)
    result = pca(values, ncomp=4)

    loadings = np.asarray(result.loadings["X"], dtype=float)
    np.testing.assert_allclose(
        loadings.T @ loadings, np.eye(4), atol=1e-10, rtol=0
    )


def test_variates_reconstruct_the_centered_data():
    """The variates rebuild the centered data through the loadings."""
    values = _data(n_samples=25, n_features=5)
    result = pca(values, ncomp=5)

    loadings = np.asarray(result.loadings["X"], dtype=float)
    variates = np.asarray(result.variates["X"], dtype=float)
    np.testing.assert_allclose(
        variates @ loadings.T, result.X, atol=1e-10, rtol=0
    )


def test_centered_columns_have_zero_mean_and_unit_variance():
    """Scaling centers and standardizes every column."""
    values = _data(n_samples=30, n_features=5)
    result = pca(values, ncomp=2, scale=True)

    np.testing.assert_allclose(result.X.mean(axis=0), 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        result.X.std(axis=0, ddof=1), 1.0, atol=1e-12, rtol=0
    )


def test_center_false_keeps_the_original_values():
    """Without centering the processed matrix equals the input."""
    values = _data(n_samples=18, n_features=4)
    result = pca(values, ncomp=2, center=False)

    np.testing.assert_allclose(result.X, values, atol=1e-12, rtol=0)
    assert result.center is False


def test_vector_center_and_scale_are_applied():
    """Explicit centering and scaling vectors are honoured."""
    values = _data(n_samples=20, n_features=4)
    center = np.array([1.0, 2.0, 3.0, 4.0])
    scale = np.array([2.0, 2.0, 2.0, 2.0])

    result = pca(values, ncomp=2, center=center, scale=scale)

    np.testing.assert_allclose(result.center, center, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.scale, scale, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        result.X, (values - center) / scale, atol=1e-12, rtol=0
    )


def test_ncomp_none_uses_the_smallest_dimension():
    """``ncomp=None`` selects ``min(n_samples, n_features)``."""
    values = _data(n_samples=12, n_features=5)
    result = pca(values, ncomp=None)

    assert result.ncomp == 5
    assert result.sdev.shape == (5,)


def test_clr_transformation_shifts_compositional_data():
    """The CLR branch centres the log-ratio coordinates."""
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    result = pca(values, ncomp=2, logratio="CLR")

    assert result.X.shape == (3, 3)
    np.testing.assert_allclose(
        result.X.mean(axis=0), 0.0, atol=1e-12, rtol=0
    )


def test_ilr_transformation_reduces_the_dimension():
    """The ILR branch removes one coordinate."""
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    result = pca(values, ncomp=2, logratio="ILR")

    assert result.X.shape == (3, 2)
    assert result.loadings["X"].shape == (3, 2)


def test_multilevel_removes_the_between_variation():
    """The multilevel branch subtracts the subject means."""
    values = np.array(
        [
            [1.0, 1.0],
            [3.0, 3.0],
            [5.0, 5.0],
            [10.0, 10.0],
        ]
    )
    design = np.array([1, 1, 2, 2])
    result = pca(values, ncomp=1, multilevel=design)

    np.testing.assert_allclose(
        np.asarray(result.Xw, dtype=float),
        np.array([[-1.0, -1.0], [1.0, 1.0], [-2.5, -2.5], [2.5, 2.5]]),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(
        result.design["multilevel"].to_numpy(), np.array([1, 1, 2, 2])
    )


def test_nipals_branch_handles_missing_values():
    """Missing values activate the NIPALS algorithm and stay finite."""
    values = _data(n_samples=20, n_features=5)
    values[0, 0] = np.nan
    values[3, 2] = np.nan

    result = pca(values, ncomp=3)

    assert np.isfinite(np.asarray(result.sdev, dtype=float)).all()
    assert np.isfinite(np.asarray(result.variates["X"], dtype=float)).all()
    assert np.isfinite(np.asarray(result.loadings["X"], dtype=float)).all()
    assert np.isnan(result.X[0, 0])


def test_nan_scaling_uses_the_observed_values_of_each_column():
    """The scale factor ignores the missing values of its own column."""
    values = np.array(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, np.nan],
            [5.0, 50.0],
        ]
    )
    result = pca(values, ncomp=2, scale=True)

    expected = np.std(np.array([10.0, 20.0, 30.0, 50.0]), ddof=1)
    assert result.scale[1] == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(
        result.X[3, 1], np.nan, atol=1e-12, rtol=0
    )


def test_dataframe_names_are_preserved():
    """DataFrame inputs keep their row and column names."""
    frame = pd.DataFrame(
        _data(n_samples=15, n_features=3),
        index=[f"s{index}" for index in range(15)],
        columns=["a", "b", "c"],
    )
    result = pca(frame, ncomp=2)

    assert result.names["X"] == ["a", "b", "c"]
    assert result.names["sample"] == [f"s{index}" for index in range(15)]
    assert list(result.loadings["X"].index) == ["a", "b", "c"]


def test_plain_arrays_get_generated_names():
    """Array inputs receive the mixOmics ``V`` names and row numbers."""
    result = pca(_data(n_samples=10, n_features=3), ncomp=2)

    assert result.names["X"] == ["V1", "V2", "V3"]
    assert result.names["sample"] == [str(index) for index in range(1, 11)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"ncomp": -1}, "invalid value for 'ncomp'."),
        ({"ncomp": 99}, "use smaller 'ncomp'"),
        ({"max_iter": 0}, "invalid value for 'max.iter'."),
        ({"tol": -1}, "invalid value for 'tol'."),
        (
            {"center": "a"},
            "'center' should be either a logical value or a numeric vector of "
            "length equal to the number of columns of 'X'.",
        ),
        (
            {"center": [1.0, 2.0]},
            "'center' should be either a logical value or a numeric vector of "
            "length equal to the number of columns of 'X'.",
        ),
        (
            {"scale": "a"},
            "'scale' should be either a logical value or a numeric vector of "
            "length equal to the number of columns of 'X'.",
        ),
        (
            {"logratio": "bad"},
            "'arg' should be one of \"none\", \"CLR\", \"ILR\"",
        ),
    ),
)
def test_validation_errors_use_the_mixomics_messages(kwargs, message):
    """Invalid arguments raise the mixOmics error messages."""
    with pytest.raises(ValueError) as exc_info:
        pca(_data(), **kwargs)
    assert str(exc_info.value) == message


def test_negative_values_are_rejected_for_log_ratio():
    """Negative values cannot be log-transformed."""
    with pytest.raises(ValueError) as exc_info:
        pca(_data() - 100, logratio="CLR")
    assert str(exc_info.value) == (
        "'X' contains negative values, you can not log-transform your data"
    )


def test_constant_columns_are_rejected_when_scaling():
    """A constant column stops the fit before scaling."""
    values = _data()
    values[:, 1] = 3.0
    with pytest.raises(ValueError) as exc_info:
        pca(values, scale=True)
    assert str(exc_info.value) == (
        "columns with zero variance in 'X': 2. Remove these columns before "
        "scaling.\n"
    )


def test_multilevel_shape_errors_use_the_mixomics_messages():
    """The multilevel design must match the number of rows and have one column."""
    values = _data()
    with pytest.raises(ValueError) as exc_info:
        pca(values, multilevel=[1, 2])
    assert str(exc_info.value) == "unequal number of rows in 'X' and 'multilevel'."

    with pytest.raises(ValueError) as exc_info:
        pca(values, multilevel=np.ones((values.shape[0], 2), dtype=int))
    assert str(exc_info.value) == (
        "'multilevel' should have a single column for the repeated measurements."
    )


def test_nipals_rejects_entirely_missing_rows_or_columns():
    """NIPALS refuses rows or columns without any observation."""
    values = _data()
    values[0, :] = np.nan
    with pytest.raises(ValueError) as exc_info:
        NipalsPCA(n_components=2).fit(values)
    assert "entirely missing" in str(exc_info.value)
