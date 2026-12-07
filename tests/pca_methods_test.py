# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for the PCA result methods and the estimator wrapper."""

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud
from pythomics.tools import NipalsPCA, pca


@pytest.fixture(scope="module")
def result():
    """Return a PCA fit of the linnerud exercise matrix."""
    return pca(load_linnerud().exercise, ncomp=3)


def test_print_reports_eigenvalues_and_explained_variance(result, capsys):
    """The report mentions the eigenvalues and the explained variance."""
    text = result.print()

    assert capsys.readouterr().out.strip() == text.strip()
    assert "Eigenvalues for the first 3 principal components" in text
    assert "Proportion of  explained variance" in text
    assert "Cumulative proportion of  explained variance" in text
    assert "loading vectors: see object$rotation" in text
    assert "plotIndiv, plot, plotVar, selectVar, biplot" in text
    assert str(result) == text


def test_select_var_orders_by_absolute_loading(result):
    """Selected variables are ordered by decreasing absolute loading."""
    selected = result.select_var(comp=1)

    assert set(selected) == {"name", "value", "comp"}
    assert selected["comp"] == 1
    values = selected["value"]["value.var"].to_numpy()
    assert np.all(np.diff(np.abs(values)) <= 0)
    assert set(selected["name"]).issubset(set(result.loadings["X"].index))


def test_select_var_accepts_the_x_block(result):
    """Requesting the X block nests the selection."""
    selected = result.select_var(comp=1, block="X")

    assert set(selected) == {"X", "comp"}
    assert set(selected["X"]) == {"name", "value"}


def test_select_var_alias_matches(result):
    """``selectVar`` is an alias of ``select_var``."""
    pd.testing.assert_frame_equal(
        result.selectVar(comp=2)["value"], result.select_var(comp=2)["value"]
    )


def test_select_var_rejects_invalid_component(result):
    """A component beyond the fitted range is rejected."""
    with pytest.raises(ValueError) as exc_info:
        result.select_var(comp=9)
    assert str(exc_info.value) == (
        "'comp' is greater than the number of components in the fitted model"
    )


def test_select_var_rejects_unknown_block(result):
    """An unknown block name is rejected."""
    with pytest.raises(ValueError) as exc_info:
        result.select_var(comp=1, block="Z")
    assert str(exc_info.value) == "No entry of 'block'  match object$names$blocks"


def test_plot_draws_a_scree_plot(result):
    """The scree plot returns a matplotlib figure and axes."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = result.plot()

    assert figure is not None
    assert axes.get_xlabel() == "Principal Components"
    assert axes.get_ylabel() == "Explained Variance"
    plt.close(figure)


def test_plot_supports_a_line_type(result):
    """The line variant of the scree plot is available."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = result.plot(type="l")

    assert len(axes.get_lines()) == 1
    plt.close(figure)


def test_result_exposes_the_r_slots(result):
    """The result mirrors the slots of the R object."""
    assert result.ncomp == 3
    assert result.sdev.shape == (3,)
    assert list(result.sdev.index) == ["PC1", "PC2", "PC3"]
    assert result.loadings["X"].shape == (3, 3)
    assert result.variates["X"].shape == (20, 3)
    assert result.prop_expl_var["X"].shape == (3,)
    assert result.cum_var.shape == (3,)
    assert result.var_tot > 0
    assert result.call["ncomp"] == 3
    assert result.is_multilevel is False


def test_rotation_and_x_mirror_the_r_aliases(result):
    """``rotation`` and ``x`` alias the loadings and variates."""
    pd.testing.assert_frame_equal(result.rotation, result.loadings["X"])
    pd.testing.assert_frame_equal(result.x, result.variates["X"])


def test_nipals_pca_and_pca_agree():
    """The estimator and the function share the same engine."""
    values = load_linnerud().exercise.to_numpy(dtype=float)

    estimator = NipalsPCA(n_components=3).fit(values)
    function = pca(values, ncomp=3)

    np.testing.assert_allclose(
        estimator.sdev_, np.asarray(function.sdev, dtype=float), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        estimator.loadings_,
        np.asarray(function.loadings["X"], dtype=float),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        estimator.variates_,
        np.asarray(function.variates["X"], dtype=float),
        atol=1e-12,
        rtol=0,
    )


def test_nipals_transform_projects_new_samples():
    """The estimator transforms new data with the fitted basis."""
    values = load_linnerud().exercise.to_numpy(dtype=float)
    estimator = NipalsPCA(n_components=2).fit(values)

    projected = estimator.transform(values)

    assert projected.shape == (values.shape[0], 2)
    np.testing.assert_allclose(
        projected, estimator.variates_, atol=1e-10, rtol=0
    )


def test_nipals_inverse_transform_reverses_the_projection():
    """The estimator maps projected data back to the feature space."""
    values = load_linnerud().exercise.to_numpy(dtype=float)
    estimator = NipalsPCA(n_components=3).fit(values)

    restored = estimator.inverse_transform(estimator.variates_)

    np.testing.assert_allclose(restored, values, atol=1e-9, rtol=0)


def test_nipals_feature_names_are_the_components():
    """The estimator names the components after the PCs."""
    estimator = NipalsPCA(n_components=2).fit(load_linnerud().exercise)
    assert list(estimator.get_feature_names_out()) == ["PC1", "PC2"]


def test_result_is_multilevel_when_design_is_given():
    """A multilevel fit exposes the within matrix and the design."""
    values = load_linnerud().exercise.to_numpy(dtype=float)
    design = np.repeat(np.arange(10), 2)

    result = pca(values, ncomp=2, multilevel=design)

    assert result.is_multilevel is True
    assert result.Xw.shape == values.shape
    assert result.design.shape == (values.shape[0], 1)
