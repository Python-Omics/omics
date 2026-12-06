# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

from pythomics.models import rcc
from pythomics.models.rcc_methods import (
    cim_rcc_matrix,
    cor_pairwise,
    format_rcc,
    loadings_rcc,
    summary_rcc,
)
from pythomics.visualizations._cim_cluster import dendrogram_order
from pythomics.visualizations._ellipse import ellipse_coordinates


def _fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 6))
    Y = rng.normal(size=(30, 5))
    return rcc(X, Y, ncomp=2, method="ridge", lambda1=0.1, lambda2=0.1)


def test_rcc_result_has_call_and_names():
    res = _fit()
    assert res.call["method"] == "ridge"
    assert res.call["ncomp"] == 2
    assert "X" in res.names and "Y" in res.names
    assert len(res.names["X"]) == 6


def test_rcc_print_and_summary():
    res = _fit()
    text = res.print()
    assert "rCCA with 2 components" in text
    summary = res.summary()
    assert summary.ncomp == 2
    assert len(summary.cor) == 2


def test_rcc_plot_methods_return_fig_ax():
    res = _fit()
    fig, ax = res.plot()
    assert fig is not None
    fig, ax = res.plot_indiv()
    assert fig is not None
    fig, ax = res.plot_var()
    assert fig is not None
    fig, ax = res.plot_loadings()
    assert fig is not None
    fig, ax = res.cim()
    assert fig is not None


def test_cor_pairwise_matches_numpy_and_handles_nan():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(12, 4))
    B = rng.normal(size=(12, 3))
    np.testing.assert_allclose(
        cor_pairwise(A, B), np.corrcoef(A.T, B.T)[:4, 4:], atol=1e-12, rtol=0
    )
    A_nan = A.copy()
    A_nan[0, 0] = np.nan
    got = cor_pairwise(A_nan, B)
    mask = ~np.isnan(A_nan[:, 0])
    expected = np.corrcoef(A_nan[mask, 0], B[mask, 0])[0, 1]
    np.testing.assert_allclose(got[0, 0], expected, atol=1e-12, rtol=0)


def test_summary_is_pure_and_returns_r_like_frames(capsys):
    res = _fit()
    summary = summary_rcc(res)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert summary.what == ("all", "communalities", "redundancy")
    assert summary.keep is not None
    assert summary.communalities["Cm.X"]["own"].shape == (6, 2)
    assert list(summary.redundance["Rd.X"]["own"].columns) == [
        "Proportion",
        "Cumulative",
    ]
    text = str(summary)
    assert text.count("object$Rd.Y$opp") == 1
    assert "own" in text and "opp" in text


def test_summary_accepts_unique_prefix_and_rejects_ambiguous_input():
    res = _fit()
    summary = summary_rcc(res, what="comm")
    assert summary.what == ("communalities",)
    assert not summary.redundance
    with pytest.raises(ValueError, match="ambiguous"):
        summary_rcc(res, what="")
    with pytest.raises(ValueError, match="should be one of"):
        summary_rcc(res, what="unknown")


def test_summary_high_cutoff_raises_r_message():
    res = _fit()
    with pytest.raises(ValueError) as exc:
        summary_rcc(res, cutoff=1.0)
    assert "Cutoff value very high" in str(exc.value)
    assert "No variable was selected" in str(exc.value)


def test_format_rcc_is_side_effect_free(capsys):
    res = _fit()
    text = format_rcc(res)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "rCCA with 2 components" in text
    assert str(res) == text


def test_plot_rcc_validates_arguments():
    res = _fit()
    with pytest.raises(ValueError, match="scree.type"):
        res.plot(scree_type="barplot")
    with pytest.raises(ValueError, match="unsupported plot type"):
        res.plot(type="violin")


def test_plot_indiv_multi_rejects_single_axis():
    import matplotlib.pyplot as plt

    res = _fit()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="requires two axes"):
        res.plot_indiv(ax=ax)
    plt.close(fig)


def test_plot_var_high_cutoff_raises_r_message():
    res = _fit()
    with pytest.raises(ValueError, match="Cutoff value very high"):
        res.plot_var(cutoff=1.0)


def test_cim_matrix_legacy_comp_and_validation():
    res = _fit()
    np.testing.assert_allclose(
        cim_rcc_matrix(res, comp=(2, None)).to_numpy(),
        cim_rcc_matrix(res, comp=None).to_numpy(),
    )
    with pytest.raises(ValueError, match="between 1 and 2"):
        cim_rcc_matrix(res, comp=3)
    with pytest.raises(ValueError, match="should be one of"):
        cim_rcc_matrix(res, mapping="bad")


def test_loadings_are_sorted_and_respect_ndisplay():
    res = _fit()
    frame = loadings_rcc(res, block="X", comp=1)
    assert np.all(np.diff(np.abs(frame["value"].to_numpy())) <= 0)
    assert len(loadings_rcc(res, block="X", comp=1, ndisplay=2)) == 2
    with pytest.raises(ValueError, match="between 1 and 2"):
        loadings_rcc(res, comp=3)


def test_dendrogram_order_matches_r_reorder_for_small_tree():
    data = np.array(
        [
            [10.0, 10.0, 10.0, 10.0],
            [10.1, 10.1, 10.1, 10.1],
            [0.0, 0.0, 0.0, 0.0],
            [0.1, 0.1, 0.1, 0.1],
        ]
    )
    np.testing.assert_array_equal(
        dendrogram_order(data, weights=data.mean(axis=1)), [2, 3, 0, 1]
    )
    np.testing.assert_array_equal(
        dendrogram_order(data, weights=np.array([5.0, 1.0, 2.0, 0.0])),
        [3, 2, 1, 0],
    )


def test_dendrogram_order_rejects_ward_d_and_unknown_methods():
    data = np.arange(12, dtype=float).reshape(4, 3)
    with pytest.raises(NotImplementedError, match="ward.D"):
        dendrogram_order(data, clust_method="ward.D")
    with pytest.raises(NotImplementedError, match="unsupported dist_method"):
        dendrogram_order(data, dist_method="unknown")


def test_ellipse_coordinates_center_and_shape():
    x = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    coordinates = ellipse_coordinates(x, y, level=0.95)
    assert coordinates.shape == (100, 2)
    np.testing.assert_allclose(coordinates.mean(axis=0), [0.5, 0.5], atol=0.02)
    with pytest.raises(ValueError, match="between 0 and 1"):
        ellipse_coordinates(x, y, level=1.5)
    with pytest.raises(ValueError, match="at least two"):
        ellipse_coordinates([0.0], [0.0])
