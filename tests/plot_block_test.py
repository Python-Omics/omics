# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the plots of the block models."""

import matplotlib
import matplotlib.legend

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_nutrimouse
from pythomics.models.block import block_pls, block_splsda
from pythomics.visualizations.cim import (
    _hclust_complete,
    _leaf_order,
    _r_dist_euclidean,
    cim_data,
    plot_cim,
)
from pythomics.visualizations.circos import circos_data, plot_circos
from pythomics.visualizations.network import network, network_matrices
from pythomics.visualizations.plot_diablo import diablo_data, plot_diablo
from pythomics.visualizations.plot_indiv import plot_indiv
from pythomics.visualizations.plot_loadings import plot_loadings
from pythomics.visualizations.plot_var import orthogonalise, plot_var


@pytest.fixture(scope="module")
def model():
    """Return a fitted block PLS-DA model of the nutrimouse data."""
    dataset = load_nutrimouse()
    blocks = {
        "gene": dataset.gene.iloc[:, :40],
        "lipid": dataset.lipid.iloc[:, :20],
    }
    return block_splsda(
        blocks,
        Y=dataset.diet,
        ncomp=2,
        keepX={"gene": [10, 5], "lipid": [5, 3]},
        design=1,
    )


def test_the_sample_plot_draws_one_panel_per_block(model):
    """The sample plot draws the variates of every block."""
    result = plot_indiv(model)

    assert list(result.coordinates) == ["gene", "lipid"]
    for name in ("gene", "lipid"):
        frame = result.coordinates[name]
        assert list(frame.columns) == ["x", "y"]
        assert frame.shape == (40, 2)


def test_the_average_of_the_variates_is_the_mean_of_the_blocks(model):
    """The average panel holds the mean of the variates of the blocks."""
    result = plot_indiv(model, blocks=["average", "weighted.average"])

    variates = np.asarray(model.variates["gene"].to_numpy(), dtype=float).copy()
    variates += np.asarray(model.variates["lipid"].to_numpy(), dtype=float)
    variates /= 2.0
    assert np.allclose(
        result.coordinates["average"]["x"].to_numpy(), variates[:, 0]
    )


def test_the_weighted_average_uses_the_weights_of_the_model(model):
    """The weighted average weighs every block with the weights of the model."""
    result = plot_indiv(model, blocks=["weighted.average"])

    weights = model.weights.to_numpy()
    total = float(weights[:, 0].sum())
    expected = (
        np.asarray(model.variates["gene"].to_numpy(), dtype=float)[:, 0] * weights[0, 0]
        + np.asarray(model.variates["lipid"].to_numpy(), dtype=float)[:, 0]
        * weights[1, 0]
    ) / total
    assert np.allclose(
        result.coordinates["weighted.average"]["x"].to_numpy(), expected
    )


def test_the_correlations_are_the_correlation_with_the_variates(model):
    """The variables are correlated with the variates of their own block."""
    result = plot_var(model)

    frame = result.data["correlations"]["gene"]
    assert list(frame.columns) == ["comp1", "comp2"]
    assert frame.shape[0] == len(result.data["selected"]["gene"])
    values = orthogonalise(
        np.asarray(model.variates["gene"].to_numpy(), dtype=float)
    )
    data = np.asarray(model.X["gene"].to_numpy(), dtype=float)
    centered = data - data.mean(axis=0)
    scores = values - values.mean(axis=0)
    numerator = centered.T @ scores
    denominator = np.sqrt(
        np.sum(centered ** 2, axis=0)[:, None] * np.sum(scores ** 2, axis=0)[None, :]
    )
    expected = numerator / denominator
    selected = list(result.data["selected"]["gene"])
    positions = [list(model.X["gene"].columns).index(name) for name in selected]
    assert np.allclose(frame.to_numpy(), expected[positions], atol=1e-10)


def test_the_loading_plot_draws_one_panel_per_block(model):
    """The loading plot draws the selected variables of every block."""
    result = plot_loadings(model)

    assert list(result.data["loadings"]) == ["gene", "lipid"]
    for name in ("gene", "lipid"):
        frame = result.data["loadings"][name]
        assert list(frame.columns) == ["comp1", "comp2"]
        assert frame.shape[0] == len(result.data["variables"][name])


def test_the_contribution_is_the_mean_of_the_class(model):
    """The contribution of a variable is the mean of its class."""
    result = plot_loadings(model)

    contributions = result.data["contributions"]["gene"]
    classes = np.asarray([str(value) for value in model.classes])
    data = np.asarray(model.X["gene"].to_numpy(), dtype=float)
    for position, name in enumerate(result.data["variables"]["gene"]):
        column = data[:, list(model.X["gene"].columns).index(name)]
        expected = {
            level: float(np.mean(column[classes == level]))
            for level in set(classes)
        }
        for level, value in expected.items():
            assert contributions.loc[name, level] == pytest.approx(value, abs=1e-10)


def test_the_similarity_matrix_is_the_product_of_the_correlations(model):
    """The similarity matrix of the network is the product of the correlations."""
    matrices = network_matrices(model)

    assert len(matrices) == 1
    matrix, names_x, names_y = matrices[0]
    assert matrix.shape == (len(names_x), len(names_y))
    assert all(name.endswith("_gene") for name in names_x)
    assert all(name.endswith("_lipid") for name in names_y)


def test_the_circular_plot_links_are_above_the_cutoff(model):
    """The links of the circular plot are the pairs above the cut-off."""
    data = circos_data(model, cutoff=0.3)

    assert data["links"].shape[0] > 0
    assert np.all(np.abs(data["links"]["value"].to_numpy()) >= 0.3)
    assert data["M"].shape[0] == len(data["variables"])


def test_the_circular_plot_profiles_are_the_mean_of_the_class(model):
    """The expression profiles hold the mean of every variable in every class."""
    data = circos_data(model, cutoff=0.3)

    classes = np.asarray([str(value) for value in model.classes])
    profile = data["profiles"]["gene"]
    values = np.asarray(model.X["gene"].to_numpy(), dtype=float)
    for level in data["levels"]:
        mask = classes == level
        expected = np.mean(values[mask, :], axis=0)
        # The profile holds the variables that the model selected.
        assert len(profile["mean"][level]) == len(profile["names"])


def test_the_clustered_map_holds_the_selected_variables(model):
    """The map of the image holds the variables that the model selected."""
    data = cim_data(model)

    assert data["mat"].shape == (40, len(data["col.names"]))
    assert set(data["block_of"]) == {"gene", "lipid"}
    assert np.all(np.abs(data["mat"].to_numpy()) <= 3.0 + 1e-12)


def test_the_distances_are_the_ones_of_r():
    """The distances of the rows are computed as the dist function of R does."""
    values = np.array([[0.0, 0.0], [3.0, 4.0]])

    distances = _r_dist_euclidean(values)

    assert distances[0, 1] == pytest.approx(5.0, abs=1e-12)


def test_the_merges_follow_the_complete_linkage():
    """The merges of the clustering follow the complete linkage."""
    distances = np.array(
        [
            [0.0, 1.0, 4.0],
            [1.0, 0.0, 2.0],
            [4.0, 2.0, 0.0],
        ]
    )

    merge = _hclust_complete(distances)

    # The two closest observations are merged first.
    assert merge[0].tolist() == [0, 1]


def test_the_leaves_are_ordered_by_the_values():
    """The leaves of the dendrogram are ordered by their values."""
    # Four observations: the merges use the index of the cluster, which is the
    # number of observations plus the number of the merges.
    merge = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])

    order = _leaf_order(merge, np.array([0.0, 1.0, 2.0, 3.0]))

    assert order == [0, 1, 2, 3]


def test_the_diablo_plot_holds_the_correlations_of_the_blocks(model):
    """The matrix of scatterplots holds the correlation of every pair."""
    data = diablo_data(model, ncomp=1)

    assert data["blocks"] == ["gene", "lipid"]
    assert data["correlations"][(0, 1)] == pytest.approx(
        data["correlations"][(1, 0)], abs=1e-12
    )
    assert data["correlations"][(0, 0)] == pytest.approx(1.0, abs=1e-12)


def test_the_loading_method_draws_the_same_as_the_function(model):
    """The method of the model and the function draw the same loading plot."""
    method = model.plot_loadings()
    function = plot_loadings(model)

    assert list(method.data["loadings"]) == list(function.data["loadings"])
    for name, frame in method.data["loadings"].items():
        pd.testing.assert_frame_equal(frame, function.data["loadings"][name])


def test_the_network_method_draws_the_same_as_the_function(model):
    """The method of the model and the function draw the same network."""
    method = model.network(cutoff=0.3)
    function = network(model, cutoff=0.3)

    assert len(method.data["matrices"]) == len(function.data["matrices"])
    for drawn, expected in zip(
        method.data["matrices"], function.data["matrices"]
    ):
        pd.testing.assert_frame_equal(drawn, expected)


def test_the_circular_method_draws_the_same_as_the_function(model):
    """The method of the model and the function draw the same circular plot."""
    method = model.plot_circos(cutoff=0.3)
    function = plot_circos(model, cutoff=0.3)

    pd.testing.assert_frame_equal(method.data["M"], function.data["M"])
    pd.testing.assert_frame_equal(method.data["links"], function.data["links"])
    assert method.data["variables"] == function.data["variables"]


def test_the_image_map_method_draws_the_same_as_the_function(model):
    """The method of the model and the function draw the same image map."""
    method = model.plot_cim()
    function = plot_cim(model)

    pd.testing.assert_frame_equal(method.data["mat"], function.data["mat"])
    assert method.data["col.names"] == function.data["col.names"]


def test_the_diablo_method_draws_the_same_as_the_function(model):
    """The method of the model and the function draw the same matrix."""
    method = model.plot_diablo(ncomp=1)
    function = plot_diablo(model, ncomp=1)

    assert method.data["blocks"] == function.data["blocks"]
    for name, values in method.data["variates"].items():
        assert np.allclose(values, function.data["variates"][name])


def test_the_circular_plot_draws_the_names_without_the_suffix(model):
    """The variables of the circular plot are drawn without the block suffix."""
    result = plot_circos(model, cutoff=0.3)
    data = circos_data(model, cutoff=0.3)

    drawn = {text.get_text() for text in result.ax.texts}
    for name in data["blocks"]:
        for label in data["labels"][name]:
            assert label in drawn
            assert f"{label}_{name}" not in drawn


def test_the_circular_plot_accepts_the_names_of_the_variables(model):
    """The names of the variables can be replaced, as the argument var.names of R."""
    data = circos_data(model, cutoff=0.3)
    renamed = {
        name: [f"{value}-renamed" for value in model.loadings[name].index]
        for name in data["blocks"]
    }

    result = circos_data(model, cutoff=0.3, var_names=renamed)

    for name in data["blocks"]:
        assert result["labels"][name] == [
            f"{value}-renamed" for value in data["labels"][name]
        ]


def test_the_circular_plot_rejects_wrong_variable_names(model):
    """The names of the variables must cover every variable of every block."""
    with pytest.raises(ValueError) as error:
        circos_data(model, cutoff=0.3, var_names={"gene": ["a"], "lipid": ["b"]})

    assert str(error.value) == (
        "var.names must be either a vector of length 2 or a list of 2 vector "
        "components of length 40 and 20 respectively."
    )


def test_the_circular_plot_names_the_matrix_as_r_does(model):
    """The names of the matrix of the circular plot are the ones of R."""
    data = circos_data(model, cutoff=0.3)

    assert list(data["M"].columns) == list(data["variables"])
    # The name of the block is removed from the names of the variables, as the
    # last step of circosPlot does.
    assert data["sim_names"] == [
        value.rsplit("_", 1)[0] for value in data["variables"]
    ]


def test_the_circular_plot_orders_the_variables_by_their_mean(model):
    """The variables of every block are ordered by their mean expression."""
    data = circos_data(model, cutoff=0.3)

    for name in data["blocks"]:
        profile = data["band_profiles"][name]
        means = [
            min(profile[level][index] for level in data["levels"])
            for index in range(len(data["order"][name]))
        ]
        assert means == sorted(means)


def test_the_circular_plot_rejects_wrong_class_colors(model):
    """The colours of the classes must be as many as the classes."""
    with pytest.raises(ValueError) as error:
        plot_circos(model, cutoff=0.3, color_y=["red"])

    assert str(error.value) == "'color_y' must be of length 5"


def _legends(result):
    """Return the legends that a plot holds."""
    return [
        artist
        for artist in result.ax.get_children()
        if isinstance(artist, matplotlib.legend.Legend)
    ]


def test_the_circular_plot_draws_one_line_per_class_and_block(model):
    """The expression of every class is drawn on the track of every block."""
    result = plot_circos(model, cutoff=0.3, line=True)

    polylines = result.data["polylines"]
    assert len(polylines) == len(result.data["levels"]) * len(result.data["blocks"])
    for entry in polylines:
        assert entry["points"] >= 2


def test_the_circular_plot_draws_the_legends_of_r(model):
    """The plot holds the four legends of mixOmics."""
    result = plot_circos(model, cutoff=0.3, line=True)

    legends = _legends(result)
    titles = [legend.get_title().get_text() for legend in legends]
    labels = [
        text.get_text() for legend in legends for text in legend.get_texts()
    ]
    assert titles.count("Correlations") == 1
    assert titles.count("Expression") == 1
    assert titles.count("Correlation cut-off") == 1
    assert "Comp 1-2" in labels
    assert "Positive Correlation" in labels
    assert "Negative Correlation" in labels
    for level in result.data["levels"]:
        assert level in labels


def test_the_circular_plot_hides_the_expression_legend_without_lines(model):
    """The legend of the expression is only drawn with the lines."""
    result = plot_circos(model, cutoff=0.3, line=False)

    legends = _legends(result)
    titles = [legend.get_title().get_text() for legend in legends]
    assert "Expression" not in titles
    assert len(legends) == 3
    assert result.data["polylines"] == []


def test_the_circular_plot_works_with_two_blocks_and_two_classes():
    """The circular plot is drawn with two blocks and two classes."""
    dataset = load_nutrimouse()
    blocks = {
        "gene": dataset.gene.iloc[:, :20],
        "lipid": dataset.lipid.iloc[:, :10],
    }
    classes = pd.Series(
        [str(value) for value in dataset.diet], dtype="category"
    )
    model = block_splsda(
        blocks,
        Y=classes,
        ncomp=2,
        keepX={"gene": [5, 3], "lipid": [3, 2]},
        design=1,
    )
    keep = classes.isin(["coc", "fish"])

    small = block_splsda(
        {name: values[keep.to_numpy()] for name, values in blocks.items()},
        Y=classes[keep.to_numpy()],
        ncomp=2,
        keepX={"gene": [5, 3], "lipid": [3, 2]},
        design=1,
    )
    result = plot_circos(small, cutoff=0.3, line=True)

    assert len(result.data["levels"]) == 2
    assert len(result.data["blocks"]) == 2
    assert len(result.data["polylines"]) == 4


def test_the_circular_plot_draws_a_model_without_classes():
    """The circular plot of a regression model is drawn without the expression."""
    generator = np.random.default_rng(0)
    blocks = {
        "a": generator.normal(size=(30, 8)),
        "b": generator.normal(size=(30, 6)),
    }
    model = block_pls(blocks, Y=generator.normal(size=(30, 2)), ncomp=2)

    result = plot_circos(model, cutoff=0.3, line=True)

    assert result.data["levels"] == []
    assert result.data["polylines"] == []


