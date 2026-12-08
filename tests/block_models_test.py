# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the native block models."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.models.block import (
    block_pls,
    block_plsda,
    block_spls,
    block_splsda,
)

ATOL = 1e-10


@pytest.fixture(scope="module")
def nutrimouse_blocks():
    """Return the blocks and the classes of the nutrimouse data."""
    dataset = load_nutrimouse()
    blocks = {
        "gene": dataset.gene.iloc[:, :20],
        "lipid": dataset.lipid.iloc[:, :10],
    }
    return blocks, dataset.lipid.iloc[:, :3], dataset.diet


@pytest.fixture(scope="module")
def linnerud_blocks():
    """Return the blocks and the response of the linnerud data."""
    dataset = load_linnerud()
    blocks = {
        "exercise": dataset.exercise,
        "physiological": dataset.physiological,
    }
    return blocks, dataset.physiological


def test_the_blocks_must_have_a_name():
    """The blocks of a model are given in a dictionary."""
    with pytest.raises(ValueError, match="named list"):
        block_pls([np.ones((5, 2))])


def test_the_blocks_must_have_the_same_number_of_rows():
    """Every block of a model has the same number of samples."""
    with pytest.raises(ValueError, match="same number of rows"):
        block_pls({"a": np.ones((5, 2)), "b": np.ones((4, 2))})


def test_a_model_needs_a_response():
    """A model needs a response block or the index of one."""
    with pytest.raises(ValueError, match="Either 'Y' or 'indY'"):
        block_pls({"a": np.ones((5, 2)), "b": np.ones((5, 2))})


def test_the_number_of_components_is_checked(nutrimouse_blocks):
    """The number of components is checked."""
    blocks, response, _ = nutrimouse_blocks
    with pytest.raises(ValueError, match="ncomp"):
        block_pls(blocks, Y=response, ncomp=1000)


def test_the_design_is_checked(nutrimouse_blocks):
    """The design of the model is checked."""
    blocks, response, _ = nutrimouse_blocks
    with pytest.raises(ValueError, match="design"):
        block_pls(blocks, Y=response, ncomp=2, design=5.0)


def test_the_mode_is_checked(nutrimouse_blocks):
    """The mode of the model is checked."""
    blocks, response, _ = nutrimouse_blocks
    with pytest.raises(ValueError, match="mode"):
        block_pls(blocks, Y=response, ncomp=2, mode="unknown")


def test_the_outcome_needs_more_than_one_level(nutrimouse_blocks):
    """The outcome of a discriminant model has more than one level."""
    blocks, _, _ = nutrimouse_blocks
    with pytest.raises(ValueError, match="more than one level"):
        block_plsda(blocks, Y=np.array(["a"] * 40), ncomp=2)


def test_the_sparse_model_keeps_the_variables(nutrimouse_blocks):
    """A sparse model keeps the requested number of variables."""
    blocks, response, _ = nutrimouse_blocks

    model = block_spls(
        blocks,
        Y=response,
        ncomp=2,
        keepX={"gene": [5, 3], "lipid": [4, 2]},
        keepY=[2, 2],
    )

    assert list(model.keep_x["gene"]) == [5, 3]
    assert list(model.keep_y) == [2, 2]
    for block, keep in (("gene", 5), ("lipid", 4)):
        loadings = model.loadings[block].iloc[:, 0]
        assert int((loadings != 0).sum()) <= keep


def test_the_discriminant_model_has_the_classes(nutrimouse_blocks):
    """A discriminant model exposes its classes and its indicator matrix."""
    blocks, _, diet = nutrimouse_blocks

    model = block_plsda(blocks, Y=diet, ncomp=2)

    assert model.is_da
    assert list(model.classes.cat.categories) == ["coc", "fish", "lin", "ref", "sun"]
    assert model.ind_mat.shape == (40, 5)
    assert "Y" not in model.X


def test_the_weights_are_the_correlations_of_the_blocks(nutrimouse_blocks):
    """The weights of the model are the correlations with the response."""
    blocks, response, _ = nutrimouse_blocks

    model = block_pls(blocks, Y=response, ncomp=2)

    assert list(model.weights.index) == ["gene", "lipid"]
    assert list(model.weights.columns) == ["comp1", "comp2"]
    for index, block in enumerate(["gene", "lipid"]):
        correlation = np.corrcoef(
            model.variates[block].to_numpy().T,
            model.variates["Y"].to_numpy().T,
        )[:2, 2:]
        np.testing.assert_allclose(
            model.weights.iloc[index].to_numpy(),
            np.diag(correlation),
            atol=ATOL,
        )


def test_the_explained_variance_is_a_proportion(nutrimouse_blocks):
    """The explained variance of every block is a proportion."""
    blocks, response, _ = nutrimouse_blocks

    model = block_pls(blocks, Y=response, ncomp=2)

    for name in ("gene", "lipid", "Y"):
        values = np.asarray(model.prop_expl_var[name], dtype=float)
        assert np.all(values >= 0)
        assert np.all(values <= 1)


def test_the_selection_holds_the_variables(nutrimouse_blocks):
    """The selection of the variables holds the ones of the component."""
    blocks, response, _ = nutrimouse_blocks

    model = block_spls(
        blocks,
        Y=response,
        ncomp=2,
        keepX={"gene": [5, 3], "lipid": [4, 2]},
        keepY=[2, 2],
    )

    selected = model.select_var(comp=1)
    assert set(selected) == {"gene", "lipid", "Y", "comp"}
    for name in ("gene", "lipid"):
        assert len(selected[name]["name"]) <= 5


def test_the_prediction_returns_the_predictions(nutrimouse_blocks):
    """The prediction of a model returns the predictions of every block."""
    blocks, response, _ = nutrimouse_blocks
    model = block_pls(blocks, Y=response, ncomp=2)
    newdata = {name: values.iloc[:4] for name, values in blocks.items()}

    prediction = model.predict(newdata)

    assert set(prediction["predict"]) == {"gene", "lipid"}
    assert prediction["AveragedPredict"].shape == (4, 3, 2)
    assert prediction["WeightedPredict"].shape == (4, 3, 2)


def test_the_prediction_accepts_the_blocks_in_another_order(nutrimouse_blocks):
    """The blocks of the new samples can be given in another order."""
    blocks, response, _ = nutrimouse_blocks
    model = block_pls(blocks, Y=response, ncomp=2)
    newdata = {name: values.iloc[:4] for name, values in blocks.items()}
    reversed_data = {name: newdata[name] for name in reversed(list(newdata))}

    first = model.predict(newdata)
    second = model.predict(reversed_data)

    np.testing.assert_allclose(
        first["AveragedPredict"], second["AveragedPredict"], atol=ATOL
    )


def test_the_prediction_rejects_an_unknown_block(nutrimouse_blocks):
    """A block that the model does not have is rejected."""
    blocks, response, _ = nutrimouse_blocks
    model = block_pls(blocks, Y=response, ncomp=2)
    newdata = {"unknown": blocks["gene"].iloc[:4]}

    with pytest.raises(ValueError, match="newdata"):
        model.predict(newdata)


def test_the_prediction_of_a_discriminant_model_gives_the_classes(
    nutrimouse_blocks,
):
    """The prediction of a discriminant model gives the classes."""
    blocks, _, diet = nutrimouse_blocks
    model = block_plsda(blocks, Y=diet, ncomp=2)
    newdata = {name: values.iloc[:4] for name, values in blocks.items()}

    prediction = model.predict(newdata)

    assert "class" in prediction
    assert "max.dist" in prediction["class"]
    assert prediction["class"]["max.dist"]["gene"].shape == (4, 2)
    assert "MajorityVote" in prediction


def test_the_report_mentions_the_blocks(nutrimouse_blocks):
    """The report of the model follows the one of R."""
    blocks, response, _ = nutrimouse_blocks
    model = block_pls(blocks, Y=response, ncomp=2)

    text = model.print()

    assert "Block model" in text
    assert "variates" in text


def test_the_method_and_the_function_return_the_same_data(nutrimouse_blocks):
    """The method of the model draws the same data."""
    blocks, response, _ = nutrimouse_blocks
    model = block_pls(blocks, Y=response, ncomp=2)

    assert list(model.select_var(comp=1)["gene"]["name"]) == list(
        model.selectVar(comp=1)["gene"]["name"]
    )
