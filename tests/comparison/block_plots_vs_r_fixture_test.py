# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the plots of the block models with mixOmics.

The fixtures are produced by
``tests/comparison/r_reference/generate_block_plot_fixtures.R``, which calls
the real functions of mixOmics and stores the data that they compute.  The
tests do not need R.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from pythomics.datasets import load_breast_tcga, load_nutrimouse
from pythomics.models.block import block_splsda
from pythomics.visualizations.cim import cim_data
from pythomics.visualizations.circos import circos_data
from pythomics.visualizations.network import network_matrices
from pythomics.visualizations.plot_diablo import diablo_data
from pythomics.visualizations.plot_indiv import plot_indiv
from pythomics.visualizations.plot_loadings import plot_loadings
from pythomics.visualizations.plot_var import plot_var

REFERENCE = Path(__file__).parent / "r_reference"
ATOL = 1e-6
DATASETS = ("nutrimouse", "breast.TCGA")
FIXTURES = {"nutrimouse": "nutrimouse", "breast.TCGA": "breastTCGA"}
CUTOFF = 0.3


def _fixture(name: str) -> dict:
    """Return the fixture of the plots of one dataset."""
    return json.loads(
        (REFERENCE / f"block_plots_{FIXTURES[name]}.json").read_text(encoding="utf-8")
    )


def _blocks(dataset: str):
    """Return the blocks and the classes of one dataset."""
    if dataset == "nutrimouse":
        data = load_nutrimouse()
        blocks = {
            "gene": data.gene.iloc[:, :40],
            "lipid": data.lipid.iloc[:, :20],
        }
        return blocks, data.diet
    data = load_breast_tcga()
    blocks = {
        name: data.train_blocks[name] for name in ("mrna", "mirna", "protein")
    }
    return blocks, data.train_subtype


def _model(dataset: str, fixture: dict):
    """Return the block model of one dataset, with the initialisation of R."""
    if dataset == "nutrimouse":
        data = load_nutrimouse()
        blocks = {
            "gene": data.gene.iloc[:, :40],
            "lipid": data.lipid.iloc[:, :20],
        }
        classes = data.diet
    else:
        data = load_breast_tcga()
        blocks = {
            name: data.train_blocks[name]
            for name in ("mrna", "mirna", "protein")
        }
        classes = data.train_subtype
    initialisation = [
        [np.asarray(item, dtype=float) for item in component]
        for component in fixture["plots"]["initialisation"]
    ]
    return block_splsda(
        blocks,
        Y=classes,
        ncomp=fixture["ncomp"],
        keepX=fixture["keepX"],
        design=fixture["design"],
        initialisation=initialisation,
    )


def _check(expected, actual, label):
    """Check that two arrays of values agree."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    assert expected.shape == actual.shape, label
    assert np.max(np.abs(expected - actual)) <= ATOL, label


def _column_key(column) -> tuple:
    """Return the key that identifies a column of the map.

    The variables that have the same values share the key, so that the
    columns that the clustering cannot order are interchangeable.
    """
    return tuple(np.round(np.asarray(column, dtype=float), 12))


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_sample_plot_matches_r(dataset):
    """The coordinates of the sample plot match the ones of R."""
    fixture = _fixture(dataset)
    model = _model(dataset, fixture)

    result = plot_indiv(model)
    average = plot_indiv(model, blocks=["average", "weighted.average"])

    for block, values in fixture["plots"]["indiv"].items():
        expected = np.asarray(values, dtype=float)
        if block in ("average", "weighted.average"):
            frame = average.coordinates[block]
        else:
            frame = result.coordinates[block]
        _check(expected[: len(frame)], frame["x"].to_numpy(), f"{dataset} {block} x")
        _check(expected[len(frame) :], frame["y"].to_numpy(), f"{dataset} {block} y")


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_variable_plot_matches_r(dataset):
    """The correlations of the variable plot match the ones of R."""
    fixture = _fixture(dataset)
    model = _model(dataset, fixture)

    result = plot_var(model)

    for block, values in fixture["plots"]["var_cor"].items():
        _check(
            values,
            result.data["correlations"][block].to_numpy(),
            f"{dataset} {block}",
        )
        assert list(fixture["plots"]["var_names"][block]) == list(
            result.data["selected"][block]
        ), f"{dataset} {block} names"


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_loading_plot_matches_r(dataset):
    """The loadings and the contributions of the loading plot match R."""
    fixture = _fixture(dataset)
    model = _model(dataset, fixture)

    result = plot_loadings(model)

    for block, values in fixture["plots"]["loadings"].items():
        _check(
            values,
            result.data["loadings"][block]["comp1"].to_numpy(),
            f"{dataset} {block} loadings",
        )
        _check(
            np.asarray(fixture["plots"]["contributions"][block], dtype=float),
            result.data["contributions"][block].to_numpy(),
            f"{dataset} {block} contributions",
        )
        assert list(fixture["plots"]["groups"][block]) == list(
            result.data["groups"][block]
        ), f"{dataset} {block} groups"
        assert list(fixture["plots"]["colors"][block]) == list(
            result.data["contribution_colors"][block]
        ), f"{dataset} {block} colors"


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_network_matches_r(dataset):
    """The similarity matrix of the network matches the one of R."""
    fixture = _fixture(dataset)
    model = _model(dataset, fixture)

    matrices = network_matrices(model)

    for key, values in fixture["plots"]["network"].items():
        found = None
        for matrix, names_x, names_y in matrices:
            if list(names_x) == list(values["row_names"]) and list(
                names_y
            ) == list(values["col_names"]):
                found = matrix
                break
        assert found is not None, f"{dataset} {key} not found"
        _check(values["matrix"], found, f"{dataset} {key}")


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_circular_plot_matches_r(dataset):
    """The similarity matrix, the links and the profiles of the circular plot match R."""
    fixture = _fixture(dataset)
    model = _model(dataset, fixture)

    data = circos_data(model, cutoff=CUTOFF)
    reference = fixture["plots"]["circos"]

    _check(reference["matrix"], data["M"].to_numpy(), f"{dataset} matrix")
    assert list(reference["names"]) == list(data["variables"]), f"{dataset} names"
    assert list(reference["links"]["feat1"]) == list(data["links"]["feat1"]), (
        f"{dataset} links"
    )
    assert list(reference["links"]["feat2"]) == list(data["links"]["feat2"]), (
        f"{dataset} links"
    )
    _check(
        reference["links"]["value"],
        data["links"]["value"].to_numpy(),
        f"{dataset} link values",
    )
    for block, profile in reference["profiles"].items():
        for level, values in profile["mean"].items():
            _check(
                values,
                data["profiles"][block]["mean"][level],
                f"{dataset} {block} {level}",
            )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_bands_of_the_circular_plot_match_r(dataset):
    """The order of the variables and the expression that are drawn match R."""
    fixture = _fixture(dataset)
    model = _model(dataset, fixture)

    data = circos_data(model, cutoff=CUTOFF)
    reference = fixture["plots"]["circos"]

    for block, expected in reference["order"].items():
        assert list(data["order"][block]) == list(expected), f"{dataset} {block} order"
    for block, profile in reference["band_means"].items():
        for level, values in profile.items():
            _check(
                values,
                data["band_profiles"][block][level],
                f"{dataset} {block} {level}",
            )
    bands = {
        band["block"]: band for band in data["layout"]["bands"]
    }
    for block, angles in reference["band_angles"].items():
        drawn = [
            band for band in data["layout"]["bands"] if band["block"] == block
        ]
        assert len(drawn) == len(angles["start"]), f"{dataset} {block} bands"
        _check(
            angles["start"],
            [band["angle_start"] for band in drawn],
            f"{dataset} {block} start",
        )
        _check(
            angles["end"],
            [band["angle_end"] for band in drawn],
            f"{dataset} {block} end",
        )
        _check(
            angles["mid"],
            [band["angle_mid"] for band in drawn],
            f"{dataset} {block} mid",
        )
    assert bands


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_clustered_image_map_matches_r(dataset):
    """The matrix and the orders of the clustered image map match R."""
    fixture = _fixture(dataset)
    model = _model(dataset, fixture)

    data = cim_data(model)
    reference = fixture["plots"]["cim"]

    _check(reference["mat"], data["mat"].to_numpy(), f"{dataset} matrix")
    assert [value - 1 for value in reference["rowInd"]] == list(
        data["rowInd"]
    ), f"{dataset} rows"
    assert list(reference["row_names"]) == list(data["row.names"]), (
        f"{dataset} row names"
    )
    # The variables that have the same values are interchangeable: the
    # clustering of two identical variables is a tie, and mixOmics and
    # pythomics do not break it in the same way.  The matrix that is drawn is
    # the same, and the columns that are unique keep their position.
    raw = np.asarray(reference["raw"], dtype=float)
    _check(raw, data["raw"].to_numpy(), f"{dataset} raw matrix")
    expected_order = [value - 1 for value in reference["colInd"]]
    computed_order = list(data["colInd"])
    keys = {}
    for index in range(raw.shape[1]):
        keys.setdefault(_column_key(raw[:, index]), []).append(index)
    unique = [
        index for members in keys.values() if len(members) == 1 for index in members
    ]
    assert [index for index in expected_order if index in unique] == [
        index for index in computed_order if index in unique
    ], f"{dataset} columns"
    names = list(data["col.names"])
    expected_names = [
        names[index] for index in expected_order if index in unique
    ]
    computed_names = [
        names[index] for index in computed_order if index in unique
    ]
    assert expected_names == computed_names, f"{dataset} column names"


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_diablo_plot_matches_r(dataset):
    """The variates and their correlations match the ones of R."""
    fixture = _fixture(dataset)
    model = _model(dataset, fixture)

    data = diablo_data(model, ncomp=1)
    reference = fixture["plots"]["diablo"]

    for block, values in reference["variates"].items():
        _check(values, data["variates"][block], f"{dataset} {block}")
    for key, values in reference["correlations"].items():
        first, second = (int(part) for part in key.split("|"))
        _check(
            [values],
            [data["correlations"][(first - 1, second - 1)]],
            f"{dataset} {key}",
        )


def _perf_fixture(dataset: str) -> dict:
    """Return the fixture of the assessment of one dataset."""
    name = FIXTURES[dataset]
    return json.loads(
        (REFERENCE / f"block_perf_tune_{name}.json").read_text(encoding="utf-8")
    )


def _tune_fixture(dataset: str) -> dict:
    """Return the fixture of the selection of one dataset."""
    name = FIXTURES[dataset]
    return json.loads(
        (REFERENCE / f"block_tune_{name}.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_performance_plot_of_the_blocks_matches_r(dataset):
    """The error rates that the performance plot draws are the ones of R."""
    from pythomics.models.block_assess import perf_block
    from pythomics.visualizations.plot_perf import plot_perf

    fixture = _perf_fixture(dataset)
    model = _model(dataset, _fixture(dataset))
    ncomp = 2
    folds = [
        [np.asarray(fold, dtype=int) for fold in repetition]
        for repetition in fixture["folds"]
    ]
    values = fixture["initialisation"]
    initialisations = [
        [
            [
                [np.asarray(vector, dtype=float) for vector in item]
                for item in values[
                    fold_index * ncomp : (fold_index + 1) * ncomp
                ]
            ]
            for fold_index in range(len(folds[0]))
        ]
    ]
    assessment = perf_block(
        model,
        folds_list=folds,
        nrepeat=len(folds),
        dist=("all",),
        initialisations=initialisations,
    )

    result = plot_perf(assessment, weighted=True)
    reference = fixture["perf"]["weighted_vote_error_rate"]
    # The rows of the matrix of the votes are the classes, the overall error
    # rate and the balanced error rate.
    overall = len(fixture["classes"])
    for distance, rows in reference.items():
        expected = np.asarray(rows, dtype=float)
        frame = result.data["error_rate"]
        computed = frame[f"Overall.ER_{distance}"].to_numpy()
        assert computed.shape == expected.shape[-1:], f"{dataset} {distance}"
        assert np.allclose(
            computed, expected[overall], atol=ATOL
        ), f"{dataset} {distance}"
        if result.data["error_rate_sd"] is not None:
            deviation = result.data["error_rate_sd"][f"Overall.ER_{distance}"]
            assert deviation.shape == expected.shape[-1:], f"{dataset} {distance}"
            if assessment.weighted_vote_error_rate_sd:
                assert np.allclose(
                    deviation.to_numpy(), expected[overall - 1], atol=ATOL
                ), f"{dataset} {distance} sd"


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_tuning_plot_of_the_blocks_matches_r(dataset):
    """The error rates that the tuning plot draws are the ones of R."""
    from pythomics.models.block_assess import tune_block_plsda
    from pythomics.visualizations.plot_tune import plot_tune

    fixture = _tune_fixture(dataset)
    variant = fixture["variants"]["BER_weighted"]
    blocks, classes = _blocks(dataset)
    # The selection of breast.TCGA uses a deterministic subset of the
    # variables, as the reference does.
    blocks = {
        name: values[list(fixture["blocks"][name]["names"])]
        for name, values in blocks.items()
    }
    ncomp = fixture["ncomp"]
    nrepeat = fixture["nrepeat"]
    n_folds = len(variant["folds"][0])
    values = variant["initialisation"]
    initialisations = []
    base = 0
    for component in range(1, ncomp + 1):
        level = []
        for repetition in range(nrepeat):
            folds = []
            for fold in range(n_folds):
                start = base + (repetition * n_folds + fold) * component
                folds.append(
                    [
                        [np.asarray(vector, dtype=float) for vector in item]
                        for item in values[start : start + component]
                    ]
                )
            level.append(folds)
        initialisations.append(level)
        base += nrepeat * n_folds * component
    folds_list = [
        [
            [
                np.asarray(fold, dtype=int)
                for fold in variant["folds"][component * nrepeat + repetition]
            ]
            for repetition in range(nrepeat)
        ]
        for component in range(ncomp)
    ]
    outcome = tune_block_plsda(
        blocks,
        Y=classes,
        ncomp=ncomp,
        test_keepX=fixture["test_keepX"],
        design=fixture["design"],
        validation="Mfold",
        nrepeat=nrepeat,
        dist=("max.dist",),
        measure="BER",
        weighted=True,
        folds_list=folds_list,
        initialisations=initialisations,
    )

    result = plot_tune(outcome)
    reference = variant["error_rate"]
    for index, component in enumerate(result.data["components"]):
        expected = np.asarray(reference, dtype=float)[:, index]
        frame = result.data["frames"][component]
        # The candidates are sorted by decreasing error rate.
        assert np.allclose(
            np.sort(expected)[::-1], frame["error"].to_numpy(), atol=ATOL
        ), f"{dataset} {component}"
