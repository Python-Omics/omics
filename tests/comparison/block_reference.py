# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared models and comparisons of the block models against mixOmics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pythomics.datasets import load_breast_tcga, load_linnerud, load_nutrimouse
from pythomics.models.block import block_pls, block_plsda, block_spls, block_splsda

# mixOmics initialises the loadings of the block models with an approximate
# singular value decomposition whose sign is randomised, so the reference
# needs the same initialisation to be reproduced; the comparison injects it.
# The algorithm stops when the loadings change by less than 1e-6, and the
# arithmetic of the two libraries differs in the last bits, so the variates
# agree up to 1e-4; see tests/comparison/analyse_block_initialisation.R.
ATOL = 1e-6
DATASETS = ("nutrimouse", "linnerud", "breast.TCGA")


def difference(expected, actual) -> float:
    """Return the maximum absolute difference of two arrays, ignoring NaNs."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    assert expected.shape == actual.shape, (expected.shape, actual.shape)
    differing_nans = np.isnan(expected) ^ np.isnan(actual)
    if differing_nans.any():
        return np.inf
    both_nan = np.isnan(expected) & np.isnan(actual)
    return float(np.max(np.where(both_nan, 0.0, np.abs(expected - actual))))


def sign_flips(expected, actual) -> list[int]:
    """Return the columns whose sign differs from the reference.

    The sign of the components of a decomposition is arbitrary; the columns
    whose values are the opposite of the ones of the reference are reported.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    flips = []
    for index in range(expected.shape[1]):
        if difference(expected[:, index], actual[:, index]) <= ATOL:
            continue
        if difference(expected[:, index], -actual[:, index]) <= ATOL:
            flips.append(index)
    return flips


def align(expected, actual) -> tuple[np.ndarray, list[int]]:
    """Return the actual values with the sign of the reference.

    The columns whose sign differs are flipped, and the flipped columns are
    returned.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    flips = sign_flips(expected, actual)
    aligned = actual.copy()
    for index in flips:
        aligned[:, index] = -aligned[:, index]
    return aligned, flips


def nutrimouse_blocks():
    """Return the gene and the lipid blocks of the nutrimouse data."""
    dataset = load_nutrimouse()
    blocks = {
        "gene": dataset.gene.iloc[:, :40],
        "lipid": dataset.lipid.iloc[:, :20],
    }
    response = dataset.lipid.iloc[:, :3]
    return blocks, response, dataset.diet


def linnerud_blocks():
    """Return the exercise and the physiological blocks of the linnerud data."""
    dataset = load_linnerud()
    blocks = {
        "exercise": dataset.exercise,
        "physiological": dataset.physiological,
    }
    return blocks, dataset.physiological, None


def breast_tcga_blocks():
    """Return the blocks and the classes of the breast.TCGA data."""
    dataset = load_breast_tcga()
    return dataset.train_blocks, dataset.train_subtype


def breast_tcga_test_blocks():
    """Return the blocks of the test data of breast.TCGA.

    The test data hold no proteomics: the prediction is made with a block that
    is missing.
    """
    dataset = load_breast_tcga()
    return {"mrna": dataset.test_mrna, "mirna": dataset.test_mirna}


def initialisation_of(reference: dict) -> list:
    """Return the initialisation that mixOmics used for a model.

    The initialisation is a list with one entry per component; every entry
    holds the loadings of every block.
    """
    values = reference.get("initialisation")
    if not values:
        return None
    return [
        [np.asarray(item, dtype=float) for item in component]
        for component in values
    ]


def build_models(dataset: str, reference: dict | None = None) -> dict:
    """Return the fitted models of one dataset.

    Parameters
    ----------
    dataset : str
        Name of the dataset.
    reference : dict, optional
        The fixture of the dataset; the initialisation of mixOmics is injected
        when it is given.

    Returns
    -------
    dict
        The models, keyed by the name of the case.
    """
    if dataset == "nutrimouse":
        blocks, response, diet = nutrimouse_blocks()
        missing = {name: values.copy() for name, values in blocks.items()}
        missing["gene"].iloc[0, 0] = np.nan
        missing["gene"].iloc[5, 3] = np.nan
        # The modes of the algorithm need the response to be a block of the
        # data: mixOmics does not extend the number of components when the
        # response is given apart.
        with_response = dict(blocks)
        with_response["Y"] = response

        def init(name):
            return None if reference is None else initialisation_of(reference[name])

        return {
            "pls": block_pls(
                blocks,
                Y=response,
                ncomp=2,
                design=1,
                mode="regression",
                initialisation=init("pls"),
            ),
            "pls_design0": block_pls(
                blocks,
                Y=response,
                ncomp=2,
                design=0,
                mode="regression",
                initialisation=init("pls_design0"),
            ),
            "pls_canonical": block_pls(
                with_response,
                indY="Y",
                ncomp=2,
                design=1,
                mode="canonical",
                initialisation=init("pls_canonical"),
            ),
            "pls_invariant": block_pls(
                with_response,
                indY="Y",
                ncomp=2,
                design=1,
                mode="invariant",
                initialisation=init("pls_invariant"),
            ),
            "pls_classic": block_pls(
                with_response,
                indY="Y",
                ncomp=2,
                design=1,
                mode="classic",
                initialisation=init("pls_classic"),
            ),
            "spls": block_spls(
                blocks,
                Y=response,
                ncomp=2,
                keepX={"gene": [10, 5], "lipid": [5, 3]},
                keepY=[2, 2],
                design=0.1,
                mode="regression",
                initialisation=init("spls"),
            ),
            "plsda": block_plsda(
                blocks, Y=diet, ncomp=2, design=1, initialisation=init("plsda")
            ),
            "splsda": block_splsda(
                blocks,
                Y=diet,
                ncomp=2,
                keepX={"gene": [10, 5], "lipid": [5, 3]},
                design=0.1,
                initialisation=init("splsda"),
            ),
            "pls_nan": block_pls(
                missing,
                Y=response,
                ncomp=2,
                design=1,
                mode="regression",
                initialisation=init("pls_nan"),
            ),
        }
    if dataset == "linnerud":
        blocks, response, _ = linnerud_blocks()

        def init(name):
            return None if reference is None else initialisation_of(reference[name])

        return {
            "pls": block_pls(
                blocks,
                Y=response,
                ncomp=2,
                design=1,
                mode="regression",
                initialisation=init("pls"),
            ),
            "spls": block_spls(
                blocks,
                Y=response,
                ncomp=2,
                keepX={"exercise": [2, 1], "physiological": [2, 1]},
                keepY=[2, 2],
                design=1,
                mode="regression",
                initialisation=init("spls"),
            ),
        }
    if dataset == "breast.TCGA":
        blocks, subtype = breast_tcga_blocks()

        def init(name):
            return None if reference is None else initialisation_of(reference[name])

        return {
            "splsda": block_splsda(
                blocks,
                Y=subtype,
                ncomp=2,
                keepX={"mrna": [10, 5], "mirna": [5, 3], "protein": [2, 2]},
                design=0.1,
                initialisation=init("splsda"),
            ),
        }
    raise ValueError(f"unknown dataset: {dataset!r}")


def newdata_blocks(dataset: str) -> dict:
    """Return the new samples of one dataset."""
    if dataset == "nutrimouse":
        blocks, _, _ = nutrimouse_blocks()
        return {
            name: values.iloc[:5]
            for name, values in blocks.items()
        }
    if dataset == "breast.TCGA":
        return breast_tcga_test_blocks()
    blocks, _, _ = linnerud_blocks()
    return {name: values.iloc[:4] for name, values in blocks.items()}


def missing_newdata_blocks(dataset: str) -> dict:
    """Return the new samples of one dataset, without one of its blocks."""
    blocks = newdata_blocks(dataset)
    if dataset == "nutrimouse":
        return {"gene": blocks["gene"]}
    if dataset == "breast.TCGA":
        # The test data of breast.TCGA hold no proteomics.
        return blocks
    return {"exercise": blocks["exercise"]}


def reordered_newdata_blocks(dataset: str) -> dict:
    """Return the new samples of one dataset, with the blocks in another order."""
    blocks = newdata_blocks(dataset)
    return {name: blocks[name] for name in reversed(list(blocks))}


def check_model(result, reference: dict, label: str) -> list[int]:
    """Compare the output of a block model with the reference.

    The sign of the components is arbitrary, so the columns whose sign
    differs are flipped before the comparison; the flipped columns are
    returned.
    """
    flips: list[int] = []
    assert list(result.X) == list(reference["blocks"]), label
    for name in reference["blocks"]:
        expected = np.asarray(reference["variates"][name], dtype=float)
        actual = result.variates[name].to_numpy()
        aligned, columns = align(expected, actual)
        flips.extend(columns)
        assert difference(expected, aligned) <= ATOL, f"{label} variates {name}"
        expected = np.asarray(reference["loadings"][name], dtype=float)
        actual = result.loadings[name].to_numpy()
        aligned, columns = align(expected, actual)
        flips.extend(columns)
        assert difference(expected, aligned) <= ATOL, f"{label} loadings {name}"
        if reference.get("loadings_star") and name in reference["loadings_star"]:
            expected = np.asarray(reference["loadings_star"][name], dtype=float)
            actual = result.loadings_star[name].to_numpy()
            aligned, columns = align(expected, actual)
            flips.extend(columns)
            assert difference(expected, aligned) <= ATOL, (
                f"{label} loadings.star {name}"
            )
        expected = np.asarray(reference["prop_expl_var"][name], dtype=float)
        actual = np.asarray(result.prop_expl_var[name], dtype=float)
        assert difference(expected, actual) <= ATOL, f"{label} prop {name}"
    for name, values in reference["ave_x"].items():
        assert difference(
            values, result.ave["AVE_X"][name]
        ) <= ATOL, f"{label} ave {name}"
    assert difference(
        reference["ave_outer"], result.ave["AVE_outer"]
    ) <= ATOL, f"{label} ave_outer"
    assert difference(reference["weights"], result.weights.to_numpy()) <= ATOL, (
        f"{label} weights"
    )
    assert difference(reference["design"], np.asarray(result.design)) <= ATOL, (
        f"{label} design"
    )
    # The algorithm stops when the loadings change by less than 1e-6, so the
    # number of iterations can differ by a few units when the arithmetic of
    # the two libraries differs in the last bits.
    expected_iter = [int(value) for value in reference["iter"]]
    computed_iter = [int(value) for value in result.iter_]
    assert len(expected_iter) == len(computed_iter), f"{label} iter"
    assert all(
        abs(first - second) <= 5
        for first, second in zip(expected_iter, computed_iter)
    ), f"{label} iter"
    return sorted(set(flips))


def check_predict(result, reference: dict, label: str) -> list[int]:
    """Compare the predictions of a block model with the reference."""
    flips: list[int] = []
    for name, values in reference["predict"].items():
        expected = np.asarray(values[0], dtype=float)
        actual = result["predict"][name][:, :, 0]
        aligned, columns = align(expected, actual)
        flips.extend(columns)
        assert difference(expected, aligned) <= ATOL, f"{label} predict {name}"
    if reference.get("averaged"):
        expected = np.asarray(reference["averaged"][0], dtype=float)
        actual = result["AveragedPredict"][:, :, 0]
        aligned, columns = align(expected, actual)
        flips.extend(columns)
        assert difference(expected, aligned) <= ATOL, f"{label} averaged"
    if reference.get("weighted"):
        expected = np.asarray(reference["weighted"][0], dtype=float)
        actual = result["WeightedPredict"][:, :, 0]
        aligned, columns = align(expected, actual)
        flips.extend(columns)
        assert difference(expected, aligned) <= ATOL, f"{label} weighted"
    if reference.get("classes"):
        for distance, per_block in reference["classes"].items():
            computed = result["class"].get(distance, {})
            for name, values in per_block.items():
                if name not in computed:
                    continue
                for component, labels in enumerate(values):
                    assert list(computed[name][:, component]) == list(labels), (
                        f"{label} class {distance} {name} {component}"
                    )
    if reference.get("majority_vote"):
        for distance, values in reference["majority_vote"].items():
            computed = result["MajorityVote"].get(distance, {})
            for component, labels in enumerate(values):
                key = f"comp{component + 1}"
                if key not in computed:
                    continue
                assert list(computed[key]) == list(labels), (
                    f"{label} vote {distance} {component}"
                )
    if reference.get("weighted_vote"):
        for distance, values in reference["weighted_vote"].items():
            computed = result["WeightedVote"].get(distance, {})
            for component, labels in enumerate(values):
                key = f"comp{component + 1}"
                if key not in computed:
                    continue
                assert list(computed[key]) == list(labels), (
                    f"{label} weighted vote {distance} {component}"
                )
    return sorted(set(flips))
