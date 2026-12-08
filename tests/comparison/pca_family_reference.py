# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared models and comparisons of the PCA family against mixOmics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pythomics.datasets import (
    load_diverse_16S,
    load_liver_toxicity,
    load_multidrug,
    load_nutrimouse,
    load_srbct,
)
from pythomics.tools.ipca import ipca, sipca
from pythomics.tools.spca import spca
from pythomics.tools.tune_pca import tune_pca, tune_spca

ATOL = 1e-6
DATASETS = ("multidrug", "liver", "srbct", "nutrimouse", "diverse16S")
LIVER_GENES = sorted(set(list(range(1, 121)) + list(range(500, 561)) + list(range(1200, 1261))))
SRBCT_GENES = sorted(set(list(range(1, 121)) + list(range(400, 461)) + list(range(900, 961))))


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

    The sign of the components of the decomposition is arbitrary; the columns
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


def groups(values: int, levels: int) -> np.ndarray:
    """Return a cyclic group of every sample, as the fixtures of mixOmics do."""
    labels = np.array([chr(ord("a") + index) for index in range(levels)], dtype=object)
    return labels[np.arange(values) % levels]


def liver_block():
    """Return the gene block and the clinical block of the liver data."""
    dataset = load_liver_toxicity()
    genes = dataset.gene.iloc[:, [gene - 1 for gene in LIVER_GENES]]
    clinical = dataset.clinic[["BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L."]]
    return genes, clinical


def build_models(dataset: str) -> dict:
    """Return the fitted models of one dataset and their sample groups.

    Parameters
    ----------
    dataset : str
        Name of the dataset.

    Returns
    -------
    dict
        The models and their groups, keyed by the name of the model.
    """
    if dataset == "multidrug":
        data = load_multidrug()
        block = data.ABC_trans
        group = groups(len(block), 3)
        return {
            "spca": (spca(block, ncomp=2, keepX=[5, 3]), group),
            "tune_pca": (tune_pca(block, ncomp=3), group),
        }
    if dataset == "liver":
        block, _ = liver_block()
        group = groups(len(block), 3)
        multilevel = np.repeat(np.arange(len(block) // 2), 2)
        return {
            "spca": (spca(block, ncomp=2, keepX=[10, 5]), group),
            "spca_unscaled": (
                spca(block, ncomp=2, keepX=[10, 5], scale=False),
                group,
            ),
            "spca_multilevel": (
                spca(block, ncomp=2, keepX=[10, 5], multilevel=multilevel),
                group,
            ),
            "ipca": (ipca(block, ncomp=2), group),
            "ipca_parallel": (ipca(block, ncomp=2, mode="parallel"), group),
            "ipca_exp": (ipca(block, ncomp=2, fun="exp"), group),
            "ipca_ncomp3": (ipca(block, ncomp=3), group),
            "sipca": (sipca(block, ncomp=2, keepX=[10, 5]), group),
            "sipca_parallel": (
                sipca(block, ncomp=2, keepX=[10, 5], mode="parallel"),
                group,
            ),
            "sipca_exp": (sipca(block, ncomp=2, keepX=[10, 5], fun="exp"), group),
            "sipca_ncomp3": (
                sipca(block, ncomp=3, keepX=[10, 5, 5]),
                group,
            ),
            "tune_pca": (tune_pca(block, ncomp=3), group),
        }
    if dataset == "diverse16S":
        data = load_diverse_16S()
        block = data.data_TSS
        group = groups(len(block), 2)
        return {
            "spca_clr": (
                spca(block, ncomp=2, keepX=[10, 5], logratio="CLR"),
                group,
            ),
        }
    if dataset == "srbct":
        data = load_srbct()
        block = data.gene.iloc[:, [gene - 1 for gene in SRBCT_GENES]]
        group = groups(len(block), 2)
        return {
            "spca": (spca(block, ncomp=2, keepX=[10, 5]), group),
        }
    if dataset == "nutrimouse":
        data = load_nutrimouse()
        block = data.lipid
        group = groups(len(block), 4)
        return {
            "spca": (spca(block, ncomp=2, keepX=[10, 5]), group),
            "tune_pca": (tune_pca(block, ncomp=3), group),
        }
    raise ValueError(f"unknown dataset: {dataset!r}")


def check_model(result, reference: dict, label: str) -> None:
    """Compare the output of a decomposition with the reference."""
    if reference.get("keepX"):
        assert [int(value) for value in result.keepX] == [
            int(value) for value in reference["keepX"]
        ], label
    if reference.get("iter"):
        assert [int(value) for value in result.iter] == [
            int(value) for value in reference["iter"]
        ], label
    assert difference(
        reference["prop_expl_var"], np.asarray(result.prop_expl_var["X"], dtype=float)
    ) <= ATOL, label
    if reference.get("cum_var"):
        assert difference(
            reference["cum_var"], np.asarray(result.cum_var, dtype=float)
        ) <= ATOL, label
    loadings = np.asarray(result.loadings["X"].to_numpy(), dtype=float)
    variates = np.asarray(result.variates["X"].to_numpy(), dtype=float)
    expected_loadings = np.asarray(reference["loadings"], dtype=float).T
    expected_variates = np.asarray(reference["variates"], dtype=float).T
    assert expected_loadings.shape == loadings.shape, label
    assert expected_variates.shape == variates.shape, label
    assert not sign_flips(expected_loadings, loadings), label
    assert not sign_flips(expected_variates, variates), label
    assert difference(expected_loadings, loadings) <= ATOL, label
    assert difference(expected_variates, variates) <= ATOL, label
    if reference.get("kurtosis") is not None:
        assert difference(
            reference["kurtosis"], np.asarray(result.kurtosis, dtype=float)
        ) <= ATOL, label
    if reference.get("unmixing") is not None:
        unmixing = np.asarray(result.unmixing.to_numpy(), dtype=float).T
        mixing = np.asarray(result.mixing.to_numpy(), dtype=float).T
        assert difference(
            np.asarray(reference["unmixing"], dtype=float), unmixing
        ) <= ATOL, label
        assert difference(
            np.asarray(reference["mixing"], dtype=float), mixing
        ) <= ATOL, label


def check_tune_pca(result, reference: dict, label: str) -> None:
    """Compare the output of the tuning of a PCA with the reference."""
    assert difference(
        reference["prop_expl_var"], np.asarray(result.prop_expl_var["X"], dtype=float)
    ) <= ATOL, label
    assert difference(
        reference["cum_var"], np.asarray(result.cum_var, dtype=float)
    ) <= ATOL, label
    assert difference(
        reference["sdev"], np.asarray(result.sdev, dtype=float)
    ) <= ATOL, label


def check_tune_spca(result, reference: dict, label: str) -> None:
    """Compare the output of the tuning of a sparse PCA with the reference."""
    for index, (name, frame) in enumerate(result.cor_comp.items()):
        expected = reference["cor_comp"][index]
        assert [int(value) for value in frame["keepX"]] == [
            int(value) for value in expected["keepX"]
        ], label
        assert difference(
            expected["cor_mean"], frame["cor.mean"].to_numpy()
        ) <= ATOL, label
        assert difference(expected["cor_sd"], frame["cor.sd"].to_numpy()) <= ATOL, label
        assert [bool(value) for value in frame["opt.keepX"].fillna(False)] == [
            bool(value) for value in expected["opt_keepX"]
        ], label
    if isinstance(reference["choice_keepX"], list):
        assert [int(value) for value in result.choice_keep_x] == [
            int(value) for value in reference["choice_keepX"]
        ], label
    else:
        assert str(result.choice_keep_x) == str(reference["choice_keepX"]), label


def fold_sets(reference: dict):
    """Return the test folds of every component and candidate."""
    folds = []
    for component in reference["folds"]:
        candidates = []
        for candidate in component:
            repetitions = []
            for repetition in candidate:
                repetitions.append(
                    [np.asarray(fold, dtype=int) for fold in repetition]
                )
            candidates.append(repetitions)
        folds.append(candidates)
    return folds
