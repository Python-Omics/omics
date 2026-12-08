# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared models and comparisons of the plot tests against mixOmics."""

from __future__ import annotations

import numpy as np

from pythomics.datasets import (
    load_linnerud,
    load_liver_toxicity,
    load_multidrug,
    load_nutrimouse,
    load_srbct,
)
from pythomics.models import pls, plsda, rcc, splsda
from pythomics.tools import pca

ATOL = 1e-6
DATASETS = ("linnerud", "nutrimouse", "srbct", "liver", "multidrug")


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


def groups(values: int, levels: int) -> np.ndarray:
    """Return a cyclic group of every sample, as the fixtures of mixOmics do."""
    labels = np.array([chr(ord("a") + index) for index in range(levels)], dtype=object)
    return labels[np.arange(values) % levels]


def build_models(dataset: str) -> dict:
    """Return the fitted models of one dataset and their sample groups."""
    if dataset == "linnerud":
        data = load_linnerud()
        X, Y = data.exercise, data.physiological
        group = groups(len(X), 3)
        return {
            "pls": (pls(X, Y, ncomp=2), group),
            "rcc": (rcc(X, Y, ncomp=2, lambda1=0.1, lambda2=0.1), group),
        }
    if dataset == "nutrimouse":
        data = load_nutrimouse()
        X, y = data.lipid, data.diet
        return {
            "plsda": (plsda(X, y, ncomp=2), None),
            "splsda": (splsda(X, y, ncomp=2, keep_x=[5, 3]), None),
            "pca": (pca(X, ncomp=2), groups(len(X), 4)),
        }
    if dataset == "srbct":
        data = load_srbct()
        genes = sorted(set(list(range(1, 61)) + list(range(200, 241))))
        X = data.gene.iloc[:, [gene - 1 for gene in genes]]
        return {
            "plsda": (plsda(X, data.label, ncomp=2), None),
            "splsda": (splsda(X, data.label, ncomp=2, keep_x=[5, 3]), None),
        }
    if dataset == "liver":
        data = load_liver_toxicity()
        X = data.gene.iloc[:, :200]
        return {"pca": (pca(X, ncomp=2, scale=False), groups(len(X), 4))}
    if dataset == "multidrug":
        data = load_multidrug()
        X = data.ABC_trans
        return {"pca": (pca(X, ncomp=2, scale=True), groups(len(X), 3))}
    raise ValueError(f"unknown dataset: {dataset!r}")


def _panel_label(outcome, panel: str) -> str:
    """Return the block label that mixOmics uses for a panel."""
    if panel == "XY-variate" or len(outcome.data["coordinates"]) == 1:
        return "PlotIndiv"
    return f"Block: {panel}"


def _aligned(outcome, panel: str, reference: dict, label: str):
    """Return the fixture rows and the coordinates aligned on the sample names."""
    rows = [index for index, block in enumerate(reference["df_block"]) if block == label]
    names = [str(reference["df_names"][index]) for index in rows]
    frame = outcome.data["coordinates"][panel]
    missing = [name for name in names if name not in frame.index]
    assert not missing, f"missing samples: {missing[:5]}"
    return rows, names, frame.loc[names]


def check_indiv(outcome, reference: dict, label: str) -> None:
    """Compare the data of a sample plot with a fixture."""
    for panel in outcome.data["coordinates"]:
        block_label = _panel_label(outcome, panel)
        rows, names, frame = _aligned(outcome, panel, reference, block_label)
        expected_x = [reference["df"]["x"][index] for index in rows]
        expected_y = [reference["df"]["y"][index] for index in rows]
        assert difference(expected_x, frame["x"].to_numpy()) <= ATOL, label
        assert difference(expected_y, frame["y"].to_numpy()) <= ATOL, label

        sample_groups = outcome.data["group"]
        colors = dict(zip(sample_groups.index, outcome.data["colors"]))
        assert [str(reference["df_group"][index]) for index in rows] == [
            str(sample_groups.loc[name]) for name in names
        ], label
        assert [str(reference["df_col"][index]) for index in rows] == [
            str(colors[name]) for name in names
        ], label

        centroids = outcome.data["centroid"].get(panel, {})
        ellipses = outcome.data["ellipse"].get(panel, {})
        ellipse_rows = [
            index
            for index, block in enumerate(reference["df_ellipse_block"])
            if block == block_label
        ]
        for index, level in enumerate(str(value) for value in reference["levels"]):
            level_rows = [
                row for row in rows if str(reference["df_group"][row]) == level
            ]
            if level_rows and level in centroids:
                expected = [
                    reference["df_x0"][level_rows[0]],
                    reference["df_y0"][level_rows[0]],
                ]
                assert difference(expected, centroids[level]) <= ATOL, f"{label} {level}"
            if ellipse_rows and level in ellipses:
                expected = np.column_stack(
                    (
                        [
                            reference["df_ellipse"][f"Col{2 * index + 1}"][row]
                            for row in ellipse_rows
                        ],
                        [
                            reference["df_ellipse"][f"Col{2 * index + 2}"][row]
                            for row in ellipse_rows
                        ],
                    )
                )
                assert difference(expected, ellipses[level]) <= ATOL, f"{label} {level}"


def normalise_selection(selected: dict) -> dict:
    """Return the selection of a model keyed by block."""
    if "X" in selected and isinstance(selected["X"], dict):
        return {block: selected[block] for block in ("X", "Y") if block in selected}
    return {"X": selected}


def check_var(outcome, reference: dict, label: str) -> None:
    """Compare the correlations of a variable plot with a fixture."""
    blocks = reference["block"]
    variables = reference["variables"]
    for block in dict.fromkeys(blocks):
        rows = [index for index, value in enumerate(blocks) if value == block]
        frame = outcome.data["correlations"][block]
        expected_names = [str(variables[index]) for index in rows]
        assert list(frame.index) == expected_names, f"{label} {block}"
        expected_x = [reference["df"]["x"][index] for index in rows]
        expected_y = [reference["df"]["y"][index] for index in rows]
        assert difference(expected_x, frame.iloc[:, 0].to_numpy()) <= ATOL, label
        assert difference(expected_y, frame.iloc[:, 1].to_numpy()) <= ATOL, label
        assert outcome.data["colors"][block] == [
            str(reference["col"][index]) for index in rows
        ], label


def check_loadings(outcome, reference: dict, label: str, block: str | None = None) -> None:
    """Compare the importance of a loading plot with a fixture."""
    if reference["kind"] == "data.frame":
        assert outcome.data["variables"] == [
            str(value) for value in reference["variables"][0]
        ], label
        expected = reference["df"][0]["importance"]
        assert difference(
            expected, outcome.data["loadings"].iloc[:, 0].to_numpy()
        ) <= ATOL, label
        return
    index = reference["blocks"].index(block)
    expected = reference["df"][index]["importance"]
    assert difference(
        expected, outcome.data["loadings"].iloc[:, 0].to_numpy()
    ) <= ATOL, label


def check_loadings_contributions(outcome, reference: dict, label: str) -> None:
    """Compare the contributions and colours of a loading plot with a fixture."""
    index = 0
    assert outcome.data["variables"] == [
        str(value) for value in reference["variables"][index]
    ], label
    assert difference(
        reference["df"][index]["importance"],
        outcome.data["loadings"].iloc[:, 0].to_numpy(),
    ) <= ATOL, label
    for level in outcome.data["contributions"].columns:
        assert difference(
            reference["df"][index][level],
            outcome.data["contributions"][level].to_numpy(),
        ) <= ATOL, label
    assert list(outcome.data["groups"]) == [
        str(value) for value in reference["group"][index]
    ], label
    assert list(outcome.data["contribution_colors"]) == [
        str(value) for value in reference["col"][index]
    ], label


def check_select_var(selected: dict, reference: dict, label: str) -> None:
    """Compare the selection of the variables with a fixture."""
    selected = normalise_selection(selected)
    flat = not isinstance(reference["names"][0], list)
    blocks = ["X"] if flat else reference["blocks"]
    for index, block in enumerate(blocks):
        expected_names = reference["names"] if flat else reference["names"][index]
        expected_values = reference["values"] if flat else reference["values"][index]
        computed = selected[block]
        assert [str(value) for value in computed["name"]] == [
            str(value) for value in expected_names
        ], f"{label} {block}"
        assert difference(
            expected_values,
            np.asarray(computed["value"]["value.var"], dtype=float).ravel(),
        ) <= ATOL, label
