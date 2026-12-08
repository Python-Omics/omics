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
import pandas as pd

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


def folds(entry) -> list[np.ndarray]:
    """Return the partitions of one fold set."""
    return [np.atleast_1d(np.asarray(fold, dtype=int)) for fold in entry]


def fold_sets(entries) -> list[list[np.ndarray]]:
    """Return the partitions of every repetition."""
    return [folds(entry) for entry in entries]


def color_difference(expected: str, actual: str) -> int:
    """Return the largest difference of two hexadecimal colours.

    The palette of the network is interpolated in the CIELAB space, so the
    channels of the colours can differ by one unit.
    """
    first = expected.lstrip("#")
    second = actual.lstrip("#")
    if len(first) == 8:
        first = first[:6]
    if len(second) == 8:
        second = second[:6]
    channels = [
        abs(int(first[index : index + 2], 16) - int(second[index : index + 2], 16))
        for index in (0, 2, 4)
    ]
    return max(channels)


def check_background(outcome, reference: dict, label: str) -> None:
    """Compare the predicted background with a fixture."""
    expected = np.asarray(reference["grid"], dtype=float)
    assert difference(expected, outcome.grid.to_numpy()) <= ATOL, label
    computed = outcome.classes.to_numpy()
    assert computed.shape[1] == len(reference["cls"][0]), label
    for index, row in enumerate(reference["cls"]):
        assert [str(value) for value in row] == [
            str(value) for value in computed[index]
        ], f"{label} {index}"
    for level, polygon in reference["polygons"].items():
        if polygon is None:
            assert level not in outcome.polygons, f"{label} {level}"
            continue
        assert level in outcome.polygons, f"{label} {level}"
        expected_polygon = np.asarray(polygon, dtype=float)
        computed_polygon = outcome.polygons[level].to_numpy()
        assert expected_polygon.shape == computed_polygon.shape, f"{label} {level}"
        assert difference(expected_polygon, computed_polygon) <= ATOL, f"{label} {level}"


def check_network(outcome, reference: dict, label: str) -> None:
    """Compare the similarity matrix and the edges of a network."""
    expected = np.asarray(reference["M"], dtype=float)
    computed = outcome.data["M"].to_numpy()
    assert expected.shape == computed.shape, label
    assert difference(expected, computed) <= ATOL, label
    assert list(outcome.data["M"].index) == [
        str(value) for value in reference["M_names"]["rownames"]
    ], label
    assert list(outcome.data["M"].columns) == [
        str(value) for value in reference["M_names"]["colnames"]
    ], label
    expected_edges = {
        (str(source), str(target)): (float(weight), str(color))
        for source, target, weight, color in zip(
            reference["edges"]["from"],
            reference["edges"]["to"],
            reference["edges"]["weight"],
            reference["edges"]["color"],
        )
    }
    computed_edges = {
        (str(row["from"]), str(row["to"])): (float(row["weight"]), str(row["color"]))
        for _, row in outcome.data["edges"].iterrows()
    }
    assert set(expected_edges) == set(computed_edges), label
    for key, (weight, color) in expected_edges.items():
        assert abs(weight - computed_edges[key][0]) <= ATOL, f"{label} {key}"
        assert color_difference(color, computed_edges[key][1]) <= 2, f"{label} {key}"
    expected_nodes = {
        str(name): str(group)
        for name, group in zip(
            reference["vertices"]["name"], reference["vertices"]["group"]
        )
    }
    computed_nodes = {
        str(row["name"]): str(row["group"])
        for _, row in outcome.data["nodes"].iterrows()
    }
    assert expected_nodes == computed_nodes, label


def check_arrow(outcome, reference: dict, label: str) -> None:
    """Compare the coordinates of the arrows with a fixture."""
    frame = outcome.data["arrows"]
    assert [str(value) for value in frame["sample"]] == [
        str(value) for value in reference["names"]
    ], label
    for column in ("x_X", "y_X", "x_Y", "y_Y"):
        assert difference(
            reference["df"][column], frame[column].to_numpy()
        ) <= ATOL, f"{label} {column}"
    assert [str(value) for value in frame["group"]] == [
        str(value) for value in reference["group"]
    ], label


def check_perf_measures(outcome, reference: dict, label: str) -> None:
    """Compare the plotted measures of a regression performance."""
    computed = outcome.data["measures"]
    for criterion, values in reference["measures"].items():
        selected = computed[computed["measure"] == criterion]
        if selected.empty:
            continue
        assert len(selected) == len(values["feature"]), f"{label} {criterion}"
        assert [str(value) for value in selected["feature"]] == [
            str(value) for value in values["feature"]
        ], f"{label} {criterion}"
        assert [str(value) for value in selected["comp"]] == [
            str(value) for value in values["comp"]
        ], f"{label} {criterion}"
        assert difference(values["mean"], selected["mean"].to_numpy()) <= ATOL, (
            f"{label} {criterion}"
        )
        assert difference(values["sd"], selected["sd"].to_numpy()) <= ATOL, (
            f"{label} {criterion}"
        )


def check_perf_error_rate(outcome, reference: dict, label: str) -> None:
    """Compare the plotted error rates of a discriminant performance."""
    computed = outcome.data["error_rate"]
    distances = [str(value) for value in reference["distances"]]
    for measure, values in reference["error_rate"].items():
        expected = np.asarray(values, dtype=float)
        actual = computed[[f"{measure}_{distance}" for distance in distances]].to_numpy()
        assert difference(expected, actual) <= ATOL, f"{label} {measure}"
    computed_sd = outcome.data["error_rate_sd"]
    for measure, values in reference["error_rate_sd"].items():
        expected = np.asarray(values, dtype=float)
        actual = computed_sd[[f"{measure}_{distance}" for distance in distances]].to_numpy()
        assert difference(expected, actual) <= ATOL, f"{label} {measure}"


def check_tune_error_rate(outcome, reference: dict, label: str) -> None:
    """Compare the plotted error rates of a discriminant tuning."""
    assert difference(
        reference["error_rate"], outcome.data["error_rate"].to_numpy()
    ) <= ATOL, label
    assert difference(
        reference["error_rate_sd"], outcome.data["error_rate_sd"].to_numpy()
    ) <= ATOL, label
    assert [int(value) for value in outcome.data["optimum"]["keep_x"]] == [
        int(value) for value in reference["choice_keep_x"]
    ], label


def check_tune_measure(outcome, reference: dict, label: str) -> None:
    """Compare the plotted criterion of a regression tuning."""
    expected = pd.DataFrame(
        {
            "comp": reference["comp"],
            "keepX": reference["keep_x"],
            "keepY": reference["keep_y"],
            "V": reference["V"],
            "measure": reference["measure"],
            "optimum.keepA": reference["optimum"],
            "mean": reference["mean"],
            "sd": reference["sd"],
        }
    )
    expected = expected[expected["measure"] == outcome.data["measure"]]
    order = ["comp", "keepX", "keepY", "V", "measure"]
    expected = expected.sort_values(order, kind="stable").reset_index(drop=True)
    computed = outcome.data["measure_pred"]
    computed = computed.sort_values(order, kind="stable").reset_index(drop=True)
    assert len(expected) == len(computed), label
    assert difference(expected["mean"].to_numpy(), computed["mean"].to_numpy()) <= ATOL, label
    assert difference(expected["sd"].to_numpy(), computed["sd"].to_numpy()) <= ATOL, label
    assert [bool(value) for value in expected["optimum.keepA"]] == [
        bool(value) for value in computed["optimum.keepA"]
    ], label


def compare_assessment_plots(dataset: str, fixture: dict) -> None:
    """Compare the performance, tuning, network and arrow plots.

    The comparisons are the ones of the new plots of the session: the
    predicted background of the discriminant models, the network and the
    arrows of the canonical models, and the plots of the performance and of
    the tuning.
    """
    from pythomics.datasets import load_liver_toxicity
    from pythomics.models import pls
    from pythomics.tools.perf import perf_pls, perf_plsda
    from pythomics.tools.tune_pls import tune_spls, tune_splsda
    from pythomics.visualizations import (
        background_predict,
        network,
        plot_arrow,
        plot_perf,
        plot_tune,
    )

    models = build_models(dataset)

    for name, key in (
        ("background_plsda", "plsda"),
        ("background_splsda", "splsda"),
        ("background_centroids", "plsda"),
        ("background_mahalanobis", "plsda"),
    ):
        if name not in fixture:
            continue
        reference = fixture[name]
        dist = "max.dist"
        if "centroids" in name:
            dist = "centroids.dist"
        elif "mahalanobis" in name:
            dist = "mahalanobis.dist"
        outcome = background_predict(
            models[key][0],
            comp_predicted=reference["comp_predicted"],
            dist=dist,
            resolution=reference["resolution"],
        )
        check_background(outcome, reference, f"{dataset} {name}")

    if "network" in fixture:
        model = models["rcc"][0]
        outcome = network(
            model, comp=(1, 2), cutoff=fixture["network"]["cutoff"]
        )
        check_network(outcome, fixture["network"], f"{dataset} network")

    if "arrow" in fixture:
        outcome = plot_arrow(models["rcc"][0], comp=(1, 2))
        check_arrow(outcome, fixture["arrow"], f"{dataset} arrow")

    if "perf_pls" in fixture:
        reference = fixture["perf_pls"]
        if dataset == "liver":
            data = load_liver_toxicity()
            X = data.gene.iloc[:, :200]
            Y = data.clinic[["BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L."]]
            model = pls(X, Y, ncomp=2)
        else:
            model = models["pls"][0]
        assessment = perf_pls(
            model, folds_list=fold_sets(reference["folds"]), nrepeat=3
        )
        for criterion in reference["measures"]:
            outcome = plot_perf(assessment, criterion=criterion)
            check_perf_measures(outcome, reference, f"{dataset} perf_pls")

    if "perf_plsda" in fixture:
        reference = fixture["perf_plsda"]
        assessment = perf_plsda(
            models["plsda"][0],
            folds_list=fold_sets(reference["folds"]),
            dist="all",
            nrepeat=3,
        )
        outcome = plot_perf(assessment)
        check_perf_error_rate(outcome, reference, f"{dataset} perf_plsda")

    if "tune_splsda" in fixture:
        reference = fixture["tune_splsda"]
        model = models["splsda"][0]
        partitions = [
            [folds(entry) for entry in component] for component in reference["folds"]
        ]
        tuning = tune_splsda(
            model.X,
            model.classes,
            ncomp=2,
            keep_x_grid=reference["keep_x_grid"],
            measure="BER",
            dist="max.dist",
            folds_list=partitions,
            nrepeat=3,
        )
        outcome = plot_tune(tuning)
        check_tune_error_rate(outcome, reference, f"{dataset} tune_splsda")

    if "tune_spls" in fixture:
        reference = fixture["tune_spls"]
        data = load_liver_toxicity()
        X = data.gene.iloc[:, :200]
        Y = data.clinic[["BUN.mg.dL.", "ALT.IU.L.", "AST.IU.L."]]
        partitions = [
            [[folds(entry) for entry in candidate] for candidate in component]
            for component in reference["folds"]
        ]
        tuning = tune_spls(
            X,
            Y,
            keep_x_grid=reference["keep_x_grid"],
            keep_y_grid=reference["keep_y_grid"],
            ncomp=2,
            folds_list=partitions,
            nrepeat=3,
        )
        outcome = plot_tune(tuning)
        check_tune_measure(outcome, reference, f"{dataset} tune_spls")
