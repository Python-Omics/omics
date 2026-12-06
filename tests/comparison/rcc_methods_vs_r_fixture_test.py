# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Fixture-based comparison of RCC summary/plot methods against R/mixOmics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pythomics.models.rcc import rcc
from pythomics.models.rcc_methods import (
    cim_rcc,
    cim_rcc_matrix,
    cor_pairwise,
    indiv_coordinates_rcc,
    loadings_rcc,
    summary_rcc,
    var_coordinates_rcc,
)
from pythomics.visualizations._ellipse import ellipse_coordinates

FIXTURE = json.loads(
    (Path(__file__).parent / "r_reference" / "rcc_fixtures.json").read_text(
        encoding="utf-8"
    )
)
ATOL = 1e-8


def _matrix(value):
    return np.asarray(value, dtype=float)


def _frame_matrix(reference):
    return _matrix(reference["values"])


def _align_sign(result, reference):
    fit = reference["fit"]
    for block in ("x", "y"):
        expected = _matrix(fit[f"variates_{block}"])
        actual = np.asarray(getattr(result, f"variates_{block}"), dtype=float)
        signs = np.where(np.sum(expected * actual, axis=0) < 0, -1.0, 1.0)
        setattr(result, f"variates_{block}", actual * signs)
        coefficients = f"{block}coef"
        setattr(
            result,
            coefficients,
            np.asarray(getattr(result, coefficients), dtype=float) * signs,
        )
    return result


def _fit(dataset):
    block = FIXTURE[dataset]
    methods = block["methods"]
    fit = methods["fit"]
    X = pd.DataFrame(
        _matrix(block["X"]),
        columns=fit["x_names"],
        index=fit["sample_names"] or None,
    )
    Y = pd.DataFrame(
        _matrix(block["Y"]),
        columns=fit["y_names"],
        index=fit["sample_names"] or None,
    )
    result = rcc(
        X,
        Y,
        ncomp=methods["ncomp"],
        lambda1=methods["lambdas"][0],
        lambda2=methods["lambdas"][1],
    )
    return _align_sign(result, methods)


def _compare(label, actual, expected):
    np.testing.assert_allclose(
        _matrix(actual),
        _matrix(expected),
        atol=ATOL,
        rtol=0,
        equal_nan=True,
        err_msg=label,
    )


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
def test_summary_no_cutoff_matches_r(dataset):
    reference = FIXTURE[dataset]["methods"]["summary"]["no_cutoff"]
    summary = summary_rcc(_fit(dataset))
    _compare("can.cor", summary.cor, reference["can_cor"])
    assert summary.can_cor is not None
    assert list(summary.can_cor.index) == [f"{i}th" for i in range(1, len(summary.cor) + 1)]
    assert summary.keep == reference["keep"]
    for key, actual in (
        ("cm_x_own", summary.communalities["Cm.X"]["own"]),
        ("cm_x_opp", summary.communalities["Cm.X"]["opp"]),
        ("cm_y_own", summary.communalities["Cm.Y"]["own"]),
        ("cm_y_opp", summary.communalities["Cm.Y"]["opp"]),
        ("rd_x_own", summary.redundance["Rd.X"]["own"]),
        ("rd_x_opp", summary.redundance["Rd.X"]["opp"]),
        ("rd_y_own", summary.redundance["Rd.Y"]["own"]),
        ("rd_y_opp", summary.redundance["Rd.Y"]["opp"]),
    ):
        expected = reference[key]
        _compare(f"{key} values", actual.to_numpy(), _frame_matrix(expected))
        assert list(actual.index) == expected["rownames"]
        assert list(actual.columns) == expected["colnames"]


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
def test_summary_cutoff_and_error_match_r(dataset):
    methods = FIXTURE[dataset]["methods"]
    expected = methods["summary"]["cutoff_0_5"]
    summary = summary_rcc(_fit(dataset), cutoff=0.5)
    assert summary.keep == expected["keep"]
    for key, actual in (
        ("cm_x_own", summary.communalities["Cm.X"]["own"]),
        ("cm_x_opp", summary.communalities["Cm.X"]["opp"]),
        ("cm_y_own", summary.communalities["Cm.Y"]["own"]),
        ("cm_y_opp", summary.communalities["Cm.Y"]["opp"]),
    ):
        _compare(f"cutoff {key}", actual.to_numpy(), _frame_matrix(expected[key]))
    with pytest.raises(ValueError) as exc:
        summary_rcc(_fit(dataset), cutoff=0.99)
    assert str(exc.value).strip() == methods["summary"]["cutoff_error"].strip()


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
@pytest.mark.parametrize(("key", "comp"), (("comp_1", 1), ("comp_1_2", (1, 2)), ("comp_all", None)))
def test_cim_matrix_matches_r(dataset, key, comp):
    expected = FIXTURE[dataset]["methods"]["cim"]["comp"][key]
    actual = cim_rcc_matrix(_fit(dataset), comp=comp)
    _compare(f"cim {key}", actual.to_numpy(), _frame_matrix(expected))
    assert list(actual.index) == expected["rownames"]
    assert list(actual.columns) == expected["colnames"]


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
def test_cim_cutoff_mapping_and_error_match_r(dataset):
    methods = FIXTURE[dataset]["methods"]["cim"]
    actual = cim_rcc_matrix(_fit(dataset), comp=(1, 2), cutoff=0.5)
    _compare("cim cutoff", actual.to_numpy(), _frame_matrix(methods["cutoff_0_5"]))
    with pytest.raises(ValueError) as exc:
        cim_rcc_matrix(_fit(dataset), comp=(1, 2), cutoff=0.99)
    assert str(exc.value) == methods["cutoff_error"]
    for key, mapping in (("mapping_x", "X"), ("mapping_y", "Y")):
        got = cim_rcc_matrix(_fit(dataset), comp=(1, 2), mapping=mapping, cutoff=0.5)
        _compare(f"cim {key}", got.to_numpy(), _frame_matrix(methods[key]))


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
@pytest.mark.parametrize("case", ("comp_1_2", "comp_2_3"))
def test_plot_var_coordinates_match_r(dataset, case):
    expected = FIXTURE[dataset]["methods"]["plotvar"][case]
    actual = var_coordinates_rcc(_fit(dataset), comp=tuple(expected["comp"]))
    indexed = actual.set_index(["block", "variable"])
    for block, name, x, y in zip(
        expected["block"], expected["names"], expected["x"], expected["y"]
    ):
        point = indexed.loc[(block, name)]
        _compare(f"plotVar {block}:{name} x", point["x"], [x])
        _compare(f"plotVar {block}:{name} y", point["y"], [y])


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
@pytest.mark.parametrize(
    "space", ("XY-variate", "X-variate", "Y-variate", "multi")
)
def test_plot_indiv_coordinates_match_r(dataset, space):
    expected = FIXTURE[dataset]["methods"]["plotindiv"][space]
    actual = indiv_coordinates_rcc(_fit(dataset), comp=(1, 2), rep_space=space)
    _compare(f"{space} x", actual["x"], expected["x"])
    _compare(f"{space} y", actual["y"], expected["y"])
    assert list(actual["block"]) == expected["block"]


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _as_comp(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return tuple(int(item) for item in value)


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
@pytest.mark.parametrize(
    "space", ("XY_variate", "X_variate", "Y_variate", "multi")
)
def test_plot_indiv_ellipses_match_r(dataset, space):
    expected = FIXTURE[dataset]["methods"]["ellipse"]
    reference = expected[space]
    labels = np.asarray(expected["group"], dtype=int)
    levels = [int(value) for value in reference["groups"]]
    values = _matrix(reference["values"])
    block_names = _as_list(reference["block_names"])
    expected_blocks = _as_list(reference["block"])
    rep_space = space.replace("_", "-")
    actual = indiv_coordinates_rcc(_fit(dataset), comp=(1, 2), rep_space=rep_space)
    for block_index, block_name in enumerate(block_names):
        block = actual[actual["block"] == block_name]
        block_rows = values[block_index * 100 : (block_index + 1) * 100]
        assert expected_blocks[block_index * 100 : (block_index + 1) * 100] == [
            block_name
        ] * 100
        for group_index, level in enumerate(levels):
            mask = labels == level
            coordinates = ellipse_coordinates(
                block["x"].to_numpy()[mask],
                block["y"].to_numpy()[mask],
                level=reference["level"],
            )
            np.testing.assert_allclose(
                coordinates,
                block_rows[:, [2 * group_index, 2 * group_index + 1]],
                atol=1e-6,
                rtol=0,
                err_msg=f"{dataset} {space} {block_name} group {level}",
            )


CIM_CLUSTER_CASES = tuple(FIXTURE["linnerud"]["methods"]["cim_cluster"])


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
@pytest.mark.parametrize("case", CIM_CLUSTER_CASES)
def test_cim_cluster_order_and_matrix_match_r(dataset, case):
    reference = FIXTURE[dataset]["methods"]["cim_cluster"][case]
    assert "error" not in reference
    fit = _fit(dataset)
    matrix = cim_rcc_matrix(
        fit,
        comp=_as_comp(reference["comp"]),
        mapping=reference["mapping"],
        cutoff=reference["cutoff"],
    )
    fig, ax, order = cim_rcc(
        fit,
        comp=_as_comp(reference["comp"]),
        mapping=reference["mapping"],
        cutoff=reference["cutoff"],
        cluster=reference["cluster"],
        dist_method=reference["dist_method"],
        clust_method=reference["clust_method"],
        return_order=True,
    )
    fig.canvas.draw()
    expected_rows = reference["row_ind"]
    if expected_rows is None:
        assert order["row"] is None
    else:
        np.testing.assert_array_equal(
            np.asarray(expected_rows, dtype=int) - 1, order["row"]
        )
        matrix = matrix.iloc[order["row"]]
    expected_columns = reference["col_ind"]
    if expected_columns is None:
        assert order["column"] is None
    else:
        np.testing.assert_array_equal(
            np.asarray(expected_columns, dtype=int) - 1, order["column"]
        )
        matrix = matrix.iloc[:, order["column"]]
    expected_values = _frame_matrix(reference["mat"])
    np.testing.assert_allclose(
        matrix.to_numpy(), expected_values, atol=1e-8, rtol=0
    )


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
@pytest.mark.parametrize("comp", (1, 2, 3))
@pytest.mark.parametrize("block", ("X", "Y"))
def test_loadings_match_r(dataset, block, comp):
    key = f"{block.lower()}_comp_{comp}"
    expected = FIXTURE[dataset]["methods"]["loadings"][key]
    actual = loadings_rcc(_fit(dataset), block=block, comp=comp)
    assert list(actual["variable"]) == expected["name"]
    _compare(f"{key} values", actual["value"], expected["value"])


@pytest.mark.parametrize("case", ("nan", "zero_variance"))
def test_cor_pairwise_matches_r(case):
    expected = FIXTURE["cor_pairwise"][case]
    actual = cor_pairwise(expected["X"], expected["Y"])
    _compare(f"cor_pairwise {case}", actual, expected["expected"])


@pytest.mark.parametrize("dataset", ("linnerud", "nutrimouse"))
def test_r_reference_notes_are_documented(dataset):
    notes = FIXTURE[dataset]["methods"]["notes"]
    assert notes["summary_has_ncomp_arg"] is False
    assert notes["cim_has_plot_arg"] is False
    assert "selectVar" in notes["plotLoadings_rcc_error"]
