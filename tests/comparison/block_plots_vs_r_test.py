# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the plots of the block models with mixOmics.

The test regenerates the fixtures with the real functions of mixOmics and
compares the data that the plots compute with the ones of the live R objects.
It is marked with ``r_oracle`` and is skipped when R or mixOmics is not
installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from block_plots_vs_r_fixture_test import (
    DATASETS,
    _check,
    _column_key,
    _model,
)

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = (
    Path(__file__).parent / "r_reference" / "generate_block_plot_fixtures.R"
)
FIXTURES = {"nutrimouse": "nutrimouse", "breast.TCGA": "breastTCGA"}
CUTOFF = 0.3


def _r_has_mixomics() -> bool:
    if shutil.which("Rscript") is None:
        return False
    proc = subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            'suppressPackageStartupMessages(library(mixOmics)); cat("OK")',
        ],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and "OK" in proc.stdout


pytestmark = [
    pytest.mark.r_oracle,
    pytest.mark.skipif(
        not _r_has_mixomics(),
        reason="R + mixOmics are required for the R/Python parity tests",
    ),
]


@pytest.fixture(scope="module")
def live_fixtures(tmp_path_factory):
    """Regenerate the fixtures with the installed mixOmics."""
    output = tmp_path_factory.mktemp("block_plots_live")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(output)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    return {
        name: json.loads(
            (output / f"block_plots_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_plots_of_the_blocks_match_live_r(dataset, live_fixtures):
    """The data of the plots of the blocks match the ones of mixOmics."""
    import numpy as np

    from pythomics.visualizations.cim import cim_data
    from pythomics.visualizations.circos import circos_data
    from pythomics.visualizations.network import network_matrices
    from pythomics.visualizations.plot_diablo import diablo_data
    from pythomics.visualizations.plot_indiv import plot_indiv
    from pythomics.visualizations.plot_loadings import plot_loadings
    from pythomics.visualizations.plot_var import plot_var

    fixture = live_fixtures[dataset]
    model = _model(dataset, fixture)
    plots = fixture["plots"]

    result = plot_indiv(model)
    average = plot_indiv(model, blocks=["average", "weighted.average"])
    for block, values in plots["indiv"].items():
        expected = np.asarray(values, dtype=float)
        frame = (
            average.coordinates[block]
            if block in ("average", "weighted.average")
            else result.coordinates[block]
        )
        _check(expected[: len(frame)], frame["x"].to_numpy(), f"{dataset} {block} x")
        _check(expected[len(frame) :], frame["y"].to_numpy(), f"{dataset} {block} y")

    result = plot_var(model)
    for block, values in plots["var_cor"].items():
        _check(
            values,
            result.data["correlations"][block].to_numpy(),
            f"{dataset} {block}",
        )

    result = plot_loadings(model)
    for block, values in plots["loadings"].items():
        _check(
            values,
            result.data["loadings"][block]["comp1"].to_numpy(),
            f"{dataset} {block} loadings",
        )

    matrices = network_matrices(model)
    for key, values in plots["network"].items():
        found = None
        for matrix, names_x, names_y in matrices:
            if list(names_x) == list(values["row_names"]) and list(
                names_y
            ) == list(values["col_names"]):
                found = matrix
                break
        assert found is not None, f"{dataset} {key} not found"
        _check(values["matrix"], found, f"{dataset} {key}")

    data = circos_data(model, cutoff=CUTOFF)
    _check(plots["circos"]["matrix"], data["M"].to_numpy(), f"{dataset} matrix")
    assert list(plots["circos"]["links"]["feat1"]) == list(data["links"]["feat1"])
    for block, expected in plots["circos"]["order"].items():
        assert list(data["order"][block]) == list(expected), f"{dataset} {block}"
    for block, profile in plots["circos"]["band_means"].items():
        for level, values in profile.items():
            _check(
                values,
                data["band_profiles"][block][level],
                f"{dataset} {block} {level}",
            )
    for block, angles in plots["circos"]["band_angles"].items():
        drawn = [
            band for band in data["layout"]["bands"] if band["block"] == block
        ]
        _check(
            angles["mid"],
            [band["angle_mid"] for band in drawn],
            f"{dataset} {block} angles",
        )

    data = cim_data(model)
    _check(plots["cim"]["mat"], data["mat"].to_numpy(), f"{dataset} matrix")
    raw = np.asarray(plots["cim"]["raw"], dtype=float)
    keys = {}
    for index in range(raw.shape[1]):
        keys.setdefault(_column_key(raw[:, index]), []).append(index)
    unique = [
        index for members in keys.values() if len(members) == 1 for index in members
    ]
    expected_order = [value - 1 for value in plots["cim"]["colInd"]]
    computed_order = list(data["colInd"])
    assert [index for index in expected_order if index in unique] == [
        index for index in computed_order if index in unique
    ], f"{dataset} columns"

    data = diablo_data(model, ncomp=1)
    for block, values in plots["diablo"]["variates"].items():
        _check(values, data["variates"][block], f"{dataset} {block}")
