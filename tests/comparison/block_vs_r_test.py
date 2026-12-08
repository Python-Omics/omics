# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the native block models with mixOmics.

The tests regenerate the fixtures with the real functions of mixOmics and
compare the output of ``pythomics`` with the live R objects.  They are marked
with ``r_oracle`` and are skipped when R or mixOmics is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from block_reference import (
    DATASETS,
    build_models,
    check_model,
    check_predict,
    missing_newdata_blocks,
    newdata_blocks,
    reordered_newdata_blocks,
)

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = Path(__file__).parent / "r_reference" / "generate_block_fixtures.R"
FIXTURES = {
    "nutrimouse": "nutrimouse",
    "linnerud": "linnerud",
    "breast.TCGA": "breastTCGA",
}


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
    output = tmp_path_factory.mktemp("block_live")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(output)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    return {
        name: json.loads(
            (output / f"block_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


@pytest.mark.parametrize("dataset", DATASETS)
def test_block_models_match_live_r(dataset, live_fixtures):
    """The block models match the live mixOmics objects."""
    fixture = live_fixtures[dataset]
    models = build_models(dataset, fixture)

    for name, model in models.items():
        check_model(model, fixture[name], f"{dataset} {name}")


@pytest.mark.parametrize("dataset", DATASETS)
def test_block_predictions_match_live_r(dataset, live_fixtures):
    """The predictions of the block models match the live mixOmics objects."""
    fixture = live_fixtures[dataset]
    models = build_models(dataset, fixture)
    newdata = newdata_blocks(dataset)
    missing = missing_newdata_blocks(dataset)
    reordered = reordered_newdata_blocks(dataset)

    for key, reference in fixture.items():
        if not key.startswith("predict_"):
            continue
        name = key[len("predict_") :]
        if name not in models:
            continue
        if name.endswith("_missing"):
            values = missing
        elif name.endswith("_reordered"):
            values = reordered
        else:
            values = newdata
        prediction = models[name].predict(values)
        check_predict(prediction, reference, f"{dataset} {name}")
