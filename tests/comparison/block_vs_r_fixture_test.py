# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the native block models with the mixOmics fixtures.

The fixtures are produced by
``tests/comparison/r_reference/generate_block_fixtures.R``, which calls the
real functions of mixOmics and stores the data that they return.  The tests
do not need R.
"""

import json
from pathlib import Path

import pytest

from block_reference import (
    DATASETS,
    build_models,
    check_model,
    check_predict,
    newdata_blocks,
)

REFERENCE = Path(__file__).parent / "r_reference"


def _fixture(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads(
        (REFERENCE / f"block_{name}.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_block_models_match_r_fixture(dataset):
    """The block models match the ones of mixOmics."""
    fixture = _fixture(dataset)
    models = build_models(dataset, fixture)

    for name, model in models.items():
        check_model(model, fixture[name], f"{dataset} {name}")


@pytest.mark.parametrize("dataset", DATASETS)
def test_block_predictions_match_r_fixture(dataset):
    """The predictions of the block models match the ones of mixOmics."""
    fixture = _fixture(dataset)
    models = build_models(dataset, fixture)
    newdata = newdata_blocks(dataset)

    for name in ("pls", "spls", "plsda", "splsda"):
        if name not in models or f"predict_{name}" not in fixture:
            continue
        prediction = models[name].predict(newdata)
        check_predict(prediction, fixture[f"predict_{name}"], f"{dataset} {name}")
