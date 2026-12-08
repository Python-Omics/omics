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
    missing_newdata_blocks,
    newdata_blocks,
    reordered_newdata_blocks,
)

REFERENCE = Path(__file__).parent / "r_reference"
FIXTURES = {"nutrimouse": "nutrimouse", "linnerud": "linnerud", "breast.TCGA": "breastTCGA"}


def _fixture(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads(
        (REFERENCE / f"block_{FIXTURES[name]}.json").read_text(encoding="utf-8")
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
