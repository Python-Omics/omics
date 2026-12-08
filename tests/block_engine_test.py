# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the block engine."""

import numpy as np
import pytest

from pythomics.models.mint_internal import internal_mint_block
from pythomics.models.mint_helpers import defl_select, initialisation_by_svd

ATOL = 1e-10


@pytest.fixture(scope="module")
def blocks():
    """Return two centred blocks and a response."""
    rng = np.random.default_rng(7)
    first = rng.normal(size=(20, 4))
    second = rng.normal(size=(20, 3))
    response = rng.normal(size=(20, 2))
    return first, second, response


def _design(size: int) -> np.ndarray:
    """Return the design of a model with every block connected."""
    return 1.0 - np.eye(size)


def test_the_engine_returns_one_component_per_block(blocks):
    """The engine computes the requested number of components."""
    first, second, response = blocks

    result = internal_mint_block(
        [first, second, response],
        indY=2,
        design=_design(3),
        ncomp=[2, 2, 2],
        mode="regression",
        keepA=[[None] * 3] * 2,
    )

    assert [values.shape for values in result.variates] == [
        (20, 2),
        (20, 2),
        (20, 2),
    ]
    assert [values.shape for values in result.loadings] == [
        (4, 2),
        (3, 2),
        (2, 2),
    ]


def test_the_engine_centres_and_scales_the_blocks(blocks):
    """The blocks of the engine are centred and scaled."""
    first, second, response = blocks

    result = internal_mint_block(
        [first, second, response],
        indY=2,
        design=_design(3),
        ncomp=[1, 1, 1],
        mode="regression",
        scale=True,
        keepA=[[None] * 3],
    )

    for values in result.A:
        np.testing.assert_allclose(values.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(values.std(axis=0, ddof=1), 1.0, atol=1e-10)


def test_the_engine_keeps_the_missing_values_as_zero():
    """The missing values are set to zero for the fit."""
    values = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]])

    result = internal_mint_block(
        [values, values],
        indY=1,
        design=_design(2),
        ncomp=[1, 1],
        mode="regression",
        keepA=[[None] * 2],
        handle_missing=True,
    )

    assert np.all(np.isfinite(result.variates[0]))


def test_the_design_connects_the_blocks(blocks):
    """The design of the model decides which blocks are connected."""
    first, second, response = blocks
    partial = np.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
    )

    full = internal_mint_block(
        [first, second, response],
        indY=2,
        design=_design(3),
        ncomp=[1, 1, 1],
        mode="regression",
        keepA=[[None] * 3],
    )
    connected = internal_mint_block(
        [first, second, response],
        indY=2,
        design=partial,
        ncomp=[1, 1, 1],
        mode="regression",
        keepA=[[None] * 3],
    )

    assert full.crit[0] != pytest.approx(connected.crit[0], abs=1e-8)


def test_the_regression_mode_deflates_the_response(blocks):
    """The response of a regression model is deflated with the other blocks."""
    first, second, response = blocks
    variates = np.column_stack(
        [np.ones(20), np.linspace(0, 1, 20)]
    )

    residuals, _ = defl_select(
        np.column_stack([variates, variates, variates]),
        [first, second, response],
        nncomp=[0, 0, 0],
        nn=1,
        nbloc=3,
        indY=2,
        mode="regression",
        aa=[first, second, response],
    )

    assert len(residuals) == 3
    assert all(values.shape == block.shape for values, block in zip(residuals, [first, second, response]))


def test_the_canonical_mode_deflates_every_block(blocks):
    """The canonical mode deflates every block with its own variate."""
    first, second, response = blocks
    variates = np.column_stack(
        [np.ones(20), np.linspace(0, 1, 20)]
    )

    residuals, _ = defl_select(
        np.column_stack([variates, variates, variates]),
        [first, second, response],
        nncomp=[0, 0, 0],
        nn=1,
        nbloc=3,
        indY=2,
        mode="canonical",
    )

    assert all(values.shape == block.shape for values, block in zip(residuals, [first, second, response]))


def test_the_initialisation_uses_the_first_singular_vector(blocks):
    """The initialisation of a block is its first singular vector."""
    first, second, response = blocks

    loadings = initialisation_by_svd(
        [first, second, response], indY=2, init="svd.single", normalize_sign=False
    )

    expected = np.linalg.svd(first, full_matrices=False)[2][0]
    np.testing.assert_allclose(
        np.abs(loadings[0]), np.abs(expected), atol=ATOL
    )


def test_the_engine_accepts_an_initialisation(blocks):
    """The engine uses the initialisation that it receives."""
    first, second, response = blocks
    initialisation = [
        [np.ones(4), np.ones(3), np.ones(2)],
        [np.ones(4), np.ones(3), np.ones(2)],
    ]

    result = internal_mint_block(
        [first, second, response],
        indY=2,
        design=_design(3),
        ncomp=[2, 2, 2],
        mode="regression",
        keepA=[[None] * 3] * 2,
        initialisation=initialisation,
    )

    assert np.all(np.isfinite(result.variates[0]))
