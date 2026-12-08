# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the PCA family with the mixOmics fixtures.

The fixtures are produced by
``tests/comparison/r_reference/generate_pca_family_fixtures.R``, which calls
the real functions of mixOmics and stores the data that they return.  The
tests do not need R.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

from plots_reference import (
    check_indiv,
    check_loadings,
    check_select_var,
    check_var,
)
from pca_family_reference import (
    DATASETS,
    build_models,
    check_model,
    check_tune_pca,
    check_tune_spca,
    fold_sets,
)

from pythomics.tools.tune_pca import tune_spca
from pythomics.visualizations import plot_indiv, plot_loadings, plot_var

REFERENCE = Path(__file__).parent / "r_reference"
FIXTURES = {
    "multidrug": "multidrug",
    "liver": "liver_toxicity",
    "srbct": "srbct",
    "nutrimouse": "nutrimouse",
    "diverse16S": "diverse16S",
}


@pytest.fixture(autouse=True)
def _close_figures():
    """Close the figures of the plots after every test."""
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def _fixture(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads(
        (REFERENCE / f"pca_family_{FIXTURES[name]}.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_spca_matches_r_fixture(dataset):
    """The sparse model matches the one of mixOmics."""
    fixture = _fixture(dataset)
    models = build_models(dataset)
    for name, (model, group) in models.items():
        if not name.startswith("spca"):
            continue
        reference = fixture[name]
        check_model(model, reference, f"{dataset} {name}")

        outcome = plot_indiv(
            model, group=group, comp=(1, 2), ellipse=True, centroid=True
        )
        check_indiv(outcome, reference["plots"]["indiv"], f"{dataset} {name}")
        outcome = plot_var(model, comp=(1, 2))
        check_var(outcome, reference["plots"]["var"], f"{dataset} {name}")
        outcome = plot_loadings(model, comp=(1, 2))
        check_loadings(outcome, reference["plots"]["loadings"], f"{dataset} {name}")
        for plot, comp in (("selectvar", 1), ("selectvar2", 2)):
            check_select_var(
                model.select_var(comp=comp),
                reference["plots"][plot],
                f"{dataset} {name} {plot}",
            )


@pytest.mark.parametrize("dataset", ["liver"])
def test_ipca_matches_r_fixture(dataset):
    """The independent model matches the one of mixOmics."""
    fixture = _fixture(dataset)
    models = build_models(dataset)
    for name, (model, group) in models.items():
        if not name.startswith("ipca"):
            continue
        reference = fixture[name]
        check_model(model, reference, f"{dataset} {name}")

        outcome = plot_indiv(
            model, group=group, comp=(1, 2), ellipse=True, centroid=True
        )
        check_indiv(outcome, reference["plots"]["indiv"], f"{dataset} {name}")
        outcome = plot_var(model, comp=(1, 2))
        check_var(outcome, reference["plots"]["var"], f"{dataset} {name}")
        outcome = plot_loadings(model, comp=(1, 2))
        check_loadings(outcome, reference["plots"]["loadings"], f"{dataset} {name}")


@pytest.mark.parametrize("dataset", ["liver"])
def test_sipca_matches_r_fixture(dataset):
    """The sparse independent model matches the one of mixOmics."""
    fixture = _fixture(dataset)
    models = build_models(dataset)
    for name, (model, group) in models.items():
        if not name.startswith("sipca"):
            continue
        reference = fixture[name]
        check_model(model, reference, f"{dataset} {name}")

        outcome = plot_indiv(
            model, group=group, comp=(1, 2), ellipse=True, centroid=True
        )
        check_indcome = reference["plots"]["indiv"]
        check_indiv(outcome, check_indcome, f"{dataset} {name}")
        outcome = plot_var(model, comp=(1, 2))
        check_var(outcome, reference["plots"]["var"], f"{dataset} {name}")
        outcome = plot_loadings(model, comp=(1, 2))
        check_loadings(outcome, reference["plots"]["loadings"], f"{dataset} {name}")


@pytest.mark.parametrize("dataset", ["multidrug", "liver", "nutrimouse"])
def test_tune_pca_matches_r_fixture(dataset):
    """The tuning of a PCA matches the one of mixOmics."""
    fixture = _fixture(dataset)
    models = build_models(dataset)
    model, _ = models["tune_pca"]

    check_tune_pca(model, fixture["tune_pca"], f"{dataset} tune.pca")


def test_tune_spca_matches_r_fixture():
    """The tuning of a sparse PCA matches the one of mixOmics."""
    fixture = _fixture("liver")
    reference = fixture["tune_spca"]
    from pca_family_reference import liver_block

    block, _ = liver_block()
    tuning = tune_spca(
        block,
        ncomp=reference["ncomp"],
        nrepeat=reference["nrepeat"],
        folds=reference["folds_number"],
        test_keepX=reference["keep_x_grid"],
        center=True,
        scale=True,
        folds_list=fold_sets(reference),
    )

    check_tune_spca(tuning, reference, "liver tune.spca")
