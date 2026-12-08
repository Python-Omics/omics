# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Compare the sample, variable and loading plots with the mixOmics fixtures.

The fixtures are produced by
``tests/comparison/r_reference/generate_plot_fixtures.R``, which calls the
real functions of mixOmics and stores the data that they return.  The tests
do not need R.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

from pythomics.visualizations import plot_indiv, plot_loadings, plot_var

from plots_reference import (
    DATASETS,
    build_models,
    check_indiv,
    check_loadings,
    check_loadings_contributions,
    check_select_var,
    check_var,
    compare_assessment_plots,
)

REFERENCE = Path(__file__).parent / "r_reference"


@pytest.fixture(autouse=True)
def _close_figures():
    """Close the figures of the plots after every test."""
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def _fixture(name: str) -> dict:
    """Return the fixture of one dataset."""
    return json.loads((REFERENCE / f"plots_{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def linnerud():
    """Return the linnerud fixture and its models."""
    return _fixture("linnerud"), build_models("linnerud")


@pytest.fixture(scope="module")
def nutrimouse():
    """Return the nutrimouse fixture and its models."""
    return _fixture("nutrimouse"), build_models("nutrimouse")


@pytest.fixture(scope="module")
def srbct():
    """Return the srbct fixture and its models."""
    return _fixture("srbct"), build_models("srbct")


@pytest.fixture(scope="module")
def liver():
    """Return the liver toxicity fixture and its model."""
    return _fixture("liver_toxicity"), build_models("liver")


@pytest.fixture(scope="module")
def multidrug():
    """Return the multidrug fixture and its model."""
    return _fixture("multidrug"), build_models("multidrug")


@pytest.mark.parametrize("dataset", DATASETS)
def test_plot_indiv_matches_r_fixture(dataset, request):
    """The sample plot of every model matches the one of mixOmics."""
    fixture, models = request.getfixturevalue(dataset)
    for key, (model, group) in models.items():
        outcome = plot_indiv(
            model,
            group=group,
            comp=(1, 2),
            ellipse=True,
            centroid=True,
            star=True,
        )
        check_indiv(outcome, fixture[key]["indiv"], f"{dataset} {key}")


@pytest.mark.parametrize("dataset", DATASETS)
def test_plot_indiv_multi_matches_r_fixture(dataset, request):
    """The sample plot with one panel per block matches mixOmics."""
    fixture, models = request.getfixturevalue(dataset)
    for key, (model, group) in models.items():
        outcome = plot_indiv(
            model,
            group=group,
            comp=(1, 2),
            rep_space="multi",
            ellipse=True,
            centroid=True,
            star=True,
        )
        check_indiv(outcome, fixture[key]["indiv_multi"], f"{dataset} {key}")


@pytest.mark.parametrize("dataset", DATASETS)
def test_plot_indiv_xy_matches_r_fixture(dataset, request):
    """The XY-variate sample plot of every model matches mixOmics."""
    fixture, models = request.getfixturevalue(dataset)
    for key, (model, group) in models.items():
        outcome = plot_indiv(
            model,
            group=group,
            comp=(1, 2),
            rep_space="XY-variate",
            ellipse=True,
            centroid=True,
            star=True,
        )
        check_indiv(outcome, fixture[key]["indiv_xy"], f"{dataset} {key}")


@pytest.mark.parametrize("dataset", DATASETS)
def test_plot_var_matches_r_fixture(dataset, request):
    """The correlations of the variable plot match the ones of mixOmics."""
    fixture, models = request.getfixturevalue(dataset)
    for key, (model, _) in models.items():
        outcome = plot_var(model, comp=(1, 2))
        check_var(outcome, fixture[key]["var"], f"{dataset} {key}")


@pytest.mark.parametrize("dataset", DATASETS)
def test_plot_loadings_matches_r_fixture(dataset, request):
    """The importance of the loading plot matches the one of mixOmics."""
    fixture, models = request.getfixturevalue(dataset)
    for key, (model, _) in models.items():
        if key == "rcc":
            # mixOmics does not provide ``selectVar`` for RCC, so the loading
            # plot raises the same error on both sides.
            continue
        reference = fixture[key]["loadings"]
        if reference["kind"] == "data.frame":
            outcome = plot_loadings(model, comp=(1, 2))
            check_loadings(outcome, reference, f"{dataset} {key}")
            continue
        for block in reference["blocks"]:
            outcome = plot_loadings(model, comp=(1, 2), block=block)
            check_loadings(outcome, reference, f"{dataset} {key} {block}", block)


@pytest.mark.parametrize("dataset", DATASETS)
def test_plot_loadings_contributions_match_r_fixture(dataset, request):
    """The contributions and colours of the loading plot match mixOmics."""
    fixture, models = request.getfixturevalue(dataset)
    for key, (model, _) in models.items():
        if key == "rcc" or not getattr(model, "is_da", False):
            continue
        for name, options in (
            ("loadings_contrib", {"contrib": "max", "method": "mean"}),
            ("loadings_min", {"contrib": "min", "method": "median"}),
        ):
            outcome = plot_loadings(model, comp=(1, 2), **options)
            check_loadings_contributions(
                outcome, fixture[key][name], f"{dataset} {key} {name}"
            )


@pytest.mark.parametrize("dataset", DATASETS)
def test_select_var_matches_r_fixture(dataset, request):
    """The selection of the variables matches the one of mixOmics."""
    fixture, models = request.getfixturevalue(dataset)
    for key, (model, _) in models.items():
        for name, comp in (("selectvar", 1), ("selectvar2", 2)):
            check_select_var(
                model.select_var(comp=comp),
                fixture[key][name],
                f"{dataset} {key} {name}",
            )


def test_the_new_plots_match_r_fixture(request):
    """The background, the network, the arrows and the assessments match R."""
    for dataset in DATASETS:
        fixture, _ = request.getfixturevalue(dataset)
        compare_assessment_plots(dataset, fixture)
