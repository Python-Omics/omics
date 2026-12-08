# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the sample, variable and loading plots with mixOmics.

The tests regenerate the fixtures with the real functions of mixOmics and
compare the output of ``pythomics`` with the live R objects.  They are marked
with ``r_oracle`` and are skipped when R or mixOmics is not installed.
"""

import json
import shutil
import subprocess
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

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = Path(__file__).parent / "r_reference" / "generate_plot_fixtures.R"
FIXTURES = {
    "linnerud": "linnerud",
    "nutrimouse": "nutrimouse",
    "srbct": "srbct",
    "liver": "liver_toxicity",
    "multidrug": "multidrug",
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
    output = tmp_path_factory.mktemp("plots_live")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(output)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    return {
        name: json.loads((output / f"plots_{file}.json").read_text(encoding="utf-8"))
        for name, file in FIXTURES.items()
    }


@pytest.fixture(autouse=True)
def _close_figures():
    """Close the figures of the plots after every test."""
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.mark.parametrize("dataset", DATASETS)
def test_plot_indiv_matches_live_r(dataset, live_fixtures):
    """The sample plot of every model matches the live mixOmics objects."""
    fixture = live_fixtures[dataset]
    for key, (model, group) in build_models(dataset).items():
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
def test_plot_indiv_multi_matches_live_r(dataset, live_fixtures):
    """The sample plot with one panel per block matches the live objects."""
    fixture = live_fixtures[dataset]
    for key, (model, group) in build_models(dataset).items():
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
def test_plot_indiv_xy_matches_live_r(dataset, live_fixtures):
    """The XY-variate sample plot of every model matches the live objects."""
    fixture = live_fixtures[dataset]
    for key, (model, group) in build_models(dataset).items():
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
def test_plot_var_matches_live_r(dataset, live_fixtures):
    """The correlations of the variable plot match the live mixOmics objects."""
    fixture = live_fixtures[dataset]
    for key, (model, _) in build_models(dataset).items():
        outcome = plot_var(model, comp=(1, 2))
        check_var(outcome, fixture[key]["var"], f"{dataset} {key}")


@pytest.mark.parametrize("dataset", DATASETS)
def test_plot_loadings_matches_live_r(dataset, live_fixtures):
    """The importance of the loading plot matches the live mixOmics objects."""
    fixture = live_fixtures[dataset]
    for key, (model, _) in build_models(dataset).items():
        if key == "rcc":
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
def test_plot_loadings_contributions_match_live_r(dataset, live_fixtures):
    """The contributions and colours of the loading plot match mixOmics."""
    fixture = live_fixtures[dataset]
    for key, (model, _) in build_models(dataset).items():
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
def test_select_var_matches_live_r(dataset, live_fixtures):
    """The selection of the variables matches the live mixOmics objects."""
    fixture = live_fixtures[dataset]
    for key, (model, _) in build_models(dataset).items():
        for name, comp in (("selectvar", 1), ("selectvar2", 2)):
            check_select_var(
                model.select_var(comp=comp),
                fixture[key][name],
                f"{dataset} {key} {name}",
            )


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_new_plots_match_live_r(dataset, live_fixtures):
    """The background, the network, the arrows and the assessments match R."""
    compare_assessment_plots(dataset, live_fixtures[dataset])
