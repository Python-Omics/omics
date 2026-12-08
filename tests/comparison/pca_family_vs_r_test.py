# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the PCA family with mixOmics.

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

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = (
    Path(__file__).parent / "r_reference" / "generate_pca_family_fixtures.R"
)
FIXTURES = {
    "multidrug": "multidrug",
    "liver": "liver_toxicity",
    "srbct": "srbct",
    "nutrimouse": "nutrimouse",
    "diverse16S": "diverse16S",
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
    output = tmp_path_factory.mktemp("pca_family_live")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(GENERATOR), str(output)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    return {
        name: json.loads(
            (output / f"pca_family_{file}.json").read_text(encoding="utf-8")
        )
        for name, file in FIXTURES.items()
    }


@pytest.fixture(autouse=True)
def _close_figures():
    """Close the figures of the plots after every test."""
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.mark.parametrize("dataset", DATASETS)
def test_spca_matches_live_r(dataset, live_fixtures):
    """The sparse model matches the live mixOmics objects."""
    fixture = live_fixtures[dataset]
    for name, (model, group) in build_models(dataset).items():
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


def test_ipca_matches_live_r(live_fixtures):
    """The independent model matches the live mixOmics objects."""
    fixture = live_fixtures["liver"]
    for name, (model, group) in build_models("liver").items():
        if not name.startswith("ipca"):
            continue
        reference = fixture[name]
        check_model(model, reference, f"liver {name}")

        outcome = plot_indiv(
            model, group=group, comp=(1, 2), ellipse=True, centroid=True
        )
        check_indiv(outcome, reference["plots"]["indiv"], f"liver {name}")
        outcome = plot_var(model, comp=(1, 2))
        check_var(outcome, reference["plots"]["var"], f"liver {name}")
        outcome = plot_loadings(model, comp=(1, 2))
        check_loadings(outcome, reference["plots"]["loadings"], f"liver {name}")


def test_sipca_matches_live_r(live_fixtures):
    """The sparse independent model matches the live mixOmics objects."""
    fixture = live_fixtures["liver"]
    for name, (model, group) in build_models("liver").items():
        if not name.startswith("sipca"):
            continue
        reference = fixture[name]
        check_model(model, reference, f"liver {name}")

        outcome = plot_indiv(
            model, group=group, comp=(1, 2), ellipse=True, centroid=True
        )
        check_indiv(outcome, reference["plots"]["indiv"], f"liver {name}")
        outcome = plot_var(model, comp=(1, 2))
        check_var(outcome, reference["plots"]["var"], f"liver {name}")
        outcome = plot_loadings(model, comp=(1, 2))
        check_loadings(outcome, reference["plots"]["loadings"], f"liver {name}")


@pytest.mark.parametrize("dataset", ["multidrug", "liver", "nutrimouse"])
def test_tune_pca_matches_live_r(dataset, live_fixtures):
    """The tuning of a PCA matches the live mixOmics objects."""
    fixture = live_fixtures[dataset]
    model, _ = build_models(dataset)["tune_pca"]

    check_tune_pca(model, fixture["tune_pca"], f"{dataset} tune.pca")


def test_tune_spca_matches_live_r(live_fixtures):
    """The tuning of a sparse PCA matches the live mixOmics objects."""
    from pca_family_reference import liver_block

    fixture = live_fixtures["liver"]
    reference = fixture["tune_spca"]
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
