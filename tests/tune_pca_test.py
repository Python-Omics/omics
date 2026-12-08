# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the model selection of the PCA family."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from pythomics.datasets import load_liver_toxicity, load_multidrug
from pythomics.tools.tune_pca import tune_pca, tune_spca

ATOL = 1e-10


@pytest.fixture(scope="module")
def liver_block():
    """Return the gene block of the liver data."""
    dataset = load_liver_toxicity()
    genes = sorted(set(list(range(1, 61)) + list(range(500, 561))))
    return dataset.gene.iloc[:, [gene - 1 for gene in genes]]


@pytest.fixture(scope="module")
def multidrug_block():
    """Return the ABC transporter block of the multidrug data."""
    return load_multidrug().ABC_trans


def test_the_tuning_of_a_pca_returns_the_variance(multidrug_block):
    """The tuning of a PCA returns the explained variance of the model."""
    result = tune_pca(multidrug_block, ncomp=3)

    assert result.ncomp == 3
    assert len(result.prop_expl_var["X"]) == 3
    assert np.all(np.asarray(result.prop_expl_var["X"], dtype=float) >= 0)
    assert result.cum_var[-1] >= result.cum_var[0]


def test_the_tuning_of_a_pca_reports_the_model(multidrug_block):
    """The report of the tuning follows the one of R."""
    result = tune_pca(multidrug_block, ncomp=3)

    text = result.print()

    assert "for all principal components" in text


def test_the_tuning_of_a_sparse_pca_measures_the_correlation(liver_block):
    """The correlation of every candidate is a proportion."""
    result = tune_spca(
        liver_block,
        ncomp=2,
        nrepeat=3,
        folds=4,
        test_keepX=[5, 10, 20],
        seed=42,
    )

    for frame in result.cor_comp.values():
        assert np.all(frame["cor.mean"].to_numpy() >= 0)
        assert np.all(frame["cor.mean"].to_numpy() <= 1)


def test_the_optimum_is_not_computable_with_one_repetition(liver_block):
    """The optimum needs three repetitions, as in R."""
    result = tune_spca(
        liver_block,
        ncomp=2,
        nrepeat=1,
        folds=4,
        test_keepX=[5, 10, 20],
        seed=42,
    )

    assert result.choice_keep_x == "not computable with 'nrepeat < 3'"
    assert all(
        frame["opt.keepX"].isna().all() for frame in result.cor_comp.values()
    )


def test_the_optimum_is_selected_with_three_repetitions(liver_block):
    """The optimum is one of the candidates."""
    result = tune_spca(
        liver_block,
        ncomp=2,
        nrepeat=3,
        folds=4,
        test_keepX=[5, 10, 20],
        seed=42,
    )

    assert isinstance(result.choice_keep_x, list)
    assert len(result.choice_keep_x) == 2
    for component, frame in zip(result.choice_keep_x, result.cor_comp.values()):
        assert int(component) in [int(value) for value in frame["keepX"]]
        assert int(frame["opt.keepX"].fillna(False).sum()) == 1


def test_the_explicit_folds_are_used(liver_block):
    """The folds that are given are the ones that are used."""
    folds = [
        [
            [
                [
                    np.arange(0, 16),
                    np.arange(16, 32),
                    np.arange(32, 48),
                    np.arange(48, 64),
                ]
                for _ in range(3)
            ]
            for _ in range(2)
        ]
        for _ in range(2)
    ]

    result = tune_spca(
        liver_block,
        ncomp=2,
        nrepeat=3,
        folds=4,
        test_keepX=[5, 10],
        folds_list=folds,
    )

    assert result.cor_comp["comp1"].shape[0] == 2


def test_the_plot_of_the_tuning_draws_the_correlation(liver_block):
    """The plot of the tuning draws the correlation of the candidates."""
    result = tune_spca(
        liver_block,
        ncomp=2,
        nrepeat=3,
        folds=4,
        test_keepX=[5, 10, 20],
        seed=42,
    )

    outcome = result.plot()

    assert "correlations" in outcome.data
    assert len(outcome.data["correlations"]) == 6


def test_the_parallel_execution_gives_the_same_result(liver_block):
    """The number of jobs does not change the result of the tuning."""
    arguments = dict(
        ncomp=2,
        nrepeat=3,
        folds=4,
        test_keepX=[5, 10, 20],
        seed=42,
    )

    sequential = tune_spca(liver_block, n_jobs=1, **arguments)
    parallel = tune_spca(liver_block, n_jobs=2, **arguments)

    assert sequential.choice_keep_x == parallel.choice_keep_x
    for name, frame in sequential.cor_comp.items():
        np.testing.assert_allclose(
            frame["cor.mean"].to_numpy(),
            parallel.cor_comp[name]["cor.mean"].to_numpy(),
            atol=ATOL,
        )
        np.testing.assert_allclose(
            frame["cor.sd"].to_numpy(),
            parallel.cor_comp[name]["cor.sd"].to_numpy(),
            atol=ATOL,
        )


def test_an_invalid_number_of_folds_is_rejected(liver_block):
    """The number of folds is checked."""
    with pytest.raises(ValueError, match="folds"):
        tune_spca(liver_block, ncomp=2, nrepeat=1, folds=2, test_keepX=[5])


def test_an_invalid_number_of_repetitions_is_rejected(liver_block):
    """The number of repetitions is checked."""
    with pytest.raises(ValueError, match="nrepeat"):
        tune_spca(liver_block, ncomp=2, nrepeat=0, folds=4, test_keepX=[5])


def test_an_invalid_candidate_is_rejected(liver_block):
    """The candidates are checked."""
    with pytest.raises(ValueError, match="test.keepX"):
        tune_spca(
            liver_block, ncomp=2, nrepeat=1, folds=4, test_keepX=[10000]
        )


def test_an_invalid_number_of_components_is_rejected(liver_block):
    """The number of components is checked."""
    with pytest.raises(ValueError, match="ncomp"):
        tune_spca(
            liver_block, ncomp=1000, nrepeat=1, folds=4, test_keepX=[5]
        )
