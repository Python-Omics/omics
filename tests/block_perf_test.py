# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the performance assessment of the block models."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_nutrimouse
from pythomics.models.block import block_plsda
from pythomics.models.block_assess import perf_block

ATOL = 1e-10


@pytest.fixture(scope="module")
def dataset():
    """Return the blocks and the classes of the nutrimouse data."""
    data = load_nutrimouse()
    blocks = {
        "gene": data.gene.iloc[:, :40],
        "lipid": data.lipid.iloc[:, :20],
    }
    return blocks, data.diet


@pytest.fixture(scope="module")
def model(dataset):
    """Return a fitted block PLS-DA model."""
    blocks, diet = dataset
    return block_plsda(blocks, Y=diet, ncomp=2, design=1)


def test_the_error_rate_is_the_proportion_of_the_wrong_classes(model):
    """The error rate is the proportion of the samples that are wrong."""
    outcome = model.perf(folds=3, nrepeat=1, seed=42)

    error_rate = outcome.error_rate["gene"]
    assert error_rate.shape == (2, 3)
    assert list(error_rate.columns) == [
        "max.dist",
        "centroids.dist",
        "mahalanobis.dist",
    ]
    assert np.all(error_rate.to_numpy() >= 0)
    assert np.all(error_rate.to_numpy() <= 1)


def test_the_error_rate_of_a_perfect_prediction_is_zero():
    """A model that predicts the classes of every sample has no error."""
    from pythomics.models.block_assess import _error_rates

    truth = np.asarray(["a", "b", "a", "b"], dtype=object)
    predicted = np.asarray(["a", "b", "a", "b"], dtype=object)

    error, per_class = _error_rates(truth, predicted)

    assert error == pytest.approx(0.0, abs=ATOL)
    assert list(per_class) == [0.0, 0.0]


def test_the_error_rate_of_a_wrong_prediction_is_one():
    """A model that predicts the wrong class of every sample has an error of one."""
    from pythomics.models.block_assess import _error_rates

    truth = np.asarray(["a", "b"], dtype=object)
    predicted = np.asarray(["b", "a"], dtype=object)

    error, per_class = _error_rates(truth, predicted)

    assert error == pytest.approx(1.0, abs=ATOL)
    assert list(per_class) == [1.0, 1.0]


def test_the_error_rate_of_a_class_is_the_proportion_of_its_wrong_samples():
    """The error rate of a class is divided by the number of its samples."""
    from pythomics.models.block_assess import _error_rates

    truth = np.asarray(["a", "a", "a", "a", "b", "b"], dtype=object)
    predicted = np.asarray(["a", "a", "b", "b", "b", "b"], dtype=object)

    error, per_class = _error_rates(truth, predicted)

    # Two of the four samples of the class "a" are wrong.
    assert list(per_class) == [0.5, 0.0]
    assert error == pytest.approx(2 / 6, abs=ATOL)


def test_a_prediction_outside_the_levels_is_an_error():
    """A prediction that is not a level of the outcome counts as an error."""
    from pythomics.models.block_assess import _error_rates

    truth = np.asarray(["a", "b"], dtype=object)
    predicted = np.asarray(["a", "a/b"], dtype=object)

    error, per_class = _error_rates(truth, predicted, ["a", "b"])

    assert error == pytest.approx(0.5, abs=ATOL)
    assert list(per_class) == [0.0, 1.0]


def test_the_error_rate_of_the_votes_is_the_proportion_of_the_wrong_votes():
    """The error rate of a vote ignores the samples without a class."""
    from pythomics.models.block_assess import _vote_error

    truth = np.asarray(["a", "b", "a", "b"], dtype=object)
    predicted = np.asarray(["a", None, "b", "a"], dtype=object)

    error = _vote_error(truth, predicted)

    assert error == pytest.approx(0.5, abs=ATOL)


def test_a_vote_without_a_consensus_is_an_error():
    """A sample without a consensus of the blocks counts as an error."""
    from pythomics.models.block_assess import _vote_rates_by_class

    truth = np.asarray(["a", "b"], dtype=object)
    predicted = np.asarray(["a", None], dtype=object)

    rates = _vote_rates_by_class(truth, predicted, ["a", "b"])

    assert rates[2] == pytest.approx(0.5, abs=ATOL)
    assert rates[0] == pytest.approx(0.0, abs=ATOL)
    assert rates[1] == pytest.approx(1.0, abs=ATOL)
    assert rates[3] == pytest.approx(0.5, abs=ATOL)


def test_the_weights_of_the_folds_are_stored(model):
    """The weights of every fold of the assessment are stored."""
    outcome = model.perf(folds=3, nrepeat=2, seed=42)

    assert outcome.weights is not None
    assert set(outcome.weights.columns) >= {"comp1", "comp2", "fold", "rep"}
    # One row per block, fold and repetition.
    assert len(outcome.weights) == 3 * 2 * 2
    assert set(outcome.weights["block"]) == {"gene", "lipid"}


def test_the_features_of_the_blocks_are_stored(model):
    """The variables that are selected in every fold are stored."""
    outcome = model.perf(folds=3, nrepeat=1, seed=42)

    assert set(outcome.features) == {"gene", "lipid"}
    for name, components in outcome.features.items():
        assert set(components) == {1, 2}
        for selected in components.values():
            # One list of variables per fold.
            assert len(selected) == 3
            assert all(isinstance(value, str) for value in selected[0])


def test_the_error_rate_of_every_class_is_stored(model):
    """The error rate of every class of every distance is stored."""
    outcome = model.perf(folds=3, nrepeat=1, seed=42)

    for name in ("gene", "lipid"):
        per_distance = outcome.error_rate_per_class[name]
        assert set(per_distance) == {
            "max.dist",
            "centroids.dist",
            "mahalanobis.dist",
        }
        for frame in per_distance.values():
            # One row per class of the outcome and one column per component.
            assert list(frame.index) == ["coc", "fish", "lin", "ref", "sun"]
            assert list(frame.columns) == ["comp1", "comp2"]
            assert np.all(frame.to_numpy() >= 0)
            assert np.all(frame.to_numpy() <= 1)


def test_the_error_rate_of_the_votes_is_stored(model):
    """The error rate of the votes of every distance is stored."""
    outcome = model.perf(folds=3, nrepeat=1, seed=42)

    for votes in (outcome.majority_vote_error_rate, outcome.weighted_vote_error_rate):
        assert set(votes) == {
            "max.dist",
            "centroids.dist",
            "mahalanobis.dist",
        }
        for frame in votes.values():
            assert list(frame.index) == [
                "coc",
                "fish",
                "lin",
                "ref",
                "sun",
                "Overall.ER",
                "Overall.BER",
            ]
            assert list(frame.columns) == ["comp1", "comp2"]


def test_the_error_rate_of_the_predictions_is_stored(model):
    """The error rate of the averaged and of the weighted prediction is stored."""
    outcome = model.perf(folds=3, nrepeat=1, seed=42)

    for frame in (
        outcome.averaged_predict_error_rate,
        outcome.weighted_predict_error_rate,
    ):
        assert list(frame.index) == [
            "coc",
            "fish",
            "lin",
            "ref",
            "sun",
            "Overall.ER",
            "Overall.BER",
        ]
        assert list(frame.columns) == ["comp1", "comp2"]


def test_the_repetitions_are_aggregated(model):
    """The repetitions are averaged and their deviation is reported."""
    outcome = model.perf(folds=3, nrepeat=3, seed=42)

    assert "gene" in outcome.error_rate_sd
    assert outcome.error_rate_sd["gene"].shape == (2, 3)
    assert "gene" in outcome.error_rate_per_class_sd
    frame = outcome.error_rate_per_class_sd["gene"]["max.dist"]
    assert list(frame.index) == ["coc", "fish", "lin", "ref", "sun"]
    assert list(frame.columns) == ["comp1", "comp2"]
    assert outcome.averaged_predict_error_rate_sd is not None
    assert outcome.weighted_predict_error_rate_sd is not None
    for distance in outcome.majority_vote_error_rate_sd:
        assert outcome.majority_vote_error_rate_sd[distance].shape == (7, 2)
    for distance in outcome.weighted_vote_error_rate_sd:
        assert outcome.weighted_vote_error_rate_sd[distance].shape == (7, 2)


def test_the_number_of_components_needs_three_repetitions(model):
    """The number of optimal components needs three repetitions, as in R."""
    outcome = model.perf(folds=3, nrepeat=2, seed=42)

    for framework in (
        "AveragedPredict",
        "WeightedPredict",
        "MajorityVote",
        "WeightedVote",
    ):
        assert outcome.choice_ncomp[framework] is None


def test_the_number_of_components_is_selected_with_three_repetitions(model):
    """The number of optimal components is selected with three repetitions."""
    outcome = model.perf(folds=3, nrepeat=3, seed=42)

    frame = outcome.choice_ncomp["AveragedPredict"]
    assert list(frame.index) == ["Overall.ER", "Overall.BER"]
    assert frame.loc["Overall.ER", "value"] in (1, 2)
    frame = outcome.choice_ncomp["MajorityVote"]
    assert list(frame.index) == ["Overall.ER", "Overall.BER"]
    assert list(frame.columns) == [
        "max.dist",
        "centroids.dist",
        "mahalanobis.dist",
    ]


def test_the_same_seed_gives_the_same_result(model):
    """The seed of the folds makes the assessment reproducible."""
    first = model.perf(folds=3, nrepeat=1, seed=42)
    second = model.perf(folds=3, nrepeat=1, seed=42)

    pd.testing.assert_frame_equal(first.error_rate["gene"], second.error_rate["gene"])


def test_different_seeds_give_different_folds(model):
    """Two seeds give two different partitions of the samples."""
    first = model.perf(folds=3, nrepeat=1, seed=42)
    second = model.perf(folds=3, nrepeat=1, seed=7)

    assert not first.error_rate["gene"].equals(second.error_rate["gene"])


def test_the_explicit_folds_are_used(model):
    """The folds that are given are the ones that are used."""
    folds = [
        np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        np.asarray(list(range(10, 30))),
        np.asarray(list(range(30, 40))),
    ]

    outcome = model.perf(folds_list=[folds], nrepeat=1)

    assert outcome.call["folds"] == 3
    # One row per block and fold.
    assert len(outcome.weights) == 3 * 2


def test_the_explicit_folds_are_not_repeated(model):
    """The explicit folds define the repetitions of the cross-validation."""
    folds = [
        np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        np.asarray(list(range(10, 30))),
        np.asarray(list(range(30, 40))),
    ]

    with pytest.warns(UserWarning, match="nrepeat"):
        outcome = model.perf(folds_list=[folds], nrepeat=3)

    assert outcome.call["nrepeat"] == 1


def test_the_distances_keep_the_order_of_mixomics(model):
    """The distances are computed in the canonical order of mixOmics."""
    outcome = model.perf(folds=3, nrepeat=1, seed=42, dist=("all",))

    assert outcome.call["dist"] == [
        "max.dist",
        "centroids.dist",
        "mahalanobis.dist",
    ]


def test_the_names_of_the_distances_follow_the_argument(model):
    """The names of the distances follow the order of the argument.

    The internal routine of mixOmics computes the distances in the canonical
    order and names them with the order of the argument.
    """
    outcome = model.perf(
        folds=3, nrepeat=1, seed=42, dist=("mahalanobis.dist", "max.dist")
    )

    assert list(outcome.error_rate["gene"].columns) == [
        "mahalanobis.dist",
        "max.dist",
    ]
    assert set(outcome.error_rate_per_class["gene"]) == {
        "mahalanobis.dist",
        "max.dist",
    }


def test_an_invalid_validation_is_rejected(model):
    """The validation scheme is checked."""
    with pytest.raises(ValueError, match="Mfold"):
        model.perf(validation="unknown")


def test_a_regression_model_is_rejected(dataset):
    """The assessment needs a discriminant model, as perf.diablo does."""
    blocks, diet = dataset
    regression = block_plsda(blocks, Y=diet, ncomp=2, design=1)
    regression.classes = None

    with pytest.raises(ValueError, match="discriminant"):
        perf_block(regression, folds=3, nrepeat=1, seed=42)


def test_an_invalid_distance_is_rejected(model):
    """The distances of the prediction are checked."""
    with pytest.raises(ValueError, match="distances"):
        model.perf(dist=("unknown",))


def test_the_leave_one_out_scheme_uses_one_repetition(model):
    """The leave-one-out scheme is not repeated."""
    outcome = model.perf(validation="loo")

    assert outcome.call["nrepeat"] == 1
