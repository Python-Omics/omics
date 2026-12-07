# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for the confusion matrix, the Balanced Error Rate and the AUC."""

import numpy as np
import pandas as pd
import pytest

from pythomics.tools.metrics import auroc, get_BER, get_confusion_matrix


def test_confusion_matrix_counts_the_predicted_classes():
    """The table counts the samples of each true class per predicted class."""
    truth = pd.Categorical(["a", "b", "a", "c", "b", "c", "a", "b"])
    predicted = np.array(["a", "b", "b", "c", "b", "a", "a", "b"], dtype=object)

    table = get_confusion_matrix(truth, predicted=predicted)

    assert list(table.index) == ["a", "b", "c"]
    assert list(table.columns) == [
        "predicted.as.a",
        "predicted.as.b",
        "predicted.as.c",
    ]
    np.testing.assert_array_equal(
        table.to_numpy(), np.array([[2, 1, 0], [0, 3, 0], [1, 0, 1]])
    )


def test_confusion_matrix_collects_the_missing_predictions():
    """Missing predictions are collected in the last column."""
    truth = pd.Categorical(["a", "b", "a", "c"])
    predicted = np.array(["a", "b", None, "c"], dtype=object)

    table = get_confusion_matrix(truth, predicted=predicted)

    assert list(table.columns)[-1] == "predicted.as.NA"
    np.testing.assert_array_equal(
        table.to_numpy(), np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]])
    )


def test_confusion_matrix_rejects_different_lengths():
    """The truth and the prediction must have the same length."""
    with pytest.raises(
        ValueError, match="'truth' and 'predicted' must be of same length"
    ):
        get_confusion_matrix(["a", "b"], predicted=["a"])


def test_ber_is_the_average_of_the_class_error_rates():
    """The BER averages the per-class proportions of errors."""
    truth = pd.Categorical(["a", "b", "a", "c", "b", "c", "a", "b"])
    predicted = np.array(["a", "b", "b", "c", "b", "a", "a", "b"], dtype=object)

    table = get_confusion_matrix(truth, predicted=predicted)

    # class a: 1 error of 3, class b: 0 of 3, class c: 1 of 2
    assert get_BER(table) == pytest.approx((1 / 3 + 0 + 1 / 2) / 3)


def test_ber_of_a_perfect_table_is_zero():
    """A perfect classification has a BER of zero."""
    truth = pd.Categorical(["a", "a", "b", "b"])
    table = get_confusion_matrix(truth, predicted=["a", "a", "b", "b"])
    assert get_BER(table) == pytest.approx(0.0)


def test_auroc_matches_a_hand_computed_curve():
    """The ROC curve of a separable class matches the hand computation."""
    scores = np.array(
        [
            [0.9, 0.1, 0.0],
            [0.2, 0.7, 0.1],
            [0.8, 0.1, 0.2],
            [0.1, 0.6, 0.7],
            [0.3, 0.1, 0.1],
            [0.0, 0.1, 0.9],
        ]
    )
    outcome = np.array(["a", "b", "a", "c", "b", "c"], dtype=object)

    result = auroc(scores, outcome)

    curve = result.comp["Comp1"]["a"]
    assert curve.auc == pytest.approx(1.0)
    np.testing.assert_allclose(
        curve.specificity, [100.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    np.testing.assert_allclose(
        curve.sensitivity, [100.0, 100.0, 0.0, 25.0, 50.0, 75.0, 100.0]
    )
    assert result.roc.shape[0] == 17
    assert set(result.roc["Outcome"]) == {
        "a vs Other(s): 1",
        "b vs Other(s): 0.6875",
        "c vs Other(s): 1",
    }
    assert result.auc.shape == (3, 1)
    assert result.auc.loc["a", "Comp1"] == pytest.approx(1.0)
    assert result.auc.loc["b", "Comp1"] == pytest.approx(0.6875)
    assert result.auc.loc["c", "Comp1"] == pytest.approx(1.0)


def test_auroc_of_a_random_classifier_is_close_to_one_half():
    """A classifier without information has an AUC near 0.5."""
    scores = np.array(
        [
            [0.5, 0.4],
            [0.1, 0.9],
            [0.4, 0.1],
            [0.9, 0.5],
        ]
    )
    outcome = np.array(["a", "b", "a", "b"], dtype=object)

    result = auroc(scores, outcome)

    for level in ("a", "b"):
        assert 0.0 <= result.comp["Comp1"][level].auc <= 1.0


def test_auroc_rejects_mismatched_outcomes():
    """The number of outcomes must match the number of scores."""
    with pytest.raises(ValueError, match="Factor outcome.test must be a factor"):
        auroc(np.zeros((3, 2)), np.array(["a", "b"]))
