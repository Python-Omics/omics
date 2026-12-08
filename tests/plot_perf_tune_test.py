# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests of the performance and tuning plots."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.models import pls, plsda, splsda
from pythomics.tools.perf import perf_pls, perf_plsda
from pythomics.tools.tune_pls import tune_splsda
from pythomics.visualizations import plot_perf, plot_tune

ATOL = 1e-10


@pytest.fixture(scope="module")
def regression_assessment():
    """Return the assessed regression model and its measures."""
    dataset = load_linnerud()
    model = pls(dataset.exercise, dataset.physiological, ncomp=2)
    assessment = perf_pls(model, folds=4, nrepeat=3, seed=42)
    return model, assessment


@pytest.fixture(scope="module")
def discriminant_assessment():
    """Return the assessed discriminant model and its error rates."""
    dataset = load_nutrimouse()
    model = plsda(dataset.lipid, dataset.diet, ncomp=2)
    assessment = perf_plsda(model, folds=3, nrepeat=3, seed=42, dist="all")
    return model, assessment


@pytest.fixture(scope="module")
def discriminant_tuning():
    """Return the tuned discriminant model and its error rates."""
    dataset = load_nutrimouse()
    model = splsda(dataset.lipid, dataset.diet, ncomp=2, keep_x=[5, 3])
    tuning = tune_splsda(
        dataset.lipid,
        dataset.diet,
        ncomp=2,
        keep_x_grid=[3, 5, 8, 10],
        measure="BER",
        dist="max.dist",
        folds=3,
        nrepeat=3,
        seed=42,
    )
    return model, tuning


def test_the_plotted_measure_is_the_mean_of_the_repetitions(regression_assessment):
    """The plotted value of a measure is the mean of its repetitions."""
    _, assessment = regression_assessment

    outcome = plot_perf(assessment, criterion="MSEP")

    plotted = outcome.data["measures"]
    expected = (
        assessment.measures[assessment.measures["measure"] == "MSEP"]
        .groupby(["feature", "comp"])["value"]
        .mean()
    )
    for (feature, comp), value in expected.items():
        row = plotted[
            (plotted["feature"] == feature) & (plotted["comp"].astype(str) == str(comp))
        ]
        assert float(row["mean"].iloc[0]) == pytest.approx(value, abs=ATOL)


def test_the_plotted_deviation_is_the_one_of_the_repetitions(regression_assessment):
    """The error bars of a measure are the deviation of its repetitions."""
    _, assessment = regression_assessment

    outcome = plot_perf(assessment, criterion="MSEP")

    plotted = outcome.data["measures"]
    expected = (
        assessment.measures[assessment.measures["measure"] == "MSEP"]
        .groupby(["feature", "comp"])["value"]
        .std()
    )
    for (feature, comp), value in expected.items():
        row = plotted[
            (plotted["feature"] == feature) & (plotted["comp"].astype(str) == str(comp))
        ]
        assert float(row["sd"].iloc[0]) == pytest.approx(value, abs=ATOL)


def test_the_q2_measure_draws_its_limit(regression_assessment):
    """The Q2 criterion draws the limit of mixOmics."""
    _, assessment = regression_assessment

    outcome = plot_perf(assessment, criterion="Q2")

    assert outcome.data["lim_q2"] == pytest.approx(0.0975)
    axis = np.atleast_1d(outcome.ax)[0]
    limits = [line.get_ydata()[0] for line in axis.get_lines() if len(line.get_ydata())]
    assert 0.0975 in limits


def test_an_unknown_measure_is_rejected(regression_assessment):
    """A measure that the assessment does not have is rejected."""
    _, assessment = regression_assessment

    with pytest.raises(ValueError, match="criterion"):
        plot_perf(assessment, criterion="unknown")


def test_the_error_rate_plot_concatenates_the_measures(discriminant_assessment):
    """The error rate plot has one series per measure and distance."""
    _, assessment = discriminant_assessment

    outcome = plot_perf(assessment)

    assert outcome.data["measures"] == ["overall", "BER"]
    assert outcome.data["dist"] == list(assessment.error_rate.columns)
    for measure in ("overall", "BER"):
        for distance in assessment.error_rate.columns:
            column = f"{measure}_{distance}"
            np.testing.assert_allclose(
                outcome.data["error_rate"][column].to_numpy(),
                getattr(assessment, "error_rate" if measure == "overall" else "error_rate_ber")[
                    distance
                ].to_numpy(),
                atol=ATOL,
            )


def test_the_error_rate_plot_draws_the_deviation(discriminant_assessment):
    """The error rate plot draws the deviation of every repetition."""
    _, assessment = discriminant_assessment

    outcome = plot_perf(assessment)

    np.testing.assert_allclose(
        outcome.data["error_rate_sd"]["BER_max.dist"].to_numpy(),
        assessment.error_rate_ber_sd["max.dist"].to_numpy(),
        atol=ATOL,
    )


def test_the_overlay_draws_one_panel_per_distance(discriminant_assessment):
    """The overlay of the measures draws one panel per distance."""
    _, assessment = discriminant_assessment

    outcome = plot_perf(assessment, overlay="measure")

    assert len(np.atleast_1d(outcome.ax)) == len(assessment.error_rate.columns)


def test_the_overlay_draws_one_panel_per_measure(discriminant_assessment):
    """The overlay of the distances draws one panel per measure."""
    _, assessment = discriminant_assessment

    outcome = plot_perf(assessment, overlay="dist")

    assert len(np.atleast_1d(outcome.ax)) == 2


def test_the_tuning_plot_draws_the_error_rate(discriminant_tuning):
    """The tuning plot draws the error rate of every candidate."""
    _, tuning = discriminant_tuning

    outcome = plot_tune(tuning)

    np.testing.assert_allclose(
        outcome.data["error_rate"].to_numpy(),
        tuning.error_rate.to_numpy(),
        atol=ATOL,
    )


def test_the_tuning_plot_marks_the_optimum(discriminant_tuning):
    """The tuning plot marks the number of variables that was selected."""
    _, tuning = discriminant_tuning

    outcome = plot_tune(tuning)

    selected = tuning.choice_keep_x["max.dist"]
    assert [int(value) for value in outcome.data["optimum"]["keep_x"]] == list(selected)


def test_the_tuning_plot_marks_the_optimum_of_the_repetitions(discriminant_tuning):
    """The optimum is only marked when the tuning was repeated."""
    dataset = load_nutrimouse()
    tuning = tune_splsda(
        dataset.lipid,
        dataset.diet,
        ncomp=2,
        keep_x_grid=[3, 5, 8, 10],
        measure="BER",
        dist="max.dist",
        folds=3,
        nrepeat=2,
        seed=42,
    )

    outcome = plot_tune(tuning)

    assert outcome.data["optimum"].empty


def test_the_performance_method_returns_the_same_data(regression_assessment):
    """The method of the assessment draws the same data."""
    model, assessment = regression_assessment

    from_function = plot_perf(assessment, criterion="MSEP")
    from_method = assessment.plot(criterion="MSEP")

    pd.testing.assert_frame_equal(
        from_function.data["measures"], from_method.data["measures"]
    )


def test_the_tuning_method_returns_the_same_data(discriminant_tuning):
    """The method of the tuning draws the same data."""
    _, tuning = discriminant_tuning

    from_function = plot_tune(tuning)
    from_method = tuning.plot()

    pd.testing.assert_frame_equal(
        from_function.data["error_rate"], from_method.data["error_rate"]
    )
