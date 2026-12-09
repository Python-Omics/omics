# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Performance plots of the cross-validation of the PLS family.

The module ports the ``plot`` methods of the ``perf`` objects of mixOmics:
``plot.perf.pls.mthd`` for the regression models and ``plot.perf.plsda.mthd``
for the discriminant ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._plot_common import PlotResult, mixo_colors

LIM_Q2 = 0.0975


def _summary(measures: pd.DataFrame) -> pd.DataFrame:
    """Return the mean and the deviation of every measure.

    The summary of R groups the values of every feature and every component
    and computes their mean and their sample standard deviation.
    """
    frame = measures.copy()
    frame["comp"] = frame["comp"].astype(str)
    summary = (
        frame.groupby(["measure", "feature", "comp"], as_index=False)["value"]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary["sd"] = summary["std"].fillna(0.0)
    summary = summary.drop(columns=["std"])
    summary["comp"] = summary["comp"].astype(int)
    summary = summary.sort_values(["measure", "feature", "comp"], kind="stable")
    return summary.reset_index(drop=True)


def _regression_data(result, criterion: str, sd: bool) -> dict:
    """Return the data of the performance plot of a regression model."""
    measures = result.measures
    names = sorted(measures["measure"].unique())
    if criterion not in names:
        raise ValueError(
            "'criterion' must be one of the measures of the assessment: "
            + ", ".join(names)
        )
    summary = _summary(measures)
    summary = summary[summary["measure"] == criterion].copy()
    summary["lower"] = summary["mean"] - summary["sd"]
    summary["upper"] = summary["mean"] + summary["sd"]
    features = sorted(summary["feature"].unique())
    limits = None
    if criterion.startswith("cor"):
        limits = (
            float(min(0.0, summary["lower"].min())),
            float(max(1.0, summary["upper"].max())),
        )
    return {
        "measures": summary,
        "criterion": criterion,
        "features": features,
        "components": sorted(summary["comp"].unique().tolist()),
        "ylim": limits,
        "lim_q2": LIM_Q2,
        "sd": bool(sd),
    }


def _discriminant_data(result, measure, dist) -> dict:
    """Return the data of the performance plot of a discriminant model."""
    available = {"overall": result.error_rate, "BER": result.error_rate_ber}
    deviations = {"overall": result.error_rate_sd, "BER": result.error_rate_ber_sd}
    measures = list(available)
    if "all" in measure:
        measure = measures
    else:
        measure = [value for value in measure if value in available]
    if not measure:
        raise ValueError(
            "'measure' should be among the ones used in the assessment: "
            + ", ".join(measures)
        )
    distances = list(result.error_rate.columns)
    if "all" in dist:
        dist = distances
    else:
        dist = [value for value in dist if value in distances]
    if not dist:
        raise ValueError(
            "'dist' should be among the ones used in the assessment: "
            + ", ".join(distances)
        )
    error_rate = pd.DataFrame(index=result.error_rate.index)
    error_rate_sd = pd.DataFrame(index=result.error_rate.index)
    for name in measure:
        for distance in dist:
            error_rate[f"{name}_{distance}"] = available[name][distance]
            if deviations[name] is not None:
                error_rate_sd[f"{name}_{distance}"] = deviations[name][distance]
    return {
        "error_rate": error_rate,
        "error_rate_sd": error_rate_sd if result.error_rate_sd is not None else None,
        "measures": measure,
        "dist": dist,
        "components": [str(value) for value in result.error_rate.index],
    }


def _block_data(result, measure, dist, weighted: bool, sd: bool) -> dict:
    """Return the data of the performance plot of a block model.

    The error rates of the votes of the blocks are drawn, as the
    ``plot.perf.sgccda.mthd`` method of mixOmics does: the overall error rate
    and the balanced error rate of the majority or of the weighted vote, one
    series per distance.
    """
    votes = (
        result.weighted_vote_error_rate
        if weighted
        else result.majority_vote_error_rate
    )
    deviations = (
        result.weighted_vote_error_rate_sd
        if weighted
        else result.majority_vote_error_rate_sd
    )
    distances = list(votes)
    if "all" in dist:
        dist = distances
    else:
        dist = [value for value in dist if value in distances]
    if not dist:
        raise ValueError(
            "'dist' should be among the ones used in your call to 'perf': "
            + ", ".join(distances)
        )
    measures = ["Overall.BER", "Overall.ER"]
    if "all" in measure or measure is None:
        selected = measures
    else:
        selected = [
            value
            for value, name in (("Overall.BER", "BER"), ("Overall.ER", "overall"))
            if name in measure or value in measure
        ]
    if not selected:
        raise ValueError(
            "'measure' should be among the ones used in your call to 'perf': "
            + ", ".join(["BER", "overall"])
        )
    components = list(next(iter(votes.values())).columns)
    error_rate = pd.DataFrame(index=components)
    error_rate_sd = pd.DataFrame(index=components)
    for name in selected:
        for distance in dist:
            frame = votes[distance]
            error_rate[f"{name}_{distance}"] = frame.loc[name].to_numpy()
            if sd and deviations is not None and distance in deviations:
                error_rate_sd[f"{name}_{distance}"] = (
                    deviations[distance].loc[name].to_numpy()
                )
            else:
                error_rate_sd[f"{name}_{distance}"] = np.nan
    return {
        "error_rate": error_rate,
        "error_rate_sd": error_rate_sd if sd else None,
        "measures": selected,
        "dist": dist,
        "components": components,
        "weighted": bool(weighted),
        "blocks": list(result.error_rate),
    }


def plot_perf(
    result,
    criterion: str = "MSEP",
    measure=("all",),
    dist=("all",),
    overlay: str = "all",
    sd: bool | None = None,
    weighted: bool = True,
    colors=None,
    ax=None,
    figsize: tuple[float, float] = (8.0, 6.0),
    title: str | None = None,
) -> PlotResult:
    """Draw the performance of a cross-validation, as ``perf`` does.

    Parameters
    ----------
    result : PerfPLSResult, PerfPLSDAResult or BlockPerfResult
        The assessed model.
    criterion : str, default="MSEP"
        The measure of the regression models that is drawn; the measures of
        the assessment are used by default.
    measure : {"all", "overall", "BER"}, default="all"
        The measures of the discriminant models that are drawn.
    dist : {"all", "max.dist", "centroids.dist", "mahalanobis.dist"}, default="all"
        The distances of the discriminant models that are drawn.
    overlay : {"all", "measure", "dist"}, default="all"
        Whether every series is drawn on the same panel, whether the measures
        share a panel per distance or whether the distances share a panel per
        measure.
    sd : bool, optional
        Whether the deviation of the repetitions is drawn. The deviation is
        drawn when the assessment was repeated at least three times.
    weighted : bool, default=True
        Whether the weighted vote or the majority vote is drawn, for the block
        models.
    colors : sequence of str, optional
        The colours of the series.
    ax : matplotlib.axes.Axes or list of matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(8.0, 6.0)
        The size of the figure of every panel.
    title : str, optional
        The title of the plot.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt

    if hasattr(result, "majority_vote_error_rate"):
        return _plot_block(
            result, measure, dist, overlay, sd, weighted, colors, ax, figsize, title
        )
    if hasattr(result, "error_rate"):
        return _plot_discriminant(
            result, measure, dist, overlay, sd, colors, ax, figsize, title
        )
    return _plot_regression(result, criterion, sd, colors, ax, figsize, title)


def _plot_block(
    result, measure, dist, overlay, sd, weighted, colors, ax, figsize, title
) -> PlotResult:
    """Draw the error rate of the votes of a block model."""
    import matplotlib.pyplot as plt

    if sd is None:
        sd = result.majority_vote_error_rate_sd is not None
    data = _block_data(result, measure, dist, bool(weighted), bool(sd))
    palette = mixo_colors(len(data["dist"]), colors)
    components = np.arange(1, len(data["components"]) + 1, dtype=float)

    if overlay == "measure":
        panels = data["dist"]
    elif overlay == "dist":
        panels = data["measures"]
    else:
        panels = [None]

    if ax is None:
        fig, axes = plt.subplots(
            1, len(panels), figsize=(figsize[0] * len(panels), figsize[1]),
            squeeze=False,
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    for axis, panel in zip(axes, panels):
        if panel is None:
            series = list(data["error_rate"].columns)
        elif panel in data["dist"]:
            series = [f"{name}_{panel}" for name in data["measures"]]
        else:
            series = [f"{panel}_{distance}" for distance in data["dist"]]
        for name in series:
            values = data["error_rate"][name].to_numpy()
            distance = name.split("_", 1)[1]
            color = palette[data["dist"].index(distance)]
            axis.plot(components, values, color=color, marker="o", linewidth=2)
            if sd and data["error_rate_sd"] is not None:
                deviation = data["error_rate_sd"][name].to_numpy()
                axis.errorbar(
                    components,
                    values,
                    yerr=deviation,
                    fmt="none",
                    ecolor=color,
                    capsize=3,
                )
        axis.set_xticks(components)
        axis.set_xticklabels(data["components"])
        axis.set_xlabel("Component")
        axis.set_ylabel("Classification error rate")
        if panel is not None:
            axis.set_title(str(panel))

    if title is not None:
        fig.suptitle(title)

    data["overlay"] = overlay
    data["colors"] = palette
    return PlotResult(
        fig=fig,
        ax=axes if len(axes) > 1 else axes[0],
        data=data,
    )


def _plot_regression(
    result, criterion, sd, colors, ax, figsize, title
) -> PlotResult:
    """Draw the performance of a regression model."""
    import matplotlib.pyplot as plt

    if sd is None:
        sd = bool(result.measures["nrep"].max() >= 3)
    data = _regression_data(result, criterion, bool(sd))
    summary = data["measures"]
    features = data["features"]
    palette = mixo_colors(len(features), colors)

    if ax is None:
        fig, axes = plt.subplots(
            1, len(features), figsize=(figsize[0] * len(features), figsize[1]),
            squeeze=False,
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    for axis, feature, color in zip(axes, features, palette):
        frame = summary[summary["feature"] == feature]
        components = frame["comp"].to_numpy()
        values = frame["mean"].to_numpy()
        axis.plot(components, values, color=color, marker="o", linestyle="-")
        if data["sd"]:
            axis.errorbar(
                components,
                values,
                yerr=frame["sd"].to_numpy(),
                fmt="none",
                ecolor=mixo_colors(2)[1],
                capsize=3,
            )
        if "Q2" in criterion:
            axis.axhline(data["lim_q2"], color="0.3", linewidth=1.3)
        if data["ylim"] is not None:
            axis.set_ylim(*data["ylim"])
        axis.set_xticks(data["components"])
        axis.set_xlabel("Number of components")
        axis.set_ylabel(criterion)
        axis.set_title(str(feature))

    if title is not None:
        fig.suptitle(title)

    return PlotResult(
        fig=fig,
        ax=axes if len(axes) > 1 else axes[0],
        data=data,
    )


def _plot_discriminant(
    result, measure, dist, overlay, sd, colors, ax, figsize, title
) -> PlotResult:
    """Draw the error rate of a discriminant model."""
    import matplotlib.pyplot as plt

    if sd is None:
        sd = result.error_rate_sd is not None
    data = _discriminant_data(result, measure, dist)
    palette = mixo_colors(len(data["dist"]), colors)
    components = np.arange(1, len(data["components"]) + 1, dtype=float)

    if overlay == "measure":
        panels = data["dist"]
    elif overlay == "dist":
        panels = data["measures"]
    else:
        panels = [None]

    if ax is None:
        fig, axes = plt.subplots(
            1, len(panels), figsize=(figsize[0] * len(panels), figsize[1]),
            squeeze=False,
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    for axis, panel in zip(axes, panels):
        if panel is None:
            series = list(data["error_rate"].columns)
        elif panel in data["dist"]:
            series = [
                f"{name}_{panel}" for name in data["measures"]
            ]
        else:
            series = [
                f"{panel}_{distance}" for distance in data["dist"]
            ]
        for name in series:
            values = data["error_rate"][name].to_numpy()
            if panel is None:
                color = palette[data["dist"].index(name.split("_", 1)[1])]
            elif panel in data["dist"]:
                color = palette[data["dist"].index(panel)]
            else:
                color = palette[data["dist"].index(name.split("_", 1)[1])]
            axis.plot(components, values, color=color, marker="o", linewidth=2)
            if sd and data["error_rate_sd"] is not None:
                deviation = data["error_rate_sd"][name].to_numpy()
                axis.errorbar(
                    components,
                    values,
                    yerr=deviation,
                    fmt="none",
                    ecolor=color,
                    capsize=3,
                )
        axis.set_xticks(components)
        axis.set_xticklabels(data["components"])
        axis.set_xlabel("Component")
        axis.set_ylabel("Classification error rate")
        if panel is not None:
            axis.set_title(str(panel))

    if title is not None:
        fig.suptitle(title)

    data["overlay"] = overlay
    data["colors"] = palette
    return PlotResult(
        fig=fig,
        ax=axes if len(axes) > 1 else axes[0],
        data=data,
    )
