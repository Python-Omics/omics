# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tuning plots of the PLS family.

The module ports the ``plot`` methods of the ``tune`` objects of mixOmics:
``plot.tune.spls`` for the regression models and ``plot.tune.splsda`` for the
discriminant ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._plot_common import PlotResult, mixo_colors


def _legend_labels(components: list[str], selected: list) -> list[str]:
    """Return the labels of the legend of the discriminant tuning plot.

    The first component is labelled with its number and the other ones with
    the number of the components that they summarise, as in R.
    """
    numbers = [
        str(value).replace("comp", "") or str(index + 1)
        for index, value in enumerate(components)
    ]
    if len(selected) == 1:
        return ["1"]
    if len(selected) == len(components):
        return ["1"] + [f"1 to {number}" for number in numbers[1:]]
    return [f"1 to {number}" for number in numbers]


def _discriminant_data(result, optimal: bool) -> dict:
    """Return the data of the tuning plot of a discriminant model."""
    error_rate = result.error_rate
    error_rate_sd = result.error_rate_sd
    components = [str(value) for value in error_rate.columns]
    distances = list(result.choice_keep_x)
    distance = distances[0] if distances else None
    selected = (
        list(result.choice_keep_x[distance])
        if distance is not None
        else []
    )
    legend = _legend_labels(components, selected)
    marked = pd.DataFrame(columns=["comp", "keep_x"])
    if optimal and selected:
        rows = []
        for index, value in enumerate(selected):
            rows.append({"comp": components[index], "keep_x": value})
        marked = pd.DataFrame(rows)
    return {
        "error_rate": error_rate,
        "error_rate_sd": error_rate_sd,
        "components": components,
        "legend": legend,
        "optimum": marked,
        "dist": distance,
    }


def _regression_data(result, measure: str | None, sd: bool) -> dict:
    """Return the data of the tuning plot of a regression model."""
    frame = result.measure_pred.copy()
    measures = sorted(frame["measure"].unique())
    if measure is None:
        measure = result.call.get("measure") or measures[0]
    if measure not in measures:
        raise ValueError(
            "'measure' must be one of the measures of the tuning: "
            + ", ".join(measures)
        )
    frame = frame[frame["measure"] == measure].copy()
    keep_x = sorted(frame["keepX"].unique())
    keep_y = sorted(frame["keepY"].unique())
    if len(keep_x) > 1 and len(keep_y) > 1:
        layout = "bubble"
        keep = None
    elif len(keep_x) > 1:
        layout = "line"
        keep = "keepX"
        frame = frame[frame["V"] == "t"].copy()
    elif len(keep_y) > 1:
        layout = "line"
        keep = "keepY"
        frame = frame[frame["V"] == "u"].copy()
    else:
        raise ValueError("Unexpected error. Invalid keepX and/or keepY.")
    return {
        "measure_pred": frame,
        "layout": layout,
        "keep": keep,
        "measure": measure,
        "optimum": frame[frame["optimum.keepA"]].copy(),
        "sd": bool(sd),
    }


def plot_tune_spca(
    result,
    optimal: bool = True,
    sd: bool | None = None,
    colors=None,
    ax=None,
    figsize: tuple[float, float] = (8.0, 6.0),
    title: str | None = None,
) -> PlotResult:
    """Draw the correlation of the candidates of a sparse tuning.

    Port of ``mixOmics::plot.tune.spca``. Every component is drawn with the
    correlation of its candidates, the deviation of the repetitions when the
    tuning was repeated, and the selected candidate marked.

    Parameters
    ----------
    result : TuneSPCAResult
        The tuned model.
    optimal : bool, default=True
        Whether the selected candidate is marked. mixOmics only marks it when
        the tuning was repeated at least three times.
    sd : bool, optional
        Whether the deviation of the repetitions is drawn.
    colors : sequence of str, optional
        The colours of the components.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(8.0, 6.0)
        The size of the figure.
    title : str, optional
        The title of the plot.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    frames = list(result.cor_comp.values())
    components = list(result.cor_comp)
    if sd is None:
        sd = bool(result.call.get("nrepeat", 1) > 2)
    palette = mixo_colors(len(components), colors)

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize)
    else:
        axis = ax
        fig = axis.figure

    drawn = pd.concat(
        [frame.assign(comp=component) for frame, component in zip(frames, components)],
        ignore_index=True,
    )
    for index, (frame, component) in enumerate(zip(frames, components)):
        axis.plot(
            frame["keepX"].to_numpy(),
            frame["cor.mean"].to_numpy(),
            color=palette[index],
            marker="o",
            label=f"comp {index + 1}",
        )
        if sd and np.isfinite(frame["cor.sd"].to_numpy()).all():
            axis.errorbar(
                frame["keepX"].to_numpy(),
                frame["cor.mean"].to_numpy(),
                yerr=frame["cor.sd"].to_numpy(),
                fmt="none",
                ecolor=palette[index],
                capsize=3,
            )
        if optimal and result.call.get("nrepeat", 1) > 2:
            selected = frame[frame["opt.keepX"].notna()]
            if len(selected):
                axis.scatter(
                    selected["keepX"].to_numpy(),
                    selected["cor.mean"].to_numpy(),
                    color=palette[index],
                    marker="D",
                    s=70,
                    zorder=5,
                )
    axis.set_xscale("log")
    axis.set_xticks(sorted(drawn["keepX"].unique()))
    axis.get_xaxis().set_major_formatter(ScalarFormatter())
    axis.set_xlabel("Number of features selected")
    axis.set_ylabel("Correlation of components")
    axis.legend(title="Comp")
    if title is not None:
        axis.set_title(title)

    return PlotResult(
        fig=fig,
        ax=axis,
        data={
            "correlations": drawn,
            "components": components,
            "colors": palette,
        },
    )


def _block_data(result, sd: bool) -> dict:
    """Return the data of the tuning plot of a block model.

    The candidates of every component are sorted by decreasing error rate, as
    the ``plot.tune.block.splsda`` method of mixOmics does.
    """
    error = result.error_rate
    deviations = result.error_rate_sd
    components = list(error.columns)
    frames = {}
    for component in components:
        values = error[component].to_numpy()
        order = np.argsort(-values, kind="stable")
        frame = pd.DataFrame(
            {
                "name": list(error.index),
                "error": values[order],
            }
        )
        if sd and deviations is not None:
            frame["error_sd"] = deviations[component].to_numpy()[order]
        frames[component] = frame
    return {
        "error_rate": error,
        "error_rate_sd": deviations,
        "frames": frames,
        "components": components,
        "candidates": list(error.index),
        "choice_keep_x": result.choice_keep_x,
        "measure": result.measure,
    }


def plot_tune(
    result,
    measure: str | None = None,
    optimal: bool = True,
    sd: bool | None = None,
    colors=None,
    ax=None,
    figsize: tuple[float, float] = (8.0, 6.0),
    title: str | None = None,
) -> PlotResult:
    """Draw the result of a tuning, as ``tune`` does.

    Parameters
    ----------
    result : TunePLSResult, TuneSPLSResult or BlockTuneResult
        The tuned model.
    measure : str, optional
        The criterion of the regression models that is drawn; ``"cor"`` and
        ``"RSS"`` are the criteria of mixOmics.
    optimal : bool, default=True
        Whether the selected candidate is marked. mixOmics only marks it when
        the tuning was repeated at least three times.
    sd : bool, optional
        Whether the deviation of the repetitions is drawn. The deviation is
        drawn when the tuning was repeated at least three times.
    colors : sequence of str, optional
        The colours of the components.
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

    if hasattr(result, "choice_keep_x") and hasattr(result, "measure"):
        return _plot_block(result, sd, colors, ax, figsize, title)
    if hasattr(result, "measure_pred"):
        return _plot_regression(result, measure, sd, colors, ax, figsize, title)
    return _plot_discriminant(result, optimal, sd, colors, ax, figsize, title)


def _plot_block(result, sd, colors, ax, figsize, title) -> PlotResult:
    """Draw the error rate of the candidates of a block model."""
    import matplotlib.pyplot as plt

    if sd is None:
        sd = result.error_rate_sd is not None
    data = _block_data(result, bool(sd))
    palette = mixo_colors(len(data["components"]), colors)
    label = (
        "Classification error rate"
        if data["measure"] == "overall"
        else "Balanced error rate"
    )

    if ax is None:
        fig, axes = plt.subplots(
            1,
            len(data["components"]),
            figsize=(figsize[0] * len(data["components"]), figsize[1]),
            squeeze=False,
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    for index, (axis, component) in enumerate(zip(axes, data["components"])):
        frame = data["frames"][component]
        positions = np.arange(len(frame))
        axis.barh(
            positions,
            frame["error"].to_numpy(),
            color=palette[index],
            height=0.7,
        )
        if sd and "error_sd" in frame:
            deviation = frame["error_sd"].to_numpy()
            axis.errorbar(
                frame["error"].to_numpy(),
                positions,
                xerr=deviation,
                fmt="none",
                ecolor="black",
                capsize=3,
            )
        axis.set_yticks(positions)
        axis.set_yticklabels(frame["name"])
        axis.set_xlabel("Number of selected features for each block")
        axis.set_ylabel(label)
        axis.set_title(str(component))

    if title is not None:
        fig.suptitle(title)

    return PlotResult(
        fig=fig,
        ax=axes if len(axes) > 1 else axes[0],
        data=data,
    )


def _plot_discriminant(result, optimal, sd, colors, ax, figsize, title) -> PlotResult:
    """Draw the error rate of the candidates of a discriminant model."""
    import matplotlib.pyplot as plt

    if sd is None:
        sd = result.error_rate_sd is not None
    repeats = int(result.call.get("nrepeat", 1) or 1)
    data = _discriminant_data(result, bool(optimal) and repeats > 2)
    palette = mixo_colors(len(data["components"]), colors)
    features = data["error_rate"].index.to_numpy(dtype=float)

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize)
    else:
        axis = ax
        fig = axis.figure

    for index, component in enumerate(data["components"]):
        values = data["error_rate"][component].to_numpy()
        axis.plot(
            features,
            values,
            color=palette[index],
            marker="o",
            linewidth=2,
            label=data["legend"][index],
        )
        if sd and data["error_rate_sd"] is not None:
            axis.errorbar(
                features,
                values,
                yerr=data["error_rate_sd"][component].to_numpy(),
                fmt="none",
                ecolor=palette[index],
                capsize=3,
            )
    for row in data["optimum"].itertuples(index=False):
        component = data["components"].index(row.comp)
        value = data["error_rate"].loc[
            data["error_rate"].index == row.keep_x, row.comp
        ]
        if len(value):
            axis.scatter(
                [row.keep_x],
                [float(value.iloc[0])],
                color=palette[component],
                marker="D",
                s=70,
                zorder=5,
            )
    axis.set_xscale("log")
    axis.set_xticks(features)
    axis.set_xticklabels([str(int(value)) for value in features])
    axis.set_xlabel("Number of selected features")
    axis.set_ylabel(
        "Balanced error rate"
        if result.call.get("measure") == "BER"
        else "Classification error rate"
    )
    axis.legend(title="Component")
    if title is not None:
        axis.set_title(title)

    return PlotResult(fig=fig, ax=axis, data=data)


def _plot_regression(result, measure, sd, colors, ax, figsize, title) -> PlotResult:
    """Draw the criterion of the candidates of a regression model."""
    import matplotlib.pyplot as plt

    if sd is None:
        sd = not bool(result.measure_pred["sd"].isna().any())
    data = _regression_data(result, measure, bool(sd))
    frame = data["measure_pred"]

    if data["layout"] == "bubble":
        return _plot_bubbles(data, colors, ax, figsize, title)
    return _plot_lines(data, colors, ax, figsize, title)


def _plot_bubbles(data, colors, ax, figsize, title) -> PlotResult:
    """Draw the candidates of a tuning as bubbles."""
    import matplotlib.pyplot as plt

    frame = data["measure_pred"]
    facets = [
        (value, component)
        for value in frame["V"].unique()
        for component in sorted(frame["comp"].unique())
    ]
    palette = mixo_colors(len(facets), colors)
    values = frame["mean"].to_numpy()
    sizes = pd.Series(
        20.0
        + 180.0
        * (values - values.min())
        / max(float(values.max() - values.min()), 1e-12),
        index=frame.index,
    )
    deviations = frame["sd"].to_numpy()

    if ax is None:
        fig, axes = plt.subplots(
            1, len(facets), figsize=(figsize[0] * len(facets), figsize[1]),
            squeeze=False,
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    for axis, (value, component), color in zip(axes, facets, palette):
        selected = frame[(frame["V"] == value) & (frame["comp"] == component)]
        positions = selected.index.to_numpy()
        axis.scatter(
            selected["keepX"].to_numpy(),
            selected["keepY"].to_numpy(),
            s=sizes[positions],
            c=selected["sd"].to_numpy(),
            cmap="coolwarm",
            marker="o",
        )
        optimum = selected[selected["optimum.keepA"]]
        if len(optimum):
            axis.scatter(
                optimum["keepX"].to_numpy(),
                optimum["keepY"].to_numpy(),
                s=sizes[optimum.index.to_numpy()],
                facecolors="none",
                edgecolors="green",
                linewidths=1.3,
            )
        axis.set_xlabel("keepX")
        axis.set_ylabel("keepY")
        axis.set_title(f"V = {value}, comp {component}")

    if title is not None:
        fig.suptitle(title)

    return PlotResult(fig=fig, ax=axes if len(axes) > 1 else axes[0], data=data)


def _plot_lines(data, colors, ax, figsize, title) -> PlotResult:
    """Draw the criterion of the candidates of a tuning as lines."""
    import matplotlib.pyplot as plt

    frame = data["measure_pred"]
    keep = data["keep"]
    components = sorted(frame["comp"].unique())
    palette = mixo_colors(len(components), colors)

    if ax is None:
        fig, axis = plt.subplots(figsize=figsize)
    else:
        axis = ax
        fig = axis.figure

    for index, component in enumerate(components):
        selected = frame[frame["comp"] == component].sort_values(keep)
        axis.plot(
            selected[keep].to_numpy(),
            selected["mean"].to_numpy(),
            color=palette[index],
            marker="o",
            label=f"comp {component}",
        )
        if data["sd"]:
            axis.errorbar(
                selected[keep].to_numpy(),
                selected["mean"].to_numpy(),
                yerr=selected["sd"].to_numpy(),
                fmt="none",
                ecolor=palette[index],
                capsize=3,
            )
        optimum = selected[selected["optimum.keepA"]]
        if len(optimum):
            axis.scatter(
                optimum[keep].to_numpy(),
                optimum["mean"].to_numpy(),
                facecolors="none",
                edgecolors="green",
                s=90,
                linewidths=1.3,
                zorder=5,
            )
    axis.set_xlabel(keep)
    axis.set_ylabel(data["measure"])
    axis.legend(title="Component")
    if title is not None:
        axis.set_title(title)

    return PlotResult(fig=fig, ax=axis, data=data)
