# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Variable plots, the equivalent of ``mixOmics::plotVar``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._plot_common import (
    PlotResult,
    as_frame,
    block_data,
    block_loadings,
    block_names,
    block_variates,
    feature_names,
    is_block_model,
    mixo_colors,
)


def _correlation_variates(
    model, block: str, comp: tuple[int, int], blocks: tuple[str, ...]
) -> np.ndarray:
    """Return the variates that ``plotVar`` correlates a block with.

    RCC correlates both blocks with the sum of the variates of the two blocks,
    the canonical PLS models correlate the outcome with its own variates and
    every other model correlates the block with the variates of ``X``.  The
    block models correlate every block with its own variates.
    """
    columns = [int(comp[0]) - 1, int(comp[1]) - 1]
    if is_block_model(model):
        return block_variates(model, block)[:, columns]
    is_rcc = (
        "Y" in blocks
        and not getattr(model, "is_da", False)
        and getattr(model, "mode", None) is None
    )
    if is_rcc:
        values = (
            block_variates(model, "X")[:, columns]
            + block_variates(model, "Y")[:, columns]
        )
    elif block == "Y" and getattr(model, "mode", None) == "canonical":
        values = block_variates(model, "Y")[:, columns]
    else:
        values = block_variates(model, "X")[:, columns]
    return values


def _selected_variables(
    model, block: str, comp: tuple[int, int]
) -> list[int] | None:
    """Return the positions of the variables drawn by ``plotVar``.

    The sparse models only draw the variables that they selected on one of the
    drawn components, keeping the order of the block.  ``None`` is returned
    when every variable of the block is drawn.
    """
    try:
        loadings = np.asarray(block_loadings(model, block), dtype=float)
    except ValueError:
        return None
    columns = [int(comp[0]) - 1, int(comp[1]) - 1]
    mask = np.zeros(loadings.shape[0], dtype=bool)
    for column in columns:
        if 0 <= column < loadings.shape[1]:
            mask |= np.abs(loadings[:, column]) > np.finfo(float).eps
    if mask.all():
        return None
    if not mask.any():
        return []
    return list(np.flatnonzero(mask))


def orthogonalise(variates: np.ndarray) -> np.ndarray:
    """Return the orthogonalised variates, as mixOmics does.

    The variates are centered, each column is scaled to unit norm and the
    columns are rotated with the eigenvectors of their correlation matrix, so
    that the correlations with the variables are the ones of the orthogonal
    components.

    Parameters
    ----------
    variates : numpy.ndarray
        The variates of a block, with one column per component.

    Returns
    -------
    numpy.ndarray
        The orthogonalised variates.
    """
    values = np.asarray(variates, dtype=float)
    centered = values - values.mean(axis=0)
    norms = np.sqrt(np.sum(centered ** 2, axis=0))
    norms[norms == 0] = 1.0
    normalized = centered / norms
    covariance = normalized.T @ normalized
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if float(np.min(eigenvalues)) < 1e-10:
        return normalized * np.nan
    rotation = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    return normalized @ rotation


def block_correlations(data: np.ndarray, variates: np.ndarray) -> np.ndarray:
    """Return the correlations of the variables with the components.

    Parameters
    ----------
    data : numpy.ndarray
        The data of a block.
    variates : numpy.ndarray
        The variates of the block.

    Returns
    -------
    numpy.ndarray
        The correlations, with one row per variable and one column per
        component.
    """
    values = np.asarray(data, dtype=float)
    scores = orthogonalise(variates)
    if np.isfinite(values).all() and np.isfinite(scores).all():
        centered = values - values.mean(axis=0)
        scores = scores - scores.mean(axis=0)
        numerator = centered.T @ scores
        denominator = np.sqrt(
            np.sum(centered ** 2, axis=0)[:, None]
            * np.sum(scores ** 2, axis=0)[None, :]
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            correlations = np.where(denominator > 0, numerator / denominator, np.nan)
        return correlations
    # ``cor`` uses the pairwise complete observations, so the missing values of
    # a variable only affect its own correlations.
    correlations = np.full((values.shape[1], scores.shape[1]), np.nan)
    usable_scores = np.isfinite(scores).all(axis=1)
    for column in range(values.shape[1]):
        keep = usable_scores & np.isfinite(values[:, column])
        if int(np.sum(keep)) < 2:
            continue
        variable = values[keep, column]
        variable = variable - variable.mean()
        score = scores[keep]
        score = score - score.mean(axis=0)
        numerator = variable @ score
        denominator = np.sqrt(np.sum(variable ** 2) * np.sum(score ** 2, axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            correlations[column] = np.where(denominator > 0, numerator / denominator, np.nan)
    return correlations


def plot_var(
    model,
    comp: tuple[int, int] = (1, 2),
    cutoff: float = 0.0,
    rad_in: float = 0.5,
    var_names: bool = True,
    blocks: tuple[str, ...] | None = None,
    overlap: bool | None = None,
    colors=None,
    ax=None,
    figsize: tuple[float, float] = (8.0, 6.0),
) -> PlotResult:
    """Plot the correlation circles of the variables, as ``mixOmics::plotVar``.

    Parameters
    ----------
    model : object
        A fitted PCA, PLS, sPLS, PLS-DA, sPLS-DA, RCC or block model.
    comp : tuple of int, default=(1, 2)
        The components drawn on the x and the y axis.
    cutoff : float, default=0.0
        The variables whose correlations are below this value in absolute
        value are not drawn.
    rad_in : float, default=0.5
        The radius of the inner circle.
    var_names : bool, default=True
        Whether the names of the variables are drawn.
    blocks : tuple of str, optional
        The blocks drawn; every block of the model is drawn by default.
    overlap : bool, optional
        Whether the variables of every block are drawn in one single panel.
        The default is the one of mixOmics for the block models, which draw
        every variable in one figure, and one panel per block for the other
        models.
    colors : sequence of str, optional
        The colours of the blocks.
    ax : matplotlib.axes.Axes, optional
        The axes of the plot; they are created when they are not given.
    figsize : tuple of float, default=(8.0, 6.0)
        The size of the figure of every panel.

    Returns
    -------
    PlotResult
        The figure, the axes and the data that were drawn.
    """
    import matplotlib.pyplot as plt

    comp = (int(comp[0]), int(comp[1]))
    if not 0.0 <= float(cutoff) <= 1.0:
        raise ValueError("'cutoff' must be between 0 and 1")
    if not 0.0 <= float(rad_in) <= 1.0:
        raise ValueError("'rad_in' must be between 0 and 1")
    block_model = is_block_model(model)
    if overlap is None:
        overlap = bool(block_model)

    available = block_names(model)
    if blocks is None:
        # The outcome of a discriminant model is a factor, so mixOmics only
        # draws the correlation circle of its predictors.
        if block_model:
            blocks = tuple(available)
        else:
            blocks = ("X",) if getattr(model, "is_da", False) else tuple(available)
    else:
        blocks = tuple(str(block) for block in blocks)
        unknown = [block for block in blocks if block not in available]
        if unknown:
            raise ValueError(f"unknown blocks: {', '.join(unknown)}")

    palette = mixo_colors(max(len(blocks), 1), colors)
    correlations = {}
    selected = {}
    for block in blocks:
        data = block_data(model, block)
        names = feature_names(model, block)
        # The sparse models only draw the variables that they select on the
        # drawn components; the variables keep the order of the block, as
        # ``plotVar`` does.
        keep = _selected_variables(model, block, comp)
        if keep is not None:
            data = data[:, keep]
            names = [names[index] for index in keep]
        # mixOmics correlates the variables with the drawn variates, using the
        # sum of both blocks for RCC and the variates of the outcome for the
        # canonical models.
        variates = _correlation_variates(model, block, comp, tuple(available))
        values = block_correlations(data, variates)
        frame = as_frame(
            values,
            index=names,
            columns=[f"comp{comp[0]}", f"comp{comp[1]}"],
        )
        if cutoff:
            keep = (
                (frame.abs() > float(cutoff)).any(axis=1).to_numpy()
            )
            frame = frame.iloc[np.flatnonzero(keep)]
            if frame.empty:
                raise ValueError(
                    "Cutoff value very high for the components "
                    f"{comp[0]} and {comp[1]}. No variable was selected."
                )
        correlations[block] = frame
        selected[block] = list(frame.index)

    # The block models draw one panel per block, or one single panel with
    # every variable when the blocks overlap.
    single_panel = bool(overlap)
    if single_panel:
        frames = [correlations[block] for block in blocks]
        merged = pd.concat(frames, keys=list(blocks))
    else:
        merged = None

    if ax is None:
        columns = 1 if single_panel else len(blocks)
        fig, axes = plt.subplots(
            1,
            columns,
            figsize=(figsize[0] * columns, figsize[1]),
            squeeze=False,
        )
        axes = list(axes.ravel())
    else:
        axes = list(np.atleast_1d(ax))
        fig = axes[0].figure

    if single_panel:
        axis = axes[0]
        for index, block in enumerate(blocks):
            frame = correlations[block]
            x_values = frame.iloc[:, 0].to_numpy()
            y_values = frame.iloc[:, 1].to_numpy()
            axis.scatter(x_values, y_values, color=palette[index], s=30)
            if var_names:
                for position, name in enumerate(frame.index):
                    axis.annotate(
                        str(name), (x_values[position], y_values[position]), fontsize=8
                    )
        unit = np.linspace(0, 2 * np.pi, 100)
        axis.plot(np.cos(unit), np.sin(unit), color="grey", linewidth=0.8)
        axis.plot(
            float(rad_in) * np.cos(unit),
            float(rad_in) * np.sin(unit),
            color="grey",
            linewidth=0.8,
            linestyle="--",
        )
        axis.set_xlim(-1.1, 1.1)
        axis.set_ylim(-1.1, 1.1)
        axis.set_aspect("equal", adjustable="datalim")
        axis.set_xlabel(f"comp {comp[0]}")
        axis.set_ylabel(f"comp {comp[1]}")
        axis.set_title("Correlation Circle Plot")
    else:
        for index, (axis, block) in enumerate(zip(axes, blocks)):
            frame = correlations[block]
            x_values = frame.iloc[:, 0].to_numpy()
            y_values = frame.iloc[:, 1].to_numpy()
            axis.scatter(x_values, y_values, color=palette[index], s=30)
            if var_names:
                for position, name in enumerate(frame.index):
                    axis.annotate(
                        str(name), (x_values[position], y_values[position]), fontsize=8
                    )
            unit = np.linspace(0, 2 * np.pi, 100)
            axis.plot(np.cos(unit), np.sin(unit), color="grey", linewidth=0.8)
            axis.plot(
                float(rad_in) * np.cos(unit),
                float(rad_in) * np.sin(unit),
                color="grey",
                linewidth=0.8,
                linestyle="--",
            )
            axis.set_xlim(-1.1, 1.1)
            axis.set_ylim(-1.1, 1.1)
            axis.set_aspect("equal", adjustable="datalim")
            axis.set_xlabel(f"comp {comp[0]}")
            axis.set_ylabel(f"comp {comp[1]}")
            axis.set_title(block)

    return PlotResult(
        fig=fig,
        ax=axes,
        data={
            "correlations": correlations,
            "selected": selected,
            "colors": {
                block: [palette[index]] * len(correlations[block])
                for index, block in enumerate(blocks)
            },
            "overlap": merged,
            "rad_in": float(rad_in),
            "cutoff": float(cutoff),
        },
    )
