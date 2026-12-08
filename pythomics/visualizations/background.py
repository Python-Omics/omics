# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Predicted background of a discriminant model.

The module ports ``mixOmics::background.predict``, which simulates a grid
over the space of the variates of the predictors and assigns every point of
the grid to a class, so that the sample plot can show the region that the
model predicts for each class.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._plot_common import block_variates, class_labels, ind_matrix

DISTANCES = ("max.dist", "centroids.dist", "mahalanobis.dist")


@dataclass
class BackgroundPredict:
    """The predicted background of a discriminant model.

    Attributes
    ----------
    grid : pandas.DataFrame
        The simulated points, with the columns ``x`` and ``y``.
    classes : pandas.DataFrame
        The class of every point of the grid, with one column per component.
    polygons : dict
        The boundary of the region of every class, one data frame with the
        columns ``x`` and ``y`` per class.
    increment : tuple of float
        The distance between two points of the grid.
    xlim : tuple of float
        The limits of the grid on the first component.
    ylim : tuple of float
        The limits of the grid on the second component.
    dist : str
        The distance that was used.
    comp_predicted : int
        The component whose classes were used to draw the regions.
    """

    grid: pd.DataFrame
    classes: pd.DataFrame
    polygons: dict = field(default_factory=dict)
    increment: tuple = (0.0, 0.0)
    xlim: tuple = (0.0, 0.0)
    ylim: tuple = (0.0, 0.0)
    dist: str = "max.dist"
    comp_predicted: int = 1

    def __iter__(self):
        """Iterate over the grid and the classes of the background."""
        yield self.grid
        yield self.classes


def _sequence(start: float, stop: float, step: float) -> np.ndarray:
    """Return the sequence of ``seq`` of R.

    The length of the sequence is computed the way R computes it, so that the
    last point does not exceed the limit because of a rounding of the
    division.
    """
    length = int(np.floor((stop - start) / step + 1e-10)) + 1
    return start + np.arange(length) * step


def _as_character_number(value: float) -> float:
    """Return the number as R converts it with ``as.character``.

    The comparison of the points of the grid of R uses the value that the
    double precision number takes when it is converted to a string with
    fifteen significant digits and parsed again.
    """
    return float("%.15g" % value)


def _scaled_indicator(model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the scaled indicator matrix of a discriminant model.

    The matrix of mixOmics is the indicator matrix of the classes, centred
    and scaled with the sample standard deviation of every column.
    """
    indicator = ind_matrix(model)
    if indicator is None:
        raise ValueError(
            "the background can only be calculated for a discriminant model"
        )
    values = np.asarray(indicator, dtype=float)
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=1)
    scale = np.where(scale > 0, scale, 1.0)
    return (values - center) / scale, center, scale


def _max_dist_classes(
    model, grid: np.ndarray, comp_predicted: int
) -> np.ndarray:
    """Return the class of every point of the grid with the maximum distance.

    The class of a point is the class whose prediction is the largest; the
    classes that are tied are joined with a slash, as in R.
    """
    variates = np.asarray(block_variates(model, "X"), dtype=float)
    variates = variates[:, :comp_predicted]
    scaled, center, scale = _scaled_indicator(model)
    coefficients = scaled.T @ variates
    levels = class_labels(model)
    classes = np.empty((grid.shape[0], comp_predicted), dtype=object)
    for component in range(comp_predicted):
        norms = np.sum(variates[:, : component + 1] ** 2, axis=0)
        denominators = np.tile(norms, (grid.shape[0], 1))
        predictions = (grid[:, : component + 1] / denominators) @ coefficients[
            :, : component + 1
        ].T
        predictions = predictions * scale + center
        best = predictions.max(axis=1)
        for row in range(grid.shape[0]):
            winners = [
                levels[index]
                for index in range(len(levels))
                if predictions[row, index] == best[row]
            ]
            classes[row, component] = "/".join(winners)
    return classes


def _centroid_classes(
    model, grid: np.ndarray, comp_predicted: int
) -> np.ndarray:
    """Return the class of every point of the grid with the centroid distance."""
    variates = np.asarray(block_variates(model, "X"), dtype=float)
    indicator = ind_matrix(model)
    levels = class_labels(model)
    classes = np.empty((grid.shape[0], comp_predicted), dtype=object)
    for component in range(comp_predicted):
        centroids = np.zeros((len(levels), comp_predicted), dtype=float)
        for index, level in enumerate(levels):
            mask = np.asarray(indicator[:, index], dtype=float) == 1
            centroids[index] = variates[mask, :comp_predicted].mean(axis=0)
        distances = np.zeros((grid.shape[0], len(levels)), dtype=float)
        for index, level in enumerate(levels):
            difference = grid[:, : component + 1] - centroids[index, : component + 1]
            distances[:, index] = np.sum(difference ** 2, axis=1)
        best = distances.min(axis=1)
        for row in range(grid.shape[0]):
            winners = [
                levels[index]
                for index in range(len(levels))
                if distances[row, index] == best[row]
            ]
            classes[row, component] = "/".join(winners)
    return classes


def _mahalanobis_classes(
    model, grid: np.ndarray, comp_predicted: int
) -> np.ndarray:
    """Return the class of every point of the grid with the Mahalanobis distance."""
    variates = np.asarray(block_variates(model, "X"), dtype=float)
    indicator = np.asarray(ind_matrix(model), dtype=float)
    levels = class_labels(model)
    classes = np.empty((grid.shape[0], comp_predicted), dtype=object)
    for component in range(comp_predicted):
        size = component + 1
        centroids = np.zeros((len(levels), size), dtype=float)
        for index in range(len(levels)):
            mask = indicator[:, index] == 1
            centroids[index] = variates[mask, :size].mean(axis=0)
        expected = indicator @ centroids
        residuals = variates[:, :size] - expected
        covariance = residuals.T @ residuals / indicator.shape[0]
        inverse = np.linalg.inv(covariance)
        stacked = grid[:, None, :size] - centroids[None, :, :size]
        if size == 1:
            distances = inverse[0, 0] * stacked[:, :, 0] ** 2
        else:
            matrix = np.einsum("iqk,kl,ipl->iqp", stacked, inverse, stacked)
            distances = np.sum(matrix ** 2, axis=2)
        best = distances.min(axis=1)
        for row in range(grid.shape[0]):
            winners = [
                levels[index]
                for index in range(len(levels))
                if distances[row, index] == best[row]
            ]
            classes[row, component] = "/".join(winners)
    return classes


def _contour(area: np.ndarray, increment: tuple[float, float]) -> list[int]:
    """Return the indices of the boundary of a region of the grid.

    The algorithm is the one of R: the first two points that do not have the
    nine neighbours of the grid are the start of the boundary, and the
    boundary grows with the neighbour that has the fewest neighbours.
    """
    increment_x, increment_y = increment
    areax = area[:, 0]
    areay = area[:, 1]
    contour: list[int] = []
    for index in range(area.shape[0]):
        a = areax[index]
        b = areay[index]
        found = 0
        for x in (a - increment_x, a, a + increment_x):
            for y in (b - increment_y, b, b + increment_y):
                matches_x = np.flatnonzero(areax == _as_character_number(x))
                matches_y = np.flatnonzero(areay == _as_character_number(y))
                if len(np.intersect1d(matches_x, matches_y)) > 0:
                    found += 1
        if found != 9:
            contour.append(index)
        if len(contour) == 2:
            break
    added = True
    while added:
        added = False
        point = contour[-1]
        a = areax[point]
        b = areay[point]
        candidates: list[int] = []
        neighbours: list[int] = []
        for x in (a - increment_x, a, a + increment_x):
            for y in (b - increment_y, b, b + increment_y):
                found = 0
                for xx in (x - increment_x, x, x + increment_x):
                    for yy in (y - increment_y, y, y + increment_y):
                        matches_x = np.flatnonzero(np.abs(areax - xx) < 1e-05)
                        matches_y = np.flatnonzero(np.abs(areay - yy) < 1e-05)
                        if len(np.intersect1d(matches_x, matches_y)) > 0:
                            found += 1
                if found != 9:
                    matches_x = np.flatnonzero(np.abs(areax - x) < 1e-05)
                    matches_y = np.flatnonzero(np.abs(areay - y) < 1e-05)
                    found_points = np.intersect1d(matches_x, matches_y)
                    for candidate in found_points:
                        if candidate not in contour:
                            candidates.append(int(candidate))
                            neighbours.append(found)
                            added = True
        if candidates:
            contour.append(candidates[int(np.argmin(neighbours))])
        else:
            added = False
    return contour


def background_predict(
    model,
    comp_predicted: int = 1,
    dist: str = "max.dist",
    xlim=None,
    ylim=None,
    resolution: int = 100,
) -> BackgroundPredict:
    """Predict the background of a discriminant model.

    Port of ``mixOmics::background.predict``. A grid is simulated over the
    space of the variates of the predictors, and every point of the grid is
    assigned to a class, so that the sample plot can show the region that the
    model predicts for each class.

    Parameters
    ----------
    model : object
        A fitted PLS-DA or sPLS-DA model.
    comp_predicted : int, default=1
        The component whose classes are used to draw the regions; ``1`` or
        ``2``.
    dist : {"max.dist", "centroids.dist", "mahalanobis.dist"}, default="max.dist"
        The distance that assigns a class to a point of the grid.
    xlim : tuple of float, optional
        The limits of the grid on the first component. The range of the
        variates, scaled by ``1.2``, is used by default.
    ylim : tuple of float, optional
        The limits of the grid on the second component.
    resolution : int, default=100
        The number of points of the grid per dimension.

    Returns
    -------
    BackgroundPredict
        The grid, the class of every point and the boundary of every region.

    Raises
    ------
    ValueError
        If the model is not a discriminant model, if the distance is unknown
        or if the component is not one or two.
    """
    if not getattr(model, "is_da", False):
        raise ValueError(
            "'background_predict' can only be calculated for 'plsda' and "
            "'splsda' models"
        )
    if dist not in DISTANCES:
        raise ValueError(
            "Choose one of the three following distances: 'max.dist', "
            "'centroids.dist' or 'mahalanobis.dist'"
        )
    if int(comp_predicted) not in (1, 2):
        raise ValueError("Can only show predicted background for 1 or 2 components")
    if xlim is not None and len(xlim) != 2:
        raise ValueError("'xlim' must be a vector of two values")
    if ylim is not None and len(ylim) != 2:
        raise ValueError("'ylim' must be a vector of two values")
    if float(resolution) <= 0:
        raise ValueError("'resolution' must be a positive value")

    variates = np.asarray(block_variates(model, "X"), dtype=float)
    limits = np.vstack([variates.min(axis=0), variates.max(axis=0)]) * 1.2
    if xlim is None:
        x_limits = limits[:, 0]
    else:
        x_limits = np.asarray(xlim, dtype=float)
    if ylim is None:
        y_limits = limits[:, 1]
    else:
        y_limits = np.asarray(ylim, dtype=float)
    increment_x = float((abs(x_limits[0]) + abs(x_limits[1])) / float(resolution))
    increment_y = float((abs(y_limits[0]) + abs(y_limits[1])) / float(resolution))
    x_values = _sequence(x_limits[0], x_limits[1], increment_x)
    y_values = _sequence(y_limits[0], y_limits[1], increment_y)
    grid = np.column_stack(
        [
            np.tile(x_values, len(y_values)),
            np.repeat(y_values, len(x_values)),
        ]
    )

    if dist == "max.dist":
        classes = _max_dist_classes(model, grid, int(comp_predicted))
    elif dist == "centroids.dist":
        classes = _centroid_classes(model, grid, int(comp_predicted))
    else:
        classes = _mahalanobis_classes(model, grid, int(comp_predicted))

    levels = class_labels(model)
    polygons = {}
    for level in levels:
        selected = np.flatnonzero(classes[:, int(comp_predicted) - 1] == level)
        if selected.size == 0:
            continue
        area = grid[selected]
        contour = _contour(area, (increment_x, increment_y))
        polygons[level] = pd.DataFrame(
            area[contour], columns=["x", "y"]
        ).reset_index(drop=True)

    frame = pd.DataFrame(
        classes,
        columns=[f"comp{index + 1}" for index in range(classes.shape[1])],
    )
    return BackgroundPredict(
        grid=pd.DataFrame(grid, columns=["x", "y"]),
        classes=frame,
        polygons=polygons,
        increment=(increment_x, increment_y),
        xlim=(float(x_limits[0]), float(x_limits[1])),
        ylim=(float(y_limits[0]), float(y_limits[1])),
        dist=dist,
        comp_predicted=int(comp_predicted),
    )
