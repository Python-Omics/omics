# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Confidence ellipse coordinates compatible with the R ``ellipse`` package."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def ellipse_coordinates(
    x: np.ndarray, y: np.ndarray, level: float = 0.95, npoints: int = 100
) -> np.ndarray:
    """Return the ``npoints`` x 2 coordinates of a confidence ellipse.

    The computation mirrors ``ellipse:::ellipse.default`` when called by
    ``mixOmics::plotIndiv`` with a covariance matrix and a centre: the
    covariance is estimated with ``n - 1`` in the denominator, the correlation
    is clamped to ``[-1, 1]``, and the ellipse radius is
    ``sqrt(qchisq(level, df = 2))``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("'x' and 'y' must be one-dimensional arrays of equal length")
    if not 0 <= float(level) <= 1:
        raise ValueError("The value taken by 'ellipse.level' must be between 0 and 1")
    if int(npoints) < 2:
        raise ValueError("'npoints' must be at least 2")
    if x.size < 2:
        raise ValueError("at least two observations are required to build an ellipse")

    coordinates = np.column_stack((x, y))
    covariance = np.cov(coordinates, rowvar=False, ddof=1)
    scale = np.sqrt(np.diag(covariance))
    centre = coordinates.mean(axis=0)
    # ``ellipse.default`` divides the correlation by each scale only when the
    # scale is positive, so a degenerate (zero variance) group collapses to its
    # centre instead of producing missing coordinates.
    correlation = covariance[0, 1]
    if scale[0] > 0:
        correlation = correlation / scale[0]
    if scale[1] > 0:
        correlation = correlation / scale[1]
    correlation = np.clip(correlation, -1.0, 1.0)
    angle = np.arccos(correlation)
    radius = np.sqrt(chi2.ppf(float(level), 2))
    t = np.linspace(0.0, 2.0 * np.pi, int(npoints))
    return np.column_stack(
        (
            centre[0] + radius * scale[0] * np.cos(t + angle / 2.0),
            centre[1] + radius * scale[1] * np.cos(t - angle / 2.0),
        )
    )
