# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared helpers for the visualization modules."""

import warnings

import numpy as np


def get_cross_corr(X, T):
    """Calculate Pearson correlations between the columns of ``X`` and ``T``.

    .. deprecated::
        The helper approximated the correlations with a standard deviation
        rounded by ``1e-8``; the plots of the blocks use the exact
        correlations of mixOmics, computed by
        :func:`pythomics.visualizations.network._pairwise_correlation`.

    Parameters
    ----------
    X : numpy.ndarray, shape (n_samples, n_features_x)
        First block.
    T : numpy.ndarray, shape (n_samples, n_features_t)
        Second block or latent components.

    Returns
    -------
    numpy.ndarray, shape (n_features_x, n_features_t)
        Pearson correlation matrix between columns of ``X`` and ``T``.
    """
    warnings.warn(
        "'get_cross_corr' is deprecated and approximates the correlations; "
        "use the exact correlations of the block plots instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float)
    left = X - X.mean(axis=0)
    right = T - T.mean(axis=0)
    numerator = left.T @ right
    denominator = np.sqrt(
        np.sum(left ** 2, axis=0)[:, None] * np.sum(right ** 2, axis=0)[None, :]
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)
