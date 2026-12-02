# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared helpers for the visualization modules."""


def get_cross_corr(X, T):
    """Calculate Pearson correlations between the columns of ``X`` and ``T``.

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
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    T_std = (T - T.mean(axis=0)) / (T.std(axis=0) + 1e-8)
    return (X_std.T @ T_std) / X.shape[0]
