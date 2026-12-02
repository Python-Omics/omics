# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""
Utility functions for Regularized Canonical Correlation Analysis (rcc).

Provides helper routines for pairwise-complete covariance calculations,
explained variance estimation, and shrinkage covariance estimations matching 
the internal operations of the mixOmics R package.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def cor_pairwise(A, B=None):
    """Pearson correlations computed pairwise-complete.

    Python equivalent of R ``cor(A, B, use = "pairwise")`` (and of
    ``cor(A, use = "pairwise")`` when ``B`` is ``None``). Each pair of columns
    uses only the rows where both entries are observed; the subset mean and
    standard deviation (ddof=1) are recomputed for that pair. A zero-variance
    subset yields ``NaN``, matching R's ``NA`` (R additionally emits a warning;
    this function logs one via :mod:`logging`). Unlike the old ``_safe_corr``,
    no division by the sample size is applied and NaNs are not imputed with
    zero after centring.

    Parameters
    ----------
    A : array-like, shape (n_samples, n_features_a)
        First matrix.
    B : array-like, shape (n_samples, n_features_b), optional
        Second matrix. When omitted, the auto-correlation of ``A`` is returned.

    Returns
    -------
    numpy.ndarray, shape (n_features_a, n_features_b)
        Pairwise-complete Pearson correlations.

    Raises
    ------
    ValueError
        If the inputs are not 2-D matrices with the same number of rows.
    """
    A = np.asarray(A, dtype=float)
    symmetric = B is None
    B = A if symmetric else np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("'A' and 'B' must be 2-D matrices.")
    n, p = A.shape
    if B.shape[0] != n:
        raise ValueError("'A' and 'B' must have the same number of rows.")
    q = B.shape[1]

    if not np.any(np.isnan(A)) and not np.any(np.isnan(B)):
        Ac = A - A.mean(axis=0, keepdims=True)
        Bc = B - B.mean(axis=0, keepdims=True)
        denom = np.sqrt(
            np.sum(Ac ** 2, axis=0)[:, None] * np.sum(Bc ** 2, axis=0)[None, :]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            C = (Ac.T @ Bc) / denom
        C[(denom == 0) | np.isnan(denom)] = np.nan
        if np.any(np.isnan(C)):
            logger.warning("the standard deviation is zero: correlation is NaN")
        return C

    C = np.empty((p, q), dtype=float)
    mask_a = ~np.isnan(A)
    mask_b = ~np.isnan(B)
    zero_variance = False
    for i in range(p):
        for j in range(q):
            if symmetric and j < i:
                C[i, j] = C[j, i]
                continue
            m = mask_a[:, i] & mask_b[:, j]
            a = A[m, i]
            b = B[m, j]
            if a.size < 2:
                C[i, j] = np.nan
                zero_variance = True
                continue
            a = a - a.mean()
            b = b - b.mean()
            denom = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
            if denom == 0:
                C[i, j] = np.nan
                zero_variance = True
            else:
                C[i, j] = (a @ b) / denom
    if zero_variance:
        logger.warning("the standard deviation is zero: correlation is NaN")
    return C


def cov_pairwise(A, B=None):
    """
    Compute pairwise-complete covariance matrix.

    Equivalent to R's 'var(X, na.rm=TRUE, use="pairwise")' when 'B' is None, or
    'cov(X, Y, use="pairwise")'. For each pair of features (i, j), only sample rows 
    where both features have observed (non-NaN) values are used, centering each column 
    by its subset mean.

    Param:
    A: array-like of shape (n_samples, n_features_a); First input dataset.
    B: array-like of shape (n_samples, n_features_b), optional; Second input dataset. 
    If None, computes the auto-covariance matrix of 'A'.

    Return:
    np.ndarray of shape (n_features_a, n_features_b); Pairwise-complete covariance matrix.
    """

    A = np.asarray(A, dtype=float)
    symmetric = B is None
    B = A if symmetric else np.asarray(B, dtype=float)

    n, p = A.shape
    q = B.shape[1]

    # Fast path: if no NaNs, use standard covariance matrix formula
    if not np.any(np.isnan(A)) and not np.any(np.isnan(B)):
        Ac = A - A.mean(axis=0)
        Bc = B - B.mean(axis=0)
        return (Ac.T @ Bc) / (n - 1)

    C = np.empty((p, q))
    mask_A = ~np.isnan(A)
    mask_B = ~np.isnan(B)
    for i in range(p):
        mi = mask_A[:, i]
        ai_full = A[:, i]

        for j in range(q):
            if symmetric and j < i:
                C[i, j] = C[j, i]
                continue
            m = mi & mask_B[:, j]
            cnt = int(m.sum())
            if cnt < 2:
                C[i, j] = np.nan
                continue
            ai = ai_full[m] - ai_full[m].mean()
            bj = B[m, j] - B[m, j].mean()
            C[i, j] = (ai @ bj) / (cnt - 1)
    return C


def explained_variance(data, variates, ncomp):
    """Calculate the proportion of variance explained by orthogonal variates.

    Python equivalent of "mixOmics::explained_variance" (R file
    "R/explained_variance.R"), including its "Check.entry.single" input
    validation.

    Differences from R:
        * Accepts pandas "DataFrame" in addition to NumPy arrays.
        * Returns a "pandas.Series" indexed "comp1..compK" instead of a
          named numeric vector.

    The redundancy formula is unchanged: missing values in "data" are set to
    zero, the total variance is the squared Frobenius norm of "data", and the
    result is "t(t_h) @ data @ data.T @ t_h / ||t_h||^2 / ||data||_F^2".
    "data" must be the *original* (uncentered) input, as in R; "variates"
    are computed from centered data by :func:'pythomics.models.rcc.rcc'.

    Parameters
    ----------
    data : numpy.ndarray or pandas.DataFrame, shape (n_samples, n_features)
        Original data matrix. NaN values are treated as zero.
    variates : numpy.ndarray or pandas.DataFrame, shape (n_samples, n_components)
        Orthogonal variates/components.
    ncomp : int
        Number of components to evaluate, with "1 <= ncomp <=
        variates.shape[1]".

    Returns
    -------
    pandas.Series
        Proportion of explained variance per component, indexed
        "["comp1", ..., "compK"]".

    Raises
    ------
    TypeError
        If "data" or "variates" are not arrays/DataFrames.
    ValueError
        If inputs are not numeric and 2D, or "ncomp" is out of range.
    """
    if not isinstance(data, (np.ndarray, pd.DataFrame)):
        raise TypeError("'data' must be a numeric matrix.")
    if not isinstance(variates, (np.ndarray, pd.DataFrame)):
        raise TypeError("'variates' must be a numeric matrix.")

    data_values = data.to_numpy(dtype=float) if isinstance(data, pd.DataFrame) else data
    variates_values = (
        variates.to_numpy(dtype=float)
        if isinstance(variates, pd.DataFrame)
        else variates
    )

    for name, matrix in (("data", data_values), ("variates", variates_values)):
        if matrix.ndim != 2:
            raise ValueError(f"'{name}' must be a numeric matrix.")
        if not np.issubdtype(matrix.dtype, np.number):
            raise ValueError(f"'{name}' must be a numeric matrix.")

    if ncomp is None or not np.isfinite(ncomp):
        raise ValueError("invalid value for 'ncomp'.")
    ncomp = int(round(ncomp))
    if ncomp < 1 or ncomp > variates_values.shape[1]:
        raise ValueError("invalid value for 'ncomp'.")

    data_values = np.where(np.isnan(data_values), 0.0, data_values)
    norm2 = np.sum(data_values ** 2)  # ||data||_F^2

    expl_var = np.zeros(ncomp)
    for h in range(ncomp):
        t_h = variates_values[:, h]
        a = t_h @ data_values  # shape (p,)
        expl_var[h] = np.sum(a ** 2) / np.sum(t_h ** 2) / norm2

    return pd.Series(
        expl_var, index=[f"comp{h + 1}" for h in range(ncomp)], name=None
    )

def estimate_lambda_var(xc, n):
    """
    Estimate shrinkage parameter for feature variances (diagonal shrinkage target).

    Param:
    xc: np.ndarray of shape (n_samples, n_features); Column-centered data matrix.
    n: int; Number of samples.

    Return:
    lambda_var: float; Optimal variance shrinkage intensity between 0.0 and 1.0.
    target: float; Shrinkage target value (median empirical variance across columns).
    v: np.ndarray of shape (n_features,); Empirical variance for each feature (ddof=1).
    """

    # bias correction factors, w = rep(1/n, n)
    h1 = n / (n - 1) # 
    h1w2 = 1.0 / (n - 1) 
 
    v = h1 * np.mean(xc ** 2, axis=0) # empirical variance (ddof=1)
    target = np.median(v)
 
    zz = xc ** 2
    q1 = np.mean(zz, axis=0)
    q2 = np.mean(zz ** 2, axis=0) - q1 ** 2
    numerator = np.sum(q2)
    denominator = np.sum((q1 - target / h1) ** 2)
 
    if denominator == 0:
        lambda_var = 1.0
    else:
        lambda_var = max(0.0, min(1.0, numerator / denominator * h1w2))
 
    return lambda_var, target, v
 
 
def estimate_lambda_cor(xs, n, p):
    """
    Estimate shrinkage parameter for feature correlation matrix.

    Param:
    xs: np.ndarray of shape (n_samples, n_features); Standardized data matrix 
    (mean=0, variance=1, ddof=1).
    n: int; Number of samples.
    p: int; Number of features.

    Return:
    float: Optimal correlation shrinkage intensity ('lambda_cor') between 0.0 and 1.0.
    """

    if p == 1:
        return 1.0
 
    h1w2 = 1.0 / (n - 1)
    sw = 1.0 / np.sqrt(n)  # sqrt(w), where w=1/n
 
    xsw = xs * sw
    r0 = xsw.T @ xsw 
    E2R = r0 ** 2
 
    xs2w = (xs ** 2) * sw
    ER2 = xs2w.T @ xs2w
 
    sE2R = np.sum(E2R) - np.trace(E2R)
    sER2 = np.sum(ER2) - np.trace(ER2)
 
    denominator = sE2R
    numerator = sER2 - sE2R
 
    if denominator == 0:
        lam = 1.0
    else:
        lam = max(0.0, min(1.0, numerator / denominator * h1w2))
 
    return lam
 
 
def cov_shrink(X, n, p):
    """
    Compute shrunk (regularized) covariance matrix using Ledoit-Wolf-style estimation.

    Param:
    X: array-like of shape (n_samples, n_features); Input dataset matrix.
    n: int; Number of samples (rows).
    p: int; Number of features (columns).

    Return:
    Cov_shrunk: np.ndarray of shape (p, p); Regularized covariance matrix.
    lambda_cor: float; Estimated correlation shrinkage intensity.
    sc: np.ndarray of shape (p,); Square root of shrunk variance per feature.
    xs: np.ndarray of shape (n, p); Standardized input dataset used in downstream cross-covariance estimations.
    """

    if n < 3:
        raise ValueError("Sample size too small.")
 
    xc = X - X.mean(axis=0)
    std = X.std(axis=0, ddof=1)
    xs = xc / std
 
    lambda_var, target_var, emp_var = estimate_lambda_var(xc, n)
    sv = lambda_var * target_var + (1 - lambda_var) * emp_var  # shrunk variance
    sc = np.sqrt(sv)
 
    lambda_cor = estimate_lambda_cor(xs, n, p)
    corr_emp = (xs.T @ xs) / (n - 1)
    corr_shrunk = (1 - lambda_cor) * corr_emp
    np.fill_diagonal(corr_shrunk, 1.0)
 
    Cov_shrunk = np.outer(sc, sc) * corr_shrunk
 
    return Cov_shrunk, lambda_cor, sc, xs
