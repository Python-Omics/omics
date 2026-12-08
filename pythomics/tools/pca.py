# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Principal component analysis ported from the R package ``mixOmics``.

The module provides two entry points that share a single engine:

``pca``
    A mixOmics-style function returning a :class:`PCAResult` whose slots
    mirror the R object returned by ``mixOmics::pca()``.
``NipalsPCA``
    A scikit-learn compatible estimator built on the same engine.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

logger = logging.getLogger(__name__)

try:
    check_array(np.zeros((1, 1)), ensure_all_finite="allow-nan")
    _NAN_KW = {"ensure_all_finite": "allow-nan"}
except TypeError:
    _NAN_KW = {"force_all_finite": "allow-nan"}

_LOG_RATIO_CHOICES = ("CLR", "ILR", "none")


def _nipals(X, ncomp=2, max_iter=500, tol=1e-6):
    """Port of ``nipals()`` (R), including the notes that R emits via message().

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix. NaN values are handled by the iterative algorithm.
    ncomp : int, default=2
        Number of components to compute.
    max_iter : int, default=500
        Maximum number of iterations per component.
    tol : float, default=1e-6
        Convergence tolerance on the squared loading change.

    Returns
    -------
    dict
        ``eig`` pseudo-singular values, ``p`` loadings and ``t`` scores.
    """
    X = np.asarray(X, dtype=float)
    nr, nc = X.shape

    if ncomp is None:
        ncomp = 2
    ncomp = min(ncomp, min(nr, nc))

    if np.any(np.all(np.isnan(X), axis=0)) or np.any(np.all(np.isnan(X), axis=1)):
        raise ValueError(
            "Some rows or columns are completely empty (NaN). "
            "Remove them before running the PCA."
        )

    p = np.zeros((nc, ncomp))
    t_mat = np.zeros((nr, ncomp))
    eig = np.zeros(ncomp)

    is_na_X = np.isnan(X)
    na_X = np.any(is_na_X)
    X_iter = X.copy()

    for h in range(ncomp):
        if na_X:
            init_col = np.argmin(np.sum(np.isnan(X_iter), axis=0))
        else:
            init_col = np.argmax(np.nanvar(X_iter, axis=0))

        th = X_iter[:, init_col].copy()
        th[np.isnan(th)] = 0
        ph_old = np.full(nc, 1.0 / np.sqrt(nc))
        iter_count = 1
        diff = 1.0

        if na_X:
            X_aux = X_iter.copy()
            X_aux[is_na_X] = 0

        while diff > tol and iter_count <= max_iter:
            if na_X:
                ph_new = X_aux.T @ th
                Th = np.outer(th, np.ones(nc))
                Th[is_na_X] = 0
                th_cross = Th.T @ Th
                ph_new = ph_new / np.diag(th_cross)
            else:
                ph_new = (X_iter.T @ th) / (th @ th)

            ph_new = ph_new / np.sqrt(ph_new @ ph_new)

            if na_X:
                th = X_aux @ ph_new
                P = np.outer(ph_new, np.ones(nr))
                P[is_na_X.T] = 0
                ph_cross = P.T @ P
                th = th / np.diag(ph_cross)
            else:
                th = (X_iter @ ph_new) / (ph_new @ ph_new)

            diff = np.sum((ph_new - ph_old) ** 2)
            ph_old = ph_new.copy()
            iter_count += 1

        if iter_count > max_iter:
            warnings.warn(
                f"Maximum number of iterations reached for component {h + 1}."
            )
            logger.warning(
                f"Maximum number of iterations reached for component {h + 1}."
            )

        X_iter = X_iter - np.outer(th, ph_new)

        if h > 0:
            corr = np.corrcoef(th, t_mat[:, :h], rowvar=False)[0, 1:]
            max_corr = np.max(np.abs(corr)) if corr.size else 0.0
            if max_corr >= 0.05:
                warnings.warn(
                    f"Component {h + 1} is not orthogonal to the previous ones "
                    f"(max corr = {max_corr:.3f}). Consider filtering variables with "
                    "a high rate of missing data or imputing them."
                )
                logger.warning(
                    f"Component {h + 1} is not orthogonal to the previous ones "
                    f"(max corr = {max_corr:.3f}). Consider filtering variables with "
                    "a high rate of missing data or imputing them."
                )

        p[:, h] = ph_new
        t_mat[:, h] = th
        eig[h] = np.nansum(th * th)

    eig = np.sqrt(eig)
    for h in range(ncomp):
        if eig[h] != 0:
            t_mat[:, h] = t_mat[:, h] / eig[h]

    return {"eig": eig, "p": p, "t": t_mat}


def _validate_nipals_matrix(X) -> np.ndarray:
    """Validate the numeric matrix accepted by ``nipals`` and ``impute_nipals``.

    Parameters
    ----------
    X : array-like
        Candidate numeric matrix.

    Returns
    -------
    numpy.ndarray
        The validated matrix as floats.

    Raises
    ------
    ValueError
        If the input is not a finite two-dimensional numeric matrix.
    """
    error = "'X' must be a numeric matrix (possibly including NA's) with finite values"
    try:
        values = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(error) from exc
    if values.ndim != 2 or not np.all(np.isfinite(values) | np.isnan(values)):
        raise ValueError(error)
    return values


def _validate_nipals_components(
    ncomp: int | float | None, shape: tuple[int, int]
) -> int:
    """Validate the component count accepted by ``nipals``.

    Parameters
    ----------
    ncomp : int or None
        Requested number of components.
    shape : tuple of int
        Shape of the data matrix.

    Returns
    -------
    int
        The validated number of components.
    """
    ncomp = 2 if ncomp is None else ncomp
    minimum = min(shape)
    message = (
        "'ncomp' must be a positive integer smaller than or equal to the "
        f"smallest dimenion in X: {minimum}\n"
    )
    if (
        isinstance(ncomp, (bool, np.bool_))
        or not isinstance(ncomp, (int, float, np.integer, np.floating))
        or not np.isfinite(ncomp)
        or int(ncomp) != ncomp
        or ncomp < 1
        or ncomp > minimum
    ):
        raise ValueError(message)
    return int(ncomp)


def nipals(
    X, ncomp: int | None = 2, max_iter: int = 500, tol: float = 1e-6
) -> dict[str, np.ndarray]:
    """Compute an SVD-like decomposition with mixOmics NIPALS.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix. NaN values are allowed; infinite values are rejected.
    ncomp : int, default=2
        Number of components, bounded by the smallest matrix dimension.
    max_iter : int, default=500
        Maximum number of iterations per component.
    tol : float, default=1e-6
        Convergence tolerance.

    Returns
    -------
    dict
        Arrays ``eig``, ``t``, and ``p`` corresponding to the R result slots.
    """
    values = _validate_nipals_matrix(X)
    ncomp = _validate_nipals_components(ncomp, values.shape)
    if (
        np.any(np.all(np.isnan(values), axis=0))
        or np.any(np.all(np.isnan(values), axis=1))
    ):
        raise ValueError(
            "some rows or columns are entirely missing. "
            "Remove those before running pca."
        )
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("'max_iter' must be a positive integer.")
    if not isinstance(tol, (int, float, np.integer, np.floating)) or tol <= 0:
        raise ValueError("'tol' must be positive.")
    return _nipals(values, ncomp=ncomp, max_iter=int(max_iter), tol=float(tol))


def impute_nipals(
    X, ncomp: int, max_iter: int = 500, tol: float = 1e-6
) -> np.ndarray:
    """Impute NaN entries by reconstructing the matrix from NIPALS components.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix, optionally containing NaN values.
    ncomp : int
        Number of NIPALS components used for reconstruction.
    max_iter : int, default=500
        Maximum number of iterations per component.
    tol : float, default=1e-6
        Convergence tolerance.

    Returns
    -------
    numpy.ndarray
        Copy of ``X`` with its missing entries imputed.
    """
    values = _validate_nipals_matrix(X)
    if not np.isnan(values).any():
        logger.info("no missing values in 'X' to impute")
        return values.copy()

    if ncomp < min(5, min(values.shape)):
        warnings.warn(
            "consider high 'ncomp' for more accurate imputation of the missing values.",
            UserWarning,
            stacklevel=2,
        )

    decomposition = nipals(
        values, ncomp=ncomp, max_iter=max_iter, tol=tol
    )
    reconstructed = (
        decomposition["t"]
        @ np.diag(decomposition["eig"])
        @ decomposition["p"].T
    )
    imputed = values.copy()
    missing = np.isnan(imputed)
    imputed[missing] = reconstructed[missing]
    return imputed


def _scale_matrix(X, center=True, scale=False):
    """Port of R's ``base::scale`` applied with booleans or vectors.

    R computes the scale factor per column from the non-missing values only,
    using ``sqrt(sum(v^2) / max(1, length(v) - 1))``; the divisor therefore
    depends on the number of observed values in each column.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix.
    center : bool or array-like of shape (n_features,)
        Centering vector, or ``True``/``False``.
    scale : bool or array-like of shape (n_features,)
        Scaling vector, or ``True``/``False``.

    Returns
    -------
    tuple
        The scaled matrix, the centering values and the scaling values.
    """
    nr, nc = X.shape
    X = np.asarray(X, dtype=float)

    if isinstance(center, (bool, np.bool_)):
        if center:
            cen = np.nanmean(X, axis=0)
        else:
            cen = np.zeros(nc)
    else:
        cen = np.asarray(center, dtype=float).reshape(-1)

    X_centered = X - cen

    if isinstance(scale, (bool, np.bool_)):
        if scale:
            sc = np.empty(nc, dtype=float)
            for column in range(nc):
                observed = X_centered[:, column]
                observed = observed[~np.isnan(observed)]
                divisor = max(1, observed.size - 1)
                sc[column] = np.sqrt(np.sum(observed ** 2) / divisor)
        else:
            sc = np.ones(nc)
    else:
        sc = np.asarray(scale, dtype=float).reshape(-1)

    with np.errstate(invalid="ignore", divide="ignore"):
        scaled = X_centered / sc
    return scaled, cen, sc


def _clr_backtransfo(X):
    """Return the orthonormal CLR back-transformation basis used by mixOmics.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Matrix whose number of columns defines the basis size.

    Returns
    -------
    numpy.ndarray
        Basis matrix of shape ``(n_features, n_features - 1)``.
    """
    n_features = np.asarray(X).shape[1]
    V = np.zeros((n_features, n_features - 1))
    for i in range(1, n_features):
        V[:i, i - 1] = 1.0 / i
        V[i, i - 1] = -1.0
        V[:, i - 1] *= np.sqrt(i / (i + 1))
    return V


def _ilr_transfo(X, offset=0.001):
    """Port of R's ``ilr.transfo`` (fast version) with a multiplicative offset.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Positive compositional matrix.
    offset : float, default=0.001
        Offset added to the geometric means and to the denominators.

    Returns
    -------
    numpy.ndarray
        ILR coordinates with ``n_features - 1`` columns.
    """
    values = np.asarray(X, dtype=float)
    n_features = values.shape[1]
    result = np.zeros((values.shape[0], n_features - 1))
    for i in range(1, n_features):
        rest = values[:, i:]
        geometric = np.prod(rest, axis=1) + offset
        result[:, i - 1] = np.sqrt(
            (n_features - i) / (n_features - i + 1)
        ) * np.log(
            geometric ** (1.0 / (n_features - i))
            / (values[:, i - 1] + offset)
        )
    return result


def _clr_transfo(X, offset=0.0):
    """Port of R's ``clr.transfo``.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Non-negative compositional matrix without missing values.
    offset : float, default=0.0
        Offset added before the logarithm.

    Returns
    -------
    numpy.ndarray
        Centered log-ratio coordinates.
    """
    values = np.asarray(X, dtype=float)
    if np.any(np.isnan(values) | (values < 0)):
        raise ValueError(
            "\nFor CLR transformation, data must be non-negative with no missing values\n"
        )
    if np.any(values == 0) and offset == 0:
        raise ValueError(
            "make sure you use pseudo counts before normalisation to avoid 0 values "
            "with log ratio transformation"
        )
    shifted = values + offset
    if shifted.shape[1] == 1:
        return shifted
    geometric_mean = np.exp(np.mean(np.log(shifted), axis=1, keepdims=True))
    return np.log(shifted / geometric_mean)


def _within_variation(X, design):
    """Port of R's ``withinVariation`` for a one-factor design.

    The within matrix is ``X - Xb`` where ``Xb`` holds the mean of each
    repeated measurement; no global mean is added back.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix.
    design : array-like of shape (n_samples,)
        Repeated measurement identifiers.

    Returns
    -------
    numpy.ndarray
        The within-variation matrix.
    """
    values = np.asarray(X, dtype=float)
    labels = np.asarray(design).ravel()
    result = values.copy()
    for label in np.unique(labels):
        mask = labels == label
        result[mask] = values[mask] - np.nanmean(values[mask], axis=0)
    return result


def _match_logratio(value):
    """Match ``value`` against the mixOmics log-ratio choices.

    R uses ``pmatch`` on ``c('CLR', 'ILR', 'none')``, so the match is
    case-sensitive and only unambiguous prefixes are accepted.

    Parameters
    ----------
    value : str
        Requested log-ratio transformation.

    Returns
    -------
    str
        One of ``"CLR"``, ``"ILR"`` or ``"none"``.

    Raises
    ------
    ValueError
        If the value does not match any choice.
    """
    text = str(value)
    if text in _LOG_RATIO_CHOICES:
        return text
    matches = [
        choice
        for choice in _LOG_RATIO_CHOICES
        if choice.startswith(text) and len(text) < len(choice)
    ]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        "'arg' should be one of \"none\", \"CLR\", \"ILR\""
    )


def explained_variance(data, variates, ncomp: int) -> np.ndarray:
    """Port of R's ``mixOmics:::explained_variance``.

    The proportion of the variance of the data that is explained by every
    component, computed with the variates of the model.

    Parameters
    ----------
    data : array-like of shape (n_samples, n_features)
        The data of the fit; the missing values are set to zero.
    variates : array-like of shape (n_samples, ncomp)
        The variates of the model.
    ncomp : int
        Number of components.

    Returns
    -------
    numpy.ndarray
        The proportion of the variance explained by every component.
    """
    values = np.asarray(data, dtype=float)
    scores = np.asarray(variates, dtype=float)
    if ncomp > min(values.shape):
        raise ValueError(
            "'ncomp' must be a positive integer smaller than or equal to the "
            "smallest dimension in X: "
            f"{min(values.shape)}"
        )
    values = np.nan_to_num(values, nan=0.0)
    norm_squared = float(np.sum(values ** 2))
    explained = np.zeros(int(ncomp), dtype=float)
    for component in range(int(ncomp)):
        column = scores[:, component]
        projection = column @ values
        explained[component] = float(
            projection @ projection / (column @ column) / norm_squared
        )
    return explained


def eval_non_orthogonality(
    variates, scale, warn_threshold: float = 0.01, code_red_threshold: float = 0.1
) -> float:
    """Port of R's ``mixOmics:::.eval_non_orthogonality``.

    The function measures how far the components are from being orthogonal and
    warns when the algorithm did not converge to orthogonal components.

    Parameters
    ----------
    variates : array-like of shape (n_samples, ncomp)
        The variates of the model.
    scale : bool or array-like
        The scaling of the fit, used in the message.
    warn_threshold : float, default=0.01
        Threshold of the warning about the orthogonality.
    code_red_threshold : float, default=0.1
        Threshold of the warning about the failure of the algorithm.

    Returns
    -------
    float
        The measured lack of orthogonality.
    """
    scores = np.asarray(variates, dtype=float)
    covariance = scores.T @ scores
    trace = float(np.trace(covariance))
    if trace == 0:
        return 0.0
    normalised = covariance / trace
    non_orthogonality = float(
        np.sum(np.abs(normalised - np.diag(np.diag(normalised))))
    )
    scaling_message = ""
    if non_orthogonality >= warn_threshold and not isinstance(
        scale, (bool, np.bool_)
    ):
        scaling_message = "Consider using 'scale = TRUE' "
    elif non_orthogonality >= warn_threshold and scale is False:
        scaling_message = "Consider using 'scale = TRUE' "
    if non_orthogonality >= code_red_threshold:
        warnings.warn(
            "The sPCA algorithm failed to extract orthogonal components. "
            + scaling_message
        )
    elif non_orthogonality >= warn_threshold:
        warnings.warn(
            "The extracted components are not completely orthogonal. "
            "Regard the results with care. "
            + scaling_message
            + "\n"
        )
    return non_orthogonality


def _check_zero_var_columns(X, scale=True, block_name="X"):
    """Raise the mixOmics error for constant columns before scaling.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix.
    scale : bool or array-like
        Scaling specification; the check runs unless scaling is disabled.
    block_name : str, default="X"
        Name used in the error message.

    Raises
    ------
    ValueError
        If any column has zero variance.
    """
    if isinstance(scale, (bool, np.bool_)) and not scale:
        return
    values = np.asarray(X, dtype=float)
    zero_variance = []
    for index in range(values.shape[1]):
        observed = values[:, index]
        observed = observed[~np.isnan(observed)]
        if observed.size < 2:
            continue
        if float(np.var(observed, ddof=1)) == 0.0:
            zero_variance.append(index + 1)
    if zero_variance:
        raise ValueError(
            f"columns with zero variance in '{block_name}': "
            f"{','.join(str(value) for value in zero_variance)}. "
            "Remove these columns before scaling.\n"
        )


@dataclass
class PCAResult:
    """Result of a PCA fit, mirroring the slots of the R ``pca`` object.

    Attributes
    ----------
    X : numpy.ndarray
        The centered (and optionally scaled) matrix used for the fit.
    ncomp : int
        Number of components.
    center : numpy.ndarray or bool
        Centering values, or ``False`` when centering was disabled.
    scale : numpy.ndarray or bool
        Scaling values, or ``False`` when scaling was disabled.
    names : dict
        ``"X"`` holds the feature names and ``"sample"`` the sample names.
    sdev : numpy.ndarray
        Standard deviations of the components, indexed ``PC1..PCn``.
    loadings : dict
        ``{"X": loadings}`` with shape ``(n_features, ncomp)``.
    variates : dict
        ``{"X": variates}`` with shape ``(n_samples, ncomp)``.
    prop_expl_var : dict
        ``{"X": proportions}`` of variance explained per component.
    var_tot : float
        Total variance of the centered (and scaled) matrix.
    cum_var : numpy.ndarray
        Cumulative explained variance.
    rotation : numpy.ndarray
        The loadings matrix, as in R's ``object$rotation``.
    x : numpy.ndarray
        The variates matrix, as in R's ``object$x``.
    Xw : numpy.ndarray or None
        Within-variation matrix when ``multilevel`` was supplied.
    design : pandas.DataFrame or None
        The multilevel design, as in R's ``object$design``.
    call : dict
        Arguments used for the fit.
    """

    X: np.ndarray
    ncomp: int
    center: Any
    scale: Any
    names: dict
    sdev: np.ndarray
    loadings: dict
    variates: dict
    prop_expl_var: dict
    var_tot: float
    cum_var: np.ndarray
    rotation: np.ndarray
    x: np.ndarray
    Xw: np.ndarray | None = None
    design: pd.DataFrame | None = None
    call: dict = field(default_factory=dict)

    @property
    def is_multilevel(self) -> bool:
        """Whether the fit used a multilevel decomposition."""
        return self.Xw is not None

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return (
            f"PCAResult(ncomp={self.ncomp}, "
            f"n_samples={self.X.shape[0]}, n_features={self.X.shape[1]})"
        )

    def __str__(self) -> str:
        """Return the mixOmics-style report of the result."""
        return format_pca(self)

    def print(self):
        """Print and return the mixOmics-style report of the result."""
        return print_pca(self)

    def plot_indiv(self, *args, **kwargs):
        """Draw the sample plot of the model, as ``plotIndiv`` does."""
        from pythomics.visualizations.plot_indiv import plot_indiv

        return plot_indiv(self, *args, **kwargs)

    def plot_var(self, *args, **kwargs):
        """Draw the variable plot of the model, as ``plotVar`` does."""
        from pythomics.visualizations.plot_var import plot_var

        return plot_var(self, *args, **kwargs)

    def plot_loadings(self, *args, **kwargs):
        """Draw the loading plot of the model, as ``plotLoadings`` does."""
        from pythomics.visualizations.plot_loadings import plot_loadings

        return plot_loadings(self, *args, **kwargs)

    def select_var(self, comp: int = 1, block: str | None = None) -> dict:
        """Return the variables selected on ``comp``.

        Parameters
        ----------
        comp : int, default=1
            Component of interest.
        block : str or None, default=None
            Block name; PCA only exposes the ``"X"`` block.

        Returns
        -------
        dict
            ``{"name": ..., "value": ..., "comp": comp}``.
        """
        return select_var_pca(self, comp=comp, block=block)

    def selectVar(self, comp: int = 1, block: str | None = None) -> dict:
        """Alias of :meth:`select_var`, matching the R spelling."""
        return self.select_var(comp=comp, block=block)

    def plot(self, ncomp: int | None = None, type: str = "barplot"):
        """Draw the scree plot of the explained variance.

        Parameters
        ----------
        ncomp : int or None, default=None
            Number of components to display; defaults to all of them.
        type : str, default="barplot"
            ``"barplot"`` draws bars, any other value draws a line.

        Returns
        -------
        tuple
            The matplotlib ``(figure, axes)`` pair.
        """
        return plot_pca(self, ncomp=ncomp, type=type)


def _prepare_pca_inputs(
    X,
    ncomp,
    center,
    scale,
    max_iter,
    tol,
    logratio,
    ilr_offset,
    V,
    multilevel,
):
    """Validate the arguments of :func:`pca` the way mixOmics does.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix, possibly containing NaN values.
    ncomp : int or None
        Requested number of components.
    center : bool or array-like
        Centering specification.
    scale : bool or array-like
        Scaling specification.
    max_iter : int
        Maximum number of NIPALS iterations.
    tol : float
        NIPALS tolerance.
    logratio : str
        Log-ratio transformation.
    ilr_offset : float
        Offset used by the ILR transformation.
    V : array-like or None
        Optional CLR back-transformation basis.
    multilevel : array-like or None
        Optional repeated-measurement design.

    Returns
    -------
    dict
        The validated values plus the derived names and transformations.

    Raises
    ------
    ValueError
        If any argument is invalid, with the mixOmics message.
    """
    if isinstance(X, pd.DataFrame):
        values = X.to_numpy(dtype=float)
        feature_names = [str(name) for name in X.columns]
        sample_names = [str(name) for name in X.index]
    else:
        values = np.asarray(X, dtype=float)
        feature_names = []
        sample_names = []
    if values.ndim != 2:
        raise ValueError(
            "'X' must be a numeric matrix (possibly including NA's) with finite values"
        )
    if not np.all(np.isfinite(values) | np.isnan(values)):
        raise ValueError(
            "'X' must be a numeric matrix (possibly including NA's) with finite values"
        )

    n_samples, n_features = values.shape
    if not feature_names:
        feature_names = [f"V{index + 1}" for index in range(n_features)]
    if not sample_names:
        sample_names = [str(index + 1) for index in range(n_samples)]

    if ncomp is None:
        ncomp = min(n_samples, n_features)
    ncomp = int(round(ncomp))
    if ncomp < 1 or not np.isfinite(ncomp):
        raise ValueError("invalid value for 'ncomp'.")
    if ncomp > min(n_features, n_samples):
        raise ValueError("use smaller 'ncomp'")

    logratio = _match_logratio(logratio)
    if logratio != "none" and np.any(values < 0):
        raise ValueError(
            "'X' contains negative values, you can not log-transform your data"
        )

    for name, argument in (("center", center), ("scale", scale)):
        if isinstance(argument, (bool, np.bool_)):
            continue
        if isinstance(argument, (int, float, np.integer, np.floating)):
            raise ValueError(
                f"'{name}' should be either a logical value or a numeric vector "
                "of length equal to the number of columns of 'X'."
            )
        try:
            length = len(argument)
            numeric = np.issubdtype(
                np.asarray(argument, dtype=float).dtype, np.number
            )
        except (TypeError, ValueError):
            length = -1
            numeric = False
        if not numeric or length != n_features:
            raise ValueError(
                f"'{name}' should be either a logical value or a numeric vector "
                "of length equal to the number of columns of 'X'."
            )

    if max_iter is None or max_iter < 1 or not np.isfinite(max_iter):
        raise ValueError("invalid value for 'max.iter'.")
    max_iter = int(round(max_iter))

    if tol is None or tol < 0 or not np.isfinite(tol):
        raise ValueError("invalid value for 'tol'.")

    basis = None
    if V is None and logratio == "ILR":
        basis = _clr_backtransfo(values)
    elif V is not None:
        basis = np.asarray(V, dtype=float)

    if logratio == "CLR":
        values = _clr_transfo(values, offset=0.0)
    elif logratio == "ILR":
        values = _ilr_transfo(values, offset=ilr_offset)
    if ncomp > min(values.shape[1], values.shape[0]):
        raise ValueError("use smaller 'ncomp'")

    within = None
    design_frame = None
    if multilevel is not None:
        design = np.asarray(multilevel)
        if design.ndim == 1:
            design = design.reshape(-1, 1)
        if design.shape[0] != values.shape[0]:
            raise ValueError("unequal number of rows in 'X' and 'multilevel'.")
        if design.shape[1] != 1:
            raise ValueError(
                "'multilevel' should have a single column for the repeated measurements."
            )
        codes = pd.Categorical(design[:, 0])
        design_frame = pd.DataFrame(
            {"multilevel": codes.codes.astype(int) + 1}
        )
        within = _within_variation(values, codes.codes)
        values = within

    _check_zero_var_columns(values, scale=scale)

    scaled, center_values, scale_values = _scale_matrix(
        values, center=center, scale=scale
    )
    if isinstance(center, (bool, np.bool_)) and not center:
        center_values = False
    if isinstance(scale, (bool, np.bool_)) and not scale:
        scale_values = False

    return {
        "X": scaled,
        "ncomp": ncomp,
        "center": center_values,
        "scale": scale_values,
        "names": {"X": feature_names, "sample": sample_names},
        "max_iter": max_iter,
        "tol": float(tol),
        "logratio": logratio,
        "basis": basis,
        "Xw": within,
        "design": design_frame,
    }


def _fit_pca(X, ncomp=2, center=True, scale=False, max_iter=500, tol=1e-9,
             logratio="none", ilr_offset=0.001, V=None, multilevel=None):
    """Fit a PCA model with the mixOmics algorithm.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix, possibly containing NaN values.
    ncomp : int or None, default=2
        Number of components; ``None`` uses ``min(n_samples, n_features)``.
    center : bool or array-like of shape (n_features,), default=True
        Centering specification.
    scale : bool or array-like of shape (n_features,), default=False
        Scaling specification.
    max_iter : int, default=500
        Maximum number of NIPALS iterations.
    tol : float, default=1e-9
        NIPALS tolerance.
    logratio : {'none', 'CLR', 'ILR'}, default='none'
        Log-ratio transformation applied before the decomposition.
    ilr_offset : float, default=0.001
        Offset used by the ILR transformation.
    V : array-like or None, default=None
        Optional CLR back-transformation basis for the ILR branch.
    multilevel : array-like of shape (n_samples,) or None, default=None
        Repeated-measurement design for the within-variation decomposition.

    Returns
    -------
    PCAResult
        The fitted model.
    """
    prepared = _prepare_pca_inputs(
        X, ncomp, center, scale, max_iter, tol, logratio, ilr_offset, V,
        multilevel,
    )
    values = prepared["X"]
    ncomp = prepared["ncomp"]
    n_samples = values.shape[0]
    pc_names = [f"PC{index + 1}" for index in range(ncomp)]

    variates = None
    if np.any(np.isnan(values)):
        decomposition = nipals(
            values,
            ncomp=ncomp,
            max_iter=prepared["max_iter"],
            tol=prepared["tol"],
        )
        sdev = decomposition["eig"]
        loadings = decomposition["p"]
    elif prepared["logratio"] in ("CLR", "none"):
        _, singular, right = np.linalg.svd(values, full_matrices=False)
        sdev = singular
        loadings = right.T
    else:
        _, singular, right = np.linalg.svd(values, full_matrices=False)
        sdev = singular[:ncomp] / np.sqrt(max(1, n_samples - 1))
        loadings = prepared["basis"] @ right.T[:, :ncomp]
        variates = None

    if prepared["logratio"] == "ILR" and variates is None:
        left, singular, right = np.linalg.svd(values, full_matrices=False)
        variates = left[:, :ncomp] * singular[:ncomp]

    sdev = np.asarray(sdev[:ncomp], dtype=float) / np.sqrt(max(1, n_samples - 1))
    loadings = np.asarray(loadings, dtype=float)[:, :ncomp]
    if variates is None:
        variates = np.nan_to_num(values, nan=0.0) @ loadings
    variates = np.asarray(variates, dtype=float)

    sdev_series = pd.Series(sdev, index=pc_names, dtype=float)
    loadings_frame = pd.DataFrame(
        loadings, index=prepared["names"]["X"], columns=pc_names
    )
    variates_frame = pd.DataFrame(
        variates, index=prepared["names"]["sample"], columns=pc_names
    )

    var_tot = float(
        np.nansum(values ** 2) / max(1, n_samples - 1)
    )
    proportions = sdev ** 2 / var_tot
    cumulative = np.cumsum(proportions)

    return PCAResult(
        X=values,
        ncomp=ncomp,
        center=prepared["center"],
        scale=prepared["scale"],
        names=prepared["names"],
        sdev=sdev_series,
        loadings={"X": loadings_frame},
        variates={"X": variates_frame},
        prop_expl_var={"X": proportions},
        var_tot=var_tot,
        cum_var=cumulative,
        rotation=loadings_frame,
        x=variates_frame,
        Xw=prepared["Xw"],
        design=prepared["design"],
        call={
            "ncomp": ncomp,
            "center": center,
            "scale": scale,
            "max_iter": prepared["max_iter"],
            "tol": prepared["tol"],
            "logratio": prepared["logratio"],
            "ilr_offset": ilr_offset,
            "V": V,
            "multilevel": multilevel,
        },
    )


def pca(
    X,
    ncomp: int | None = 2,
    center: bool | np.ndarray = True,
    scale: bool | np.ndarray = False,
    max_iter: int = 500,
    tol: float = 1e-9,
    logratio: str = "none",
    ilr_offset: float = 0.001,
    V: np.ndarray | None = None,
    multilevel: np.ndarray | None = None,
) -> PCAResult:
    """Perform a principal component analysis, as ``mixOmics::pca`` does.

    Complete data are decomposed with a singular value decomposition, while
    data with missing values use the NIPALS algorithm. Log-ratio and
    multilevel decompositions are applied sequentially before the analysis.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix, possibly containing NaN values. DataFrames keep their
        row and column names.
    ncomp : int or None, default=2
        Number of components; ``None`` uses ``min(n_samples, n_features)``.
    center : bool or array-like of shape (n_features,), default=True
        Whether to center the columns, or the centering values to use.
    scale : bool or array-like of shape (n_features,), default=False
        Whether to scale the columns, or the scaling values to use.
    max_iter : int, default=500
        Maximum number of NIPALS iterations per component.
    tol : float, default=1e-9
        Tolerance of the NIPALS algorithm.
    logratio : {'none', 'CLR', 'ILR'}, default='none'
        Log-ratio transformation for compositional data.
    ilr_offset : float, default=0.001
        Offset used by the ILR transformation.
    V : array-like or None, default=None
        CLR back-transformation basis used by the ILR branch.
    multilevel : array-like of shape (n_samples,) or None, default=None
        Repeated-measurement identifiers for the within-variation decomposition.

    Returns
    -------
    PCAResult
        The fitted model.
    """
    return _fit_pca(
        X,
        ncomp=ncomp,
        center=center,
        scale=scale,
        max_iter=max_iter,
        tol=tol,
        logratio=logratio,
        ilr_offset=ilr_offset,
        V=V,
        multilevel=multilevel,
    )


def _format_number(value: float) -> str:
    """Format a number the way R's ``print`` does with its default digits."""
    return f"{value:.7g}"


def format_pca(result: PCAResult) -> str:
    """Return the mixOmics ``print.pca`` report without printing it.

    Parameters
    ----------
    result : PCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    ind_show = min(10, result.ncomp)
    sdev = np.asarray(result.sdev, dtype=float)
    per_var = np.asarray(result.prop_expl_var["X"], dtype=float)
    cumulative = np.asarray(result.cum_var, dtype=float)
    lines = [
        f"  Eigenvalues for the first {ind_show} principal components, "
        "see object$sdev^2:",
    ]
    for index in range(ind_show):
        lines.append(f"PC{index + 1} {_format_number(sdev[index] ** 2)}")
    lines.append("")
    lines.append(
        f"  Proportion of  explained variance for the first {ind_show} "
        "principal components, see object$prop_expl_var:"
    )
    for index in range(ind_show):
        lines.append(f"PC{index + 1} {_format_number(per_var[index])}")
    lines.append("")
    lines.append(
        f"  Cumulative proportion of  explained variance for the first {ind_show} "
        "principal components, see object$cum.var:"
    )
    for index in range(ind_show):
        lines.append(f"PC{index + 1} {_format_number(cumulative[index])}")
    lines.append("")
    lines.append("  Other available components: ")
    lines.append(" -------------------- ")
    lines.append("  loading vectors: see object$rotation ")
    lines.append("")
    lines.append("  Other functions: ")
    lines.append(" -------------------- ")
    lines.append("  plotIndiv, plot, plotVar, selectVar, biplot")
    return "\n".join(lines)


def print_pca(result: PCAResult):
    """Print the mixOmics ``print.pca`` report.

    Parameters
    ----------
    result : PCAResult
        The fitted model.

    Returns
    -------
    str
        The printed report.
    """
    text = format_pca(result)
    print(text)
    return text


def select_var_pca(result: PCAResult, comp: int = 1, block: str | None = None):
    """Return the variables selected on ``comp``, as R's ``selectVar.pca`` does.

    Parameters
    ----------
    result : PCAResult
        The fitted model.
    comp : int, default=1
        Component of interest.
    block : str or None, default=None
        Block name; only ``"X"`` is available for PCA.

    Returns
    -------
    dict
        ``{"name": ..., "value": ..., "comp": comp}`` for the default block, or
        ``{"X": {...}, "comp": comp}`` when a block is requested.

    Raises
    ------
    ValueError
        If ``comp`` or ``block`` are invalid.
    """
    if np.ndim(comp) != 0:
        raise ValueError("Expecting one single value for 'comp'")
    comp = int(comp)
    if comp < 1 or comp > result.ncomp:
        raise ValueError(
            "'comp' is greater than the number of components in the fitted model"
        )
    if block is not None and block != "X":
        raise ValueError("No entry of 'block'  match object$names$blocks")

    loadings = np.asarray(result.loadings["X"], dtype=float)
    values = loadings[:, comp - 1]
    keep = np.abs(values) > np.finfo(float).eps
    order = np.argsort(-np.abs(values[keep]), kind="stable")
    names = np.asarray(result.names["X"])[keep][order]
    selected = values[keep][order]
    frame = pd.DataFrame({"value.var": selected}, index=names)
    payload = {"name": names, "value": frame}
    if block is None:
        payload["comp"] = comp
        return payload
    return {"X": payload, "comp": comp}


def plot_pca(result: PCAResult, ncomp: int | None = None, type: str = "barplot"):
    """Draw the scree plot of the explained variance.

    Parameters
    ----------
    result : PCAResult
        The fitted model.
    ncomp : int or None, default=None
        Number of components to display; defaults to all of them.
    type : str, default="barplot"
        ``"barplot"`` draws bars, any other value draws a line.

    Returns
    -------
    tuple
        The matplotlib ``(figure, axes)`` pair.
    """
    import matplotlib.pyplot as plt

    if ncomp is None:
        ncomp = result.ncomp
    ncomp = int(ncomp)
    if ncomp < 1 or ncomp > result.ncomp:
        raise ValueError(
            "'ncomp' must be a positive integer smaller than or equal to the "
            f"smallest dimenion in X: {result.ncomp}\n"
        )
    proportions = np.asarray(result.prop_expl_var["X"], dtype=float)[:ncomp]
    positions = np.arange(1, ncomp + 1)
    figure, axes = plt.subplots(figsize=(max(4.0, 0.6 * ncomp + 2), 3.5))
    if type == "barplot":
        axes.bar(positions, proportions, color="#4C72B0")
    else:
        axes.plot(positions, proportions, marker="o", color="#4C72B0")
    axes.set_xticks(positions)
    axes.set_xlabel("Principal Components")
    axes.set_ylabel("Explained Variance")
    figure.tight_layout()
    return figure, axes


class NipalsPCA(BaseEstimator, TransformerMixin):
    """PCA with support for missing data via NIPALS.

    The estimator shares its engine with :func:`pca` and exposes the usual
    scikit-learn attributes. When the data are complete a singular value
    decomposition is used; when they are not, the iterative NIPALS algorithm
    is used.

    Parameters
    ----------
    n_components : int or None, default=2
        Number of components to extract.
    center : bool or array-like of shape (n_features,), default=True
        If True, centers each column at its mean. An explicit centering
        vector can also be provided.
    scale : bool or array-like of shape (n_features,), default=False
        If True, scales each column to unit standard deviation. An explicit
        vector of scales can also be provided.
    max_iter : int, default=500
        Maximum number of iterations of the NIPALS algorithm per component.
    tol : float, default=1e-9
        Convergence tolerance of NIPALS.
    logratio : {'none', 'CLR', 'ILR'}, default='none'
        Log-ratio transformation to apply before the PCA.
    ilr_offset : float, default=0.001
        Offset added to the data before the ILR/CLR transformation.
    V : array-like of shape (n_features, n_features - 1), optional
        CLR back-transformation basis for the ILR transformation. If None and
        ``logratio='ILR'``, it is computed automatically.
    multilevel : array-like of shape (n_samples,), optional
        Design vector for the multilevel analysis (repeated measurements).

    Attributes
    ----------
    n_features_in_ : int
    n_components_ : int
    mean_ : numpy.ndarray of shape (n_features,)
    scale_ : numpy.ndarray of shape (n_features,)
    components_ : numpy.ndarray of shape (n_components, n_features)
        Loadings, scikit-learn convention (rows = components).
    loadings_ : numpy.ndarray of shape (n_features, n_components)
        The same loadings, R/mixOmics convention (columns = components).
    variates_ : numpy.ndarray of shape (n_samples, n_components)
        Scores/projection of the training data.
    sdev_ : numpy.ndarray of shape (n_components,)
    explained_variance_ : numpy.ndarray of shape (n_components,)
    explained_variance_ratio_ : numpy.ndarray of shape (n_components,)
    singular_values_ : numpy.ndarray of shape (n_components,)
    cum_var_ : numpy.ndarray of shape (n_components,)
    total_variance_ : float
    Xw_ : numpy.ndarray or None
        Data after removing between-level variation (only if `multilevel`
        was provided).
    """

    def __init__(
        self,
        n_components=2,
        center=True,
        scale=False,
        max_iter=500,
        tol=1e-9,
        logratio="none",
        ilr_offset=0.001,
        V=None,
        multilevel=None,
    ):
        self.n_components = n_components
        self.center = center
        self.scale = scale
        self.max_iter = max_iter
        self.tol = tol
        self.logratio = logratio
        self.ilr_offset = ilr_offset
        self.V = V
        self.multilevel = multilevel

    def fit(self, X, y=None):
        """Fit the model to ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, possibly containing NaN values.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        NipalsPCA
            The fitted estimator.
        """
        check_array(X, dtype=float, **_NAN_KW)
        result = _fit_pca(
            X,
            ncomp=self.n_components,
            center=self.center,
            scale=self.scale,
            max_iter=self.max_iter,
            tol=self.tol,
            logratio=self.logratio,
            ilr_offset=self.ilr_offset,
            V=self.V,
            multilevel=self.multilevel,
        )
        loadings = np.asarray(result.loadings["X"], dtype=float)
        variates = np.asarray(result.variates["X"], dtype=float)
        sdev = np.asarray(result.sdev, dtype=float)

        self.n_features_in_ = result.X.shape[1]
        self.n_components_ = result.ncomp
        self.mean_ = (
            np.asarray(result.center, dtype=float)
            if not isinstance(result.center, bool)
            else np.zeros(self.n_features_in_)
        )
        self.scale_ = (
            np.asarray(result.scale, dtype=float)
            if not isinstance(result.scale, bool)
            else np.ones(self.n_features_in_)
        )
        self.sdev_ = sdev
        self.loadings_ = loadings
        self.components_ = loadings.T
        self.variates_ = variates
        self.rotation_ = loadings
        self.X_ = result.X
        self.logratio_ = result.call["logratio"]
        self.V_ = result.call["V"]
        self.explained_variance_ = sdev ** 2
        self.explained_variance_ratio_ = np.asarray(
            result.prop_expl_var["X"], dtype=float
        )
        self.total_variance_ = result.var_tot
        self.singular_values_ = sdev * np.sqrt(max(1, result.X.shape[0] - 1))
        self.cum_var_ = np.asarray(result.cum_var, dtype=float)
        self.Xw_ = result.Xw
        self.result_ = result
        logger.info(
            f"Fitting NipalsPCA | n_components: {self.n_components_} | "
            f"X: {result.X.shape[0]}x{result.X.shape[1]}"
        )
        return self

    def transform(self, X):
        """Project ``X`` onto the fitted components.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to project.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components)
            The projected scores.
        """
        check_is_fitted(self, "components_")
        X = check_array(X, dtype=float, **_NAN_KW)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has a different number of columns than the one used in fit()."
            )
        X_scaled = (X - self.mean_) / self.scale_
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)
        return X_scaled @ self.components_.T

    def fit_transform(self, X, y=None):
        """Fit the model and return the projected training data."""
        self.fit(X)
        return self.variates_

    def inverse_transform(self, X_transformed):
        """Map projected data back to the original feature space."""
        check_is_fitted(self, "components_")
        X_transformed = check_array(X_transformed, dtype=float)
        return X_transformed @ self.components_ * self.scale_ + self.mean_

    def get_feature_names_out(self, input_features=None):
        """Return the component names ``PC1..PCn``."""
        check_is_fitted(self, "components_")
        return np.array([f"PC{i + 1}" for i in range(self.n_components_)])
