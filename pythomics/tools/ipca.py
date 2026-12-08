# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Independent component analysis.

The module ports ``mixOmics::ipca`` and ``mixOmics::sipca``: a fast
independent component analysis, and its sparse variant, whose components are
computed with a soft thresholding.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .pca import (
    PCAResult,
    _scale_matrix,
    explained_variance,
)

logger = logging.getLogger(__name__)

ICA_MODES = ("deflation", "parallel")
ICA_FUNCTIONS = ("logcosh", "exp")


@dataclass
class IPCAResult(PCAResult):
    """Result of an independent component analysis.

    The attributes of :class:`pythomics.tools.pca.PCAResult` are used, and
    the slots of the R object that only the independent models have are added.

    Attributes
    ----------
    kurtosis : numpy.ndarray
        The kurtosis of every component.
    unmixing : numpy.ndarray
        The unmixing matrix.
    mixing : numpy.ndarray
        The mixing matrix.
    """

    kurtosis: np.ndarray | None = None
    unmixing: np.ndarray | None = None
    mixing: np.ndarray | None = None

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return (
            f"IPCAResult(ncomp={self.ncomp}, "
            f"n_samples={self.X.shape[0]}, n_features={self.X.shape[1]})"
        )

    def __str__(self) -> str:
        """Return the mixOmics-style report of the result."""
        return format_ipca(self)

    def print(self):
        """Print and return the mixOmics-style report of the result."""
        return print_ipca(self)


@dataclass
class SIPCAResult(IPCAResult):
    """Result of a sparse independent component analysis.

    Attributes
    ----------
    keepX : pandas.Series
        The number of variables that are kept on every component.
    """

    keepX: pd.Series | None = None

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return (
            f"SIPCAResult(ncomp={self.ncomp}, "
            f"n_samples={self.X.shape[0]}, n_features={self.X.shape[1]})"
        )

    def __str__(self) -> str:
        """Return the mixOmics-style report of the result."""
        return format_sipca(self)

    def print(self):
        """Print and return the mixOmics-style report of the result."""
        return print_sipca(self)


def _match_choice(value, choices, name: str) -> str:
    """Match a value against the choices, as R's ``pmatch`` does."""
    text = str(value)
    if text in choices:
        return text
    matches = [
        choice
        for choice in choices
        if choice.startswith(text) and len(text) < len(choice)
    ]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"'{name}' should be one of " + " or ".join(f"'{c}'" for c in choices) + ".")


def _prepare_inputs(X, ncomp, scale):
    """Validate the arguments of :func:`ipca` the way mixOmics does."""
    if isinstance(X, pd.DataFrame):
        values = X.to_numpy(dtype=float)
        feature_names = [str(name) for name in X.columns]
        sample_names = [str(name) for name in X.index]
    else:
        values = np.asarray(X, dtype=float)
        feature_names = []
        sample_names = []
    if values.ndim != 2:
        raise ValueError("'X' must be a numeric matrix.")
    if np.any(np.isinf(values)):
        raise ValueError("infinite values in 'X'.")
    if np.any(np.isnan(values)):
        raise ValueError("missing values in 'X'.")

    n_samples, n_features = values.shape
    if not feature_names:
        feature_names = [f"V{index + 1}" for index in range(n_features)]
    if not sample_names:
        sample_names = [str(index + 1) for index in range(n_samples)]

    if ncomp is None or ncomp < 1 or not np.isfinite(ncomp):
        raise ValueError("invalid value for 'ncomp'.")
    ncomp = int(round(ncomp))
    if ncomp > min(n_features, n_samples):
        raise ValueError("use smaller 'ncomp'")

    if not isinstance(scale, (bool, np.bool_)):
        try:
            length = len(scale)
            numeric = np.issubdtype(np.asarray(scale, dtype=float).dtype, np.number)
        except (TypeError, ValueError):
            length = -1
            numeric = False
        if not numeric or length != n_features:
            raise ValueError(
                "'scale' should be either a logical value or a numeric vector "
                "of length equal to the number of columns of 'X'."
            )

    scaled, center_values, scale_values = _scale_matrix(
        values, center=True, scale=scale
    )
    if np.any(np.asarray(scale_values, dtype=float) == 0):
        raise ValueError("cannot rescale a constant/zero column to unit variance.")
    if isinstance(scale, (bool, np.bool_)) and not scale:
        scale_values = False

    return {
        "X": scaled,
        "ncomp": ncomp,
        "center": center_values,
        "scale": scale_values,
        "names": {
            "X": feature_names,
            "var": feature_names,
            "sample": sample_names,
        },
    }


def _check_w_init(w_init, ncomp: int) -> np.ndarray:
    """Validate and return the initial unmixing matrix."""
    if w_init is None:
        return np.full((ncomp, ncomp), 1.0 / np.sqrt(ncomp))
    values = np.asarray(w_init, dtype=float)
    if values.ndim != 2 or values.size != ncomp ** 2:
        raise ValueError("'w.init' is not a matrix or is the wrong size")
    if np.any(np.isinf(values)):
        raise ValueError("infinite values in 'w.init'.")
    if np.all(values == 0):
        raise ValueError("'w.init' has to be a non-zero matrix")
    if np.any(np.isnan(values)):
        raise ValueError(
            "'w.init' has to be a numeric matrix matrix with non-NA values"
        )
    return values


def _orthogonalise(vector: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Return the vector orthogonal to the rows of ``previous``."""
    result = np.zeros_like(vector)
    for row in previous:
        coefficient = float((vector * row.reshape(-1, 1)).sum())
        result = result + coefficient * row.reshape(-1, 1)
    return vector - result


def _ica_def(X, ncomp, tol, fun, alpha, max_iter, w_init):
    """Port of R's ``ica.def``: the deflation flavour of the algorithm."""
    weights = np.zeros((ncomp, ncomp), dtype=float)
    for index in range(ncomp):
        vector = w_init[index, :].reshape(ncomp, 1).copy()
        if index > 0:
            vector = _orthogonalise(vector, weights[:index])
        vector = vector / np.sqrt(float((vector ** 2).sum()))
        limits = np.full(max_iter + 2, 1000.0)
        iteration = 0
        while limits[iteration] > tol and iteration < max_iter:
            projection = (vector.T @ X)
            if fun == "logcosh":
                transformed = np.tanh(alpha * projection)
                derivative = alpha * (1.0 - np.tanh(alpha * projection) ** 2)
            else:
                transformed = projection * np.exp(-(projection ** 2) / 2.0)
                derivative = (1.0 - projection ** 2) * np.exp(
                    -(projection ** 2) / 2.0
                )
            weighted = X * transformed
            first = weighted.mean(axis=1).reshape(-1, 1)
            second = derivative.mean() * vector
            update = first - second
            iteration += 1
            if index > 0:
                update = _orthogonalise(update, weights[:index])
            update = update / np.sqrt(float((update ** 2).sum()))
            limits[iteration] = abs(abs(float((update * vector).sum())) - 1.0)
            vector = update
        weights[index, :] = vector.ravel()
    return weights


def _polar(matrix: np.ndarray) -> np.ndarray:
    """Return the polar factor of a matrix, as R's ``La.svd`` does."""
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    inverse = np.zeros_like(singular)
    inverse[singular > 0] = 1.0 / singular[singular > 0]
    return left @ np.diag(inverse) @ left.T @ matrix


def _ica_par(X, ncomp, tol, fun, alpha, max_iter, w_init):
    """Port of R's ``ica.par``: the parallel flavour of the algorithm."""
    weights = w_init + np.arange(1, ncomp ** 2 + 1).reshape(ncomp, ncomp, order="F")
    weights = _polar(weights)
    limits = np.full(max_iter + 2, 1000.0)
    iteration = 0
    while limits[iteration] > tol and iteration < max_iter:
        projection = weights @ X
        if fun == "logcosh":
            transformed = np.tanh(alpha * projection)
            derivative = alpha * (1.0 - transformed ** 2)
        else:
            transformed = projection * np.exp(-(projection ** 2) / 2.0)
            derivative = (1.0 - projection ** 2) * np.exp(
                -(projection ** 2) / 2.0
            )
        first = transformed @ X.T / X.shape[1]
        second = np.diag(derivative.mean(axis=1)) @ weights
        update = first - second
        update = _polar(update)
        limits[iteration + 1] = float(
            np.max(np.abs(np.abs(np.diag(update @ weights.T)) - 1.0))
        )
        weights = update
        iteration += 1
    return weights


def _kurtosis_rows(values: np.ndarray) -> np.ndarray:
    """Return the kurtosis of every row, as R's formula of ``ipca``."""
    size = values.shape[1]
    centred = values - values.mean(axis=1, keepdims=True)
    numerator = np.sum(centred ** 4, axis=1)
    denominator = np.sum(centred ** 2, axis=1) ** 2
    return size * numerator / denominator - 3.0


def _residualise(target: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Return the residuals of the fit of ``target`` on ``basis``."""
    coefficients, _, _, _ = np.linalg.lstsq(basis, target, rcond=None)
    return target - basis @ coefficients


def ipca(
    X,
    ncomp: int = 2,
    mode: str = "deflation",
    fun: str = "logcosh",
    scale: bool | np.ndarray = False,
    w_init=None,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> IPCAResult:
    """Fit an independent component analysis.

    Port of ``mixOmics::ipca``. The components are computed with the fast
    independent component analysis of mixOmics, and they are ordered by
    decreasing kurtosis.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix without missing values.
    ncomp : int, default=2
        Number of components.
    mode : {"deflation", "parallel"}, default="deflation"
        The flavour of the algorithm.
    fun : {"logcosh", "exp"}, default="logcosh"
        The non-linearity of the algorithm.
    scale : bool or array-like of shape (n_features,), default=False
        Scaling specification; the data are always centred.
    w_init : array-like of shape (ncomp, ncomp), optional
        The initial unmixing matrix; the deterministic default of R is used
        when it is not given.
    max_iter : int, default=200
        Maximum number of iterations.
    tol : float, default=1e-4
        Tolerance of the iterations.

    Returns
    -------
    IPCAResult
        The fitted model, with the slots ``kurtosis``, ``unmixing`` and
        ``mixing`` of R.

    Raises
    ------
    ValueError
        If any argument is invalid, with the mixOmics message.
    """
    mode = _match_choice(mode, ICA_MODES, "mode")
    fun = _match_choice(fun, ICA_FUNCTIONS, "fun")
    prepared = _prepare_inputs(X, ncomp, scale)
    values = prepared["X"]
    ncomp = prepared["ncomp"]
    n_samples = values.shape[0]
    w_init = _check_w_init(w_init, ncomp)

    _, _, right = np.linalg.svd(values, full_matrices=False)
    vectors = right.T
    vectors, _, _ = _scale_matrix(vectors, center=True, scale=True)
    basis = vectors[:, :ncomp].T

    if mode == "deflation":
        weights = _ica_def(basis, ncomp, tol, fun, 1.0, int(max_iter), w_init)
    else:
        weights = _ica_par(basis, ncomp, tol, fun, 1.0, int(max_iter), w_init)

    loadings = weights @ basis
    kurtosis = _kurtosis_rows(loadings)
    order = np.argsort(-kurtosis, kind="stable")
    loadings = loadings[order]
    kurtosis = kurtosis[order]
    norms = np.sum(loadings ** 2, axis=1)
    loadings = loadings / norms[:, None]

    scores = np.zeros((n_samples, ncomp), dtype=float)
    scores[:, 0] = values @ loadings[0]
    scores[:, 0] = scores[:, 0] / np.sqrt(float(scores[:, 0] @ scores[:, 0]))
    for component in range(1, ncomp):
        scores[:, component] = _residualise(
            values @ loadings[component], scores[:, :component]
        )
        scores[:, component] = scores[:, component] / np.sqrt(
            float(scores[:, component] @ scores[:, component])
        )

    component_names = [f"IPC{index + 1}" for index in range(ncomp)]
    loadings_frame = pd.DataFrame(
        loadings.T, index=prepared["names"]["var"], columns=component_names
    )
    scores_frame = pd.DataFrame(
        scores, index=prepared["names"]["sample"], columns=component_names
    )
    proportions = explained_variance(values, scores, ncomp)
    mixing = np.linalg.solve(weights @ weights.T, weights).T

    return IPCAResult(
        X=values,
        ncomp=ncomp,
        center=prepared["center"],
        scale=prepared["scale"],
        names=prepared["names"],
        sdev=pd.Series([], dtype=float),
        loadings={"X": loadings_frame},
        variates={"X": scores_frame},
        prop_expl_var={"X": pd.Series(proportions, index=component_names, dtype=float)},
        var_tot=float(np.sum(values ** 2)),
        cum_var=pd.Series(np.cumsum(proportions), index=component_names, dtype=float),
        rotation=loadings_frame,
        x=scores_frame,
        kurtosis=pd.Series(kurtosis, index=component_names, dtype=float),
        unmixing=pd.DataFrame(weights.T, index=component_names, columns=component_names),
        mixing=pd.DataFrame(mixing, index=component_names, columns=component_names),
        call={
            "method": "ipca",
            "ncomp": ncomp,
            "mode": mode,
            "fun": fun,
            "scale": scale,
            "w_init": w_init,
            "max_iter": int(max_iter),
            "tol": float(tol),
        },
    )


def _soft_threshold_row(values: np.ndarray, keep: int) -> np.ndarray:
    """Return the values with the soft thresholding of ``sipca``."""
    values = np.asarray(values, dtype=float)
    remove = values.size - int(keep)
    if remove <= 0:
        return values
    order = np.argsort(np.abs(values), kind="stable")
    threshold = float(np.abs(values[order[remove - 1]]))
    result = np.zeros_like(values)
    mask = np.abs(values) > threshold
    result[mask] = (np.abs(values[mask]) - threshold) * np.sign(values[mask])
    return result


def sipca(
    X,
    ncomp: int = 3,
    mode: str = "deflation",
    fun: str = "logcosh",
    scale: bool | np.ndarray = False,
    max_iter: int = 200,
    tol: float = 1e-4,
    keepX=None,
    w_init=None,
) -> SIPCAResult:
    """Fit a sparse independent component analysis.

    Port of ``mixOmics::sipca``. The independent components are computed as
    in :func:`ipca` and then sparsified with a soft thresholding that keeps
    the ``keepX`` variables with the largest loadings of every component.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix without missing values.
    ncomp : int, default=3
        Number of components.
    mode : {"deflation", "parallel"}, default="deflation"
        The flavour of the algorithm.
    fun : {"logcosh", "exp"}, default="logcosh"
        The non-linearity of the algorithm.
    scale : bool or array-like of shape (n_features,), default=False
        Scaling specification; the data are always centred.
    max_iter : int, default=200
        Maximum number of iterations.
    tol : float, default=1e-4
        Tolerance of the iterations.
    keepX : sequence of int, optional
        The number of variables that are kept on every component; fifty by
        default, as in R.
    w_init : array-like of shape (ncomp, ncomp), optional
        The initial unmixing matrix.

    Returns
    -------
    SIPCAResult
        The fitted model, with the slots of R.

    Raises
    ------
    ValueError
        If any argument is invalid, with the mixOmics message.
    """
    mode = _match_choice(mode, ICA_MODES, "mode")
    fun = _match_choice(fun, ICA_FUNCTIONS, "fun")
    prepared = _prepare_inputs(X, ncomp, scale)
    values = prepared["X"]
    n_samples, n_features = values.shape
    if ncomp > min(n_samples, n_features):
        logger.warning(
            "'ncomp' is too large: reset to %s", min(n_samples, n_features)
        )
        ncomp = min(n_samples, n_features)
    if keepX is None:
        keepX = [50] * ncomp
    keepX = [int(value) for value in np.asarray(keepX).ravel()]
    if len(keepX) != ncomp:
        raise ValueError(f"length of 'keepX' must be equal to {ncomp}.")
    w_init = _check_w_init(w_init, ncomp)

    _, _, right = np.linalg.svd(values, full_matrices=False)
    vectors = right.T
    vectors, _, _ = _scale_matrix(vectors, center=True, scale=True)
    basis = vectors[:, :ncomp].T

    if mode == "deflation":
        weights = _ica_def(basis, ncomp, tol, fun, 1.0, int(max_iter), w_init)
    else:
        weights = _ica_par(basis, ncomp, tol, fun, 1.0, int(max_iter), w_init)

    independent = weights @ basis
    kurtosis = np.array(
        [
            float(
                np.mean(independent[index] ** 4)
                - 3.0 * np.mean(independent[index] ** 2) ** 2
            )
            for index in range(ncomp)
        ]
    )
    order = np.argsort(-kurtosis, kind="stable")
    independent = independent[order]
    kurtosis = kurtosis[order]
    norms = np.sum(independent ** 2, axis=1)
    independent = independent / norms[:, None]

    sparse = np.zeros_like(independent)
    for index in range(ncomp):
        sparse[index] = _soft_threshold_row(independent[index], keepX[index])

    scores = values @ sparse.T
    for component in range(ncomp):
        if component > 0:
            scores[:, component] = _residualise(
                values @ sparse[component], scores[:, :component]
            )
        scores[:, component] = scores[:, component] / np.sqrt(
            float(scores[:, component] @ scores[:, component])
        )

    component_names = [f"IPC {index + 1}" for index in range(ncomp)]
    loadings_frame = pd.DataFrame(
        sparse.T, index=prepared["names"]["var"], columns=component_names
    )
    scores_frame = pd.DataFrame(
        scores, index=prepared["names"]["sample"], columns=component_names
    )
    proportions = explained_variance(values, scores, ncomp)
    mixing = np.linalg.solve(weights @ weights.T, weights).T

    return SIPCAResult(
        X=values,
        ncomp=ncomp,
        center=prepared["center"],
        scale=prepared["scale"],
        names=prepared["names"],
        sdev=pd.Series([], dtype=float),
        loadings={"X": loadings_frame},
        variates={"X": scores_frame},
        prop_expl_var={"X": pd.Series(proportions, index=component_names, dtype=float)},
        var_tot=float(np.sum(values ** 2)),
        cum_var=pd.Series(np.cumsum(proportions), index=component_names, dtype=float),
        rotation=loadings_frame,
        x=scores_frame,
        kurtosis=pd.Series(kurtosis, index=component_names, dtype=float),
        unmixing=pd.DataFrame(weights.T, index=component_names, columns=component_names),
        mixing=pd.DataFrame(mixing, index=component_names, columns=component_names),
        keepX=pd.Series(keepX, index=component_names, dtype=int),
        call={
            "method": "sipca",
            "ncomp": ncomp,
            "mode": mode,
            "fun": fun,
            "scale": scale,
            "max_iter": int(max_iter),
            "tol": float(tol),
            "keepX": list(keepX),
            "w_init": w_init,
        },
    )


def format_ipca(result: IPCAResult) -> str:
    """Return the mixOmics ``print.ipca`` report without printing it.

    Parameters
    ----------
    result : IPCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    lines = [
        f" IPCA with {result.ncomp} independent components. ",
        f" You entered data X of dimensions: {result.X.shape[0]} "
        f"{result.X.shape[1]} ",
        " Main numerical outputs: ",
        "-------------------- ",
        " unmixing matrix: see object$unmixing ",
        " independent principal components: see object$variates$X ",
        " mixing matrix: see object$mixing ",
        " kurtosis: see object$kurtosis ",
        " variable names: see object$names ",
        " independent loading vectors: see object$loadings ",
    ]
    return "\n".join(lines)


def print_ipca(result: IPCAResult):
    """Print the mixOmics ``print.ipca`` report.

    Parameters
    ----------
    result : IPCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    text = format_ipca(result)
    print(text)
    return text


def format_sipca(result: SIPCAResult) -> str:
    """Return the mixOmics ``print.sipca`` report without printing it.

    Parameters
    ----------
    result : SIPCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    keep = list(result.keepX) if result.keepX is not None else []
    lines = [
        f" Sparse IPCA with {result.ncomp} independent components. ",
        f" You entered data X of dimensions: {result.X.shape[0]} "
        f"{result.X.shape[1]} ",
        " Selection of "
        + " ".join(str(value) for value in keep)
        + " variables on each of the principal components on the X data set. ",
        " Main numerical outputs: ",
        "-------------------- ",
        " unmixing matrix: see object$unmixing ",
        " independent principal components: see object$variates$X ",
        " mxing matrix: see object$mixing ",
        " kurtosis: see object$kurtosis ",
        " variable names: see object$names ",
        " independent loading vectors: see object$loadings ",
    ]
    return "\n".join(lines)


def print_sipca(result: SIPCAResult):
    """Print the mixOmics ``print.sipca`` report.

    Parameters
    ----------
    result : SIPCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    text = format_sipca(result)
    print(text)
    return text
