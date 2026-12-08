# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Sparse principal component analysis.

The module ports ``mixOmics::spca``: a principal component analysis whose
components are computed with a soft thresholding that keeps a given number of
variables on every component.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .pca import (
    PCAResult,
    _clr_transfo,
    _match_logratio,
    _scale_matrix,
    _within_variation,
    eval_non_orthogonality,
    explained_variance,
)

logger = logging.getLogger(__name__)


@dataclass
class SPCAResult(PCAResult):
    """Result of a sparse principal component analysis.

    The attributes of :class:`pythomics.tools.pca.PCAResult` are used, and
    the two slots of the R object that only the sparse model has are added.

    Attributes
    ----------
    keepX : pandas.Series
        The number of variables that are kept on every component.
    iter : pandas.Series
        The number of iterations of every component.
    """

    keepX: pd.Series | None = None
    iter: pd.Series | None = None

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return (
            f"SPCAResult(ncomp={self.ncomp}, "
            f"n_samples={self.X.shape[0]}, n_features={self.X.shape[1]})"
        )

    def __str__(self) -> str:
        """Return the mixOmics-style report of the result."""
        return format_spca(self)

    def print(self):
        """Print and return the mixOmics-style report of the result."""
        return print_spca(self)


def _rank_max(values: np.ndarray) -> np.ndarray:
    """Return the ranks of the values, with the ties of R.

    R uses ``rank(values, ties.method = "max")``: the elements of a group of
    ties all receive the largest rank of the group.
    """
    values = np.asarray(values, dtype=float)
    size = values.size
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(size, dtype=int)
    index = 0
    while index < size:
        end = index
        while end + 1 < size and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        ranks[index : end + 1] = end + 1
        index = end + 1
    result = np.empty(size, dtype=int)
    result[order] = ranks
    return result


def _soft_threshold(loadings: np.ndarray, keep: int) -> np.ndarray:
    """Return the loadings with the soft thresholding of mixOmics.

    The ``n_features - keep`` smallest loadings are set to zero and the
    others are shrunk by the value of the largest of them.
    """
    loadings = np.asarray(loadings, dtype=float)
    n_features = loadings.size
    remove = n_features - int(keep)
    if remove == 0:
        return loadings
    absolute = np.abs(loadings)
    ranks = _rank_max(absolute)
    selected = ranks <= remove
    if not np.any(selected):
        return loadings
    threshold = float(np.max(absolute[selected]))
    result = np.zeros_like(loadings)
    keep_mask = ~selected
    result[keep_mask] = np.sign(loadings[keep_mask]) * (
        absolute[keep_mask] - threshold
    )
    return result


def _prepare_inputs(
    X, ncomp, center, scale, keep_x, max_iter, tol, logratio, multilevel
):
    """Validate the arguments of :func:`spca` the way mixOmics does."""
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

    n_samples, n_features = values.shape
    if not feature_names:
        feature_names = [f"X{index + 1}" for index in range(n_features)]
    if not sample_names:
        sample_names = [str(index + 1) for index in range(n_samples)]

    if ncomp is None:
        ncomp = min(n_samples, n_features)
    ncomp = int(round(ncomp))
    if ncomp < 1 or not np.isfinite(ncomp):
        raise ValueError("invalid value for 'ncomp'.")
    if ncomp > min(n_features, n_samples):
        raise ValueError("use smaller 'ncomp'")

    if keep_x is None:
        keep_x = [n_features] * ncomp
    keep_x = [int(value) for value in np.asarray(keep_x).ravel()]
    if len(keep_x) != ncomp:
        raise ValueError(f"length of 'keepX' must be equal to {ncomp}.")
    if any(value > n_features for value in keep_x):
        raise ValueError(
            f"each component of 'keepX' must be no greater than {n_features}."
        )

    logratio = _match_logratio(logratio)
    if logratio not in ("none", "CLR"):
        raise ValueError(
            "'arg' should be one of \"none\", \"CLR\", \"ILR\""
        )
    if logratio != "none":
        if np.any(np.isnan(values)):
            raise ValueError(
                "data must not contain any missing or negative values when "
                "using logratio transformation. Consider imputing the missing "
                "values using mixOmics::nipals(..., reconst = TRUE)"
            )
        if np.any(values < 0):
            raise ValueError(
                "'X' must contain nonnegative values for log-transformation. "
                "See details."
            )

    for name, argument in (("center", center), ("scale", scale)):
        if isinstance(argument, (bool, np.bool_)):
            continue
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

    if logratio == "CLR":
        values = _clr_transfo(values, offset=0.0)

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
                "'multilevel' should have a single column for the repeated "
                "measurements."
            )
        codes = pd.Categorical(design[:, 0])
        design_frame = pd.DataFrame({"multilevel": codes.codes.astype(int) + 1})
        within = _within_variation(values, codes.codes)
        values = within

    scaled, center_values, scale_values = _scale_matrix(
        values, center=center, scale=scale
    )
    if np.any(np.asarray(scale_values, dtype=float) == 0):
        raise ValueError(
            "cannot rescale a constant/zero column to unit variance."
        )
    if isinstance(center, (bool, np.bool_)) and not center:
        center_values = False
    if isinstance(scale, (bool, np.bool_)) and not scale:
        scale_values = False
    if isinstance(center, (bool, np.bool_)) and not center:
        means = np.nanmean(np.asarray(values, dtype=float), axis=0)
        if np.any(means[np.isfinite(means)] != 0):
            warnings.warn(
                "data contain missing values which will be set to zero for "
                "calculations. Consider using center = TRUE for better "
                "performance, or impute missing values using 'impute.nipals' "
                "function."
            )

    return {
        "X": scaled,
        "ncomp": ncomp,
        "center": center_values,
        "scale": scale_values,
        "names": {"X": feature_names, "sample": sample_names},
        "keepX": keep_x,
        "max_iter": max_iter,
        "tol": float(tol),
        "logratio": logratio,
        "Xw": within,
        "design": design_frame,
    }


def _format_number(value: float) -> str:
    """Format a number the way R's ``print`` does with its default digits."""
    return f"{value:.7g}"


def format_spca(result: SPCAResult) -> str:
    """Return the mixOmics ``print.pca`` report of a sparse model.

    Parameters
    ----------
    result : SPCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    ind_show = min(10, result.ncomp)
    per_var = np.asarray(result.prop_expl_var["X"], dtype=float)
    cumulative = np.asarray(result.cum_var, dtype=float)
    keep = list(result.keepX) if result.keepX is not None else []
    lines = [
        f"sparse PCA with {result.ncomp} principal components. ",
        f"  Input data X of dimensions: {result.X.shape[0]} {result.X.shape[1]} ",
        "  Number of selected variables on each prinicipal components:",
        " " + " ".join(str(value) for value in keep),
        "  Proportion of  adjusted explained variance for the first "
        f"{ind_show} principal components, see object$prop_expl_var:",
    ]
    for index in range(ind_show):
        lines.append(f"PC{index + 1} {_format_number(per_var[index])}")
    lines.append("")
    lines.append(
        "  Cumulative proportion of  adjusted explained variance for the first "
        f"{ind_show} principal components, see object$cum.var:"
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


def print_spca(result: SPCAResult):
    """Print the mixOmics ``print.pca`` report of a sparse model.

    Parameters
    ----------
    result : SPCAResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    text = format_spca(result)
    print(text)
    return text


def spca(
    X,
    ncomp: int = 2,
    center: bool | np.ndarray = True,
    scale: bool | np.ndarray = True,
    keepX=None,
    max_iter: int = 500,
    tol: float = 1e-6,
    logratio: str = "none",
    multilevel=None,
    verbose_call: bool = False,
) -> SPCAResult:
    """Fit a sparse principal component analysis.

    Port of ``mixOmics::spca``. Every component is computed with an iterative
    soft thresholding that keeps the ``keepX`` variables with the largest
    loadings, and the components are deflated as in R.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric matrix; the missing values are set to zero for the fit.
    ncomp : int, default=2
        Number of components.
    center : bool or array-like of shape (n_features,), default=True
        Centering specification.
    scale : bool or array-like of shape (n_features,), default=True
        Scaling specification.
    keepX : sequence of int, optional
        The number of variables that are kept on every component; every
        variable is kept by default.
    max_iter : int, default=500
        Maximum number of iterations of every component.
    tol : float, default=1e-6
        Tolerance of the iterations.
    logratio : {"none", "CLR"}, default="none"
        Log-ratio transformation applied before the decomposition.
    multilevel : array-like of shape (n_samples,), optional
        Repeated-measurement design for the within-variation decomposition.
    verbose_call : bool, default=False
        Whether the call is stored with its arguments.

    Returns
    -------
    SPCAResult
        The fitted model, with the slots ``keepX`` and ``iter`` of R.

    Raises
    ------
    ValueError
        If any argument is invalid, with the mixOmics message.
    """
    prepared = _prepare_inputs(
        X, ncomp, center, scale, keepX, max_iter, tol, logratio, multilevel
    )
    values = np.array(prepared["X"], dtype=float)
    ncomp = prepared["ncomp"]
    n_samples, n_features = values.shape
    pc_names = [f"PC{index + 1}" for index in range(ncomp)]

    missing = np.isnan(values)
    filled = np.nan_to_num(values, nan=0.0)
    working = filled.copy()

    variates = np.zeros((n_samples, ncomp), dtype=float)
    loadings = np.zeros((n_features, ncomp), dtype=float)
    iterations = np.zeros(ncomp, dtype=int)
    variance = np.zeros(ncomp, dtype=float)

    for component in range(ncomp):
        current = working.copy()
        left, _, right = np.linalg.svd(current, full_matrices=False)
        scores = left[:, 0].copy()
        vectors = right[0].copy()
        old_scores = scores.copy()
        old_vectors = vectors.copy()
        iteration = 0
        while True:
            iteration += 1
            vectors = current.T @ scores
            vectors = _soft_threshold(vectors, prepared["keepX"][component])
            norm = float(np.sqrt(vectors @ vectors))
            if norm == 0:
                break
            vectors = vectors / norm
            scores = current @ vectors
            if float((scores - old_scores) @ (scores - old_scores)) < prepared["tol"]:
                break
            if float(
                (vectors - old_vectors) @ (vectors - old_vectors)
            ) < prepared["tol"]:
                break
            if iteration >= prepared["max_iter"]:
                warnings.warn(
                    "Maximum number of iterations reached for the component "
                    f"{component + 1}"
                )
                break
            old_scores = scores.copy()
            old_vectors = vectors.copy()
        coefficient = (current.T @ scores) / float(scores @ scores)
        working = current - np.outer(scores, coefficient)
        iterations[component] = iteration
        loadings[:, component] = vectors
        variates[:, component] = scores
        block = loadings[:, : component + 1]
        try:
            inverse = np.linalg.solve(
                block.T @ block, np.eye(block.shape[1])
            )
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "the loadings of the component are linearly dependent."
            ) from exc
        reconstruction = filled @ block @ inverse @ block.T
        variance[component] = float(np.sum(reconstruction ** 2))

    total = float(np.sum(filled ** 2))
    cumulative = variance / total if total else variance
    proportions = explained_variance(values, variates, ncomp)
    eval_non_orthogonality(variates, prepared["scale"])

    loadings_frame = pd.DataFrame(loadings, index=prepared["names"]["X"], columns=pc_names)
    variates_frame = pd.DataFrame(
        variates, index=prepared["names"]["sample"], columns=pc_names
    )
    return SPCAResult(
        X=values,
        ncomp=ncomp,
        center=prepared["center"],
        scale=prepared["scale"],
        names=prepared["names"],
        sdev=pd.Series([], dtype=float),
        loadings={"X": loadings_frame},
        variates={"X": variates_frame},
        prop_expl_var={"X": pd.Series(proportions, index=pc_names, dtype=float)},
        var_tot=total,
        cum_var=pd.Series(cumulative, index=pc_names, dtype=float),
        rotation=loadings_frame,
        x=variates_frame,
        Xw=prepared["Xw"],
        design=prepared["design"],
        keepX=pd.Series(prepared["keepX"], index=pc_names, dtype=int),
        iter=pd.Series(iterations, index=pc_names, dtype=int),
        call={
            "method": "spca",
            "ncomp": ncomp,
            "center": center,
            "scale": scale,
            "keepX": list(prepared["keepX"]),
            "max_iter": prepared["max_iter"],
            "tol": prepared["tol"],
            "logratio": prepared["logratio"],
            "multilevel": multilevel,
            "verbose_call": verbose_call,
        },
    )
