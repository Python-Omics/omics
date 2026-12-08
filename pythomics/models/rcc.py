# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Regularized Canonical Correlation Analysis (rcc).

Python port of the "rcc" method from mixOmics ("R/rcc.R"). Supports ridge
and shrinkage regularization, pairwise-complete covariance estimation and
missing values (except with shrinkage, as in R).
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pythomics.models.rcc_methods import (
    cim_rcc,
    cim_rcc_matrix,
    format_rcc,
    indiv_coordinates_rcc,
    loadings_rcc,
    plot_indiv_rcc,
    plot_loadings_rcc,
    plot_rcc,
    plot_var_rcc,
    print_rcc,
    summary_rcc,
    var_coordinates_rcc,
)
from pythomics.models.rcc_utilities import (
    cov_pairwise,
    cov_shrink,
    explained_variance,
)

logger = logging.getLogger(__name__)


@dataclass
class RCCResult:
    """Result of :func:`rcc`, mirroring the R "rcc" S3 object.

    The flat fields preserve the original Python API. "X", "Y",
    "sample_names" and the read-only properties expose the equivalent of R's
    "result$X", "result$Y", "result$names$sample", "result$loadings",
    "result$variates", "result$lambda" and "result$prop_expl_var".
    """

    cor: np.ndarray
    xcoef: np.ndarray
    ycoef: np.ndarray
    variates_x: np.ndarray
    variates_y: np.ndarray
    lambda1: float
    lambda2: float
    ncomp: int
    method: str
    x_names: list
    y_names: list
    prop_expl_var_x: Any
    prop_expl_var_y: Any
    X: Any = None
    Y: Any = None
    sample_names: list = field(default_factory=list)
    cor_named: Any = None
    call: dict = field(default_factory=dict)

    @property
    def loadings(self):
        """dict: R-style "result$loadings" ("{"X": ..., "Y": ...}")."""
        return {"X": self.xcoef, "Y": self.ycoef}

    @property
    def variates(self):
        """dict: R-style "result$variates" ("{"X": ..., "Y": ...}")."""
        return {"X": self.variates_x, "Y": self.variates_y}

    @property
    def lambda_(self):
        """dict: R-style "result$lambda" ("lambda1" and "lambda2")."""
        return {"lambda1": self.lambda1, "lambda2": self.lambda2}

    @property
    def prop_expl_var(self):
        """dict: R-style "result$prop_expl_var" ("{"X": ..., "Y": ...}")."""
        return {"X": self.prop_expl_var_x, "Y": self.prop_expl_var_y}

    @property
    def names(self):
        """dict: R-style "result$names" (sample/colnames/X/Y)."""
        return {
            "sample": self.sample_names,
            "colnames": {"X": self.x_names, "Y": self.y_names},
            "X": self.x_names,
            "Y": self.y_names,
        }

    def select_var(self, comp: int = 1, block=None):
        """Return the non-zero loadings of ``comp`` ordered by absolute value.

        The implementation follows the workaround of ``selectVar.rcc`` of
        mixOmics, which delegates to the method of the PLS models, because
        mixOmics 6.39.0 does not register a method for the canonical
        correlation models.
        """
        import pandas as pd

        comp = int(comp)
        if comp < 1 or comp > int(self.ncomp):
            raise ValueError(
                "'comp' is greater than the number of components in the fitted model"
            )
        if block is None:
            blocks = ["X", "Y"]
        else:
            blocks = [str(block)]
            unknown = [name for name in blocks if name not in ("X", "Y")]
            if unknown:
                raise ValueError(
                    "No entry of 'block'  match object$names$blocks"
                )
        output = {}
        for name in blocks:
            loadings = np.asarray(self.loadings[name], dtype=float)[:, comp - 1]
            variable_names = self.names["colnames"][name]
            keep = np.abs(loadings) > np.finfo(float).eps
            order = np.argsort(-np.abs(loadings[keep]), kind="stable")
            selected = np.asarray(variable_names)[keep][order]
            values = loadings[keep][order]
            output[name] = {
                "name": selected,
                "value": pd.DataFrame({"value.var": values}, index=selected),
            }
        output["comp"] = comp
        return output

    def selectVar(self, comp: int = 1, block=None):
        """Alias of :meth:`select_var`."""
        return self.select_var(comp=comp, block=block)

    def __str__(self) -> str:
        """Return R `print.rcc` text without side effects."""
        return format_rcc(self)

    def print(self):
        """Print and return R `print.rcc` text."""
        return print_rcc(self)

    def summary(self, cutoff=None, digits=4, what=None):
        """Return R `summary.rcc` text data without printing it."""
        return summary_rcc(self, cutoff=cutoff, digits=digits, what=what)

    def plot(self, type="barplot", **kwargs):
        """Plot canonical correlations, analogous to R `plot.rcc`."""
        return plot_rcc(self, type=type, **kwargs)

    def plot_indiv(self, **kwargs):
        """Sample plot analogous to R `plotIndiv.rcc`."""
        return plot_indiv_rcc(self, **kwargs)

    def plotIndiv(self, **kwargs):
        return self.plot_indiv(**kwargs)

    def plot_var(self, **kwargs):
        """Variable plot analogous to R `plotVar.rcc`."""
        return plot_var_rcc(self, **kwargs)

    def plotVar(self, **kwargs):
        return self.plot_var(**kwargs)

    def loadings_rcc(self, block="X", comp=1, ndisplay=None):
        """Return loadings ordered by decreasing absolute value, as R does."""
        return loadings_rcc(self, block=block, comp=comp, ndisplay=ndisplay)

    def variable_coordinates(self, comp=(1, 2)):
        """Return R `plotVar.rcc` coordinates without plotting."""
        return var_coordinates_rcc(self, comp=comp)

    def individual_coordinates(self, comp=(1, 2), rep_space="multi"):
        """Return R `plotIndiv.rcc` coordinates without plotting."""
        return indiv_coordinates_rcc(self, comp=comp, rep_space=rep_space)

    def cim_matrix(self, comp=None, mapping="XY", cutoff=0.0):
        """Return R `cim.rcc` matrix without plotting."""
        return cim_rcc_matrix(self, comp=comp, mapping=mapping, cutoff=cutoff)

    def plot_loadings(self, **kwargs):
        """Draw ordered loading bars, analogous to R `plotLoadings.rcc`."""
        return plot_loadings_rcc(self, **kwargs)

    def plotLoadings(self, **kwargs):
        return self.plot_loadings(**kwargs)

    def network(self, **kwargs):
        """Draw the network of the variables, analogous to R `network`."""
        from pythomics.visualizations.network import network

        return network(self, **kwargs)

    def plot_arrow(self, **kwargs):
        """Draw the arrows between the blocks, analogous to R `plotArrow`."""
        from pythomics.visualizations.plot_arrow import plot_arrow

        return plot_arrow(self, **kwargs)

    def cim(self, **kwargs):
        """Clustered image map analogous to R `cim.rcc`."""
        return cim_rcc(self, **kwargs)


def _check_matrix(M, name, allow_nan=True):
    """Validate a 2D numeric matrix and return it as a float NumPy array.

    Parameters
    ----------
    M : array-like
        Matrix to validate; pandas DataFrames are accepted.
    name : str
        Name used in error messages.
    allow_nan : bool, default=True
        Whether NaN values are allowed (ridge only). Infinite values are
        always rejected, as in R.

    Returns
    -------
    numpy.ndarray
        Validated 2D float array.
    """
    if isinstance(M, (pd.DataFrame, pd.Series)):
        M = M.to_numpy()
    try:
        M = np.asarray(M, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a numeric matrix.") from None
    if M.ndim != 2:
        raise ValueError(f"'{name}' does not match expected shape (n_samples, n_features).")
    if np.any(np.isinf(M)):
        raise ValueError(f"infinite values in '{name}'.")
    if not allow_nan and np.any(np.isnan(M)):
        raise ValueError(
            f"missing values in '{name}' matrix. "
            "NAs not allowed if method = 'shrinkage'."
        )
    return M


def _extract_names(data, prefix, n_samples):
    """Return "(values, column_names, sample_names)" following R rules.

    R "rcc" takes column names from the matrix and sample names from X (or
    Y when X has none), defaulting to 1..n and the prefixed variable names.
    """
    if isinstance(data, pd.DataFrame):
        values = data.to_numpy(dtype=float)
        col_names = [str(c) for c in data.columns]
        sample_names = [str(i) for i in data.index]
    else:
        values = np.asarray(data, dtype=float)
        col_names = [f"{prefix}{i + 1}" for i in range(values.shape[1])]
        sample_names = list(range(n_samples))
    return values, col_names, sample_names


def rcc(X, Y, ncomp=2, method="ridge", lambda1=0.0, lambda2=0.0):
    """Perform regularized canonical correlation analysis.

    Python equivalent of "mixOmics::rcc" (R file "R/rcc.R"). Differences
    from R:

    * "verbose.call" is not supported; the call is not stored.
    * "cor" remains a NumPy array for backwards compatibility; the R-style
      names "1..k" are available through "result.cor_named".
    * Sample names from pandas indices are strings, while R defaults to
      integer sample names "1..n" when neither input has row names.
    * NumPy's LAPACK may choose opposite singular-vector signs than R's
      "svd". Correlations/loadings are equivalent, but the sign of an
      individual variate can differ; this affects CV scores in "tune_rcc"
      for near-singular cases.

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame, shape (n_samples, p/q)
        Input blocks with the same number of rows. NaN values are allowed for
        "method="ridge"" and handled pairwise.
    ncomp : int, default=2
        Number of components; rounded and clipped to "min(p, q)" as in R.
    method : {"ridge", "shrinkage"}, default="ridge"
        Regularization method.
    lambda1, lambda2 : float, default=0.0
        Non-negative ridge penalties (ignored/estimated for shrinkage).

    Returns
    -------
    RCCResult
        Canonical correlations, loadings, variates and explained variances.
    """
    if method not in ("ridge", "shrinkage"):
        raise ValueError("Method needs to be 'ridge' or 'shrinkage'.")

    X_df = X if isinstance(X, pd.DataFrame) else None
    Y_df = Y if isinstance(Y, pd.DataFrame) else None

    X = _check_matrix(X, "X", allow_nan=(method == "ridge"))
    Y = _check_matrix(Y, "Y", allow_nan=(method == "ridge"))

    n, p = X.shape
    n2, q = Y.shape
    if n != n2:
        raise ValueError("X and Y need to have same number of rows.")

    x_values, x_names, x_sample_names = _extract_names(X_df if X_df is not None else X, "X", n)
    y_values, y_names, y_sample_names = _extract_names(Y_df if Y_df is not None else Y, "Y", n)
    sample_names = x_sample_names if X_df is not None else y_sample_names

    if ncomp is None or not np.isfinite(ncomp) or ncomp < 1:
        raise ValueError("Invalid value for 'ncomp'.")
    ncomp = int(round(ncomp))
    if ncomp > min(p, q):
        raise ValueError(f"'ncomp' must be between 1 and {min(p, q)}.")

    for name, value in (("lambda1", lambda1), ("lambda2", lambda2)):
        if value is None or not np.isfinite(value):
            raise ValueError(f"Invalid value for '{name}'.")
        if value < 0:
            raise ValueError(f"'{name}' must be a non-negative value.")

    logger.info(
        f"Running rcc | method: {method} | ncomp: {ncomp} | X: {n}x{p} | Y: {n}x{q}"
    )

    if method == "ridge":
        logger.debug(
            f"Ridge covariance estimation (lambda1={lambda1}, lambda2={lambda2})"
        )
        Cxx = cov_pairwise(X) + lambda1 * np.eye(p)
        Cyy = cov_pairwise(Y) + lambda2 * np.eye(q)
        Cxy = cov_pairwise(X, Y)
    else:
        Cxx, lambda_x, sc_x, xs = cov_shrink(X, n, p)
        Cyy, lambda_y, sc_y, ys = cov_shrink(Y, n, q)

        corr_xy_emp = (xs.T @ ys) / (n - 1)
        Cxy = (
            np.sqrt((1 - lambda_x) * (1 - lambda_y))
            * np.outer(sc_x, sc_y)
            * corr_xy_emp
        )

        lambda1, lambda2 = lambda_x, lambda_y
        logger.info(
            f"Shrinkage-estimated lambdas: lambda1={lambda1:.4f}, lambda2={lambda2:.4f}"
        )

    if np.any(np.isnan(Cxx)) or np.any(np.isnan(Cyy)):
        logger.warning(
            "NaN values detected in covariance matrices (insufficient pairwise "
            "observations); Cholesky may fail."
        )

    # R chol() is upper triangular, NumPy cholesky() is lower triangular.
    Lx = np.linalg.cholesky(Cxx)
    Ly = np.linalg.cholesky(Cyy)
    Lx_inv = np.linalg.inv(Lx)
    Ly_inv = np.linalg.inv(Ly)

    mat = Lx_inv @ Cxy @ Ly_inv.T

    if p >= q:
        U, cor, Vt = np.linalg.svd(mat, full_matrices=False)
        u = U[:, :ncomp]
        v = Vt.T[:, :ncomp]
        xcoef = Lx_inv.T @ u
        ycoef = Ly_inv.T @ v
    else:
        U2, cor, Vt2 = np.linalg.svd(mat.T, full_matrices=False)
        v2 = Vt2.T[:, :ncomp]
        u2 = U2[:, :ncomp]
        xcoef = Lx_inv.T @ v2
        ycoef = Ly_inv.T @ u2

    logger.info(f"Canonical correlations: {np.round(cor[:ncomp], 4)}")

    # R centers with scale(..., center=TRUE), then sets NAs to zero.
    Xc = X - np.nanmean(X, axis=0)
    Yc = Y - np.nanmean(Y, axis=0)
    Xc = np.where(np.isnan(Xc), 0.0, Xc)
    Yc = np.where(np.isnan(Yc), 0.0, Yc)

    variates_x = Xc @ xcoef
    variates_y = Yc @ ycoef

    # R passes result$X / result$Y (the original, uncentered data).
    prop_expl_var_x = explained_variance(X, variates_x, ncomp)
    prop_expl_var_y = explained_variance(Y, variates_y, ncomp)

    logger.debug(
        f"Proportion of explained variance | X: {np.round(prop_expl_var_x, 4)} "
        f"| Y: {np.round(prop_expl_var_y, 4)}"
    )
    logger.info("rcc completed.")

    result = RCCResult(
        cor=cor,
        xcoef=xcoef,
        ycoef=ycoef,
        variates_x=variates_x,
        variates_y=variates_y,
        lambda1=lambda1,
        lambda2=lambda2,
        ncomp=ncomp,
        method=method,
        x_names=x_names,
        y_names=y_names,
        prop_expl_var_x=prop_expl_var_x,
        prop_expl_var_y=prop_expl_var_y,
        X=x_values,
        Y=y_values,
        sample_names=sample_names,
        cor_named=pd.Series(
            cor, index=[str(i + 1) for i in range(len(cor))], name="cor"
        ),
        call={
            "ncomp": ncomp,
            "method": method,
            "lambda1": float(lambda1),
            "lambda2": float(lambda2),
        },
    )
    return result
