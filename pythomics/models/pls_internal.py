# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Input validation and low-level fitting shared by the PLS models."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pythomics.models.mint_internal import internal_mint_block
from pythomics.models.pls_utilities import (
    ClassIndicator,
    logratio_transfo,
    near_zero_var,
    unmap,
)

logger = logging.getLogger(__name__)

_MODES = ("canonical", "invariant", "classic", "regression")


@dataclass
class PLSCheck:
    """Validated PLS inputs, analogous to ``Check.entry.pls``."""

    X: np.ndarray
    Y: np.ndarray
    input_X: np.ndarray
    x_names: list
    y_names: list
    sample_names: list
    ncomp: int
    mode: str
    keep_x: list
    keep_y: list
    nzv: object | None
    logratio: str
    scale: bool
    da: bool
    tol: float = 1e-6
    max_iter: int = 100
    classes: np.ndarray | pd.Categorical | None = None
    ind_mat: ClassIndicator | None = None


def _matrix_parts(data, name):
    if isinstance(data, pd.DataFrame):
        values = data.to_numpy(dtype=float)
        columns = list(data.columns)
        index = list(data.index)
    else:
        values = np.asarray(data, dtype=float)
        columns = None
        index = None
    if values.ndim != 2:
        raise ValueError(f"'{name}' must be a numeric matrix.")
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"'{name}' must be a numeric matrix.")
    return values, columns, index


def _classes_from_y(Y):
    categorical = None
    if isinstance(Y, pd.Series):
        values = Y.to_numpy()
        if isinstance(Y.dtype, pd.CategoricalDtype):
            categorical = Y.cat
    elif isinstance(Y, pd.Categorical):
        values = Y.to_numpy()
        categorical = Y
    else:
        values = np.asarray(Y)
    if values.ndim != 1:
        raise ValueError("'Y' should be a factor or a class vector.")
    if pd.isna(values).any():
        raise ValueError(
            "Unmapped Y contains samples with no associated class. "
            "May be caused by NAs in input Y vector"
        )
    if np.unique(values).size < 2:
        raise ValueError("'Y' should be a factor with more than one level")
    if categorical is not None:
        return pd.Categorical(
            values,
            categories=categorical.categories,
            ordered=categorical.ordered,
        )
    return values


def _default_names(prefix, n):
    if prefix == "Y" and n == 1:
        return ["Y"]
    return [f"{prefix}{i + 1}" for i in range(n)]


def _expand_keep(values, ncomp, limit, name):
    if values is None:
        return [int(limit)] * ncomp
    if np.isscalar(values):
        values = [values]
    values = [int(value) for value in values]
    if len(values) < ncomp:
        values = values + [int(limit)] * (ncomp - len(values))
    elif len(values) > ncomp:
        logger.warning(
            "%s is of length %d while ncomp is %d; trimming it to ncomp.",
            name,
            len(values),
            ncomp,
        )
        values = values[:ncomp]
    if any(value < 0 for value in values):
        raise ValueError(f"each component of '{name}' must be non negative ")
    if any(value > limit for value in values):
        raise ValueError(
            f"each component of '{name}' must be no greater than {limit}."
        )
    return values


def check_entry_pls(
    X,
    Y,
    ncomp=2,
    keep_x=None,
    keep_y=None,
    mode="regression",
    scale=True,
    near_zero_var_flag=False,
    max_iter=100,
    tol=1e-6,
    logratio="none",
    da=False,
):
    """Validate and format inputs for a PLS or PLS-DA model."""
    if mode not in _MODES:
        raise ValueError(
            "Choose one of the four following modes: canonical, invariant, "
            "classic or regression"
        )
    if logratio not in ("none", "CLR"):
        raise ValueError(
            "Choose one of the two following logratio transformation: none or CLR"
        )
    if not isinstance(scale, (bool, np.bool_)):
        raise ValueError("'scale' must be either TRUE or FALSE")
    if not isinstance(near_zero_var_flag, (bool, np.bool_)):
        raise ValueError("'near.zero.var' must be either TRUE or FALSE")
    if not isinstance(tol, (int, float, np.integer, np.floating)) or tol <= 0:
        raise ValueError("tol must be non negative")
    if (
        not isinstance(max_iter, (int, float, np.integer, np.floating))
        or max_iter <= 0
    ):
        raise ValueError("max.iter must be non negative")

    classes = _classes_from_y(Y) if da else None
    if da:
        ind_mat = unmap(classes)
        Y_values = np.asarray(ind_mat, dtype=float)
        Y_columns = [str(level) for level in ind_mat.levels]
        Y_index = ind_mat.sample_names
    else:
        Y_values, Y_columns, Y_index = _matrix_parts(Y, "Y")
        Y_columns = Y_columns or _default_names("Y", Y_values.shape[1])

    X_values, X_columns, X_index = _matrix_parts(X, "X")
    X_columns = X_columns or _default_names("X", X_values.shape[1])

    n_samples, n_features = X_values.shape
    n_targets = Y_values.shape[1]
    if n_samples != Y_values.shape[0]:
        raise ValueError("Unequal number of rows in 'X' and 'Y'.")

    if (
        ncomp is None
        or not isinstance(ncomp, (int, float, np.integer, np.floating))
        or ncomp <= 0
    ):
        raise ValueError("invalid number of variates, 'ncomp'.")
    if mode == "canonical" and ncomp > n_targets:
        raise ValueError(
            f"For `canonical mode', 'ncomp' needs to be lower than ncol(Y)= "
            f"{n_targets}"
        )
    ncomp = int(round(ncomp))
    if ncomp > n_features:
        logger.warning(
            "Reset maximum number of variates 'ncomp' to ncol(X) = %d.",
            n_features,
        )
        ncomp = n_features

    if X_index is None:
        if Y_index is not None:
            X_index = Y_index
        else:
            X_index = list(range(1, n_samples + 1))
    if Y_index is None:
        Y_index = X_index

    if len(set(X_index)) != n_samples:
        raise ValueError("samples should have a unique identifier/rowname")
    if len(set(X_columns)) != n_features:
        raise ValueError("Unique indentifier is needed for the columns of X")
    if len(set(Y_columns)) != n_targets:
        raise ValueError("Unique indentifier is needed for the columns of Y")

    keep_x = _expand_keep(keep_x, ncomp, n_features, "keepX")
    keep_y = _expand_keep(keep_y, ncomp, n_targets, "keepY")

    nzv_result = None
    if near_zero_var_flag:
        nzv_result = near_zero_var(X_values)
        positions = nzv_result.position
        if positions.size:
            logger.warning(
                "Zero- or near-zero variance predictors. Reset predictors "
                "matrix to not near-zero variance predictors. See nzv for "
                "problematic predictors."
            )
            keep_mask = np.ones(n_features, dtype=bool)
            keep_mask[positions] = False
            X_values = X_values[:, keep_mask]
            X_columns = [name for name, keep in zip(X_columns, keep_mask) if keep]
            if X_values.shape[1] == 0:
                raise ValueError("No more variables in X")
            keep_x = [min(value, X_values.shape[1]) for value in keep_x]
    input_X = X_values.copy()

    return PLSCheck(
        X=X_values,
        Y=Y_values,
        input_X=input_X,
        x_names=X_columns,
        y_names=Y_columns,
        sample_names=X_index,
        ncomp=ncomp,
        mode=mode,
        keep_x=keep_x,
        keep_y=keep_y,
        nzv=nzv_result,
        logratio=logratio,
        scale=bool(scale),
        da=da,
        tol=float(tol),
        max_iter=int(max_iter),
        classes=classes,
        ind_mat=ind_mat if da else None,
    )


def fit_pls(check, all_outputs=True):
    """Fit the two-block PLS engine on validated inputs."""
    X = logratio_transfo(check.X, logratio=check.logratio)
    Y = np.asarray(check.Y, dtype=float)
    ncomp = check.ncomp

    if ncomp > min(X.shape[1], X.shape[0]):
        raise ValueError(f"'ncomp' should be smaller than {min(X.shape[1], X.shape[0])}")

    keep_a = [
        [check.keep_x[comp], check.keep_y[comp]] for comp in range(ncomp)
    ]
    result = internal_mint_block(
        [X, Y],
        indY=1,
        design=np.array([[0.0, 1.0], [1.0, 0.0]]),
        ncomp=[ncomp, ncomp],
        mode=check.mode,
        scale=check.scale,
        scheme="horst",
        init="svd",
        tol=check.tol,
        max_iter=check.max_iter,
        study=np.ones(X.shape[0], dtype=int),
        keepA=keep_a,
        all_outputs=all_outputs,
        normalize_svd_sign=False,
        handle_missing=True,
    )
    return X, Y, result
