# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Cross-validation tuning of RCC regularization parameters.

Python port of "mixOmics::tune.rcc" (R file "R/tune.rcc.R") and its
"Mfold" helper.
"""

import logging
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pythomics.models.rcc import rcc

logger = logging.getLogger(__name__)


@dataclass
class TuneRCCResult:
    """Result of :func:`tune_rcc`, mirroring the R "tune.rcc" object.

    "mat[i, j]" is the CV score for "(grid1[i], grid2[j])", matching R's
    "matrix(cv.score, nrow=length(grid1))" column-major fill.
    """

    opt_lambda1: float
    opt_lambda2: float
    opt_score: float
    grid1: np.ndarray
    grid2: np.ndarray
    mat: np.ndarray
    call: dict

    def print(self):
        lines = [
            "Call:",
            f"tune_rcc(validation={self.call.get('validation')!r}, n_jobs={self.call.get('n_jobs')})",
            "",
            f"Optimal lambda1: {self.opt_lambda1}",
            f"Optimal lambda2: {self.opt_lambda2}",
            f"Optimal CV score: {self.opt_score}",
        ]
        text = "\n".join(lines)
        print(text)
        return text

    def summary(self):
        return {
            "opt_lambda1": float(self.opt_lambda1),
            "opt_lambda2": float(self.opt_lambda2),
            "opt_score": float(self.opt_score),
            "grid1": np.asarray(self.grid1),
            "grid2": np.asarray(self.grid2),
            "mat": np.asarray(self.mat),
            "call": dict(self.call),
        }


def _validate_matrix(M, name):
    """Validate a 2D numeric matrix; accepts pandas DataFrames."""
    if isinstance(M, (pd.DataFrame, pd.Series)):
        M = M.to_numpy()
    try:
        M = np.asarray(M, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("'X' and/or 'Y' must be a numeric matrix.") from None
    if M.ndim != 2:
        raise ValueError("'X' and/or 'Y' must be a numeric matrix.")
    return M


def _match_arg(value, choices, name):
    """Mimic R's "match.arg" with unambiguous prefixes."""
    matches = [c for c in choices if c.startswith(value)]
    if len(matches) != 1:
        raise ValueError(
            f"ARGUMENTS must be one of {{{', '.join(repr(c) for c in choices)}}}."
        )
    return matches[0]


def _mfold(X, Y, lambda1, lambda2, folds, normalize_sign=False):
    """Compute one CV score for a pair of penalties.

    Python equivalent of R's internal "Mfold", including the R quirk of
    permanently replacing NaN values in the omitted rows by zero on a local
    copy of the blocks (later folds therefore train on the imputed rows).

    The omitted block is projected **without subtracting the training means**,
    exactly as R does ("X[omit, ] %*% loadings" on the raw block). Missing
    scores are handled with pairwise-complete Pearson correlation, as R's
    "cor(..., use='pairwise')".

    With "normalize_sign=True" the singular-vector sign of every fold is made
    deterministic (the largest-|xcoef| component is positive). R's default
    keeps LAPACK's signs, so this option intentionally changes CV scores when
    a fold's sign differs from R's; it is off by default for fidelity.
    """
    X_work = np.array(X, dtype=float, copy=True)
    Y_work = np.array(Y, dtype=float, copy=True)
    xscore = []
    yscore = []
    M = len(folds)
    for m in range(M):
        omit = np.asarray(folds[m], dtype=int)
        keep = np.setdiff1d(np.arange(X.shape[0]), omit)
        result = rcc(
            X_work[keep],
            Y_work[keep],
            ncomp=1,
            lambda1=lambda1,
            lambda2=lambda2,
            method="ridge",
        )
        xcoef = result.xcoef[:, 0].copy()
        ycoef = result.ycoef[:, 0].copy()
        if normalize_sign:
            j = int(np.argmax(np.abs(xcoef)))
            if xcoef[j] < 0:
                xcoef, ycoef = -xcoef, -ycoef

        X_work[omit] = np.where(np.isnan(X_work[omit]), 0.0, X_work[omit])
        Y_work[omit] = np.where(np.isnan(Y_work[omit]), 0.0, Y_work[omit])
        xscore.append(X_work[omit] @ xcoef)
        yscore.append(Y_work[omit] @ ycoef)

    xscore = np.concatenate(xscore)
    yscore = np.concatenate(yscore)
    mask = np.isfinite(xscore) & np.isfinite(yscore)
    if mask.sum() < 2 or np.std(xscore[mask]) == 0 or np.std(yscore[mask]) == 0:
        return np.nan
    return float(np.corrcoef(xscore[mask], yscore[mask])[0, 1])


def _make_folds(validation, folds, n, seed, folds_list=None):
    """Build the list of omitted indices once, before parallelization."""
    if validation == "loo":
        if folds_list is not None:
            raise ValueError("'folds_list' is only valid with validation='Mfold'.")
        return [np.array([i]) for i in range(n)]

    if folds_list is not None:
        if len(folds_list) == 0:
            raise ValueError("'folds_list' must contain at least one fold.")
        out = []
        seen = set()
        for fold in folds_list:
            indices = np.asarray(fold)
            if indices.ndim != 1 or indices.size == 0:
                raise ValueError("Every element of 'folds_list' must be a 1D index array.")
            if not np.issubdtype(indices.dtype, np.integer):
                if not np.all(np.isfinite(indices)) or not np.all(indices == np.round(indices)):
                    raise ValueError("'folds_list' indices must be integers (0-based).")
                indices = indices.astype(int)
            indices = indices.astype(int, copy=False)
            if np.any(indices < 0) or np.any(indices >= n):
                raise ValueError("'folds_list' indices must be in [0, n_obs).")
            current = set(indices.tolist())
            if len(current) != len(indices) or seen & current:
                raise ValueError("'folds_list' folds must be disjoint and have no duplicates.")
            seen.update(current)
            out.append(indices)
        return out

    M = len(folds) if isinstance(folds, (list, tuple, np.ndarray)) else folds
    if M is None or not np.isscalar(M) or not np.isfinite(M) or M < 2 or M > n:
        raise ValueError("Invalid number of folds.")
    M = int(round(M))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    # R: split(sample(1:nr), rep(1:M, length=nr)) -> perm[i::M] (interleaved).
    return [perm[i::M] for i in range(M)]


def tune_rcc(
    X,
    Y,
    grid1=None,
    grid2=None,
    validation="loo",
    folds=10,
    folds_list=None,
    normalize_sign=False,
    n_jobs=1,
    seed=None,
):
    """Tune RCC ridge penalties by leave-one-out or M-fold cross-validation.

    Python equivalent of "mixOmics::tune.rcc" (R file "R/tune.rcc.R").
    Differences from R:

    * "joblib" replaces "BiocParallel"; folds are generated once with
      "numpy.random.default_rng(seed)" and distributed as "perm[i::M]", the
      same interleaving as R's "split(sample(1:nr), rep(1:M, length=nr))".
      The RNG streams still differ, so the same seed does not give the same
      permutation; pass "folds_list" to compare against R exactly (loo is
      deterministic).
    * Ties in the optimum choose the first cell in "expand.grid" order
      (grid1 varying fastest); R would return a vector of tied optima. NaNs
      are ignored by "nanargmax" while R's "max()" propagates NA.
    * The omitted block is projected without training-means centering, and
      NaNs in omitted rows are permanently set to zero on a local copy, as
      in R (see :func:'_mfold').

    Parameters
    ----------
    X, Y : array-like or pandas.DataFrame, shape (n_samples, p/q)
        Numeric input blocks with the same number of rows.
    grid1, grid2 : array-like, optional
        Penalty grids; default to "np.linspace(0.001, 1, 5)".
    validation : {"loo", "Mfold"}, default="loo"
        Cross-validation scheme; unique prefixes are accepted ("match.arg").
    folds : int, default=10
        Number of folds for Mfold (ignored for loo). A sequence is accepted
        only for backwards compatibility and only its length is used.
    folds_list : sequence of 0-based index arrays, optional
        Explicit Mfold partitions; they take priority over "folds" and over
        the RNG. Folds must be disjoint and indices must lie in "[0, n_obs)".
    normalize_sign : bool, default=False
        Make each fold's singular-vector sign deterministic (largest
        "|xcoef|" component positive). Off by default to keep R's LAPACK
        signs and therefore R's CV scores.
    n_jobs : int, default=1
        Number of parallel jobs; "-1" uses all CPUs.
    seed : int or None, default=None
        Seed for Mfold generation with "np.random.default_rng".

    Returns
    -------
    TuneRCCResult
        Optimal penalties/score, grids, the "len(grid1) x len(grid2)" score
        matrix and a dict with the parameters used.
    """
    X = _validate_matrix(X, "X")
    Y = _validate_matrix(Y, "Y")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("unequal number of rows in 'X' and 'Y'.")

    validation = _match_arg(validation, ("loo", "Mfold"), "validation")
    grid1 = np.linspace(0.001, 1, 5) if grid1 is None else np.asarray(grid1, dtype=float)
    grid2 = np.linspace(0.001, 1, 5) if grid2 is None else np.asarray(grid2, dtype=float)
    grid1 = np.atleast_1d(grid1).ravel()
    grid2 = np.atleast_1d(grid2).ravel()

    n = X.shape[0]
    used_folds = _make_folds(validation, folds, n, seed, folds_list)

    def _score(l1, l2):
        return _mfold(X, Y, l1, l2, used_folds, normalize_sign)

    # expand.grid: grid1 varies fastest; matrix(cv.score, nrow=G1) fills by column.
    pairs = [(g1, g2) for g2 in grid2 for g1 in grid1]
    scores = Parallel(n_jobs=n_jobs)(
        delayed(_score)(l1, l2) for l1, l2 in pairs
    )
    scores = np.asarray(scores, dtype=float)
    mat = scores.reshape((len(grid1), len(grid2)), order="F")

    # mat is already indexed [i, j] = (grid1[i], grid2[j]); a C-order flat
    # argmax therefore gives the first maximum in expand.grid order.
    try:
        flat_opt = int(np.nanargmax(mat))
    except ValueError as exc:
        raise ValueError("All CV scores are NaN; cannot determine the optimum.") from exc
    opt_i, opt_j = np.unravel_index(flat_opt, mat.shape)
    result = TuneRCCResult(
        opt_lambda1=float(grid1[opt_i]),
        opt_lambda2=float(grid2[opt_j]),
        opt_score=float(mat[opt_i, opt_j]),
        grid1=grid1,
        grid2=grid2,
        mat=mat,
        call={
            "validation": validation,
            "folds": folds if validation == "Mfold" and folds_list is None else None,
            "folds_list": folds_list is not None,
            "normalize_sign": normalize_sign,
            "n_jobs": n_jobs,
            "seed": seed,
            "n_obs": n,
        },
    )
    logger.info(
        "tune_rcc completed | validation: %s | opt lambda1: %.6g | opt lambda2: %.6g "
        "| opt score: %.6g",
        validation,
        result.opt_lambda1,
        result.opt_lambda2,
        result.opt_score,
    )
    return result


def tune(X, Y, method="rcc", **kwargs):
    """Dispatch to a tuning routine, mirroring R's generic "tune".

    Only "method="rcc"" is implemented; other mixOmics methods (pls, spls,
    pca, block.pls, ...) are not available yet. For "rcc" this returns the
    same :class:'TuneRCCResult' as :func:'tune_rcc'.
    """
    if method != "rcc":
        raise NotImplementedError(
            f"tune(method={method!r}) is not implemented; only 'rcc' is available."
        )
    return tune_rcc(X, Y, **kwargs)
