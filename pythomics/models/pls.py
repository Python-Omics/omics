# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Partial Least Squares models.

Python port of the PLS family in mixOmics: ``pls``, ``spls``, ``plsda`` and
``splsda``.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pythomics.models.pls_internal import check_entry_pls, fit_pls
from pythomics.models.pls_methods import (
    format_pls,
    predict_pls,
    print_pls,
    select_var,
    summary_pls,
    vip,
)
from pythomics.models.pls_utilities import ClassIndicator

logger = logging.getLogger(__name__)


@dataclass
class PLSResult:
    """Result of a PLS-family fit, analogous to a mixOmics PLS object."""

    X: np.ndarray
    Y: Any
    ncomp: int
    mode: str
    variates: dict
    loadings: dict
    loadings_star: dict | None
    names: dict
    tol: float
    iter: np.ndarray
    max_iter: int
    nzv: Any
    scale: bool
    logratio: str
    prop_expl_var: dict | None
    input_X: np.ndarray
    input_Y: np.ndarray
    mat_c: np.ndarray | None
    keep_x: list
    keep_y: list
    ind_mat: Any = None
    classes: Any = None
    AVE: dict | None = None
    call: dict = field(default_factory=dict)

    @property
    def loadings_stars(self):
        """Alias used by some mixOmics versions."""
        return self.loadings_star

    @property
    def is_da(self):
        """Whether the model is a discriminant analysis."""
        return self.classes is not None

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

    def __repr__(self):
        kind = "plsda" if self.is_da else "pls"
        return (
            f"PLSResult(kind={kind!r}, ncomp={self.ncomp}, "
            f"mode={self.mode!r}, n_samples={self.X.shape[0]})"
        )

    def __str__(self):
        return format_pls(self)

    def print(self):
        """Print and return the R-like PLS reporting text."""
        return print_pls(self)

    def summary(self, what=("all", "communalities", "redundancy", "VIP"),
                digits=4, keep_var=False):
        """Return R `summary.mixo_pls` values without printing them."""
        return summary_pls(
            self, what=what, digits=digits, keep_var=keep_var
        )

    def predict(self, newdata, dist="all", newdata_scale=None):
        """Predict responses and class labels, analogous to R ``predict``."""
        return predict_pls(
            self, newdata, dist=dist, newdata_scale=newdata_scale
        )

    def select_var(self, comp=1, block=None):
        """Return variables selected on ``comp``, analogous to ``selectVar``."""
        return select_var(self, comp=comp, block=block)

    def selectVar(self, comp=1, block=None):
        return self.select_var(comp=comp, block=block)

    def vip(self):
        """Return the Variable Importance in the Projection table."""
        return vip(self)

    def perf(self, **kwargs):
        """Assess the cross-validated performance of the model.

        Parameters
        ----------
        **kwargs : dict
            Arguments of :func:`pythomics.tools.perf.perf_pls` for a
            regression model, or of
            :func:`pythomics.tools.perf.perf_plsda` for a discriminant one.

        Returns
        -------
        PerfPLSResult or PerfPLSDAResult
            The performance measures of the model.
        """
        from pythomics.tools.perf import perf_pls, perf_plsda

        if self.is_da:
            return perf_plsda(self, **kwargs)
        return perf_pls(self, **kwargs)

    def auroc(self, newdata=None, outcome_test=None, **kwargs):
        """Compute the one-versus-rest AUC and ROC curves of a DA model.

        Parameters
        ----------
        newdata : array-like, optional
            Predictors of the evaluation set; the training data are used by
            default.
        outcome_test : array-like, optional
            True class of every evaluated sample.
        **kwargs : dict
            Arguments of :func:`pythomics.tools.metrics.auroc`.

        Returns
        -------
        AUROCResult
            The ROC curve and AUC of every component.
        """
        from pythomics.tools.metrics import auroc

        if not self.is_da:
            raise ValueError(
                "'auroc' is only available for the discriminant PLS models."
            )
        if newdata is None:
            newdata = self.input_X
        if outcome_test is None:
            outcome_test = np.asarray(self.classes, dtype=object)
        scores = self.predict(newdata, dist="max.dist")["predict"]
        return auroc(scores, outcome_test, **kwargs)


def _fit(
    X,
    Y,
    *,
    ncomp,
    scale,
    mode,
    tol,
    max_iter,
    near_zero_var,
    logratio,
    all_outputs,
    keep_x=None,
    keep_y=None,
    da=False,
    call=None,
):
    check = check_entry_pls(
        X,
        Y,
        ncomp=ncomp,
        keep_x=keep_x,
        keep_y=keep_y,
        mode=mode,
        scale=scale,
        near_zero_var_flag=near_zero_var,
        max_iter=max_iter,
        tol=tol,
        logratio=logratio,
        da=da,
    )
    _, _, result = fit_pls(check, all_outputs=all_outputs)
    X_processed = result.A[0]
    Y_processed = result.A[1]

    prop_expl_var = None
    if result.prop_expl_var is not None:
        prop_expl_var = {
            "X": result.prop_expl_var[0],
            "Y": result.prop_expl_var[1],
        }

    loadings_star = None
    if result.loadings_star is not None:
        loadings_star = {
            "X": result.loadings_star[0],
            "Y": result.loadings_star[1],
        }

    if check.da:
        Y_out = check.classes
        ind_out = ClassIndicator(
            Y_processed,
            levels=check.ind_mat.levels,
            sample_names=check.sample_names,
        )
    else:
        Y_out = Y_processed
        ind_out = None

    return PLSResult(
        X=X_processed,
        Y=Y_out,
        ncomp=check.ncomp,
        mode=check.mode,
        variates={"X": result.variates[0], "Y": result.variates[1]},
        loadings={"X": result.loadings[0], "Y": result.loadings[1]},
        loadings_star=loadings_star,
        names={
            "sample": check.sample_names,
            "colnames": {"X": check.x_names, "Y": check.y_names},
            "blocks": ["X", "Y"],
        },
        tol=check.tol,
        iter=np.asarray(result.iter, dtype=int),
        max_iter=check.max_iter,
        nzv=None if check.nzv is None else check.nzv.position,
        scale=check.scale,
        logratio=check.logratio,
        prop_expl_var=prop_expl_var,
        input_X=check.input_X,
        input_Y=(
            np.asarray(check.ind_mat, dtype=float)
            if check.da
            else np.asarray(check.Y, dtype=float)
        ),
        mat_c=result.mat_c,
        keep_x=check.keep_x,
        keep_y=check.keep_y,
        ind_mat=ind_out,
        classes=check.classes,
        AVE=result.AVE,
        call=call or {},
    )


def pls(
    X,
    Y,
    ncomp=2,
    scale=True,
    mode="regression",
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    logratio="none",
    all_outputs=True,
    verbose_call=False,
):
    """Fit a partial least squares model (two blocks)."""
    call = {
        "ncomp": ncomp,
        "scale": scale,
        "mode": mode,
        "tol": tol,
        "max_iter": max_iter,
        "near_zero_var": near_zero_var,
        "logratio": logratio,
        "all_outputs": all_outputs,
        "verbose_call": verbose_call,
    }
    return _fit(
        X,
        Y,
        ncomp=ncomp,
        scale=scale,
        mode=mode,
        tol=tol,
        max_iter=max_iter,
        near_zero_var=near_zero_var,
        logratio=logratio,
        all_outputs=all_outputs,
        call=call,
    )


def spls(
    X,
    Y,
    ncomp=2,
    keep_x=None,
    keep_y=None,
    scale=True,
    mode="regression",
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    logratio="none",
    all_outputs=True,
):
    """Fit a sparse partial least squares model (two blocks)."""
    call = {
        "ncomp": ncomp,
        "keep_x": keep_x,
        "keep_y": keep_y,
        "scale": scale,
        "mode": mode,
        "tol": tol,
        "max_iter": max_iter,
        "near_zero_var": near_zero_var,
        "logratio": logratio,
        "all_outputs": all_outputs,
    }
    return _fit(
        X,
        Y,
        ncomp=ncomp,
        scale=scale,
        mode=mode,
        tol=tol,
        max_iter=max_iter,
        near_zero_var=near_zero_var,
        logratio=logratio,
        all_outputs=all_outputs,
        keep_x=keep_x,
        keep_y=keep_y,
        call=call,
    )


def plsda(
    X,
    Y,
    ncomp=2,
    scale=True,
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    logratio="none",
    all_outputs=True,
):
    """Fit a PLS discriminant analysis model."""
    call = {
        "ncomp": ncomp,
        "scale": scale,
        "tol": tol,
        "max_iter": max_iter,
        "near_zero_var": near_zero_var,
        "logratio": logratio,
        "all_outputs": all_outputs,
    }
    return _fit(
        X,
        Y,
        ncomp=ncomp,
        scale=scale,
        mode="regression",
        tol=tol,
        max_iter=max_iter,
        near_zero_var=near_zero_var,
        logratio=logratio,
        all_outputs=all_outputs,
        da=True,
        call=call,
    )


def splsda(
    X,
    Y,
    ncomp=2,
    keep_x=None,
    scale=True,
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    logratio="none",
    all_outputs=True,
):
    """Fit a sparse PLS discriminant analysis model."""
    call = {
        "ncomp": ncomp,
        "keep_x": keep_x,
        "scale": scale,
        "tol": tol,
        "max_iter": max_iter,
        "near_zero_var": near_zero_var,
        "logratio": logratio,
        "all_outputs": all_outputs,
    }
    return _fit(
        X,
        Y,
        ncomp=ncomp,
        scale=scale,
        mode="regression",
        tol=tol,
        max_iter=max_iter,
        near_zero_var=near_zero_var,
        logratio=logratio,
        all_outputs=all_outputs,
        keep_x=keep_x,
        da=True,
        call=call,
    )
