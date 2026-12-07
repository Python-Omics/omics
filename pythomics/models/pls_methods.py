# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Methods for PLS-family results: predict, selectVar, VIP, print and summary."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pythomics.models.pls_utilities import logratio_transfo
from pythomics.models.rcc_utilities import cor_pairwise

logger = logging.getLogger(__name__)

_DISTANCES = ("all", "max.dist", "centroids.dist", "mahalanobis.dist")


def _newdata_parts(newdata):
    if isinstance(newdata, pd.DataFrame):
        values = newdata.to_numpy(dtype=float)
        columns = list(newdata.columns)
        index = list(newdata.index)
    else:
        values = np.asarray(newdata, dtype=float)
        columns = None
        index = None
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError("'newdata' must be a numeric matrix")
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError("'newdata' must be a numeric matrix")
    if index is None:
        index = list(range(1, values.shape[0] + 1))
    return values, columns, index


def _prepare_newdata(result, newdata, newdata_scale=None):
    if newdata_scale is not None:
        values, columns, index = _newdata_parts(newdata_scale)
        expected = result.names["colnames"]["X"]
        if columns is not None and list(columns) != list(expected):
            raise ValueError("'newdata' must include all the variables of 'object$X'")
        if values.shape[1] != len(expected):
            raise ValueError(
                "'newdata' must be a numeric matrix with ncol = "
                f"{len(expected)} or a vector of length = {len(expected)}."
            )
        return values, index, np.zeros(len(expected)), np.ones(len(expected))

    values, columns, index = _newdata_parts(newdata)
    n_features_model = result.X.shape[1]
    nzv = (
        np.asarray(result.nzv, dtype=int)
        if result.nzv is not None
        else np.empty(0, dtype=int)
    )
    n_features_input = n_features_model + nzv.size
    expected = result.names["colnames"]["X"]

    if columns is not None and not nzv.size:
        if set(columns) != set(expected) or list(columns) != list(expected):
            raise ValueError("'newdata' must include all the variables of 'object$X'")

    if nzv.size:
        if values.shape[1] == n_features_input:
            keep = np.ones(n_features_input, dtype=bool)
            keep[nzv] = False
            values = values[:, keep]
            if columns is not None:
                columns = [
                    name for name, keep_name in zip(columns, keep) if keep_name
                ]
        elif values.shape[1] != n_features_model:
            raise ValueError(
                "'newdata' must be a numeric matrix with ncol = "
                f"{n_features_model} or a vector of length = {n_features_model}."
            )
    elif values.shape[1] != n_features_model:
        raise ValueError(
            "'newdata' must be a numeric matrix with ncol = "
            f"{n_features_model} or a vector of length = {n_features_model}."
        )

    expected = result.names["colnames"]["X"]
    if columns is not None:
        if len(columns) != len(set(columns)):
            raise ValueError("samples should have a unique identifier/rowname")
        if set(columns) != set(expected):
            raise ValueError("'newdata' must include all the variables of 'object$X'")
        if list(columns) != list(expected):
            raise ValueError(
                "The order of features in 'newdata' is different from 'object$X'."
            )

    train_raw = result.input_X
    train = logratio_transfo(train_raw, logratio=result.logratio)
    center = np.nanmean(train, axis=0)
    if result.scale:
        scale = np.nanstd(train, axis=0, ddof=1)
        scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    else:
        scale = np.ones(train.shape[1], dtype=float)

    transformed = logratio_transfo(values, logratio=result.logratio)
    transformed = (transformed - center) / scale
    transformed = np.where(np.isfinite(transformed), transformed, 0.0)
    return transformed, index, center, scale


def _y_scaling(result):
    raw = np.asarray(result.input_Y, dtype=float)
    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)
    center = np.nanmean(raw, axis=0)
    if result.scale:
        scale = np.nanstd(raw, axis=0, ddof=1)
        scale[scale == 0] = 1.0
    else:
        scale = np.ones(raw.shape[1], dtype=float)
    return center, scale


def _normalise_dist(dist):
    values = [dist] if isinstance(dist, str) else list(dist)
    if any(value not in _DISTANCES for value in values):
        raise ValueError(
            "ERROR : choose one of the four following modes: 'all', 'max.dist', "
            "'centroids.dist' or 'mahalanobis.dist'"
        )
    return ("all",) if "all" in values else tuple(values)


def _classify(result, t_pred, y_hat, dist):
    levels = [str(level) for level in result.names["colnames"]["Y"]]
    y_prim = np.asarray(result.input_Y, dtype=float)
    variates = np.asarray(result.variates["X"], dtype=float)
    ncomp = int(result.ncomp)
    q = y_prim.shape[1]
    centroids = np.zeros((q, ncomp), dtype=float)
    for cls in range(q):
        mask = y_prim[:, cls] == 1
        centroids[cls] = variates[mask].mean(axis=0)

    class_out = {}
    if "all" in dist or "max.dist" in dist:
        values = np.empty((t_pred.shape[0], ncomp), dtype=object)
        for h in range(ncomp):
            for row in range(t_pred.shape[0]):
                distances = y_hat[row, :, h]
                winners = np.flatnonzero(distances == distances.max())
                values[row, h] = "/".join(levels[index] for index in winners)
        class_out["max.dist"] = values

    if "all" in dist or "centroids.dist" in dist:
        values = np.empty((t_pred.shape[0], ncomp), dtype=object)
        for h in range(ncomp):
            for row in range(t_pred.shape[0]):
                distances = np.sum(
                    (centroids[:, : h + 1] - t_pred[row, : h + 1]) ** 2, axis=1
                )
                winners = np.flatnonzero(distances == distances.min())
                values[row, h] = "/".join(levels[index] for index in winners)
        class_out["centroids.dist"] = values

    if "all" in dist or "mahalanobis.dist" in dist:
        values = np.empty((t_pred.shape[0], ncomp), dtype=object)
        for h in range(ncomp):
            xe = y_prim @ centroids[:, : h + 1]
            xr = variates[:, : h + 1] - xe
            sr = xr.T @ xr / y_prim.shape[0]
            sr_inv = np.linalg.solve(sr, np.eye(h + 1))
            for row in range(t_pred.shape[0]):
                diff = centroids[:, : h + 1] - t_pred[row, : h + 1]
                if h == 0:
                    distances = sr_inv.item() * diff[:, 0] ** 2
                else:
                    mat = diff @ sr_inv @ diff.T
                    distances = np.sum(mat ** 2, axis=1)
                winners = np.flatnonzero(distances == distances.min())
                values[row, h] = "/".join(levels[index] for index in winners)
        class_out["mahalanobis.dist"] = values

    return {
        "class": class_out,
        "MajorityVote": class_out,
        "centroids": centroids,
        "dist": "all" if "all" in dist else dist[0],
    }


def predict_pls(result, newdata, dist="all", newdata_scale=None):
    """Predict responses and, for DA models, class labels."""
    dist = _normalise_dist(dist)
    x_new, sample_names, _, _ = _prepare_newdata(
        result, newdata, newdata_scale=newdata_scale
    )
    x_new = np.where(np.isfinite(x_new), x_new, 0.0)
    if result.is_da:
        y_train = np.asarray(result.ind_mat, dtype=float)
    else:
        y_train = np.asarray(result.Y, dtype=float)
    if y_train.ndim == 1:
        y_train = y_train.reshape(-1, 1)

    x_train = np.where(np.isfinite(result.X), result.X, 0.0)
    y_train = np.where(np.isfinite(y_train), y_train, 0.0)
    pmat = x_train.T @ result.variates["X"]
    cmat = y_train.T @ result.variates["X"]
    wmat = np.asarray(result.loadings["X"], dtype=float)
    ncomp = int(result.ncomp)
    means_y, sigma_y = _y_scaling(result)

    predictions = []
    for h in range(ncomp):
        p_h = pmat[:, : h + 1]
        w_h = wmat[:, : h + 1]
        c_h = cmat[:, : h + 1]
        coefficients = w_h @ np.linalg.solve(p_h.T @ w_h, np.eye(h + 1)) @ c_h.T
        predictions.append(x_new @ coefficients * sigma_y + means_y)
    y_hat = np.stack(predictions, axis=2)

    t_pred = x_new @ wmat @ np.linalg.solve(pmat.T @ wmat, np.eye(ncomp))
    norm_variates = np.sum(result.variates["X"] ** 2, axis=0)
    t_pred = t_pred * norm_variates

    b_hat = []
    for h in range(ncomp):
        p_h = pmat[:, : h + 1]
        w_h = wmat[:, : h + 1]
        c_h = cmat[:, : h + 1]
        b_hat.append(w_h @ np.linalg.solve(p_h.T @ w_h, np.eye(h + 1)) @ c_h.T)
    b_hat = np.stack(b_hat, axis=2)

    out = {
        "predict": y_hat,
        "variates": t_pred,
        "B.hat": b_hat,
        "names": {
            "sample": sample_names,
            "X": result.names["colnames"]["X"],
            "Y": result.names["colnames"]["Y"],
        },
    }
    if result.is_da:
        out.update(_classify(result, t_pred, y_hat, dist))
    return out


def select_var(result, comp=1, block=None):
    """Return the non-zero loadings of ``comp`` ordered by absolute value."""
    if np.ndim(comp) != 0:
        raise ValueError("Expecting one single value for 'comp'")
    comp = int(comp)
    if comp < 1 or comp > result.ncomp:
        raise ValueError(
            "'comp' is greater than the number of components in the fitted model"
        )

    if block is None:
        blocks = ["X"] if result.is_da else ["X", "Y"]
    else:
        blocks = [block] if isinstance(block, (str, int, np.integer)) else list(block)
        resolved = []
        for item in blocks:
            if isinstance(item, (int, np.integer)):
                position = int(item)
                if position < 1 or position > len(result.names["blocks"]):
                    raise ValueError(
                        "'block' needs to be lower than the number of blocks "
                        "in the fitted model, which is length(object$names$blocks)"
                    )
                resolved.append(result.names["blocks"][position - 1])
            else:
                resolved.append(item)
        blocks = resolved
        missing = [item for item in blocks if item not in result.names["blocks"]]
        if missing:
            raise ValueError("No entry of 'block'  match object$names$blocks")

    output = {}
    for name in blocks:
        loadings = np.asarray(result.loadings[name], dtype=float)[:, comp - 1]
        variable_names = result.names["colnames"][name]
        keep = np.abs(loadings) > np.finfo(float).eps
        order = np.argsort(-np.abs(loadings[keep]), kind="stable")
        selected = np.asarray(variable_names)[keep][order]
        values = loadings[keep][order]
        output[name] = {
            "name": selected,
            "value": pd.DataFrame({"value.var": values}, index=selected),
        }
    if result.is_da and block is None:
        output = {**output["X"], "comp": comp}
    else:
        output["comp"] = comp
    return output


def vip(result):
    """Variable Importance in the Projection for every X variable."""
    if result.is_da:
        y = np.asarray(result.ind_mat, dtype=float)
    else:
        y = np.asarray(result.Y, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    w = np.asarray(result.loadings["X"], dtype=float)
    ncomp = int(result.ncomp)
    cor2 = cor_pairwise(y, result.variates["X"]) ** 2
    values = np.zeros((w.shape[0], ncomp), dtype=float)
    values[:, 0] = w[:, 0] ** 2
    for h in range(1, ncomp):
        rd = cor2[:, : h + 1]
        rd = rd[:, 0] if rd.shape[0] == 1 else np.sum(rd, axis=0)
        values[:, h] = rd @ (w[:, : h + 1] ** 2).T / np.sum(rd)
    values = np.sqrt(w.shape[0] * values)
    return pd.DataFrame(
        values,
        index=result.names["colnames"]["X"],
        columns=[f"comp{i + 1}" for i in range(ncomp)],
    )


@dataclass
class PLSSummary:
    """Container for the values exposed by ``summary.mixo_pls``."""

    ncomp: int
    mode: str
    keep_var: dict
    what: tuple
    digits: int
    method: str
    Cm_X: dict | None = None
    Cm_Y: dict | None = None
    Rd_X: dict | None = None
    Rd_Y: dict | None = None
    VIP: pd.DataFrame | None = None
    keep_x: list | None = None
    keep_y: list | None = None

    @property
    def Cm(self):
        return {"X": self.Cm_X, "Y": self.Cm_Y}

    @property
    def Rd(self):
        return {"X": self.Rd_X, "Y": self.Rd_Y}

    def __repr__(self):
        return (
            f"PLSSummary(method={self.method!r}, ncomp={self.ncomp}, "
            f"what={self.what})"
        )

    def __str__(self):
        return _format_summary(self)


def _cumulative_corr(left, right, names):
    values = cor_pairwise(left, right) ** 2
    values = np.cumsum(values, axis=1)
    return pd.DataFrame(
        values,
        index=names,
        columns=[f"comp {i + 1}" for i in range(values.shape[1])],
    )


def _redundancy_frame(values):
    values = np.asarray(values, dtype=float)
    return pd.DataFrame(
        {"Proportion": values, "Cumulative": np.cumsum(values)},
        index=[f"comp{i + 1}" for i in range(values.size)],
    )


def summary_pls(result, what=("all", "communalities", "redundancy", "VIP"),
                digits=4, keep_var=False):
    """Return R ``summary.mixo_pls`` values without printing them."""
    values = [what] if isinstance(what, str) else list(what)
    allowed = ("all", "communalities", "redundancy", "VIP")
    if any(value not in allowed for value in values):
        raise ValueError(
            "'what' should be a subset of 'all', 'communalities', "
            "'redundancy' and 'VIP'"
        )
    what = tuple(values)
    ncomp = int(result.ncomp)
    x_names = result.names["colnames"]["X"]
    y_names = result.names["colnames"]["Y"]
    X = np.asarray(result.X, dtype=float)
    Y = np.asarray(result.ind_mat if result.is_da else result.Y, dtype=float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    p = X.shape[1]
    q = Y.shape[1]
    if keep_var:
        gp_x = np.asarray(result.loadings["X"]).sum(axis=1) != 0
        gp_y = np.asarray(result.loadings["Y"]).sum(axis=1) != 0
    else:
        gp_x = np.ones(p, dtype=bool)
        gp_y = np.ones(q, dtype=bool)

    summary = PLSSummary(
        ncomp=ncomp,
        mode=result.mode,
        keep_var={
            "X": [name for name, keep in zip(x_names, gp_x) if keep],
            "Y": [name for name, keep in zip(y_names, gp_y) if keep],
        },
        what=what,
        digits=int(digits),
        method="spls" if "keep_x" in result.call else "pls",
        keep_x=result.keep_x if "keep_x" in result.call else None,
        keep_y=result.keep_y if "keep_x" in result.call else None,
    )

    if "all" in what or "communalities" in what:
        x_sub = X[:, gp_x]
        y_sub = Y[:, gp_y]
        x_sub_names = [name for name, keep in zip(x_names, gp_x) if keep]
        y_sub_names = [name for name, keep in zip(y_names, gp_y) if keep]
        summary.Cm_X = {
            "own": _cumulative_corr(x_sub, result.variates["X"], x_sub_names),
            "opp": _cumulative_corr(x_sub, result.variates["Y"], x_sub_names),
        }
        summary.Cm_Y = {
            "own": _cumulative_corr(y_sub, result.variates["Y"], y_sub_names),
            "opp": _cumulative_corr(y_sub, result.variates["X"], y_sub_names),
        }

    if "all" in what or "redundancy" in what:
        x_sub = X[:, gp_x]
        y_sub = Y[:, gp_y]
        rd_x_own = np.sum(cor_pairwise(x_sub, result.variates["X"]) ** 2, axis=0) / p
        rd_x_opp = np.sum(cor_pairwise(x_sub, result.variates["Y"]) ** 2, axis=0) / p
        rd_y_own = np.sum(cor_pairwise(y_sub, result.variates["Y"]) ** 2, axis=0) / q
        rd_y_opp = np.sum(cor_pairwise(y_sub, result.variates["X"]) ** 2, axis=0) / q
        summary.Rd_X = {
            "own": _redundancy_frame(rd_x_own),
            "opp": _redundancy_frame(rd_x_opp),
        }
        summary.Rd_Y = {
            "own": _redundancy_frame(rd_y_own),
            "opp": _redundancy_frame(rd_y_opp),
        }

    if "all" in what or "VIP" in what:
        summary.VIP = vip(result).iloc[np.flatnonzero(gp_x)]

    return summary


def _format_keep(values):
    return " ".join(f"[{value}]" for value in values)


def format_pls(result):
    """Return the text of R ``print.mixo_pls`` without side effects."""
    is_spls = "keep_x" in result.call
    if result.is_da:
        kind = "splsda" if is_spls else "plsda"
    else:
        kind = "spls" if is_spls else "pls"
    lines = [
        "",
        "Call:",
        f"{kind}(ncomp={result.ncomp}, mode={result.mode!r})",
        "",
    ]
    if result.is_da:
        lines.extend([
            f" {'sPLS-DA' if is_spls else 'PLS-DA'} (regression mode) with "
            f"{result.ncomp} {'sPLS-DA' if is_spls else 'PLS-DA'} components.",
            f" You entered data X of dimensions: {result.X.shape[0]} {result.X.shape[1]}",
            f" You entered data Y with {result.ind_mat.shape[1]} classes.",
            "",
        ])
        if is_spls:
            lines.extend([
                f" Selection of {_format_keep(result.keep_x)} variables on each of "
                "the sPLS-DA components on the X data set.",
                " No Y variables can be selected.",
            ])
        else:
            lines.append(" No variable selection.")
    elif is_spls:
        lines.extend([
            f" sPLS with a '{result.mode}' mode with {result.ncomp} sPLS components.",
            f" You entered data X of dimensions: {result.X.shape[0]} {result.X.shape[1]}",
            f" You entered data Y of dimensions: {result.Y.shape[0]} {result.Y.shape[1]}",
            "",
            f" Selection of {_format_keep(result.keep_x)} variables on each of "
            "the sPLS components on the X data set.",
            f" Selection of {_format_keep(result.keep_y)} variables on each of "
            "the sPLS components on the Y data set.",
        ])
    else:
        lines.extend([
            f" PLS with a '{result.mode}' mode with {result.ncomp} PLS components.",
            f" You entered data X of dimensions: {result.X.shape[0]} {result.X.shape[1]}",
            f" You entered data Y of dimensions: {result.Y.shape[0]} {result.Y.shape[1]}",
            "",
            " No variable selection.",
        ])
    lines.extend([
        "",
        " Main numerical outputs: ",
        "-------------------- ",
        " loading vectors: see object$loadings ",
        " variates: see object$variates ",
        " variable names: see object$names ",
        "",
        " Functions to visualise samples: ",
        "-------------------- ",
        (" plotIndiv, plotArrow, cim " if result.is_da else " plotIndiv, plotArrow "),
        "",
        " Functions to visualise variables: ",
        "-------------------- ",
        " plotVar, plotLoadings, network, cim ",
    ])
    if result.is_da:
        lines.extend([
            "",
            " Other functions: ",
            "-------------------- ",
            f" {'selectVar, tune, perf, auc' if is_spls else 'auc'} ",
        ])
    return "\n".join(lines)


def print_pls(result):
    """Print the R-like PLS reporting text."""
    text = format_pls(result)
    print(text)
    return text


def _format_summary(summary):
    lines = []
    if summary.method == "pls":
        lines.extend([
            f" PLS mode: {summary.mode}",
            f" Number of variates considered: {summary.ncomp}",
        ])
    else:
        lines.extend([
            f" sPLS mode: {summary.mode}",
            f" Number of variates considered: {summary.ncomp}",
            f" Number of X-variables selected on each of the sPLS components: {summary.keep_x}",
            f" Number of Y-variables selected on each of the sPLS components: {summary.keep_y}",
        ])
    if "all" in summary.what or "communalities" in summary.what:
        lines.extend([
            "",
            " Communalities Analysis:",
            " ----------------------",
            " X-Variables vs their own Variates: see object$CM.X$own ",
            " X-Variables vs the opposite Variates: see object$CM.X$opp ",
            " Y-Variables vs their own Variates: see object$CM.Y$opp ",
            " Y-Variables vs the opposite Variates: see object$CM.Y$opp ",
        ])
    if "all" in summary.what or "redundancy" in summary.what:
        lines.extend([
            "",
            " Redundancy Analysis:",
            " -------------------",
            " X-Variables vs their own Variates: see object$Rd.X$own ",
            " X-Variables vs the opposite Variates: see object$Rd.X$opp ",
            " Y-Variables vs their own Variates: see object$Rd.Y$opp ",
            " Y-Variables vs the opposite Variates: see object$Rd.Y$opp ",
        ])
    if "all" in summary.what or "VIP" in summary.what:
        lines.extend([
            "",
            " Variable Importance in the Projection (VIP): see object$VIP ",
            " ------------------------------------------- ",
        ])
    return "\n".join(lines)
