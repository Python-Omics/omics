# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""S3-like methods for RCC results (print/summary/plot/plotIndiv/plotVar/cim)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RCCSummary:
    """Summary container analogous to R `summary.rcc`."""

    ncomp: int
    cor: np.ndarray
    cutoff: float | None
    communalities: dict[str, dict[str, Any]]
    redundance: dict[str, dict[str, Any]]
    digits: int

    def __repr__(self):
        return f"RCCSummary(ncomp={self.ncomp}, cutoff={self.cutoff}, digits={self.digits})"


def print_rcc(result):
    """R-like compact print for RCCResult."""
    call = getattr(result, "call", {}) or {}
    X = np.asarray(result.X)
    Y = np.asarray(result.Y)
    lines = [
        "Call:",
        f"rcc(ncomp={call.get('ncomp', result.ncomp)}, method={call.get('method', result.method)!r}, "
        f"lambda1={call.get('lambda1', result.lambda1)}, lambda2={call.get('lambda2', result.lambda2)})",
        "",
        f" rCCA with {result.ncomp} components and regularization parameters {result.lambda1} and {result.lambda2} for the X and Y data. ",
        f" You entered data X of dimensions : {X.shape[0]} {X.shape[1]} ",
        f" You entered data Y of dimensions : {Y.shape[0]} {Y.shape[1]} ",
        "",
        " Main numerical outputs: ",
        " -------------------- ",
        " canonical correlations: see object.cor ",
        " loading vectors: see object.loadings ",
        " variates: see object.variates ",
        " variable names: see object.names ",
    ]
    text = "\n".join(lines)
    print(text)
    return text


def summary_rcc(result, cutoff=None, digits=4, what=None):
    """R-like summary for RCCResult."""
    if what is None:
        what = ("all", "communalities", "redundancy")
    elif isinstance(what, str):
        what = (what,)
    what = tuple(what)

    X = np.asarray(result.X, dtype=float)
    Y = np.asarray(result.Y, dtype=float)
    varx = np.asarray(result.variates_x, dtype=float)
    vary = np.asarray(result.variates_y, dtype=float)
    ncomp = result.ncomp

    bisect = varx[:, :ncomp] + vary[:, :ncomp]
    cord_x = _safe_corr(X, bisect)
    cord_y = _safe_corr(Y, bisect)
    if cutoff is not None:
        keep_x = np.any(np.abs(cord_x) > float(cutoff), axis=1)
        keep_y = np.any(np.abs(cord_y) > float(cutoff), axis=1)
    else:
        keep_x = np.ones(X.shape[1], dtype=bool)
        keep_y = np.ones(Y.shape[1], dtype=bool)

    comm = {}
    red = {}
    want_comm = "all" in what or "communalities" in what
    want_red = "all" in what or "redundancy" in what

    if want_comm:
        comm["Cm.X"] = _communalities(X[:, keep_x], varx[:, :ncomp], vary[:, :ncomp])
        comm["Cm.Y"] = _communalities(Y[:, keep_y], vary[:, :ncomp], varx[:, :ncomp])
    if want_red:
        red["Rd.X"] = _redundancy(X[:, keep_x], varx[:, :ncomp], vary[:, :ncomp])
        red["Rd.Y"] = _redundancy(Y[:, keep_y], vary[:, :ncomp], varx[:, :ncomp])

    summary = RCCSummary(
        ncomp=ncomp,
        cor=np.asarray(result.cor[:ncomp], dtype=float),
        cutoff=None if cutoff is None else float(cutoff),
        communalities=comm,
        redundance=red,
        digits=int(digits),
    )
    print(_format_summary(summary, keep_x, keep_y))
    return summary


def _safe_corr(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    A = A - np.nanmean(A, axis=0, keepdims=True)
    B = B - np.nanmean(B, axis=0, keepdims=True)
    A = np.where(np.isnan(A), 0.0, A)
    B = np.where(np.isnan(B), 0.0, B)
    An = np.linalg.norm(A, axis=0, keepdims=True)
    Bn = np.linalg.norm(B, axis=0, keepdims=True)
    An[An == 0] = 1.0
    Bn[Bn == 0] = 1.0
    return (A / An).T @ (B / Bn) / A.shape[0]


def _communalities(block, own_var, opp_var):
    own = _safe_corr(block, own_var) ** 2
    opp = _safe_corr(block, opp_var) ** 2
    return {"own": np.cumsum(own, axis=1), "opp": np.cumsum(opp, axis=1)}


def _redundancy(block, own_var, opp_var):
    own = np.mean(_safe_corr(block, own_var) ** 2, axis=0)
    opp = np.mean(_safe_corr(block, opp_var) ** 2, axis=0)
    return {
        "own": own,
        "opp": opp,
        "cumulative_own": np.cumsum(own),
        "cumulative_opp": np.cumsum(opp),
    }


def _format_summary(summary, keep_x, keep_y):
    lines = ["Eigenvalues:"]
    for i, c in enumerate(summary.cor, 1):
        lines.append(f"  comp {i}: {c:.{summary.digits}f}")
    lines.append("")
    lines.append(f"Selected X variables: {int(keep_x.sum())}/{len(keep_x)}")
    lines.append(f"Selected Y variables: {int(keep_y.sum())}/{len(keep_y)}")
    if summary.communalities:
        for block, vals in summary.communalities.items():
            own = vals["own"]
            lines.append(f"{block} own communalities (last comp): mean={np.mean(own[:, -1]):.{summary.digits}f}")
    if summary.redundance:
        for block, vals in summary.redundance.items():
            lines.append(f"{block} redundancy: own={vals['own'].sum():.{summary.digits}f}, opp={vals['opp'].sum():.{summary.digits}f}")
    return "\n".join(lines)


def _get_ax(ax=None, figsize=(6, 5)):
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def plot_rcc(result, type="barplot", ax=None, **kwargs):
    fig, ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (6, 4)))
    cor = np.asarray(result.cor[: result.ncomp], dtype=float)
    comps = np.arange(1, len(cor) + 1)
    if type == "barplot":
        ax.bar(comps, cor, **kwargs)
    else:
        ax.plot(comps, cor, marker="o", **kwargs)
    ax.set_xlabel("Dimension")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Canonical correlation")
    ax.set_xticks(comps)
    return fig, ax


def _comp_pair(comp):
    if isinstance(comp, int):
        return (comp, comp + 1)
    comp = tuple(comp)
    if len(comp) != 2:
        raise ValueError("comp must be an int or a pair of ints")
    return comp


def _variate(result, block, comp_idx):
    if block.upper() == "X":
        V = np.asarray(result.variates_x, dtype=float)
    elif block.upper() == "Y":
        V = np.asarray(result.variates_y, dtype=float)
    else:
        raise ValueError("block must be 'X' or 'Y'")
    if comp_idx < 1 or comp_idx > V.shape[1]:
        raise ValueError(f"comp {comp_idx} out of range")
    return V[:, comp_idx - 1]


def plot_indiv_rcc(result, comp=(1, 2), rep_space="XY-variate", ax=None,
                   ind_names=True, group=None, legend=True, **kwargs):
    c1, c2 = _comp_pair(comp[0] if isinstance(comp, int) else comp)
    fig, ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (6, 5)))
    rs = rep_space.lower()
    if rs in ("xy-variate", "xy"):
        x = _variate(result, "X", c1)
        y = _variate(result, "Y", c2)
        xlabel, ylabel = f"X-variate {c1}", f"Y-variate {c2}"
    elif rs in ("x-variate", "x"):
        x = _variate(result, "X", c1)
        y = _variate(result, "X", c2)
        xlabel, ylabel = f"X-variate {c1}", f"X-variate {c2}"
    elif rs in ("y-variate", "y"):
        x = _variate(result, "Y", c1)
        y = _variate(result, "Y", c2)
        xlabel, ylabel = f"Y-variate {c1}", f"Y-variate {c2}"
    else:
        raise ValueError("rep_space must be 'X-variate', 'Y-variate' or 'XY-variate'")

    labels = result.sample_names if result.sample_names else [str(i + 1) for i in range(len(x))]
    if group is None:
        ax.scatter(x, y, **kwargs)
    else:
        group = np.asarray(group)
        for g in np.unique(group):
            mask = group == g
            ax.scatter(x[mask], y[mask], label=str(g), **kwargs)
        if legend:
            ax.legend()
    if ind_names:
        for xi, yi, lab in zip(x, y, labels):
            ax.text(xi, yi, str(lab), fontsize=8)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def plot_var_rcc(result, comp=(1, 2), cutoff=None, rad_in=0.5, ax=None, **kwargs):
    c1, c2 = _comp_pair(comp[0] if isinstance(comp, int) else comp)
    fig, ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (6, 6)))
    X = np.asarray(result.X, dtype=float)
    Y = np.asarray(result.Y, dtype=float)
    vx1, vx2 = _variate(result, "X", c1), _variate(result, "X", c2)
    vy1, vy2 = _variate(result, "Y", c1), _variate(result, "Y", c2)

    def coords(block, v1, v2):
        return (_safe_corr(block, v1.reshape(-1, 1)).ravel(),
                _safe_corr(block, v2.reshape(-1, 1)).ravel())

    x1, x2 = coords(X, vx1, vx2)
    y1, y2 = coords(Y, vy1, vy2)

    for a, b, name in zip(x1, x2, result.x_names):
        if cutoff is not None and max(abs(a), abs(b)) < float(cutoff):
            continue
        ax.scatter(a, b, color="tab:blue", marker="o")
        ax.text(a, b, str(name), fontsize=7, color="tab:blue")
    for a, b, name in zip(y1, y2, result.y_names):
        if cutoff is not None and max(abs(a), abs(b)) < float(cutoff):
            continue
        ax.scatter(a, b, color="tab:red", marker="^")
        ax.text(a, b, str(name), fontsize=7, color="tab:red")

    for radius in [rad_in, 1.0]:
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(radius * np.cos(t), radius * np.sin(t), color="grey", linewidth=0.5)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Component {c1}")
    ax.set_ylabel(f"Component {c2}")
    ax.set_title("Correlation circle plot")
    return fig, ax


def cim_rcc(result, comp=(1, None), cutoff=None, ax=None, **kwargs):
    if isinstance(comp, int):
        comps = [comp - 1]
    elif isinstance(comp, (tuple, list)) and len(comp) == 2 and comp[1] is None:
        comps = list(range(0, comp[0]))
    else:
        comps = [c - 1 for c in (comp if isinstance(comp, (tuple, list)) else [comp])]

    X = np.asarray(result.X, dtype=float)
    Y = np.asarray(result.Y, dtype=float)
    sim = None
    for c in comps:
        vx = np.asarray(result.variates_x[:, c], dtype=float).reshape(-1, 1)
        vy = np.asarray(result.variates_y[:, c], dtype=float).reshape(-1, 1)
        part = _safe_corr(X, vx) @ _safe_corr(Y, vy).T
        sim = part if sim is None else sim + part
    sim = sim / max(len(comps), 1)
    if cutoff is not None:
        sim = np.where(np.abs(sim) >= float(cutoff), sim, 0.0)

    fig, ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (8, 6)))
    im = ax.imshow(sim, aspect="auto", cmap=kwargs.pop("cmap", "coolwarm"),
                   vmin=kwargs.pop("vmin", -1), vmax=kwargs.pop("vmax", 1))
    ax.set_xticks(range(len(result.y_names)))
    ax.set_xticklabels(result.y_names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(result.x_names)))
    ax.set_yticklabels(result.x_names, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("CIM")
    fig.tight_layout()
    return fig, ax
