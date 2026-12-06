# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""S3-like methods for RCC results (print/summary/plot/plotIndiv/plotVar/cim).

The numerical helpers mirror ``mixOmics`` R functions: ``summary.rcc``,
``plot.rcc``, ``plotIndiv.rcc``, ``plotVar.rcc``, ``cim.rcc`` and
``plotLoadings.rcc``. Helpers returning values are pure; only the ``print_*``
and plotting functions have side effects.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from pythomics.models.rcc_utilities import cor_pairwise
from pythomics.visualizations._cim_cluster import dendrogram_order
from pythomics.visualizations._ellipse import ellipse_coordinates

logger = logging.getLogger(__name__)

_safe_corr = cor_pairwise

_BLOCK_COLORS = {"X": "#388ECC", "Y": "#F68B33"}
_BLOCK_MARKERS = {"X": "o", "Y": "^"}
_PLOT_TYPES = ("barplot", "p", "l", "b", "o", "h", "s")


@dataclass
class RCCSummary:
    """Container analogous to the R ``summary.rcc`` list.

    ``communalities`` and ``redundance`` keep the historical keys
    ``Cm.X``/``Cm.Y`` and ``Rd.X``/``Rd.Y`` with ``own``/``opp`` DataFrames.
    ``cor`` stays a NumPy array for backwards compatibility; ``can_cor``
    carries the R names ``1th``, ``2th``, ... .
    """

    ncomp: int
    cor: np.ndarray
    cutoff: float | None
    communalities: dict[str, dict[str, pd.DataFrame]]
    redundance: dict[str, dict[str, pd.DataFrame]]
    digits: int
    can_cor: pd.Series | None = None
    keep: dict[str, list[str]] | None = None
    what: tuple[str, ...] = ()
    method: str = "rcc"

    def __repr__(self) -> str:
        return (
            f"RCCSummary(ncomp={self.ncomp}, cutoff={self.cutoff}, "
            f"digits={self.digits}, what={self.what})"
        )

    def __str__(self) -> str:
        """Return the ``print.summary.rcc`` text without printing it."""
        return _format_summary_text(self)


def _match_arg(value: str | Iterable[str], choices: Sequence[str], name: str) -> tuple[str, ...]:
    """Resolve exact values or unique prefixes like R's ``match.arg``/``pmatch``."""
    values = [value] if isinstance(value, str) else list(value)
    resolved: list[str] = []
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"'{name}' must contain character values.")
        lower = item.lower()
        exact = [choice for choice in choices if choice.lower() == lower]
        if exact:
            resolved.append(exact[0])
            continue
        candidates = [choice for choice in choices if choice.lower().startswith(lower)]
        if len(candidates) == 1:
            resolved.append(candidates[0])
        elif len(candidates) > 1:
            raise ValueError(
                f"'{name}' is ambiguous: {item!r} matches "
                f"{', '.join(repr(candidate) for candidate in candidates)}"
            )
        else:
            raise ValueError(
                f"'{name}' should be one of "
                f"{', '.join(repr(choice) for choice in choices)}"
            )
    return tuple(resolved)


def _frames(values: np.ndarray, index: Sequence[Any], columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(
        np.asarray(values, dtype=float), index=list(index), columns=list(columns)
    )


def _redundancy_frame(values: np.ndarray, ncomp: int) -> pd.DataFrame:
    values = np.asarray(values, dtype=float)
    return pd.DataFrame(
        {"Proportion": values, "Cumulative": np.cumsum(values)},
        index=[f"comp {i}" for i in range(1, ncomp + 1)],
    )


def format_rcc(result: Any) -> str:
    """Return the text of R ``print.rcc`` without side effects.

    Differences from R: the ``call`` is reconstructed from the stored
    parameters instead of deparsing an R language object.
    """
    call = getattr(result, "call", {}) or {}
    X = np.asarray(result.X)
    Y = np.asarray(result.Y)
    lines = [
        "Call:",
        f"rcc(ncomp={call.get('ncomp', result.ncomp)}, "
        f"method={call.get('method', result.method)!r}, "
        f"lambda1={call.get('lambda1', result.lambda1)}, "
        f"lambda2={call.get('lambda2', result.lambda2)})",
        "",
        f" rCCA with {result.ncomp} components and regularization parameters "
        f"{result.lambda1} and {result.lambda2} for the X and Y data.",
        f" You entered data X of dimensions : {X.shape[0]} {X.shape[1]}",
        f" You entered data Y of dimensions : {Y.shape[0]} {Y.shape[1]}",
        "",
        " Main numerical outputs:",
        " --------------------",
        " canonical correlations: see object.cor",
        " loading vectors: see object.loadings",
        " variates: see object.variates",
        " variable names: see object.names",
    ]
    return "\n".join(lines)


def print_rcc(result: Any) -> str:
    """Print and return :func:`format_rcc`, for compatibility with ``print()``."""
    text = format_rcc(result)
    print(text)
    return text


def _format_summary_text(summary: RCCSummary) -> str:
    lines = [f" Number of canonical variates considered: {summary.ncomp}"]
    if summary.what and "all" in summary.what:
        lines.extend(["", " Canonical correlations:", " ----------------------"])
        if summary.can_cor is not None:
            lines.append(" ".join(f"{name} " for name in summary.can_cor.index))
            lines.append(
                " ".join(
                    f"{float(value):.{summary.digits}f}"
                    for value in summary.can_cor.to_numpy()
                )
            )
    if summary.communalities:
        lines.extend(
            [
                "",
                "",
                " Canonical Communalities Analysis:",
                " --------------------------------",
                "",
                " X-Variables vs their own Canonical Variates: see object$Cm.X$own",
                " X-Variables vs the opposite Canonical Variates: see object$Cm.X$opp",
                " Y-Variables vs their own Canonical Variates: see object$Cm.Y$own",
                " Y-Variables vs the opposite Canonical Variates: see object$Cm.Y$opp",
            ]
        )
    if summary.redundance:
        lines.extend(
            [
                "",
                "",
                " Redundancy Analysis:",
                " -------------------",
                "",
                " X-Variables vs their own Variates: see object$Rd.X$own",
                " X-Variables vs the opposite Variates: see object$Rd.X$opp",
                " Y-Variables vs their own Variates: see object$Rd.Y$own",
                " Y-Variables vs the opposite Variates: see object$Rd.Y$opp",
            ]
        )
    return "\n".join(lines)


def summary_rcc(
    result: Any,
    cutoff: float | None = None,
    digits: int = 4,
    what: str | Iterable[str] | None = None,
) -> RCCSummary:
    """Summarize an RCC fit, equivalent to R ``summary.rcc``.

    Differences from R: unique prefixes are accepted in ``what`` (R uses
    exact string comparisons), the Y redundancy label is corrected from the
    duplicated ``Rd.Y$opp`` of ``print.summary`` to ``own``/``opp``, and the
    result is returned without printing. R's ``summary.rcc`` has no ``ncomp``
    argument, so this function always uses ``result.ncomp``. Zero canonical
    correlations propagate as ``NaN`` in the "own" communalities, as they do
    in R.

    Parameters
    ----------
    result : RCCResult
        Fit returned by :func:`pythomics.models.rcc.rcc`.
    cutoff : float, optional
        Keep variables with at least one |correlation with the bisect| strictly
        above this value, as in R. ``None`` keeps all variables.
    digits : int, default=4
        Digits used by :meth:`RCCSummary.__str__`.
    what : str or iterable of str, optional
        ``"all"``, ``"communalities"``, ``"redundancy"`` or unique prefixes.

    Returns
    -------
    RCCSummary
        Canonical correlations, selected names, communalities and redundancy.
    """
    what_values = ("all", "communalities", "redundancy") if what is None else what
    what_tuple = _match_arg(what_values, ("all", "communalities", "redundancy"), "what")
    X = np.asarray(result.X, dtype=float)
    Y = np.asarray(result.Y, dtype=float)
    vx = np.asarray(result.variates_x, dtype=float)
    vy = np.asarray(result.variates_y, dtype=float)
    ncomp = int(result.ncomp)
    p, q = X.shape[1], Y.shape[1]
    x_names = [str(name) for name in result.x_names]
    y_names = [str(name) for name in result.y_names]
    comp_columns = [f"comp {i}" for i in range(1, ncomp + 1)]
    can = np.asarray(result.cor[:ncomp], dtype=float)

    bisect = vx[:, :ncomp] + vy[:, :ncomp]
    cord_x = cor_pairwise(X, bisect)
    cord_y = cor_pairwise(Y, bisect)
    if cutoff is None:
        keep_x = np.ones(p, dtype=bool)
        keep_y = np.ones(q, dtype=bool)
    else:
        keep_x = np.any(np.abs(cord_x) > float(cutoff), axis=1)
        keep_y = np.any(np.abs(cord_y) > float(cutoff), axis=1)
    if not keep_x.any() or not keep_y.any():
        raise ValueError(
            "Cutoff value very high for the components 1:ncomp.\n"
            "             No variable was selected."
        )

    can_cor = pd.Series(can, index=[f"{i}th" for i in range(1, ncomp + 1)], name="can.cor")
    keep = {
        "X": [name for name, kept in zip(x_names, keep_x) if kept],
        "Y": [name for name, kept in zip(y_names, keep_y) if kept],
    }
    comm: dict[str, dict[str, pd.DataFrame]] = {}
    red: dict[str, dict[str, pd.DataFrame]] = {}
    want_comm = "all" in what_tuple or "communalities" in what_tuple
    want_red = "all" in what_tuple or "redundancy" in what_tuple

    if want_comm:
        x_keep = X[:, keep_x]
        y_keep = Y[:, keep_y]
        with np.errstate(divide="ignore", invalid="ignore"):
            cxu = cor_pairwise(x_keep, vx[:, :ncomp]) ** 2 / can ** 2
            cyv = cor_pairwise(y_keep, vy[:, :ncomp]) ** 2 / can ** 2
        comm["Cm.X"] = {
            "own": _frames(np.cumsum(cxu, axis=1), keep["X"], comp_columns),
            "opp": _frames(
                np.cumsum(cor_pairwise(x_keep, vy[:, :ncomp]) ** 2, axis=1),
                keep["X"],
                comp_columns,
            ),
        }
        comm["Cm.Y"] = {
            "own": _frames(np.cumsum(cyv, axis=1), keep["Y"], comp_columns),
            "opp": _frames(
                np.cumsum(cor_pairwise(y_keep, vx[:, :ncomp]) ** 2, axis=1),
                keep["Y"],
                comp_columns,
            ),
        }

    if want_red:
        rdxu = np.sum(cor_pairwise(X, vx[:, :ncomp]) ** 2, axis=0) / p
        rdxv = np.sum(cor_pairwise(X, vy[:, :ncomp]) ** 2, axis=0) / p
        rdyu = np.sum(cor_pairwise(Y, vx[:, :ncomp]) ** 2, axis=0) / q
        rdyv = np.sum(cor_pairwise(Y, vy[:, :ncomp]) ** 2, axis=0) / q
        red["Rd.X"] = {
            "own": _redundancy_frame(rdxu, ncomp),
            "opp": _redundancy_frame(rdxv, ncomp),
        }
        red["Rd.Y"] = {
            "own": _redundancy_frame(rdyv, ncomp),
            "opp": _redundancy_frame(rdyu, ncomp),
        }

    return RCCSummary(
        ncomp=ncomp,
        cor=can,
        cutoff=None if cutoff is None else float(cutoff),
        communalities=comm,
        redundance=red,
        digits=int(digits),
        can_cor=can_cor,
        keep=keep,
        what=what_tuple,
        method="rcc",
    )


def _get_ax(ax: Any = None, figsize: tuple[float, float] = (6, 5)) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    if ax is None:
        fig, axes = plt.subplots(figsize=figsize)
    else:
        fig, axes = ax.figure, ax
    return fig, axes


def plot_rcc(
    result: Any,
    type: str = "barplot",
    ax: Any = None,
    scree_type: str | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Plot canonical correlations, equivalent to R ``plot.rcc``.

    ``barplot`` draws one bar per correlation; the other supported types are
    ``p``, ``l``, ``b``, ``o``, ``h`` and ``s``, mapped to matplotlib line
    styles. Passing ``scree_type`` raises the deprecation error of R.
    Differences from R: ``"point"`` is accepted as an alias of ``"p"`` (R
    truncates it with a warning); matplotlib styles replace R's base types.
    """
    if scree_type is not None:
        raise ValueError("'scree.type' has been replaced by 'type'. See ?plot.rcc\n")
    plot_type = "p" if type == "point" else type
    if plot_type not in _PLOT_TYPES:
        raise ValueError(f"unsupported plot type {type!r}; expected one of {_PLOT_TYPES}")
    fig, ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (6, 4)))
    cor = np.asarray(result.cor, dtype=float)
    comps = np.arange(1, len(cor) + 1)
    if plot_type == "barplot":
        ax.bar(comps, cor, **kwargs)
    elif plot_type == "h":
        ax.vlines(comps, 0, cor, **kwargs)
        ax.plot(comps, cor, linestyle="None", marker="o")
    elif plot_type == "s":
        ax.step(comps, cor, where="post", **kwargs)
    else:
        styles = {"p": ("None", "o"), "l": ("-", "None"), "b": ("-", "o"), "o": ("-", "o")}
        linestyle, marker = styles[plot_type]
        kwargs.setdefault("linestyle", linestyle)
        kwargs.setdefault("marker", marker)
        ax.plot(comps, cor, **kwargs)
    ax.set_xlabel("Dimension")
    ax.set_ylabel("Canonical correlation")
    ax.set_ylim(0, 1)
    ax.set_xticks(comps)
    return fig, ax


def _comp_pair(comp: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(comp, (int, np.integer)):
        return int(comp), int(comp) + 1
    comps = tuple(int(value) for value in comp)
    if len(comps) != 2:
        raise ValueError("comp must be an int or a pair of ints")
    return comps


def _comp_indices(result: Any, comp: Any = None) -> list[int]:
    """Normalize R ``comp`` and the legacy ``(k, None)`` form to indices."""
    ncomp = int(result.ncomp)
    if comp is None:
        values = list(range(1, ncomp + 1))
    elif isinstance(comp, (int, np.integer)):
        values = [int(comp)]
    elif isinstance(comp, (tuple, list)) and len(comp) == 2 and comp[1] is None:
        values = list(range(1, int(comp[0]) + 1))
    elif isinstance(comp, (tuple, list, np.ndarray)):
        values = [int(value) for value in comp]
    else:
        raise ValueError("comp must be an int, a sequence of ints or (k, None)")
    if not values or any(value < 1 or value > ncomp for value in values):
        raise ValueError(f"comp values must lie between 1 and {ncomp}")
    return list(dict.fromkeys(values))


def _block_variates(result: Any, block: str) -> np.ndarray:
    if block == "X":
        return np.asarray(result.variates_x, dtype=float)
    if block == "Y":
        return np.asarray(result.variates_y, dtype=float)
    raise ValueError("block must be 'X' or 'Y'")


def _orthogonalised(variates: np.ndarray) -> np.ndarray:
    """Symmetric orthogonalisation used by R ``.cor_orthogonalised``."""
    values = np.asarray(variates, dtype=float)
    values = values - values.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(values ** 2, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        values = values / norms
    gram = values.T @ values
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    if np.min(eigenvalues) < 1e-10:
        return values * np.nan
    inverse_sqrt = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    return values @ inverse_sqrt


def _var_coordinates_with_flag(
    result: Any, comp: int | Sequence[int] = (1, 2)
) -> tuple[pd.DataFrame, bool]:
    c1, c2 = _comp_pair(comp)
    comps = [c1 - 1, c2 - 1]
    vx = _block_variates(result, "X")[:, comps]
    vy = _block_variates(result, "Y")[:, comps]
    bisect = vx + vy
    orthogonal = _orthogonalised(bisect)
    with np.errstate(invalid="ignore"):
        raw_cor = cor_pairwise(bisect)
    off_diagonal = np.abs(raw_cor[~np.eye(raw_cor.shape[0], dtype=bool)])
    orthogonalised = bool(np.nanmax(off_diagonal) >= 0.01) if off_diagonal.size else False
    if orthogonalised:
        logger.info("components are correlated and have been orthogonalised")
    rows: list[tuple[str, str, float, float]] = []
    for block, data, names in (
        ("X", np.asarray(result.X, dtype=float), result.x_names),
        ("Y", np.asarray(result.Y, dtype=float), result.y_names),
    ):
        coordinates = cor_pairwise(data, orthogonal)
        for name, point in zip(names, coordinates):
            rows.append((str(name), block, float(point[0]), float(point[1])))
    frame = pd.DataFrame(rows, columns=["variable", "block", "x", "y"])
    return frame, orthogonalised


def var_coordinates_rcc(result: Any, comp: int | Sequence[int] = (1, 2)) -> pd.DataFrame:
    """Return R ``plotVar.rcc`` coordinates as a pure DataFrame.

    The coordinates are pairwise correlations of each block with the
    symmetrically orthogonalised sum of the X and Y variates on ``comp``,
    following R ``.cor_orthogonalised``. Differences from R: the
    ``orthogonalised`` attribute is logged instead of attached to the frame.
    """
    frame, _ = _var_coordinates_with_flag(result, comp)
    return frame


def plot_var_rcc(
    result: Any,
    comp: int | Sequence[int] = (1, 2),
    cutoff: float | None = None,
    rad_in: float = 0.5,
    ax: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Draw the R ``plotVar.rcc`` correlation circle.

    R's ``cutoff`` removes variables with both |x| and |y| at or below the
    threshold, so this keeps points with ``|x| > cutoff or |y| > cutoff``.
    Circles of radius ``rad_in`` and one are drawn; X uses a blue circle and
    Y an orange triangle, matching R's default ``color.mixo`` palette.
    """
    c1, c2 = _comp_pair(comp)
    if not 0 <= rad_in <= 1:
        raise ValueError("The value taken by 'rad.in' must be between 0 and 1")
    if cutoff is not None:
        if not 0 <= float(cutoff) <= 1:
            raise ValueError("The value taken by 'cutoff' must be between 0 and 1")
    frame, orthogonalised = _var_coordinates_with_flag(result, (c1, c2))
    if cutoff is not None:
        frame = frame[
            (frame["x"].abs() > float(cutoff)) | (frame["y"].abs() > float(cutoff))
        ]
        if frame.empty:
            raise ValueError(
                f"Cutoff value very high for the components {c1} and {c2}."
                "No variable was selected."
            )
    fig, ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (6, 6)))
    for row in frame.itertuples(index=False):
        color = _BLOCK_COLORS[row.block]
        marker = _BLOCK_MARKERS[row.block]
        ax.scatter(row.x, row.y, color=color, marker=marker, **kwargs)
        ax.text(row.x, row.y, row.variable, fontsize=7, color=color)
    theta = np.linspace(0, 2 * np.pi, 200)
    for radius in (rad_in, 1.0):
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="grey", linewidth=0.5)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    suffix = " (orthogonalised)" if orthogonalised else ""
    ax.set_xlabel(f"Component {c1}{suffix}")
    ax.set_ylabel(f"Component {c2}{suffix}")
    ax.set_title("Correlation Circle Plot")
    return fig, ax


def indiv_coordinates_rcc(
    result: Any, comp: int | Sequence[int] = (1, 2), rep_space: str = "multi"
) -> pd.DataFrame:
    """Return R ``plotIndiv.rcc`` coordinates as a pure DataFrame.

    ``X-variate`` and ``Y-variate`` use one block's variates, ``XY-variate``
    uses ``(variates_X + variates_Y) / 2`` in a single block named
    ``XY combined``, and R's default ``multi`` returns two blocks (X and Y).
    """
    c1, c2 = _comp_pair(comp)
    space = _match_arg(
        [rep_space], ("XY-variate", "X-variate", "Y-variate", "multi"), "rep_space"
    )[0]
    ncomp = int(result.ncomp)
    if c1 < 1 or c2 < 1 or max(c1, c2) > ncomp:
        raise ValueError(f"comp values must lie between 1 and {ncomp}")
    names = [str(name) for name in result.sample_names] or [
        str(i + 1) for i in range(np.asarray(result.X).shape[0])
    ]
    indices = (c1 - 1, c2 - 1)
    rows: list[tuple[str, str, float, float]] = []
    blocks = ("Block: X", "Block: Y") if space == "multi" else ("PlotIndiv",)
    for block in blocks:
        if space == "XY-variate":
            variates = (_block_variates(result, "X") + _block_variates(result, "Y")) / 2
        else:
            source = block.rsplit(": ", 1)[-1] if space == "multi" else space[:1]
            variates = _block_variates(result, source)
        for name, row in zip(names, variates[:, indices]):
            rows.append((name, block, float(row[0]), float(row[1])))
    return pd.DataFrame(rows, columns=["sample", "block", "x", "y"])


def _indiv_axis_labels(
    result: Any, rep_space: str, block: str, c1: int, c2: int
) -> tuple[str, str]:
    prefix = {
        "multi": "variate",
        "X-variate": "X-variate",
        "Y-variate": "Y-variate",
        "XY-variate": "XY-variate",
    }[rep_space]

    def label(component: int) -> str:
        if rep_space == "XY-variate":
            attributes = None
        else:
            source = block.rsplit(": ", 1)[-1] if rep_space == "multi" else rep_space[:1]
            attributes = (
                result.prop_expl_var_x if source == "X" else result.prop_expl_var_y
            )
        if attributes is not None and len(attributes) >= component:
            percentage = 100 * round(float(np.asarray(attributes)[component - 1]), 2)
            return f"{prefix} {component}: {percentage}% expl. var"
        return f"{prefix} {component}"

    return label(c1), label(c2)


def plot_indiv_rcc(
    result: Any,
    comp: int | Sequence[int] = (1, 2),
    rep_space: str = "multi",
    ax: Any = None,
    ind_names: bool = True,
    group: Any = None,
    legend: bool = True,
    ellipse: bool = False,
    ellipse_level: float = 0.95,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Draw sample variates, equivalent to R ``plotIndiv.rcc``.

    The default is ``multi`` (two panels, X and Y), matching R. Passing ``ax``
    together with ``multi`` raises an error because two panels are required.
    Confidence ellipses require ``group``; when it is omitted they are disabled
    with the same warning as R.
    """
    if not isinstance(ellipse, (bool, np.bool_)):
        raise ValueError("'ellipse' must be either TRUE or FALSE")
    if not 0 <= float(ellipse_level) <= 1:
        raise ValueError("The value taken by 'ellipse.level' must be between 0 and 1")
    c1, c2 = _comp_pair(comp)
    space = _match_arg(
        [rep_space], ("XY-variate", "X-variate", "Y-variate", "multi"), "rep_space"
    )[0]
    if space == "multi" and ax is not None:
        raise ValueError("rep_space='multi' requires two axes; do not pass 'ax'")
    coords = indiv_coordinates_rcc(result, (c1, c2), space)
    blocks = list(dict.fromkeys(coords["block"]))
    labels = None
    if group is None:
        if ellipse:
            warnings.warn(
                "star , ellipse and centroid work only if !group == NULL",
                UserWarning,
                stacklevel=2,
            )
            ellipse = False
    else:
        labels = np.asarray(group)
        if labels.ndim != 1 or labels.size != len(coords) // len(blocks):
            raise ValueError(
                "Length of 'group' should be of length "
                f"{len(coords) // len(blocks)}, the sample size of your data"
            )
    if space == "multi":
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            1, 2, figsize=kwargs.pop("figsize", (10, 5)), sharex=True, sharey=True
        )
    else:
        fig, single_ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (6, 5)))
        axes = [single_ax]

    levels = np.unique(labels) if labels is not None else ()
    for panel, block in zip(axes, blocks):
        subset = coords[coords["block"] == block]
        x = subset["x"].to_numpy()
        y = subset["y"].to_numpy()
        if labels is None:
            panel.scatter(x, y, **kwargs)
        else:
            scatter_kwargs = dict(kwargs)
            explicit_color = "color" in scatter_kwargs or "c" in scatter_kwargs
            for index, level in enumerate(levels):
                mask = labels == level
                point_kwargs = dict(scatter_kwargs)
                color = point_kwargs.get(
                    "color", point_kwargs.get("c", f"C{index % 10}")
                )
                if not explicit_color:
                    point_kwargs["color"] = color
                panel.scatter(
                    x[mask], y[mask], label=str(level), **point_kwargs
                )
                if ellipse and int(mask.sum()) > 1:
                    coordinates = ellipse_coordinates(
                        x[mask], y[mask], level=ellipse_level
                    )
                    panel.plot(
                        coordinates[:, 0],
                        coordinates[:, 1],
                        color=color,
                        linewidth=1,
                    )
            if legend:
                panel.legend()
        if ind_names:
            for xi, yi, name in zip(x, y, subset["sample"]):
                panel.text(xi, yi, str(name), fontsize=8)
        panel.axhline(0, color="grey", linewidth=0.5)
        panel.axvline(0, color="grey", linewidth=0.5)
        xlabel, ylabel = _indiv_axis_labels(result, space, block, c1, c2)
        panel.set_xlabel(xlabel)
        panel.set_ylabel(ylabel)
    return fig, (axes if space == "multi" else axes[0])


def cim_rcc_matrix(
    result: Any, comp: Any = None, mapping: str = "XY", cutoff: float = 0.0
) -> pd.DataFrame:
    """Return the matrix drawn by R ``cim.rcc`` as a pure DataFrame.

    For ``mapping="XY"`` the matrix is
    ``cor(X, bisect) @ t(cor(Y, bisect))`` where
    ``bisect = variates_X[, comp] + variates_Y[, comp]``; selected components
    are summed, not averaged. ``mapping="X"`` and ``"Y"`` return the
    column-centred input block, following R's ``scale(..., center=TRUE,
    scale=FALSE)``; R does not apply ``cutoff`` to those mappings either.
    Differences from R: ``comp`` additionally accepts the legacy ``(k, None)``
    form used by earlier pythomics releases, and rows/columns are labelled
    directly on the DataFrame.
    """
    indices = _comp_indices(result, comp)
    resolved = _match_arg([mapping], ("XY", "X", "Y"), "mapping")[0]
    X = np.asarray(result.X, dtype=float)
    Y = np.asarray(result.Y, dtype=float)
    vx = _block_variates(result, "X")
    vy = _block_variates(result, "Y")
    columns = [index - 1 for index in indices]

    if resolved == "XY":
        bisect = vx[:, columns] + vy[:, columns]
        matrix = cor_pairwise(X, bisect) @ cor_pairwise(Y, bisect).T
        frame = _frames(matrix, result.x_names, result.y_names)
        if float(cutoff) != 0:
            keep_rows = np.any(np.abs(frame.to_numpy()) > float(cutoff), axis=1)
            frame = frame.loc[keep_rows]
            if frame.empty:
                raise ValueError("cutoff value very high. No variable was selected.")
            keep_columns = np.any(np.abs(frame.to_numpy()) > float(cutoff), axis=0)
            frame = frame.loc[:, keep_columns]
            if frame.shape[1] == 0:
                raise ValueError("cutoff value very high. No variable was selected.")
        return frame

    if float(cutoff) != 0:
        logger.info("R ignores 'cutoff' when mapping is 'X' or 'Y'")
    block = X if resolved == "X" else Y
    names = result.x_names if resolved == "X" else result.y_names
    centered = block - np.nanmean(block, axis=0, keepdims=True)
    return _frames(centered, result.sample_names, names)


def _two_methods(value: Any, name: str) -> tuple[str, str]:
    if isinstance(value, str):
        return value, value
    values = tuple(str(item) for item in value)
    if len(values) != 2:
        raise ValueError(f"'{name}' must be a string or a sequence of two strings")
    return values[0], values[1]


def cim_rcc(
    result: Any,
    comp: Any = None,
    cutoff: float = 0.0,
    mapping: str = "XY",
    cluster: str = "none",
    ax: Any = None,
    dist_method: Any = "euclidean",
    clust_method: Any = "complete",
    return_order: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any] | tuple[Any, Any, dict[str, np.ndarray | None]]:
    """Draw the clustered image map of :func:`cim_rcc_matrix`.

    ``cluster`` defaults to ``"none"``, unlike R's ``"both"``. Row and column
    orders reproduce R ``hclust``, ``as.dendrogram``, ``reorder(ddr, weights)``
    and ``order.dendrogram``. When ``return_order=True`` the 0-based vectors
    used for rows and columns are returned as a third value.
    """
    matrix = cim_rcc_matrix(result, comp=comp, mapping=mapping, cutoff=cutoff)
    resolved = _match_arg([cluster], ("both", "row", "column", "none"), "cluster")[0]
    mapping_resolved = _match_arg([mapping], ("XY", "X", "Y"), "mapping")[0]
    row_cluster = resolved in ("both", "row")
    column_cluster = resolved in ("both", "column")
    row_order: np.ndarray | None = None
    column_order: np.ndarray | None = None

    if row_cluster or column_cluster:
        row_dist, column_dist = _two_methods(dist_method, "dist_method")
        row_clust, column_clust = _two_methods(clust_method, "clust_method")
        indices = _comp_indices(result, comp)
        columns = [index - 1 for index in indices]
        X = np.asarray(result.X, dtype=float)
        Y = np.asarray(result.Y, dtype=float)
        bisect = (
            _block_variates(result, "X")[:, columns]
            + _block_variates(result, "Y")[:, columns]
        )
        cord_x = cor_pairwise(X, bisect)
        cord_y = cor_pairwise(Y, bisect)
        row_keep = np.ones(cord_x.shape[0], dtype=bool)
        column_keep = np.ones(cord_y.shape[0], dtype=bool)
        if mapping_resolved == "XY" and float(cutoff) != 0:
            full = _frames(
                cord_x @ cord_y.T, result.x_names, result.y_names
            )
            row_keep = np.any(np.abs(full.to_numpy()) > float(cutoff), axis=1)
            remaining = full.loc[row_keep]
            column_keep = np.any(
                np.abs(remaining.to_numpy()) > float(cutoff), axis=0
            )

        if mapping_resolved == "XY":
            if row_cluster:
                cord_x_cluster = cord_x if row_dist == "correlation" else cord_x[row_keep]
                row_weights = cord_x_cluster.mean(axis=1)
                row_data = (
                    matrix.to_numpy()
                    if row_dist == "correlation"
                    else cord_x_cluster
                )
                row_order = dendrogram_order(
                    row_data, row_weights, row_dist, row_clust
                )
                matrix = matrix.iloc[row_order]
            if column_cluster:
                cord_y_cluster = (
                    cord_y if column_dist == "correlation" else cord_y[column_keep]
                )
                column_weights = cord_y_cluster.mean(axis=1)
                column_data = (
                    matrix.to_numpy().T
                    if column_dist == "correlation"
                    else cord_y_cluster
                )
                column_order = dendrogram_order(
                    column_data, column_weights, column_dist, column_clust
                )
                matrix = matrix.iloc[:, column_order]
        else:
            row_variates = _block_variates(
                result, mapping_resolved
            )[:, columns]
            column_cord = cord_x if mapping_resolved == "X" else cord_y
            if row_cluster:
                row_order = dendrogram_order(
                    row_variates,
                    row_variates.mean(axis=1),
                    row_dist,
                    row_clust,
                )
                matrix = matrix.iloc[row_order]
            if column_cluster:
                column_order = dendrogram_order(
                    column_cord,
                    column_cord.mean(axis=1),
                    column_dist,
                    column_clust,
                )
                matrix = matrix.iloc[:, column_order]

    fig, ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (8, 6)))
    image = ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap=kwargs.pop("cmap", "coolwarm"),
        vmin=kwargs.pop("vmin", -1),
        vmax=kwargs.pop("vmax", 1),
    )
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels([str(name) for name in matrix.columns], rotation=90, fontsize=6)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels([str(name) for name in matrix.index], fontsize=6)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("CIM")
    fig.tight_layout()
    if return_order:
        return fig, ax, {"row": row_order, "column": column_order}
    return fig, ax


def loadings_rcc(
    result: Any, block: str = "X", comp: int = 1, ndisplay: int | None = None
) -> pd.DataFrame:
    """Return R ``selectVar``-ordered loadings for one block and component.

    R's ``get.name.and.value`` keeps non-zero loadings and sorts them by
    decreasing absolute value; the sign is preserved. ``plotLoadings.rcc`` in
    mixOmics 6.39.0 raises because no ``selectVar.rcc`` method is registered,
    so this helper reproduces the underlying ``selectVar.mixo_pls`` logic.
    """
    resolved = _match_arg([block], ("X", "Y"), "block")[0]
    comp = int(comp)
    if comp < 1 or comp > int(result.ncomp):
        raise ValueError(f"comp must be between 1 and {result.ncomp}")
    coefficients = (
        np.asarray(result.xcoef, dtype=float)
        if resolved == "X"
        else np.asarray(result.ycoef, dtype=float)
    )
    names = result.x_names if resolved == "X" else result.y_names
    values = coefficients[:, comp - 1]
    order = np.argsort(-np.abs(values), kind="stable")
    order = order[np.abs(values[order]) > np.finfo(float).eps]
    if ndisplay is not None:
        order = order[: int(ndisplay)]
    return pd.DataFrame(
        {"variable": [str(names[i]) for i in order], "value": values[order]}
    )


def plot_loadings_rcc(
    result: Any,
    block: str = "X",
    comp: int = 1,
    ndisplay: int | None = None,
    ax: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Draw ordered loading bars, equivalent to R ``plotLoadings.rcc``."""
    resolved = _match_arg([block], ("X", "Y"), "block")[0]
    frame = loadings_rcc(result, block=resolved, comp=comp, ndisplay=ndisplay)
    fig, ax = _get_ax(ax=ax, figsize=kwargs.pop("figsize", (6, 5)))
    ax.barh(frame["variable"], frame["value"], **kwargs)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlabel(f"Loading (component {comp})")
    ax.set_title(f"Loadings: block {resolved}")
    fig.tight_layout()
    return fig, ax
