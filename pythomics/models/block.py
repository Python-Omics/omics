# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Native models of several blocks of variables.

The module ports the block models of mixOmics: ``block.pls``, ``block.spls``,
``block.plsda`` and ``block.splsda``. They are fitted with the block engine
that the MINT models share, :func:`pythomics.models.mint_internal.internal_mint_block`,
and they return a :class:`BlockResult` whose slots follow the ones of the R
objects.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .mint_internal import internal_mint_block
from .pls_utilities import unmap

logger = logging.getLogger(__name__)

BLOCK_MODES = ("regression", "canonical", "classic", "invariant")


@dataclass
class BlockResult:
    """Result of a model of several blocks.

    The slots follow the ones of the R objects: ``X``, ``variates``,
    ``loadings``, ``loadings.star``, ``AVE``, ``weights``,
    ``prop_expl_var``, ``names``, ``indY``, ``ncomp``, ``mode``, ``design``,
    ``scheme``, ``init``, ``tol``, ``iter``, ``max.iter``, ``nzv`` and
    ``scale``.

    Attributes
    ----------
    X : dict
        The blocks that were used for the fit, keyed by their name.
    variates : dict
        The variates of every block, one data frame per block.
    loadings : dict
        The loadings of every block, one data frame per block.
    loadings_star : dict or None
        The star loadings of every block, when they are computed.
    weights : pandas.DataFrame
        The correlation of every block with the response, one row per block
        and one column per component.
    ave : dict or None
        The average explained variance of the blocks.
    prop_expl_var : dict
        The proportion of variance explained by every component of every
        block.
    ind_y : int or None
        The index of the response block, with 0 for the first one.
    ncomp : dict
        The number of components of every block.
    mode : str
        The mode of the model.
    design : numpy.ndarray
        The design matrix of the model.
    scheme : str
        The scheme of the algorithm, ``"horst"``.
    init : str
        The initialisation of the algorithm.
    tol : float
        The tolerance of the iterations.
    max_iter : int
        The maximum number of iterations.
    iter_ : list
        The number of iterations of every component.
    nzv : dict or None
        The variables with a zero variance, when they are computed.
    scale : bool
        Whether the blocks were scaled.
    scaled : dict
        The centred and scaled blocks that were used for the fit.
    center : dict
        The centring value of every block.
    scale_values : dict
        The scaling value of every block.
    keep_x : dict or None
        The number of variables that is kept on every component of every
        block.
    keep_y : list or None
        The number of variables of the response block.
    classes : pandas.Series or None
        The classes of a discriminant model.
    ind_mat : numpy.ndarray or None
        The indicator matrix of the classes of a discriminant model.
    call : dict
        The arguments of the fit.
    """

    X: dict
    variates: dict
    loadings: dict
    loadings_star: dict | None = None
    weights: pd.DataFrame | None = None
    ave: dict | None = None
    prop_expl_var: dict = field(default_factory=dict)
    ind_y: int | None = None
    response_name: str | None = None
    ncomp: dict = field(default_factory=dict)
    mode: str = "regression"
    design: Any = None
    scheme: str = "horst"
    init: str = "svd.single"
    tol: float = 1e-6
    max_iter: int = 100
    iter_: list = field(default_factory=list)
    nzv: dict | None = None
    scale: bool = True
    scaled: dict = field(default_factory=dict)
    center: dict = field(default_factory=dict)
    scale_values: dict = field(default_factory=dict)
    keep_x: dict | None = None
    keep_y: list | None = None
    classes: pd.Series | None = None
    ind_mat: np.ndarray | None = None
    call: dict = field(default_factory=dict)

    @property
    def is_da(self) -> bool:
        """Whether the model is a discriminant analysis."""
        return self.classes is not None

    def __repr__(self) -> str:
        """Return a short representation of the result."""
        return (
            f"BlockResult(mode={self.mode!r}, blocks={list(self.X)}, "
            f"ncomp={self.ncomp})"
        )

    def __str__(self) -> str:
        """Return the mixOmics-style report of the result."""
        return format_block(self)

    def print(self):
        """Print and return the mixOmics-style report of the result."""
        return print_block(self)

    def select_var(self, comp: int = 1, block: str | None = None) -> dict:
        """Return the variables that are selected on a component.

        Parameters
        ----------
        comp : int, default=1
            The component of interest.
        block : str, optional
            The block of interest; every block is returned when it is not
            given.

        Returns
        -------
        dict
            The name and the value of the selected variables of every block.
        """
        return select_var_block(self, comp=comp, block=block)

    def selectVar(self, comp: int = 1, block: str | None = None) -> dict:
        """Alias of :meth:`select_var`, matching the R spelling."""
        return self.select_var(comp=comp, block=block)

    def predict(self, newdata, dist=("all",), **kwargs) -> dict:
        """Predict the response of new samples.

        Port of ``mixOmics::predict`` for the block models: every block
        predicts the response, and the predictions are averaged or weighted
        with the weights of the model.

        Parameters
        ----------
        newdata : dict
            The blocks of the new samples; the blocks can be missing or
            given in another order.
        dist : sequence of str, default=("all",)
            The distances of a discriminant model: ``"max.dist"``,
            ``"centroids.dist"`` or ``"mahalanobis.dist"``.

        Returns
        -------
        dict
            The predictions of every block, the averaged and the weighted
            predictions, the variates of the new samples and, for a
            discriminant model, the predicted classes and the votes.
        """
        return predict_block(self, newdata=newdata, dist=dist, **kwargs)

    def perf(self, **kwargs):
        """Assess the cross-validated performance of the model.

        Port of ``mixOmics::perf.diablo``: the method builds the assessment
        of :func:`pythomics.models.block_assess.perf_block` with the model.
        """
        from .block_assess import perf_block

        return perf_block(self, **kwargs)

    def plot_indiv(self, *args, **kwargs):
        """Draw the sample plot of the model."""
        from pythomics.visualizations.plot_indiv import plot_indiv

        return plot_indiv(self, *args, **kwargs)

    def plot_var(self, *args, **kwargs):
        """Draw the variable plot of the model."""
        from pythomics.visualizations.plot_var import plot_var

        return plot_var(self, *args, **kwargs)

    def plot_loadings(self, *args, **kwargs):
        """Draw the loading plot of the model."""
        from ..visualizations.plot_loadings import plot_loadings

        return plot_loadings(self, *args, **kwargs)

    def network(self, *args, **kwargs):
        """Draw the network of the variables of the model."""
        from ..visualizations.network import network

        return network(self, *args, **kwargs)

    def plot_circos(self, *args, **kwargs):
        """Draw the circular plot of the blocks of the model."""
        from ..visualizations.circos import plot_circos

        return plot_circos(self, *args, **kwargs)

    def plot_cim(self, *args, **kwargs):
        """Draw the clustered image map of the blocks of the model."""
        from ..visualizations.cim import plot_cim

        return plot_cim(self, *args, **kwargs)

    def plot_diablo(self, *args, **kwargs):
        """Draw the matrix of scatterplots of the blocks of the model."""
        from ..visualizations.plot_diablo import plot_diablo

        return plot_diablo(self, *args, **kwargs)



def _as_block(value, name: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Return the values, the feature names and the sample names of a block."""
    if isinstance(value, pd.DataFrame):
        values = value.to_numpy(dtype=float)
        features = [str(column) for column in value.columns]
        samples = [str(index) for index in value.index]
        return values, features, samples
    values = np.asarray(value, dtype=float)
    if values.ndim != 2:
        raise ValueError("'X' must be a list of numeric matrices")
    features = [f"{name}{index + 1}" for index in range(values.shape[1])]
    samples = [str(index + 1) for index in range(values.shape[0])]
    return values, features, samples


def _check_blocks(X) -> tuple[dict, dict, dict, dict]:
    """Return the blocks of a model, with their names and their samples.

    The original frames are returned as well, so that the rows of a block can
    be selected without losing the names of its variables.
    """
    if not isinstance(X, dict) or not X:
        raise ValueError("'X' must be a named list of blocks")
    blocks: dict = {}
    frames: dict = {}
    features: dict = {}
    samples: dict = {}
    for name, value in X.items():
        values, block_features, block_samples = _as_block(value, name)
        blocks[name] = values
        frames[name] = value
        features[name] = block_features
        samples[name] = block_samples
    lengths = {len(block) for block in blocks.values()}
    if len(lengths) != 1:
        raise ValueError("Each block of 'X' must have the same number of rows")
    return blocks, frames, features, samples


def _resolve_ind_y(blocks: dict, ind_y) -> int | None:
    """Return the index of the response block, with 0 for the first one."""
    if ind_y is None:
        return None
    if isinstance(ind_y, str):
        if ind_y not in blocks:
            raise ValueError(
                f"'indY' must be the name of one of the blocks: "
                f"{', '.join(blocks)}"
            )
        return list(blocks).index(ind_y)
    index = int(ind_y)
    if index < 1 or index > len(blocks):
        raise ValueError(
            f"'indY' must be an integer from 1 to the number of blocks: {len(blocks)}"
        )
    return index - 1


def _create_design(blocks: dict, design, ind_y: int | None) -> np.ndarray:
    """Return the design matrix of the model, as ``.create_design`` does.

    The response is a block of its own when its index is beyond the blocks;
    otherwise it is one of the blocks and the design holds one row and one
    column less.
    """
    names = list(blocks)
    size = len(names)
    if ind_y is not None and ind_y >= size:
        # The response is an extra block.
        size += 1
    if design is None:
        matrix = 1.0 - np.eye(size)
        return matrix
    if isinstance(design, str):
        text = design.lower()
        if text not in ("full", "null"):
            raise ValueError(
                "'design' must be a matrix, or one of c('full', 'null'), or a "
                "numeric between 0 and 1. See documentation for details."
            )
        off_diagonal = 1.0 if text == "full" else 0.0
        matrix = np.full((size, size), off_diagonal)
    elif np.isscalar(design):
        value = float(design)
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                "'design' must be a matrix, or one of c('full', 'null'), or a "
                "numeric between 0 and 1. See documentation for details."
            )
        matrix = np.full((size, size), value)
    else:
        matrix = np.asarray(design, dtype=float)
        if matrix.shape != (size, size):
            raise ValueError(
                f"'design' must be a matrix with {size} rows and {size} columns"
            )
        return matrix
    if ind_y is not None:
        matrix[:, ind_y] = 1.0
        matrix[ind_y, :] = 1.0
    np.fill_diagonal(matrix, 0.0)
    return matrix


def _ncomp_per_block(ncomp, names: list[str], sizes: list[int] | None = None) -> dict:
    """Return the number of components of every block."""
    if ncomp is None:
        return {name: 1 for name in names}
    if isinstance(ncomp, dict):
        values = {}
        for name in names:
            value = ncomp.get(name, 1)
            values[name] = int(value)
    else:
        values = {name: int(ncomp) for name in names}
    if sizes is not None:
        for name, size in zip(names, sizes):
            if values[name] < 1:
                raise ValueError("invalid value for 'ncomp'.")
            if values[name] > min(size):
                raise ValueError("use smaller 'ncomp'")
    return values


def _keep_per_component(
    keep_x, keep_y, ncomp: dict, names: list[str], ind_y: int | None
) -> list[list]:
    """Return the number of variables of every block and component."""
    components = max(ncomp.values())
    keep: list[list] = []
    for component in range(1, components + 1):
        values: list = []
        for index, name in enumerate(names):
            if index == ind_y:
                values.append(_keep_value(keep_y, "Y", component, names))
            else:
                values.append(_keep_value(keep_x, name, component, names))
        keep.append(values)
    return keep


def _keep_value(keep, key, component: int, names: list[str]):
    """Return the number of variables of one block and component."""
    if keep is None:
        return None
    if isinstance(keep, dict):
        values = keep.get(key)
    else:
        values = keep
    if values is None:
        return None
    if isinstance(values, (int, np.integer)):
        values = [int(values)]
    values = list(np.asarray(values).ravel())
    if len(values) == 1:
        return int(values[0])
    if component > len(values):
        raise ValueError(
            "the number of variables must be given for every component"
        )
    return int(values[component - 1])


def _weights(
    variates: list[np.ndarray], ind_y: int | None, names: list[str]
) -> pd.DataFrame | None:
    """Return the correlation of every block with the response."""
    if ind_y is None:
        return None
    response = variates[ind_y]
    rows = {}
    for index, block in enumerate(variates):
        if index == ind_y:
            continue
        correlation = np.corrcoef(block.T, response.T)
        correlation = np.diag(correlation[: block.shape[1], block.shape[1] :])
        rows[names[index]] = correlation
    if not rows:
        return None
    frame = pd.DataFrame(rows).T
    frame.index = list(rows)
    frame.columns = [f"comp{index + 1}" for index in range(frame.shape[1])]
    return frame


def _fit(
    blocks: dict,
    ind_y: int | None,
    design,
    ncomp: dict,
    mode: str,
    scale: bool,
    init: str,
    tol: float,
    max_iter: int,
    keep: list[list] | None,
    all_outputs: bool,
    features: dict,
    samples: dict,
    initialisation=None,
):
    """Fit the block engine and return its result."""
    names = list(blocks)
    engine = internal_mint_block(
        [blocks[name] for name in names],
        indY=ind_y,
        design=design,
        ncomp=[ncomp[name] for name in names],
        scheme="horst",
        scale=scale,
        init=init,
        tol=tol,
        max_iter=max_iter,
        mode=mode,
        study=None,
        keepA=keep,
        all_outputs=all_outputs,
        handle_missing=True,
        initialisation=initialisation,
    )
    return engine


def _result(
    engine,
    blocks: dict,
    features: dict,
    samples: dict,
    engine_names: list,
    raw_blocks: dict,
    frames: dict,
    ind_y: int | None,
    ncomp: dict,
    mode: str,
    design,
    scale: bool,
    init: str,
    tol: float,
    max_iter: int,
    keep_x,
    keep_y,
    classes,
    ind_mat,
    all_outputs: bool,
    call: dict,
) -> BlockResult:
    """Build the result of a block model from the output of the engine."""
    names = list(engine_names)
    component_names = {
        name: [f"comp{index + 1}" for index in range(ncomp[name])]
        for name in names
    }
    variates = {
        name: pd.DataFrame(
            engine.variates[index],
            index=samples[names[0]],
            columns=component_names[name],
        )
        for index, name in enumerate(names)
    }
    loadings = {
        name: pd.DataFrame(
            engine.loadings[index],
            index=features[name],
            columns=component_names[name],
        )
        for index, name in enumerate(names)
    }
    loadings_star = None
    if engine.loadings_star is not None:
        loadings_star = {
            name: pd.DataFrame(
                engine.loadings_star[index],
                index=features[name],
                columns=component_names[name],
            )
            for index, name in enumerate(names)
        }
    ave = None
    if engine.AVE is not None:
        ave = {
            "AVE_X": {
                name: np.asarray(engine.AVE["AVE_X"][index], dtype=float)
                for index, name in enumerate(names)
            },
            "AVE_outer": np.asarray(engine.AVE["AVE_outer"], dtype=float),
            "AVE_inner": np.asarray(engine.AVE["AVE_inner"], dtype=float),
        }
    prop_expl_var = {}
    if engine.prop_expl_var is not None:
        for index, name in enumerate(names):
            values = engine.prop_expl_var[index]
            if isinstance(values, dict):
                prop_expl_var[name] = values
            else:
                prop_expl_var[name] = pd.Series(
                    np.asarray(values, dtype=float),
                    index=component_names[name],
                )
    center = {}
    scale_values = {}
    for name in engine_names:
        values = np.asarray(raw_blocks[name], dtype=float)
        center[name] = np.nanmean(values, axis=0)
        scale_values[name] = (
            np.asarray(values, dtype=float).std(axis=0, ddof=1)
            if scale
            else np.ones(values.shape[1])
        )
    return BlockResult(
        X=frames,
        variates=variates,
        loadings=loadings,
        loadings_star=loadings_star,
        weights=_weights(engine.variates, ind_y, list(blocks)),
        ave=ave,
        prop_expl_var=prop_expl_var,
        ind_y=ind_y,
        response_name=(
            engine_names[ind_y] if ind_y is not None else None
        ),
        ncomp=ncomp,
        mode=mode,
        design=design,
        scheme="horst",
        init=init,
        tol=tol,
        max_iter=max_iter,
        iter_=list(engine.iter),
        nzv=None,
        scale=scale,
        scaled={
            name: np.asarray(engine.A[index], dtype=float)
            for index, name in enumerate(engine_names)
        },
        center=center,
        scale_values=scale_values,
        keep_x=keep_x,
        keep_y=keep_y,
        classes=classes,
        ind_mat=ind_mat,
        call=call,
    )


def _prepare_outcome(X: dict, Y, ind_y):
    """Return the indicator matrix of the classes and the response block."""
    if Y is not None:
        if isinstance(Y, (pd.DataFrame, np.ndarray)) and np.asarray(Y).ndim == 2:
            raise ValueError("'Y' should be a factor or a class vector.")
        classes = pd.Series(
            [str(value) for value in np.asarray(Y).ravel()], dtype="category"
        )
        if classes.nunique() < 2:
            raise ValueError("'Y' should be a factor with more than one level")
        indicator = unmap(classes)
        values = np.asarray(indicator, dtype=float)
        return classes, values
    if ind_y is None:
        raise ValueError("Either 'Y' or 'indY' is needed")
    return None, None


def block_pls(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    design=None,
    mode: str = "regression",
    scale: bool = True,
    tol: float = 1e-6,
    max_iter: int = 100,
    near_zero_var: bool = False,
    all_outputs: bool = True,
    verbose_call: bool = False,
    initialisation=None,
) -> BlockResult:
    """Fit a block PLS model.

    Port of ``mixOmics::block.pls``: the blocks are fitted with the block
    engine and the response block is predicted by every other block.

    Parameters
    ----------
    X : dict
        The blocks of the model, keyed by their name.
    Y : array-like, optional
        The response block.
    indY : int or str, optional
        The index or the name of the response block of ``X``.
    ncomp : int or dict, default=2
        The number of components of every block.
    design : array-like, float or {"full", "null"}, optional
        The design of the model; every block is connected by default.
    mode : str, default="regression"
        The mode of the model: ``"regression"``, ``"canonical"``,
        ``"classic"`` or ``"invariant"``.
    scale : bool, default=True
        Whether the blocks are scaled.
    tol : float, default=1e-6
        The tolerance of the iterations.
    max_iter : int, default=100
        The maximum number of iterations.
    near_zero_var : bool, default=False
        Whether the variables with a zero variance are reported.
    all_outputs : bool, default=True
        Whether the average explained variance and the star loadings are
        computed.
    verbose_call : bool, default=False
        Whether the call is stored with its arguments.

    Returns
    -------
    BlockResult
        The fitted model.

    Raises
    ------
    ValueError
        If any argument is invalid, with the mixOmics message.
    """
    blocks, frames, features, samples = _check_blocks(X)
    names = list(blocks)
    if mode not in BLOCK_MODES:
        raise ValueError(
            "'mode' should be one of " + ", ".join(f"'{value}'" for value in BLOCK_MODES)
        )
    response_index = _resolve_ind_y(blocks, indY)
    values = dict(blocks)
    frames = dict(frames)
    if Y is not None:
        response = np.asarray(Y, dtype=float)
        if response.ndim != 2:
            raise ValueError("'Y' must be a numeric matrix")
        values["Y"] = response
        frames["Y"] = pd.DataFrame(
            response,
            index=samples[names[0]],
            columns=[f"Y{index + 1}" for index in range(response.shape[1])],
        )
        features["Y"] = [f"Y{index + 1}" for index in range(response.shape[1])]
        response_index = len(names)
    elif response_index is None:
        raise ValueError("Either 'Y' or 'indY' is needed")
    design_matrix = _create_design(blocks, design, response_index)
    ncomp_values = _ncomp_per_block(
        ncomp,
        names,
        [blocks[name].shape for name in names],
    )
    if Y is not None:
        ncomp_values["Y"] = int(ncomp_values.get(names[0], 2))

    keep = _keep_per_component(None, None, ncomp_values, list(values), response_index)
    engine = _fit(
        values,
        response_index,
        design_matrix,
        ncomp_values,
        mode,
        scale,
        "svd.single",
        tol,
        max_iter,
        keep,
        all_outputs,
        features,
        samples,
        initialisation=initialisation,
    )
    return _result(
        engine,
        values,
        features,
        samples,
        list(values),
        values,
        frames,
        response_index,
        ncomp_values,
        mode,
        design_matrix,
        scale,
        "svd.single",
        tol,
        max_iter,
        None,
        None,
        None,
        None,
        all_outputs,
        {
            "method": "block_pls",
            "ncomp": ncomp,
            "design": design,
            "mode": mode,
            "scale": scale,
            "tol": tol,
            "max_iter": max_iter,
            "near_zero_var": near_zero_var,
            "all_outputs": all_outputs,
        },
    )


def block_spls(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    keepX=None,
    keepY=None,
    design=None,
    mode: str = "regression",
    scale: bool = True,
    tol: float = 1e-6,
    max_iter: int = 100,
    near_zero_var: bool = False,
    all_outputs: bool = True,
    verbose_call: bool = False,
    initialisation=None,
) -> BlockResult:
    """Fit a block sparse PLS model.

    Port of ``mixOmics::block.spls``.

    Parameters
    ----------
    X : dict
        The blocks of the model, keyed by their name.
    Y : array-like, optional
        The response block.
    indY : int or str, optional
        The index or the name of the response block of ``X``.
    ncomp : int or dict, default=2
        The number of components of every block.
    keepX : dict, optional
        The number of variables that are kept on every component of every
        block.
    keepY : sequence of int, optional
        The number of variables of the response block.
    design : array-like, float or {"full", "null"}, optional
        The design of the model.
    mode : str, default="regression"
        The mode of the model.
    scale : bool, default=True
        Whether the blocks are scaled.
    tol : float, default=1e-6
        The tolerance of the iterations.
    max_iter : int, default=100
        The maximum number of iterations.
    near_zero_var : bool, default=False
        Whether the variables with a zero variance are reported.
    all_outputs : bool, default=True
        Whether the average explained variance and the star loadings are
        computed.
    verbose_call : bool, default=False
        Whether the call is stored with its arguments.

    Returns
    -------
    BlockResult
        The fitted model.
    """
    blocks, frames, features, samples = _check_blocks(X)
    names = list(blocks)
    if mode not in BLOCK_MODES:
        raise ValueError(
            "'mode' should be one of " + ", ".join(f"'{value}'" for value in BLOCK_MODES)
        )
    response_index = _resolve_ind_y(blocks, indY)
    values = dict(blocks)
    frames = dict(frames)
    if Y is not None:
        response = np.asarray(Y, dtype=float)
        if response.ndim != 2:
            raise ValueError("'Y' must be a numeric matrix")
        values["Y"] = response
        frames["Y"] = pd.DataFrame(
            response,
            index=samples[names[0]],
            columns=[f"Y{index + 1}" for index in range(response.shape[1])],
        )
        features["Y"] = [f"Y{index + 1}" for index in range(response.shape[1])]
        response_index = len(names)
    elif response_index is None:
        raise ValueError("Either 'Y' or 'indY' is needed")
    design_matrix = _create_design(blocks, design, response_index)
    ncomp_values = _ncomp_per_block(
        ncomp,
        names,
        [blocks[name].shape for name in names],
    )
    if Y is not None:
        ncomp_values["Y"] = int(ncomp_values.get(names[0], 2))

    keep = _keep_per_component(
        keepX, keepY, ncomp_values, list(values), response_index
    )
    engine = _fit(
        values,
        response_index,
        design_matrix,
        ncomp_values,
        mode,
        scale,
        "svd.single",
        tol,
        max_iter,
        keep,
        all_outputs,
        features,
        samples,
        initialisation=initialisation,
    )
    return _result(
        engine,
        values,
        features,
        samples,
        list(values),
        values,
        frames,
        response_index,
        ncomp_values,
        mode,
        design_matrix,
        scale,
        "svd.single",
        tol,
        max_iter,
        keepX,
        keepY,
        None,
        None,
        all_outputs,
        {
            "method": "block_spls",
            "ncomp": ncomp,
            "keepX": keepX,
            "keepY": keepY,
            "design": design,
            "mode": mode,
            "scale": scale,
            "tol": tol,
            "max_iter": max_iter,
            "near_zero_var": near_zero_var,
            "all_outputs": all_outputs,
        },
    )


def _block_discriminant(
    X,
    Y,
    indY,
    ncomp,
    keepX,
    design,
    scale,
    tol,
    max_iter,
    near_zero_var,
    all_outputs,
    verbose_call,
    method: str,
    initialisation=None,
):
    """Fit a block discriminant model."""
    blocks, frames, features, samples = _check_blocks(X)
    names = list(blocks)
    classes = None
    indicator = None
    if Y is not None:
        classes, indicator = _prepare_outcome(X, Y, indY)
        response_index = len(names)
        values = dict(blocks)
        values["Y"] = indicator
        features["Y"] = [str(level) for level in classes.cat.categories]
    else:
        if indY is None:
            raise ValueError("Either 'Y' or 'indY' is needed")
        response_index = _resolve_ind_y(blocks, indY)
        values = dict(blocks)
        raw = values[names[response_index]]
        if isinstance(raw, pd.DataFrame) and raw.shape[1] != 1:
            raise ValueError("'X[[indY]]' should be a factor with more than one level")
        labels = (
            raw.iloc[:, 0] if isinstance(raw, pd.DataFrame) else np.asarray(raw).ravel()
        )
        classes, indicator = _prepare_outcome(X, labels, indY)
        values[names[response_index]] = indicator
        features[names[response_index]] = [str(level) for level in classes.cat.categories]
    design_matrix = _create_design(blocks, design, response_index)
    ncomp_values = _ncomp_per_block(
        ncomp,
        names,
        [blocks[name].shape for name in names],
    )
    response_name = "Y" if response_index == len(names) else names[response_index]
    ncomp_values[response_name] = int(ncomp_values.get(names[0], 2))
    keep = _keep_per_component(
        keepX, None, ncomp_values, list(values), response_index
    )
    engine = _fit(
        values,
        response_index,
        design_matrix,
        ncomp_values,
        "regression",
        scale,
        "svd.single",
        tol,
        max_iter,
        keep,
        all_outputs,
        features,
        samples,
        initialisation=initialisation,
    )
    # The R object of a discriminant model keeps the blocks of the predictors
    # in 'X' and the indicator matrix of the classes in 'ind.mat'.
    return _result(
        engine,
        {name: values[name] for name in names},
        features,
        samples,
        list(values),
        values,
        frames,
        response_index,
        ncomp_values,
        "regression",
        design_matrix,
        scale,
        "svd.single",
        tol,
        max_iter,
        keepX,
        None,
        classes,
        indicator,
        all_outputs,
        {
            "method": method,
            "ncomp": ncomp,
            "keepX": keepX,
            "design": design,
            "scale": scale,
            "tol": tol,
            "max_iter": max_iter,
            "near_zero_var": near_zero_var,
            "all_outputs": all_outputs,
        },
    )


def block_plsda(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    design=None,
    scale: bool = True,
    tol: float = 1e-6,
    max_iter: int = 100,
    near_zero_var: bool = False,
    all_outputs: bool = True,
    verbose_call: bool = False,
    initialisation=None,
) -> BlockResult:
    """Fit a block PLS-DA model.

    Port of ``mixOmics::block.plsda``: the classes of the response are
    replaced by their indicator matrix and the blocks are fitted with the
    block engine.

    Parameters
    ----------
    X : dict
        The blocks of the model, keyed by their name.
    Y : array-like, optional
        The classes of the samples.
    indY : int or str, optional
        The index or the name of the block of ``X`` that holds the classes.
    ncomp : int or dict, default=2
        The number of components of every block.
    design : array-like, float or {"full", "null"}, optional
        The design of the model.
    scale : bool, default=True
        Whether the blocks are scaled.
    tol : float, default=1e-6
        The tolerance of the iterations.
    max_iter : int, default=100
        The maximum number of iterations.
    near_zero_var : bool, default=False
        Whether the variables with a zero variance are reported.
    all_outputs : bool, default=True
        Whether the average explained variance and the star loadings are
        computed.
    verbose_call : bool, default=False
        Whether the call is stored with its arguments.

    Returns
    -------
    BlockResult
        The fitted model.
    """
    return _block_discriminant(
        X,
        Y,
        indY,
        ncomp,
        None,
        design,
        scale,
        tol,
        max_iter,
        near_zero_var,
        all_outputs,
        verbose_call,
        "block_plsda",
        initialisation=initialisation,
    )


def block_splsda(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    keepX=None,
    design=None,
    scale: bool = True,
    tol: float = 1e-6,
    max_iter: int = 100,
    near_zero_var: bool = False,
    all_outputs: bool = True,
    verbose_call: bool = False,
    initialisation=None,
) -> BlockResult:
    """Fit a block sparse PLS-DA model.

    Port of ``mixOmics::block.splsda``.

    Parameters
    ----------
    X : dict
        The blocks of the model, keyed by their name.
    Y : array-like, optional
        The classes of the samples.
    indY : int or str, optional
        The index or the name of the block of ``X`` that holds the classes.
    ncomp : int or dict, default=2
        The number of components of every block.
    keepX : dict, optional
        The number of variables that are kept on every component of every
        block.
    design : array-like, float or {"full", "null"}, optional
        The design of the model.
    scale : bool, default=True
        Whether the blocks are scaled.
    tol : float, default=1e-6
        The tolerance of the iterations.
    max_iter : int, default=100
        The maximum number of iterations.
    near_zero_var : bool, default=False
        Whether the variables with a zero variance are reported.
    all_outputs : bool, default=True
        Whether the average explained variance and the star loadings are
        computed.
    verbose_call : bool, default=False
        Whether the call is stored with its arguments.

    Returns
    -------
    BlockResult
        The fitted model.
    """
    return _block_discriminant(
        X,
        Y,
        indY,
        ncomp,
        keepX,
        design,
        scale,
        tol,
        max_iter,
        near_zero_var,
        all_outputs,
        verbose_call,
        "block_splsda",
        initialisation=initialisation,
    )


def select_var_block(result: BlockResult, comp: int = 1, block: str | None = None) -> dict:
    """Return the variables of a block that are selected on a component.

    Parameters
    ----------
    result : BlockResult
        The fitted model.
    comp : int, default=1
        The component of interest.
    block : str, optional
        The block of interest; every block is returned when it is not given.

    Returns
    -------
    dict
        The name and the value of the selected variables of every block.
    """
    names = list(result.loadings)
    if block is not None:
        if block not in names:
            raise ValueError(f"unknown block: {block!r}")
        names = [block]
    selection = {}
    for name in names:
        loadings = result.loadings[name]
        if comp > loadings.shape[1]:
            raise ValueError(
                "'comp' is greater than the number of components of the model"
            )
        column = loadings.iloc[:, comp - 1]
        selected = column[column != 0]
        order = np.argsort(-np.abs(selected.to_numpy()), kind="stable")
        selection[name] = {
            "name": list(selected.index[order]),
            "value": selected.to_numpy()[order],
        }
    selection["comp"] = comp
    return selection


def format_block(result: BlockResult) -> str:
    """Return the report of a block model without printing it.

    Parameters
    ----------
    result : BlockResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    lines = [
        f"Block model with mode {result.mode!r} and the blocks "
        f"{', '.join(result.X)}.",
        " Main numerical outputs: ",
        "-------------------- ",
        " variates: see object$variates ",
        " loadings: see object$loadings ",
        " weights: see object$weights ",
        " explained variance: see object$prop_expl_var ",
    ]
    if result.is_da:
        lines.append(" classes: see object$Y ")
    return "\n".join(lines)


def print_block(result: BlockResult):
    """Print the report of a block model.

    Parameters
    ----------
    result : BlockResult
        The fitted model.

    Returns
    -------
    str
        The report text.
    """
    text = format_block(result)
    print(text)
    return text


def _weighted_predict(values: np.ndarray, block_weights: np.ndarray) -> np.ndarray:
    """Return the weighted vote of the blocks, as R's ``.weighted_predict`` does.

    The blocks that predict the same value are grouped, and the group with
    the largest total weight wins; the cells with a tie are missing.

    The values have the shape (samples, classes, components, blocks).
    """
    samples, classes, components, blocks = values.shape
    out = np.full((samples, classes, components), np.nan)
    for component in range(components):
        for row in range(samples):
            for column in range(classes):
                groups: dict = {}
                for block in range(blocks):
                    value = values[row, column, component, block]
                    if np.isnan(value):
                        continue
                    groups.setdefault(float(value), []).append(block)
                if not groups:
                    continue
                totals = {
                    value: sum(block_weights[index] for index in members)
                    for value, members in groups.items()
                }
                best = max(totals.values())
                winners = [
                    value for value, total in totals.items() if total == best
                ]
                if len(winners) == 1:
                    out[row, column, component] = winners[0]
    return out


def predict_block(result: BlockResult, newdata, dist=("all",), **kwargs) -> dict:
    """Predict the response of new samples with a block model.

    Parameters
    ----------
    result : BlockResult
        The fitted model.
    newdata : dict
        The blocks of the new samples; a block can be missing or given in
        another order.
    dist : sequence of str, default=("all",)
        The distances of a discriminant model.

    Returns
    -------
    dict
        The predictions of every block, the averaged and the weighted
        predictions, the variates of the new samples and, for a discriminant
        model, the predicted classes and the votes.
    """
    if not isinstance(newdata, dict) or not newdata:
        raise ValueError("'newdata' should be a list of blocks")
    names = list(result.X)
    response_name = result.response_name
    if response_name is None:
        raise ValueError("the model does not have a response block")
    predictors = [name for name in names if name != response_name]
    matched = {}
    for name in predictors:
        if name in newdata:
            matched[name] = newdata[name]
    if not matched:
        raise ValueError(
            "Each entry of 'newdata' must have a unique name corresponding to "
            "a block of 'X'"
        )
    rows = None
    for name in predictors:
        if name in matched:
            rows = _as_block(matched[name], name)[0].shape[0]
            break
    prepared = {}
    for name in predictors:
        if name in matched:
            values, features, samples = _as_block(matched[name], name)
        else:
            # The blocks that are missing are replaced by zeros, as in R.
            values = np.zeros((rows, result.X[name].shape[1]))
            features = [f"{name}{index + 1}" for index in range(values.shape[1])]
            samples = []
        if values.shape[0] != rows:
            raise ValueError("All entries of 'newdata' must have the same number of rows")
        if name not in matched:
            # The blocks that are missing are replaced by zeros, and they are
            # not centred nor scaled, as in R.
            prepared[name] = values
            continue
        expected = list(result.X.columns) if hasattr(result.X, "columns") else None
        if expected is not None and list(features) != list(expected):
            raise ValueError(
                f"The set of features in 'X${name}' is different to "
                f"'newdata${name}'. Please ensure they have the same features."
            )
        centered = values - result.center[name]
        if result.scale:
            centered = centered / result.scale_values[name]
        prepared[name] = centered
    for name in predictors:
        if name not in matched:
            logger.warning(
                "Some blocks are missing in 'newdata'; the prediction is based "
                "on the following blocks only: %s",
                ", ".join(matched),
            )
    if result.is_da:
        # The outcome of a discriminant model is the indicator matrix of the
        # classes, as in R.
        response = np.asarray(result.ind_mat, dtype=float)
        scaled_response = np.asarray(result.scaled[response_name], dtype=float)
    else:
        response = np.asarray(result.X[response_name], dtype=float)
        scaled_response = np.asarray(result.scaled[response_name], dtype=float)
    means_y = response.mean(axis=0)
    scale_y = (
        response.std(axis=0, ddof=1) if result.scale else np.ones(response.shape[1])
    )
    components = min(result.ncomp[name] for name in predictors)
    predictions = {}
    variates = {}
    for name in predictors:
        train = result.scaled[name]
        train_variates = result.variates[name].to_numpy()
        loadings = result.loadings[name].to_numpy()
        projection = train.T @ train_variates
        cross = scaled_response.T @ train_variates
        blocks = []
        for component in range(1, result.ncomp[name] + 1):
            weights = loadings[:, :component]
            matrix = projection[:, :component].T @ weights
            coefficients = np.linalg.solve(matrix, cross.T[:component, :])
            blocks.append(prepared[name] @ weights @ coefficients)
        # Every component is scaled with the centre and the deviation of the
        # response, as R does; the result is indexed by sample, class and
        # component.
        blocks = [block * scale_y + means_y for block in blocks]
        predictions[name] = np.transpose(np.stack(blocks, axis=1), (0, 2, 1))
        estimated = prepared[name] @ loadings @ np.linalg.solve(
            projection.T @ loadings, np.eye(loadings.shape[1])
        )
        norms = np.sum(train_variates ** 2, axis=0)
        variates[name] = estimated * norms
    # The prediction of a block that is missing is not returned, as in R; the
    # averaged and the weighted predictions use every block, with the missing
    # ones replaced by zeros.
    present = [name for name in predictors if name in matched]
    output = {
        "predict": {name: predictions[name] for name in present},
        "variates": {name: variates[name] for name in present},
    }
    stacked = np.stack(
        [predictions[name][:, :, :components] for name in predictors], axis=3
    )
    output["AveragedPredict"] = stacked.mean(axis=3)
    if result.weights is not None:
        # The weight of a block is the mean of the weights of its
        # components, as the rowMeans of R does.
        weights = np.asarray(result.weights.to_numpy(), dtype=float).mean(axis=1)
        output["WeightedPredict"] = _weighted_predict(stacked, weights)
    if result.is_da:
        # The classes and the votes use the blocks that are given, as in R.
        stacked = np.stack(
            [predictions[name][:, :, :components] for name in present], axis=3
        )
        output.update(
            _predict_classes(result, stacked, output, dist=dist, predictors=present)
        )
    return output


def _predict_classes(result: BlockResult, stacked, output, dist, predictors) -> dict:
    """Return the predicted classes and the votes of a discriminant model."""
    levels = list(result.classes.cat.categories)
    classes = {}
    for distance in ("max.dist", "centroids.dist", "mahalanobis.dist"):
        if "all" not in dist and distance not in dist:
            continue
        per_block = {}
        for index, name in enumerate(predictors):
            values = stacked[:, :, :, index]
            variates = np.asarray(output["variates"][name], dtype=float)
            per_block[name] = _class_of_block(
                result, name, values, distance, levels, variates
            )
        classes[distance] = per_block
    votes = {}
    for distance, per_block in classes.items():
        votes[distance] = _majority_vote(per_block, result, levels)
    weighted = {}
    weights = np.asarray(result.weights.to_numpy(), dtype=float).mean(axis=1)
    for distance, per_block in classes.items():
        weighted[distance] = _weighted_vote(per_block, weights, levels)
    output["class"] = classes
    output["MajorityVote"] = votes
    output["WeightedVote"] = weighted
    return output


def _class_of_block(
    result, name, values, distance, levels, variates
) -> np.ndarray:
    """Return the class of every sample and component of one block.

    The values have the shape (samples, classes, components); the distances
    use the components up to the one that is classified, as the internal
    routine of mixOmics does.
    """
    samples = values.shape[0]
    components = values.shape[2]
    classes = np.empty((samples, components), dtype=object)
    indicator = np.asarray(result.ind_mat, dtype=float)
    for component in range(components):
        size = component + 1
        if distance == "max.dist":
            best = values[:, :, component].max(axis=1)
            for row in range(samples):
                winners = [
                    levels[index]
                    for index in range(len(levels))
                    if values[row, index, component] == best[row]
                ]
                classes[row, component] = "/".join(winners)
            continue
        train = result.variates[name].to_numpy()[:, :size]
        response = result.variates[result.response_name].to_numpy()[:, :size]
        predicted = variates[:, :size]
        centroids = np.array(
            [
                train[indicator[:, index] == 1].mean(axis=0)
                for index in range(len(levels))
            ]
        )
        if distance == "centroids.dist":
            distances = np.array(
                [
                    np.sum((predicted[row] - centroids) ** 2, axis=1)
                    for row in range(samples)
                ]
            )
        else:
            expected = indicator @ centroids
            residuals = train - expected
            covariance = residuals.T @ residuals / indicator.shape[0]
            inverse = np.linalg.inv(covariance)
            distances = np.array(
                [
                    np.sum(
                        (
                            (predicted[row] - centroids)
                            @ inverse
                            @ (predicted[row] - centroids).T
                        )
                        ** 2,
                        axis=1,
                    )
                    for row in range(samples)
                ]
            )
        for row in range(samples):
            best = distances[row].min()
            winners = [
                levels[index]
                for index in range(len(levels))
                if distances[row, index] == best
            ]
            classes[row, component] = "/".join(winners)
    return classes


def _weighted_vote(per_block, weights, levels) -> dict:
    """Return the weighted vote of the blocks, as R does.

    The blocks that predict the same class are grouped, and the group with the
    largest total weight wins; the samples with a tie are missing.
    """
    if not per_block:
        return {}
    names = list(per_block)
    first = per_block[names[0]]
    samples, components = first.shape
    votes = {}
    for component in range(components):
        column = []
        for row in range(samples):
            groups: dict = {}
            for index, name in enumerate(names):
                label = per_block[name][row, component]
                groups.setdefault(label, []).append(index)
            totals = {
                label: sum(weights[index] for index in members)
                for label, members in groups.items()
            }
            best = max(totals.values())
            winners = [
                label for label, total in totals.items() if total == best
            ]
            column.append(winners[0] if len(winners) == 1 else None)
        votes[f"comp{component + 1}"] = np.asarray(column, dtype=object)
    return votes


def _majority_vote(per_block, result, levels) -> dict:
    """Return the majority vote of the blocks of every distance."""
    if not per_block:
        return {}
    names = list(per_block)
    first = per_block[names[0]]
    samples, components = first.shape
    votes = {}
    for component in range(components):
        column = []
        for row in range(samples):
            counter = {}
            for name in names:
                label = per_block[name][row, component]
                counter[label] = counter.get(label, 0) + 1
            best = max(counter.values())
            winners = [key for key, value in counter.items() if value == best]
            column.append(winners[0] if len(winners) == 1 else None)
        votes[f"comp{component + 1}"] = np.asarray(column, dtype=object)
    return votes
