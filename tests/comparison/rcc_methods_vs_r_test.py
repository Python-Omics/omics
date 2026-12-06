# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live rpy2 comparison of RCC summary/plot methods against R/mixOmics."""

import numpy as np
import pandas as pd
import pytest

from pythomics.models.rcc import rcc
from pythomics.models.rcc_methods import (
    cim_rcc_matrix,
    indiv_coordinates_rcc,
    loadings_rcc,
    summary_rcc,
    var_coordinates_rcc,
)


def _r_bridge():
    ro = pytest.importorskip("rpy2").robjects
    R = ro.r
    R("suppressPackageStartupMessages(library(mixOmics))")
    R("data(linnerud); data(nutrimouse)")

    def rmat(matrix):
        matrix = np.asarray(matrix, dtype=float)
        return ro.r.matrix(
            ro.FloatVector(matrix.ravel(order="F").tolist()),
            nrow=matrix.shape[0],
            ncol=matrix.shape[1],
        )

    return R, rmat


def _align_sign(reference, candidate):
    reference = np.asarray(reference, dtype=float).copy()
    candidate = np.asarray(candidate, dtype=float).copy()
    for index in range(reference.shape[1]):
        if float(np.dot(reference[:, index], candidate[:, index])) < 0:
            candidate[:, index] *= -1
    return reference, candidate


@pytest.mark.r_oracle
@pytest.mark.parametrize(
    ("dataset", "x_expr", "y_expr", "lambda1", "lambda2"),
    (
        (
            "linnerud",
            "as.matrix(linnerud$exercise)",
            "as.matrix(linnerud$physiological)",
            0.1,
            0.1,
        ),
        (
            "nutrimouse",
            "as.matrix(nutrimouse$lipid)",
            "as.matrix(nutrimouse$gene)",
            0.064,
            0.008,
        ),
    ),
)
def test_rcc_methods_match_live_r(dataset, x_expr, y_expr, lambda1, lambda2):
    R, rmat = _r_bridge()
    X = np.array(R(x_expr), dtype=float, copy=True)
    Y = np.array(R(y_expr), dtype=float, copy=True)
    rfit = R("rcc")(rmat(X), rmat(Y), ncomp=3, lambda1=lambda1, lambda2=lambda2)
    pyfit = rcc(X, Y, ncomp=3, lambda1=lambda1, lambda2=lambda2)

    for block, attr in (("X", "variates_x"), ("Y", "variates_y")):
        r_var = np.asarray(rfit.rx2("variates").rx2(block), dtype=float)
        _, aligned = _align_sign(r_var, getattr(pyfit, attr))
        setattr(pyfit, attr, aligned)
        coef_attr = "xcoef" if block == "X" else "ycoef"
        r_coef = np.asarray(rfit.rx2("loadings").rx2(block), dtype=float)
        _, aligned_coef = _align_sign(r_coef, getattr(pyfit, coef_attr))
        setattr(pyfit, coef_attr, aligned_coef)

    rsum = R("summary")(rfit)
    pysum = summary_rcc(pyfit)
    np.testing.assert_allclose(pysum.cor, np.asarray(rsum.rx2("can.cor"), dtype=float), atol=1e-8)
    for key, rkey in (("Cm.X", "Cm.X"), ("Cm.Y", "Cm.Y")):
        for side in ("own", "opp"):
            expected = np.asarray(rsum.rx2(rkey).rx2(side), dtype=float)
            actual = pysum.communalities[key][side].to_numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-8, err_msg=f"{key} {side}")

    R("pdf(NULL)")
    r_cim = R("cim")(rfit, comp=R("1:2"), cluster="none")
    R("dev.off()")
    np.testing.assert_allclose(
        cim_rcc_matrix(pyfit, comp=(1, 2)).to_numpy(),
        np.asarray(r_cim.rx2("mat"), dtype=float),
        atol=1e-8,
    )

    R("pdf(NULL)")
    r_var = R("plotVar")(rfit, comp=R("1:2"), plot=False)
    R("dev.off()")
    py_var = var_coordinates_rcc(pyfit, comp=(1, 2))
    np.testing.assert_allclose(py_var["x"], np.asarray(r_var.rx2("x"), dtype=float), atol=1e-8)
    np.testing.assert_allclose(py_var["y"], np.asarray(r_var.rx2("y"), dtype=float), atol=1e-8)

    R("pdf(NULL)")
    r_ind = R("plotIndiv")(rfit, comp=R("1:2"), **{"rep.space": "XY-variate", "style": "graphics"})
    R("dev.off()")
    py_ind = indiv_coordinates_rcc(pyfit, comp=(1, 2), rep_space="XY-variate")
    np.testing.assert_allclose(py_ind["x"], np.asarray(r_ind.rx2("df").rx2("x"), dtype=float), atol=1e-8)
    np.testing.assert_allclose(py_ind["y"], np.asarray(r_ind.rx2("df").rx2("y"), dtype=float), atol=1e-8)

    r_load = R("mixOmics:::get.name.and.value")(rfit.rx2("loadings").rx2("X"), 1)
    py_load = loadings_rcc(pyfit, block="X", comp=1)
    assert len(py_load) == len(r_load.rx2("name"))
    np.testing.assert_allclose(
        py_load["value"].to_numpy(),
        np.asarray(r_load.rx2("value").rx2("value.var"), dtype=float),
        atol=1e-8,
    )

    np.testing.assert_allclose(
        var_coordinates_rcc(pyfit, comp=(1, 2))["x"].to_numpy(),
        py_var["x"].to_numpy(),
        atol=1e-12,
    )


@pytest.mark.r_oracle
@pytest.mark.parametrize(
    ("dataset", "x_expr", "y_expr", "lambda1", "lambda2"),
    (
        (
            "linnerud",
            "as.matrix(linnerud$exercise)",
            "as.matrix(linnerud$physiological)",
            0.1,
            0.1,
        ),
        (
            "nutrimouse",
            "as.matrix(nutrimouse$lipid)",
            "as.matrix(nutrimouse$gene)",
            0.064,
            0.008,
        ),
    ),
)
def test_plot_loadings_with_registered_selectvar_rcc_matches_r(
    dataset, x_expr, y_expr, lambda1, lambda2
):
    R, rmat = _r_bridge()
    X = np.array(R(x_expr), dtype=float, copy=True)
    Y = np.array(R(y_expr), dtype=float, copy=True)
    x_names = [str(name) for name in R("colnames")(R(x_expr))]
    y_names = [str(name) for name in R("colnames")(R(y_expr))]
    R.assign("rcc_X", rmat(X))
    R.assign("rcc_Y", rmat(Y))
    R(f"colnames(rcc_X) <- colnames({x_expr})")
    R(f"colnames(rcc_Y) <- colnames({y_expr})")
    rfit = R("rcc")(R("rcc_X"), R("rcc_Y"), ncomp=3, lambda1=lambda1, lambda2=lambda2)
    pyfit = rcc(
        pd.DataFrame(X, columns=x_names),
        pd.DataFrame(Y, columns=y_names),
        ncomp=3,
        lambda1=lambda1,
        lambda2=lambda2,
    )
    for block, attr in (("X", "variates_x"), ("Y", "variates_y")):
        r_var = np.asarray(rfit.rx2("variates").rx2(block), dtype=float)
        _, aligned = _align_sign(r_var, getattr(pyfit, attr))
        setattr(pyfit, attr, aligned)
        coef_attr = "xcoef" if block == "X" else "ycoef"
        r_coef = np.asarray(rfit.rx2("loadings").rx2(block), dtype=float)
        _, aligned_coef = _align_sign(r_coef, getattr(pyfit, coef_attr))
        setattr(pyfit, coef_attr, aligned_coef)

    R("selectVar.rcc <- mixOmics:::selectVar.mixo_pls")
    selected = R("selectVar")(rfit, comp=1)
    for block in ("X", "Y"):
        R("pdf(NULL)")
        contributions = R("plotLoadings")(rfit, comp=1, block=block)
        R("dev.off()")
        expected = contributions.rx2(block)
        names = [str(name) for name in selected.rx2(block).rx2("name")]
        values = np.asarray(expected.rx2("importance"), dtype=float)
        actual = loadings_rcc(pyfit, block=block, comp=1)
        assert [str(name) for name in actual["variable"]] == names
        np.testing.assert_allclose(
            actual["value"].to_numpy(), values, atol=1e-8, rtol=0
        )
