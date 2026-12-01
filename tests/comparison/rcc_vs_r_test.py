# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Comparación de ``rcc`` contra R/mixOmics.

Por defecto se usan los números generados por
``tests/comparison/r_reference/generate_rcc_fixtures.R``. Los tests marcados con
``r_oracle`` comparan en vivo con R (rpy2 + mixOmics).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pythomics.models import explained_variance, rcc

FIXTURE_PATH = Path(__file__).parent / "r_reference" / "rcc_fixtures.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _matrix(data):
    return np.asarray(data, dtype=float)


def _align_sign(reference, candidate):
    """Flip each column of ``candidate`` to match ``reference``'s sign."""
    reference = np.asarray(reference, dtype=float).copy()
    candidate = np.asarray(candidate, dtype=float).copy()
    for j in range(reference.shape[1]):
        if float(np.dot(reference[:, j], candidate[:, j])) < 0:
            candidate[:, j] *= -1
    return reference, candidate


def _compare_fixture_case(dataset, case):
    block = FIXTURE[dataset]
    X = _matrix(block["X"])
    Y = _matrix(block["Y"])
    expected = block["rcc"][case]
    if case == "shrinkage":
        method, l1, l2 = "shrinkage", 0.0, 0.0
    else:
        method = "ridge"
        l1 = l2 = float(case.removeprefix("ridge_"))
    result = rcc(X, Y, ncomp=expected["ncomp"], method=method,
                 lambda1=l1, lambda2=l2)

    np.testing.assert_allclose(result.cor, expected["cor"], atol=1e-8, rtol=0)
    for label, ref, got in (
        ("loadings X", expected["xcoef"], result.xcoef),
        ("loadings Y", expected["ycoef"], result.ycoef),
        ("variates X", expected["variates_x"], result.variates_x),
        ("variates Y", expected["variates_y"], result.variates_y),
    ):
        ref, got = _align_sign(ref, got)
        np.testing.assert_allclose(got, ref, atol=1e-8, rtol=0, err_msg=label)
    np.testing.assert_allclose(
        result.prop_expl_var_x.to_numpy(), expected["prop_expl_var_x"], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        result.prop_expl_var_y.to_numpy(), expected["prop_expl_var_y"], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        [result.lambda1, result.lambda2], expected["lambda"], atol=1e-6, rtol=0
    )


@pytest.mark.parametrize(
    ("dataset", "case"),
    [
        ("linnerud", "ridge_0"),
        ("linnerud", "ridge_0.1"),
        ("linnerud", "ridge_1"),
        ("linnerud", "shrinkage"),
        ("nutrimouse", "ridge_0.001"),
        ("nutrimouse", "ridge_0.1"),
        ("nutrimouse", "ridge_1"),
        ("nutrimouse", "shrinkage"),
    ],
)
def test_rcc_matches_r_fixture(dataset, case):
    _compare_fixture_case(dataset, case)


def test_explained_variance_matches_r_fixture_with_nan():
    case = FIXTURE["explained_variance"]
    data = _matrix(case["data"])
    variates = _matrix(case["variates"])
    data[0, 1] = np.nan
    data[3, 0] = np.nan
    got = explained_variance(data, variates, case["ncomp"]).to_numpy()
    np.testing.assert_allclose(got, case["expected"], atol=1e-8, rtol=0)


def _r_bridge():
    ro = pytest.importorskip("rpy2").robjects
    R = ro.r
    R("suppressPackageStartupMessages(library(mixOmics))")
    if not bool(R("isTRUE(requireNamespace('mixOmics', quietly=TRUE))")):
        pytest.skip("mixOmics no disponible")

    def rmat(a):
        a = np.asarray(a, dtype=float)
        return ro.r.matrix(
            ro.FloatVector(a.ravel(order="F").tolist()),
            nrow=a.shape[0], ncol=a.shape[1],
        )

    return ro, R, rmat


@pytest.mark.r_oracle
@pytest.mark.parametrize(
    ("dataset", "expr", "method", "l1", "l2"),
    [
        ("linnerud", "linnerud", "ridge", 0.1, 0.1),
        ("linnerud", "linnerud", "shrinkage", 0.0, 0.0),
        ("nutrimouse", "nutrimouse", "ridge", 1.0, 1.0),
        ("nutrimouse", "nutrimouse", "shrinkage", 0.0, 0.0),
    ],
)
def test_rcc_matches_live_r(dataset, expr, method, l1, l2):
    _, R, rmat = _r_bridge()
    R("data(linnerud); data(nutrimouse)")
    if expr == "linnerud":
        X = np.array(R("as.matrix(linnerud$exercise)"), dtype=float, copy=True)
        Y = np.array(R("as.matrix(linnerud$physiological)"), dtype=float, copy=True)
    else:
        X = np.array(R("as.matrix(nutrimouse$lipid)"), dtype=float, copy=True)
        Y = np.array(R("as.matrix(nutrimouse$gene)"), dtype=float, copy=True)

    rfit = R("rcc")(rmat(X), rmat(Y), ncomp=3, method=method,
                    lambda1=l1, lambda2=l2)
    pyfit = rcc(X, Y, ncomp=3, method=method, lambda1=l1, lambda2=l2)

    np.testing.assert_allclose(
        pyfit.cor, np.asarray(rfit.rx2("cor"), dtype=float), atol=1e-8, rtol=0
    )
    for label, rkey, pyvalue in (
        ("loadings X", "X", pyfit.xcoef),
        ("loadings Y", "Y", pyfit.ycoef),
    ):
        ref = np.asarray(rfit.rx2("loadings").rx2(rkey), dtype=float)
        ref, got = _align_sign(ref, pyvalue)
        np.testing.assert_allclose(got, ref, atol=1e-8, rtol=0, err_msg=label)
    for label, rkey, pyvalue in (
        ("variates X", "X", pyfit.variates_x),
        ("variates Y", "Y", pyfit.variates_y),
    ):
        ref = np.asarray(rfit.rx2("variates").rx2(rkey), dtype=float)
        ref, got = _align_sign(ref, pyvalue)
        np.testing.assert_allclose(got, ref, atol=1e-8, rtol=0, err_msg=label)
    for rkey, pyvalue in (
        ("X", pyfit.prop_expl_var_x.to_numpy()),
        ("Y", pyfit.prop_expl_var_y.to_numpy()),
    ):
        ref = np.asarray(rfit.rx2("prop_expl_var").rx2(rkey), dtype=float)
        np.testing.assert_allclose(pyvalue, ref, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        [pyfit.lambda1, pyfit.lambda2],
        np.asarray(rfit.rx2("lambda"), dtype=float),
        atol=1e-6, rtol=0,
    )


@pytest.mark.r_oracle
def test_explained_variance_matches_live_r_with_nan():
    _, R, rmat = _r_bridge()
    case = FIXTURE["explained_variance"]
    data = _matrix(case["data"])
    variates = _matrix(case["variates"])
    data[0, 1] = np.nan
    data[3, 0] = np.nan
    expected = np.asarray(
        R("mixOmics:::explained_variance")(rmat(data), rmat(variates), 2), dtype=float
    )
    got = explained_variance(data, variates, 2).to_numpy()
    np.testing.assert_allclose(got, expected, atol=1e-8, rtol=0)
