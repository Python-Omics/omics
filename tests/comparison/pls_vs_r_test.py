# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the PLS family against R/mixOmics."""

import numpy as np
import pandas as pd
import pytest

from pythomics.models import (
    logratio_transfo,
    near_zero_var,
    pls,
    plsda,
    spls,
    splsda,
)


def _r_bridge():
    ro = pytest.importorskip("rpy2").robjects
    R = ro.r
    R("suppressPackageStartupMessages(library(mixOmics))")
    if not bool(R("isTRUE(requireNamespace('mixOmics', quietly=TRUE))")):
        pytest.skip("mixOmics not available")

    def rmat(a):
        a = np.asarray(a, dtype=float)
        return ro.r.matrix(
            ro.FloatVector(a.ravel(order="F").tolist()),
            nrow=a.shape[0],
            ncol=a.shape[1],
        )

    return ro, R, rmat


def _compare_matrix(label, reference, candidate, atol=1e-10,
                    expected_sign_flips=()):
    reference = np.asarray(reference, dtype=float).copy()
    candidate = np.asarray(candidate, dtype=float).copy()
    if reference.ndim != 2:
        np.testing.assert_allclose(candidate, reference, atol=atol, rtol=0,
                                   err_msg=label)
        return
    measured = (
        np.flatnonzero(np.sum(reference * candidate, axis=0) < 0) + 1
    ).tolist()
    expected = list(expected_sign_flips)
    assert measured == expected, (
        f"{label}: measured sign flips {measured}, expected {expected}"
    )
    if expected:
        candidate[:, np.asarray(expected, dtype=int) - 1] *= -1
    np.testing.assert_allclose(candidate, reference, atol=atol, rtol=0, err_msg=label)


def _compare_common(pyfit, R, da=False, expected_sign_flips=None):
    expected_sign_flips = expected_sign_flips or {"X": [], "Y": []}
    np.testing.assert_allclose(
        pyfit.X, np.asarray(R("fit$X"), dtype=float), atol=1e-10, rtol=0,
        err_msg="X",
    )
    if da:
        np.testing.assert_array_equal(
            np.asarray(pyfit.classes), np.asarray(R("as.character(fit$Y)"))
        )
        _compare_matrix("ind.mat", np.asarray(R("fit$ind.mat")), pyfit.ind_mat)
    else:
        np.testing.assert_allclose(
            pyfit.Y, np.asarray(R("fit$Y"), dtype=float), atol=1e-10, rtol=0,
            err_msg="Y",
        )

    for pos, key in enumerate(("X", "Y")):
        _compare_matrix(
            f"variates {key}", np.asarray(R(f"fit$variates${key}")),
            pyfit.variates[key],
            expected_sign_flips=expected_sign_flips[key],
        )
        _compare_matrix(
            f"loadings {key}", np.asarray(R(f"fit$loadings${key}")),
            pyfit.loadings[key],
            expected_sign_flips=expected_sign_flips[key],
        )
        _compare_matrix(
            f"loadings.star {key}",
            np.asarray(R(f"fit$loadings.star[[{pos + 1}]]")),
            pyfit.loadings_star[key],
            expected_sign_flips=expected_sign_flips[key],
        )
        np.testing.assert_allclose(
            pyfit.prop_expl_var[key],
            np.asarray(R(f"fit$prop_expl_var${key}"), dtype=float),
            atol=1e-10,
            rtol=0,
            err_msg=f"prop_expl_var {key}",
        )

    _compare_matrix(
        "mat.c", np.asarray(R("fit$mat.c")), pyfit.mat_c,
        expected_sign_flips=expected_sign_flips["X"],
    )
    np.testing.assert_array_equal(
        pyfit.iter, np.asarray(R("fit$iter"), dtype=int)
    )
    np.testing.assert_allclose(
        pyfit.input_X, np.asarray(R("fit$input.X"), dtype=float),
        atol=0, rtol=0, err_msg="input.X",
    )
    if pyfit.nzv is None:
        assert bool(R("is.null(fit$nzv)"))
    else:
        np.testing.assert_array_equal(
            pyfit.nzv, np.asarray(R("fit$nzv$Position"), dtype=int) - 1
        )


@pytest.mark.r_oracle
@pytest.mark.parametrize("mode", ["regression", "canonical", "classic", "invariant"])
def test_pls_linnerud_matches_live_r(mode):
    _, R, rmat = _r_bridge()
    R("data(linnerud)")
    X = np.array(R("as.matrix(linnerud$exercise)"), dtype=float, copy=True)
    Y = np.array(R("as.matrix(linnerud$physiological)"), dtype=float, copy=True)

    R(
        "fit <- pls(as.matrix(linnerud$exercise), "
        "as.matrix(linnerud$physiological), ncomp=2, mode='%s', "
        "scale=TRUE, all.outputs=TRUE)" % mode
    )
    pyfit = pls(X, Y, ncomp=2, mode=mode, scale=True, all_outputs=True)
    _compare_common(pyfit, R)


@pytest.mark.r_oracle
def test_pls_near_zero_var_linnerud_matches_live_r():
    _, R, rmat = _r_bridge()
    R("data(linnerud)")
    X = np.array(R("as.matrix(linnerud$exercise)"), dtype=float, copy=True)
    Y = np.array(
        R("as.matrix(linnerud$physiological)"), dtype=float, copy=True
    )
    X_aug = np.column_stack([X, np.ones(X.shape[0])])
    R.assign("Xaug", rmat(X_aug))
    R("colnames(Xaug) <- c(colnames(linnerud$exercise), 'constant')")
    R(
        "fit <- pls(Xaug, as.matrix(linnerud$physiological), ncomp=2, "
        "scale=TRUE, near.zero.var=TRUE, all.outputs=TRUE)"
    )
    R("Rpred <- predict(fit, newdata=Xaug)")
    pyfit = pls(X_aug, Y, ncomp=2, near_zero_var=True)
    _compare_common(pyfit, R)
    predicted = pyfit.predict(X_aug)
    np.testing.assert_allclose(
        predicted["predict"], np.asarray(R("Rpred$predict"), dtype=float),
        atol=1e-10, rtol=0,
    )
    _compare_matrix(
        "nzv predict variates",
        np.asarray(R("Rpred$variates"), dtype=float),
        predicted["variates"],
        atol=1e-10,
    )


@pytest.mark.r_oracle
def test_pls_clr_linnerud_matches_live_r():
    _, R, rmat = _r_bridge()
    R("data(linnerud)")
    X = np.array(R("as.matrix(linnerud$exercise)"), dtype=float, copy=True)
    Y = np.array(
        R("as.matrix(linnerud$physiological)"), dtype=float, copy=True
    )
    X = X - X.min(axis=0) + 1.0
    R.assign("Xclr", rmat(X))
    R(
        "fit <- pls(Xclr, as.matrix(linnerud$physiological), ncomp=2, "
        "scale=TRUE, logratio='CLR', all.outputs=TRUE)"
    )
    pyfit = pls(X, Y, ncomp=2, logratio="CLR")
    _compare_common(pyfit, R)


@pytest.mark.r_oracle
def test_spls_linnerud_matches_live_r():
    _, R, rmat = _r_bridge()
    R("data(linnerud)")
    X = np.array(R("as.matrix(linnerud$exercise)"), dtype=float, copy=True)
    Y = np.array(R("as.matrix(linnerud$physiological)"), dtype=float, copy=True)

    R(
        "fit <- spls(as.matrix(linnerud$exercise), "
        "as.matrix(linnerud$physiological), ncomp=2, keepX=c(2, 1), "
        "keepY=c(3, 2), scale=TRUE, all.outputs=TRUE)"
    )
    pyfit = spls(
        X, Y, ncomp=2, keep_x=[2, 1], keep_y=[3, 2], scale=True,
        all_outputs=True,
    )
    _compare_common(pyfit, R)


@pytest.mark.r_oracle
def test_pls_nutrimouse_matches_live_r():
    _, R, rmat = _r_bridge()
    R("data(nutrimouse)")
    X = np.array(R("as.matrix(nutrimouse$lipid)"), dtype=float, copy=True)
    Y = np.array(R("as.matrix(nutrimouse$gene)"), dtype=float, copy=True)

    R(
        "fit <- pls(as.matrix(nutrimouse$lipid), as.matrix(nutrimouse$gene), "
        "ncomp=2, scale=TRUE, all.outputs=TRUE)"
    )
    pyfit = pls(X, Y, ncomp=2, scale=True, all_outputs=True)
    _compare_common(pyfit, R)


@pytest.mark.r_oracle
def test_plsda_nutrimouse_matches_live_r():
    _, R, rmat = _r_bridge()
    R("data(nutrimouse)")
    X = np.array(R("as.matrix(nutrimouse$gene)"), dtype=float, copy=True)
    y = np.array(R("as.character(nutrimouse$diet)"), dtype=str, copy=True)

    R(
        "fit <- plsda(as.matrix(nutrimouse$gene), nutrimouse$diet, ncomp=2, "
        "scale=TRUE, all.outputs=TRUE)"
    )
    pyfit = plsda(X, y, ncomp=2, scale=True, all_outputs=True)
    _compare_common(
        pyfit, R, da=True,
        expected_sign_flips={"X": [2], "Y": [2]},
    )


@pytest.mark.r_oracle
def test_splsda_nutrimouse_matches_live_r():
    _, R, rmat = _r_bridge()
    R("data(nutrimouse)")
    X = np.array(R("as.matrix(nutrimouse$gene)"), dtype=float, copy=True)
    y = np.array(R("as.character(nutrimouse$diet)"), dtype=str, copy=True)

    R(
        "fit <- splsda(as.matrix(nutrimouse$gene), nutrimouse$diet, ncomp=2, "
        "keepX=c(10, 5), scale=TRUE, all.outputs=TRUE)"
    )
    pyfit = splsda(
        X, y, ncomp=2, keep_x=[10, 5], scale=True, all_outputs=True
    )
    _compare_common(pyfit, R, da=True)


def _r_classes(R, expr):
    values = np.array(R(f"as.character({expr})"), dtype=str, copy=True)
    levels = [str(level) for level in R(f"levels({expr})")]
    return pd.Categorical(values, categories=levels)


@pytest.mark.r_oracle
def test_plsda_srbct_matches_live_r():
    _, R, _ = _r_bridge()
    R("data(srbct)")
    X = np.array(R("as.matrix(srbct$gene)"), dtype=float, copy=True)
    y = _r_classes(R, "srbct$class")

    R(
        "fit <- plsda(as.matrix(srbct$gene), srbct$class, ncomp=2, "
        "scale=TRUE, all.outputs=TRUE)"
    )
    pyfit = plsda(X, y, ncomp=2, scale=True, all_outputs=True)
    _compare_common(
        pyfit, R, da=True,
        expected_sign_flips={"X": [2], "Y": [2]},
    )


@pytest.mark.r_oracle
def test_splsda_srbct_matches_live_r():
    _, R, _ = _r_bridge()
    R("data(srbct)")
    X = np.array(R("as.matrix(srbct$gene)"), dtype=float, copy=True)
    y = _r_classes(R, "srbct$class")

    R(
        "fit <- splsda(as.matrix(srbct$gene), srbct$class, ncomp=2, "
        "keepX=c(10, 5), scale=TRUE, all.outputs=TRUE)"
    )
    pyfit = splsda(
        X, y, ncomp=2, keep_x=[10, 5], scale=True, all_outputs=True
    )
    _compare_common(pyfit, R, da=True)


@pytest.mark.r_oracle
def test_plsda_diverse16s_matches_live_r():
    _, R, _ = _r_bridge()
    R("data(diverse.16S)")
    X = np.array(
        R("as.matrix(diverse.16S$data.TSS)"), dtype=float, copy=True
    )
    y = _r_classes(R, "diverse.16S$bodysite")

    R(
        "fit <- plsda(as.matrix(diverse.16S$data.TSS), "
        "diverse.16S$bodysite, ncomp=2, scale=TRUE, logratio='CLR', "
        "all.outputs=TRUE)"
    )
    pyfit = plsda(X, y, ncomp=2, scale=True, logratio="CLR",
                  all_outputs=True)
    _compare_common(pyfit, R, da=True)


@pytest.mark.r_oracle
def test_splsda_diverse16s_matches_live_r():
    _, R, _ = _r_bridge()
    R("data(diverse.16S)")
    X = np.array(
        R("as.matrix(diverse.16S$data.TSS)"), dtype=float, copy=True
    )
    y = _r_classes(R, "diverse.16S$bodysite")

    R(
        "fit <- splsda(as.matrix(diverse.16S$data.TSS), "
        "diverse.16S$bodysite, ncomp=2, keepX=c(10, 5), scale=TRUE, "
        "logratio='CLR', all.outputs=TRUE)"
    )
    pyfit = splsda(
        X, y, ncomp=2, keep_x=[10, 5], scale=True, logratio="CLR",
        all_outputs=True,
    )
    _compare_common(pyfit, R, da=True)


def _dataframes_from_r(R, X_expr, Y_expr):
    X = np.array(R(X_expr), dtype=float, copy=True)
    Y = np.array(R(Y_expr), dtype=float, copy=True)
    x_columns = [str(value) for value in R(f"colnames({X_expr})")]
    y_columns = [str(value) for value in R(f"colnames({Y_expr})")]
    return (
        pd.DataFrame(X, columns=x_columns),
        pd.DataFrame(Y, columns=y_columns),
        X,
        Y,
    )


@pytest.mark.r_oracle
def test_pls_methods_linnerud_matches_live_r():
    _, R, _ = _r_bridge()
    R("data(linnerud)")
    Xdf, Ydf, _, _ = _dataframes_from_r(
        R, "as.matrix(linnerud$exercise)", "as.matrix(linnerud$physiological)"
    )
    R(
        "fit <- pls(as.matrix(linnerud$exercise), "
        "as.matrix(linnerud$physiological), ncomp=3, scale=TRUE, "
        "all.outputs=TRUE)"
    )
    R("vipfit <- vip(fit)")
    R("sfit <- summary(fit)")
    pyfit = pls(Xdf, Ydf, ncomp=3)

    vip_table = pyfit.vip()
    np.testing.assert_allclose(
        vip_table.to_numpy(), np.asarray(R("vipfit"), dtype=float),
        atol=1e-10, rtol=0,
    )
    np.testing.assert_array_equal(
        vip_table.index.to_numpy(), np.asarray(R("rownames(vipfit)"), dtype=str)
    )

    selected = pyfit.select_var(comp=2)
    for block in ("X", "Y"):
        np.testing.assert_array_equal(
            selected[block]["name"],
            np.asarray(R(f"selectVar(fit, comp=2)${block}$name"), dtype=str),
        )
        np.testing.assert_allclose(
            selected[block]["value"].to_numpy().ravel(),
            np.asarray(
                R(f"selectVar(fit, comp=2)${block}$value$value.var"),
                dtype=float,
            ),
            atol=1e-10,
            rtol=0,
        )

    summary = pyfit.summary()
    for block in ("X", "Y"):
        for kind in ("own", "opp"):
            for source, target in (
                (f"Cm.{block}", getattr(summary, f"Cm_{block}")),
                (f"Rd.{block}", getattr(summary, f"Rd_{block}")),
            ):
                np.testing.assert_allclose(
                    target[kind].to_numpy(),
                    np.asarray(R(f"sfit${source}${kind}"), dtype=float),
                    atol=1e-10,
                    rtol=0,
                )
    np.testing.assert_allclose(
        summary.VIP.to_numpy(), np.asarray(R("sfit$VIP"), dtype=float),
        atol=1e-10, rtol=0,
    )


@pytest.mark.r_oracle
def test_spls_methods_linnerud_matches_live_r():
    _, R, _ = _r_bridge()
    R("data(linnerud)")
    Xdf, Ydf, _, _ = _dataframes_from_r(
        R, "as.matrix(linnerud$exercise)", "as.matrix(linnerud$physiological)"
    )
    R(
        "fit <- spls(as.matrix(linnerud$exercise), "
        "as.matrix(linnerud$physiological), ncomp=2, keepX=c(2, 1), "
        "keepY=c(3, 2), scale=TRUE, all.outputs=TRUE)"
    )
    R("vipfit <- vip(fit)")
    pyfit = spls(Xdf, Ydf, ncomp=2, keep_x=[2, 1], keep_y=[3, 2])

    np.testing.assert_allclose(
        pyfit.vip().to_numpy(), np.asarray(R("vipfit"), dtype=float),
        atol=1e-10, rtol=0,
    )
    selected = pyfit.select_var(comp=1)
    for block in ("X", "Y"):
        np.testing.assert_array_equal(
            selected[block]["name"],
            np.asarray(R(f"selectVar(fit, comp=1)${block}$name"), dtype=str),
        )
    assert pyfit.summary().method == "spls"


@pytest.mark.r_oracle
def test_predict_pls_linnerud_matches_live_r():
    _, R, rmat = _r_bridge()
    R("data(linnerud)")
    Xdf, Ydf, X, _ = _dataframes_from_r(
        R, "as.matrix(linnerud$exercise)", "as.matrix(linnerud$physiological)"
    )
    new = X[::3].copy()
    R("newdata <- linnerud$exercise[seq(1, nrow(linnerud$exercise), by=3), ]")
    R(
        "fit <- pls(as.matrix(linnerud$exercise), "
        "as.matrix(linnerud$physiological), ncomp=3, scale=TRUE, "
        "all.outputs=TRUE)"
    )
    R("Rpred <- predict(fit, newdata=as.matrix(newdata))")
    pyfit = pls(Xdf, Ydf, ncomp=3)
    predicted = pyfit.predict(
        pd.DataFrame(new, columns=Xdf.columns, index=R("rownames(newdata)"))
    )

    np.testing.assert_allclose(
        predicted["predict"], np.asarray(R("Rpred$predict"), dtype=float),
        atol=1e-10, rtol=0,
    )
    _compare_matrix(
        "predict variates", np.asarray(R("Rpred$variates"), dtype=float),
        predicted["variates"], atol=1e-10,
    )
    np.testing.assert_allclose(
        predicted["B.hat"], np.asarray(R("Rpred$B.hat"), dtype=float),
        atol=1e-10, rtol=0,
    )


@pytest.mark.r_oracle
def test_near_zero_var_matches_live_r():
    _, R, rmat = _r_bridge()
    values = np.ones((100, 5))
    values[:, 1] = 2.0
    values[0, 1] = 1.0
    values[:, 2] = np.repeat(np.arange(50), 2)
    values[:, 3] = np.repeat(np.arange(25), 4)
    values[:, 4] = np.repeat(np.arange(20), 5)
    R.assign("M", rmat(values))
    R("nzv <- nearZeroVar(M)")

    result = near_zero_var(values)
    np.testing.assert_array_equal(
        result.position, np.asarray(R("nzv$Position"), dtype=int) - 1
    )
    np.testing.assert_allclose(
        result.metrics["freqRatio"].to_numpy(),
        np.asarray(R("nzv$Metrics$freqRatio"), dtype=float),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.metrics["percentUnique"].to_numpy(),
        np.asarray(R("nzv$Metrics$percentUnique"), dtype=float),
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.r_oracle
def test_logratio_clr_matches_live_r():
    _, R, rmat = _r_bridge()
    values = np.array(
        [[1.0, 2.0, 4.0, 8.0], [3.0, 9.0, 1.0, 1.5], [0.5, 1.5, 2.5, 4.5]]
    )
    R.assign("M", rmat(values))
    R("clr <- logratio.transfo(M, logratio='CLR')")
    transformed = logratio_transfo(values, logratio="CLR")
    np.testing.assert_allclose(
        transformed, np.asarray(R("clr"), dtype=float), atol=1e-12, rtol=0
    )


@pytest.mark.r_oracle
def test_predict_plsda_nutrimouse_matches_live_r():
    _, R, _ = _r_bridge()
    R("data(nutrimouse)")
    X = np.array(R("as.matrix(nutrimouse$gene)"), dtype=float, copy=True)
    y = np.array(R("as.character(nutrimouse$diet)"), dtype=str, copy=True)
    x_columns = [str(value) for value in R("colnames(nutrimouse$gene)")]
    new = X[::8].copy()
    n_new = new.shape[0]

    R(
        "fit <- plsda(as.matrix(nutrimouse$gene), nutrimouse$diet, ncomp=2, "
        "scale=TRUE, all.outputs=TRUE)"
    )
    R("newdata <- nutrimouse$gene[seq(1, nrow(nutrimouse$gene), by=8), ]")
    R("Rpred <- predict(fit, newdata=as.matrix(newdata), dist='all')")
    pyfit = plsda(pd.DataFrame(X, columns=x_columns), y, ncomp=2)
    predicted = pyfit.predict(
        pd.DataFrame(new, columns=x_columns, index=R("rownames(newdata)"))
    )

    np.testing.assert_allclose(
        predicted["predict"], np.asarray(R("Rpred$predict"), dtype=float),
        atol=1e-10, rtol=0,
    )
    _compare_matrix(
        "plsda predict variates",
        np.asarray(R("Rpred$variates"), dtype=float),
        predicted["variates"],
        atol=1e-10,
        expected_sign_flips=[2],
    )
    np.testing.assert_allclose(
        predicted["B.hat"], np.asarray(R("Rpred$B.hat"), dtype=float),
        atol=1e-10, rtol=0,
    )
    _compare_matrix(
        "plsda centroids", np.asarray(R("Rpred$centroids"), dtype=float),
        predicted["centroids"], atol=1e-10,
        expected_sign_flips=[2],
    )
    for dist in ("max.dist", "centroids.dist", "mahalanobis.dist"):
        reference = np.asarray(
            R(f"Rpred$class${dist}"), dtype=str
        ).reshape(n_new, 2, order="F")
        np.testing.assert_array_equal(predicted["class"][dist], reference)
