# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live R-oracle checks for the deterministic PLS NaN contract."""

import numpy as np
import pandas as pd
import pytest

from pythomics.models import near_zero_var, pls, plsda, spls, splsda
from pythomics.models.mint_helpers import deflation
from pythomics.tools import impute_nipals, nipals

from pls_vs_r_nan_fixture_test import (
    ATOL,
    EXPECTED_SIGN_FLIPS,
    FIXTURE,
    _apply_sign_flips,
    _array,
    _fit_case,
    _matrix,
    _measure_sign_flips,
)


def _r_runtime():
    ro = pytest.importorskip("rpy2").robjects
    R = ro.r
    R("suppressPackageStartupMessages(library(mixOmics))")
    return ro, R


def _assign_matrix(ro, R, name, values, row_names, col_names):
    values = np.asarray(values, dtype=float)
    R.assign(
        name,
        ro.r.matrix(
            ro.FloatVector(values.ravel(order="F").tolist()),
            nrow=values.shape[0],
            ncol=values.shape[1],
        ),
    )
    R.assign(f"{name}_rows", ro.StrVector([str(value) for value in row_names]))
    R.assign(f"{name}_cols", ro.StrVector([str(value) for value in col_names]))
    R(f"dimnames({name}) <- list({name}_rows, {name}_cols)")


def _fit_in_r(ro, R, key):
    entry = FIXTURE["cases"][key]
    reference = entry["fit"]
    data = FIXTURE["data"]
    _assign_matrix(
        ro,
        R,
        "Xna",
        _matrix(entry["X"]),
        data["sample_names"],
        data["x_names"],
    )
    model = entry["model"]
    if model in ("pls", "spls"):
        _assign_matrix(
            ro,
            R,
            "Yna",
            _matrix(entry["Y"]),
            data["sample_names"],
            data["y_names"],
        )
    else:
        R.assign("classes_na", ro.StrVector(entry["Y"]))
        R.assign("class_levels_na", ro.StrVector(data["class_levels"]))
        R("classes_na <- factor(classes_na, levels=class_levels_na)")

    keep_x = reference["keep_x"]
    keep_y = reference["keep_y"]
    mode = reference["mode"]
    ncomp = int(reference["ncomp"])
    scale = "TRUE" if reference["scale"] else "FALSE"
    near_zero_var = "TRUE" if entry["near_zero_var"] else "FALSE"
    if model == "pls":
        R(
            f"set.seed({FIXTURE['meta']['svd_seed']}); "
            f"fit <- pls(Xna, Yna, ncomp={ncomp}, mode='{mode}', scale={scale}, "
            f"near.zero.var={near_zero_var}, all.outputs=TRUE)"
        )
    elif model == "spls":
        keep_x_r = ",".join(str(int(value)) for value in keep_x)
        keep_y_r = ",".join(str(int(value)) for value in keep_y)
        R(
            f"set.seed({FIXTURE['meta']['svd_seed']}); "
            f"fit <- spls(Xna, Yna, ncomp={ncomp}, keepX=c({keep_x_r}), "
            f"keepY=c({keep_y_r}), mode='{mode}', scale={scale}, "
            "all.outputs=TRUE)"
        )
    elif model == "plsda":
        R(
            f"set.seed({FIXTURE['meta']['svd_seed']}); "
            f"fit <- plsda(Xna, classes_na, ncomp={ncomp}, scale={scale}, "
            "all.outputs=TRUE)"
        )
    else:
        keep_x_r = ",".join(str(int(value)) for value in keep_x)
        R(
            f"set.seed({FIXTURE['meta']['svd_seed']}); "
            f"fit <- splsda(Xna, classes_na, ncomp={ncomp}, "
            f"keepX=c({keep_x_r}), scale={scale}, all.outputs=TRUE)"
        )


def _assert_close(actual, expected):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        atol=ATOL,
        rtol=0,
        equal_nan=True,
    )


@pytest.mark.r_oracle
@pytest.mark.parametrize("key", sorted(FIXTURE["cases"]))
def test_nan_fit_matches_live_r(key):
    ro, R = _r_runtime()
    _fit_in_r(ro, R, key)
    entry = FIXTURE["cases"][key]
    result = _fit_case(key)
    measured = _measure_sign_flips(result, entry["fit"])
    expected = EXPECTED_SIGN_FLIPS[key]
    assert measured == expected, (
        f"{key}: measured sign flips {measured}, expected {expected}"
    )
    result = _apply_sign_flips(result, expected)

    _assert_close(result.X, np.asarray(R("fit$X"), dtype=float))
    if result.is_da:
        np.testing.assert_array_equal(
            np.asarray(result.classes, dtype=str),
            np.asarray(R("as.character(fit$Y)"), dtype=str),
        )
        _assert_close(result.ind_mat, np.asarray(R("fit$ind.mat"), dtype=float))
    else:
        _assert_close(result.Y, np.asarray(R("fit$Y"), dtype=float))
    for block, position in (("X", 1), ("Y", 2)):
        _assert_close(
            result.variates[block],
            np.asarray(R(f"fit$variates${block}"), dtype=float),
        )
        _assert_close(
            result.loadings[block],
            np.asarray(R(f"fit$loadings${block}"), dtype=float),
        )
        _assert_close(
            result.loadings_star[block],
            np.asarray(R(f"fit$loadings.star[[{position}]]"), dtype=float),
        )
        _assert_close(
            result.prop_expl_var[block],
            np.asarray(R(f"fit$prop_expl_var${block}"), dtype=float),
        )
    _assert_close(result.input_X, np.asarray(R("fit$input.X"), dtype=float))
    _assert_close(result.mat_c, np.asarray(R("fit$mat.c"), dtype=float))

    if "prediction" in entry:
        prediction = entry["prediction"]
        new_values = _matrix(prediction["newdata"])
        new_names = [f"new{i + 1}" for i in range(new_values.shape[0])]
        _assign_matrix(
            ro,
            R,
            "newdata_na",
            new_values,
            new_names,
            FIXTURE["data"]["x_names"],
        )
        if result.is_da:
            R("Rpred <- predict(fit, newdata=newdata_na, dist='all')")
        else:
            R("Rpred <- predict(fit, newdata=newdata_na)")
        python_prediction = result.predict(
            pd.DataFrame(new_values, columns=FIXTURE["data"]["x_names"]),
            dist="all",
        )
        _assert_close(
            python_prediction["predict"], np.asarray(R("Rpred$predict"), dtype=float)
        )
        _assert_close(
            python_prediction["variates"], np.asarray(R("Rpred$variates"), dtype=float)
        )
        _assert_close(
            python_prediction["B.hat"], np.asarray(R("Rpred$B.hat"), dtype=float)
        )
        if result.is_da:
            _assert_close(
                python_prediction["centroids"],
                np.asarray(R("Rpred$centroids"), dtype=float),
            )
            for distance in (
                "max.dist",
                "centroids.dist",
                "mahalanobis.dist",
            ):
                r_class = np.asarray(
                    R(f"Rpred$class${distance}"), dtype=str
                ).reshape(python_prediction["class"][distance].shape, order="F")
                np.testing.assert_array_equal(
                    python_prediction["class"][distance],
                    r_class,
                )


@pytest.mark.r_oracle
@pytest.mark.parametrize("key", ["pls_X_5_scaleT", "spls_both_5"])
def test_nan_vip_select_var_and_summary_match_live_r(key):
    ro, R = _r_runtime()
    _fit_in_r(ro, R, key)
    result = _apply_sign_flips(_fit_case(key), EXPECTED_SIGN_FLIPS[key])
    R("r_vip <- vip(fit); r_selected <- selectVar(fit, comp=1); r_summary <- summary(fit)")

    _assert_close(result.vip(), np.asarray(R("r_vip"), dtype=float))
    selected = result.select_var(comp=1)
    for block in ("X", "Y"):
        np.testing.assert_array_equal(
            selected[block]["name"],
            np.asarray(R(f"r_selected${block}$name"), dtype=str),
        )
        _assert_close(
            selected[block]["value"].to_numpy().ravel(),
            np.asarray(R(f"r_selected${block}$value$value.var"), dtype=float),
        )
    summary = result.summary()
    for block in ("X", "Y"):
        for kind in ("own", "opp"):
            _assert_close(
                summary.Cm[block][kind].to_numpy(),
                np.asarray(R(f"r_summary$Cm.{block}${kind}"), dtype=float),
            )
            _assert_close(
                summary.Rd[block][kind].to_numpy(),
                np.asarray(R(f"r_summary$Rd.{block}${kind}"), dtype=float),
            )


@pytest.mark.r_oracle
@pytest.mark.parametrize("key", ["plsda_X_5", "splsda_X_5"])
def test_nan_da_vip_and_select_var_match_live_r(key):
    ro, R = _r_runtime()
    _fit_in_r(ro, R, key)
    fit = _apply_sign_flips(_fit_case(key), EXPECTED_SIGN_FLIPS[key])
    R("r_vip <- vip(fit); r_selected <- selectVar(fit, comp=1)")
    _assert_close(fit.vip(), np.asarray(R("r_vip"), dtype=float))
    selected = fit.select_var(comp=1)
    np.testing.assert_array_equal(
        selected["name"], np.asarray(R("r_selected$name"), dtype=str)
    )
    _assert_close(
        selected["value"].to_numpy().ravel(),
        np.asarray(R("r_selected$value$value.var"), dtype=float),
    )


@pytest.mark.r_oracle
@pytest.mark.parametrize("key", ["plsda_X_5", "splsda_X_5"])
def test_da_summary_with_nan_keeps_python_extension_and_r_error(key):
    ro, R = _r_runtime()
    _fit_in_r(ro, R, key)
    fit = _fit_case(key)
    R("summary_error <- tryCatch(summary(fit), error=function(e) conditionMessage(e))")
    assert str(R("summary_error")[0]) == "argument of length 0"
    assert fit.summary().VIP is not None


@pytest.mark.r_oracle
@pytest.mark.parametrize("model", ["plsda", "splsda"])
def test_nan_class_vector_error_matches_live_r(model):
    ro, R = _r_runtime()
    X = _matrix(FIXTURE["data"]["X"])
    _assign_matrix(
        ro,
        R,
        "Xna",
        X,
        FIXTURE["data"]["sample_names"],
        FIXTURE["data"]["x_names"],
    )
    labels = list(FIXTURE["data"]["classes"])
    labels[2] = None
    R.assign("class_with_nan", ro.StrVector(["NA" if value is None else value for value in labels]))
    R.assign("class_levels", ro.StrVector(FIXTURE["data"]["class_levels"]))
    R("class_with_nan <- factor(class_with_nan, levels=class_levels); class_with_nan[3] <- NA")
    if model == "splsda":
        R(
            "class_error <- tryCatch(splsda(Xna, class_with_nan, keepX=c(5,4)), "
            "error=function(e) conditionMessage(e))"
        )
    else:
        R("class_error <- tryCatch(plsda(Xna, class_with_nan), error=function(e) conditionMessage(e))")
    expected = str(R("class_error")[0])
    with pytest.raises(ValueError) as exc_info:
        if model == "splsda":
            splsda(
                pd.DataFrame(X, columns=FIXTURE["data"]["x_names"]),
                pd.Categorical(labels, categories=FIXTURE["data"]["class_levels"]),
                keep_x=[5, 4],
            )
        else:
            plsda(
                pd.DataFrame(X, columns=FIXTURE["data"]["x_names"]),
                pd.Categorical(labels, categories=FIXTURE["data"]["class_levels"]),
            )
    assert str(exc_info.value) == expected


@pytest.mark.r_oracle
def test_near_zero_var_with_nan_matches_live_r():
    ro, R = _r_runtime()
    entry = FIXTURE["cases"]["pls_constant_one_na"]
    X = _matrix(entry["X"])
    _assign_matrix(
        ro,
        R,
        "Xna",
        X,
        FIXTURE["data"]["sample_names"],
        FIXTURE["data"]["x_names"],
    )
    R("r_nzv <- nearZeroVar(Xna)")
    result = near_zero_var(X)
    np.testing.assert_array_equal(
        result.position,
        np.asarray(R("r_nzv$Position"), dtype=int) - 1,
    )
    _assert_close(
        result.metrics["freqRatio"].to_numpy(),
        np.asarray(R("r_nzv$Metrics$freqRatio"), dtype=float),
    )
    _assert_close(
        result.metrics["percentUnique"].to_numpy(),
        np.asarray(R("r_nzv$Metrics$percentUnique"), dtype=float),
    )
    all_missing = np.column_stack([np.arange(4, dtype=float), np.full(4, np.nan)])
    _assign_matrix(
        ro,
        R,
        "Xall_missing",
        all_missing,
        [f"s{i + 1}" for i in range(4)],
        ["observed", "missing"],
    )
    R("r_nzv_all <- nearZeroVar(Xall_missing)")
    all_missing_result = near_zero_var(all_missing)
    np.testing.assert_array_equal(
        all_missing_result.position,
        np.asarray(R("r_nzv_all$Position"), dtype=int) - 1,
    )
    _assert_close(
        all_missing_result.metrics["freqRatio"].to_numpy(),
        np.asarray(R("r_nzv_all$Metrics$freqRatio"), dtype=float),
    )
    _assert_close(
        all_missing_result.metrics["percentUnique"].to_numpy(),
        np.asarray(R("r_nzv_all$Metrics$percentUnique"), dtype=float),
    )


@pytest.mark.r_oracle
def test_clr_nan_error_matches_live_r():
    ro, R = _r_runtime()
    entry = FIXTURE["cases"]["pls_X_5_scaleT"]
    X = _matrix(entry["X"]) + 2.0
    Y = _matrix(FIXTURE["data"]["Y"])
    _assign_matrix(
        ro,
        R,
        "Xna",
        X,
        FIXTURE["data"]["sample_names"],
        FIXTURE["data"]["x_names"],
    )
    _assign_matrix(
        ro,
        R,
        "Yna",
        Y,
        FIXTURE["data"]["sample_names"],
        FIXTURE["data"]["y_names"],
    )
    R(
        "clr_error <- tryCatch(pls(Xna, Yna, ncomp=2, logratio='CLR'), "
        "error=function(e) conditionMessage(e))"
    )
    expected = str(R("clr_error")[0])
    with pytest.raises(ValueError) as exc_info:
        pls(X, Y, ncomp=2, logratio="CLR")
    assert str(exc_info.value) == expected


@pytest.mark.r_oracle
def test_high_ncomp_with_nan_matches_live_r_clamping():
    ro, R = _r_runtime()
    entry = FIXTURE["cases"]["pls_X_5_scaleT"]
    _assign_matrix(
        ro,
        R,
        "Xna",
        _matrix(entry["X"]),
        FIXTURE["data"]["sample_names"],
        FIXTURE["data"]["x_names"],
    )
    _assign_matrix(
        ro,
        R,
        "Yna",
        _matrix(FIXTURE["data"]["Y"]),
        FIXTURE["data"]["sample_names"],
        FIXTURE["data"]["y_names"],
    )
    R("fit_high <- pls(Xna, Yna, ncomp=10, all.outputs=TRUE)")
    python_fit = pls(
        pd.DataFrame(_matrix(entry["X"]), columns=FIXTURE["data"]["x_names"]),
        pd.DataFrame(
            _matrix(FIXTURE["data"]["Y"]),
            columns=FIXTURE["data"]["y_names"],
        ),
        ncomp=10,
    )
    assert python_fit.ncomp == int(R("fit_high$ncomp")[0]) == 6


@pytest.mark.r_oracle
def test_missing_aware_deflation_matches_live_r_helper():
    ro, R = _r_runtime()
    values = np.array(
        [
            [1.0, 3.0, 2.0],
            [4.0, 1.0, 5.0],
            [2.0, 7.0, 3.0],
            [8.0, 2.0, 4.0],
            [3.0, 6.0, 9.0],
            [5.0, 4.0, 1.0],
        ]
    )
    y = np.array([0.3, -1.0, 0.6, 1.2, -0.5, 0.8])
    mask = np.array(
        [
            [False, True, False],
            [False, False, False],
            [True, False, False],
            [False, False, True],
            [False, False, False],
            [False, False, False],
        ]
    )
    values[mask] = 0.0
    R.assign(
        "Xres",
        ro.r.matrix(ro.FloatVector(values.ravel(order="F")), nrow=values.shape[0]),
    )
    R.assign("score", ro.FloatVector(y))
    R.assign(
        "na_mask",
        ro.r.matrix(ro.BoolVector(mask.ravel(order="F")), nrow=mask.shape[0]),
    )
    R("r_defl <- mixOmics:::deflation(Xres, score, TRUE, na_mask, which(colSums(na_mask)>0))")
    py_p, py_residual = deflation(
        values,
        y,
        misdata_q=True,
        is_na_A_q=mask,
        ind_NA=np.flatnonzero(mask.any(axis=0)),
    )
    _assert_close(py_p, np.asarray(R("r_defl$p"), dtype=float).ravel())
    _assert_close(py_residual, np.asarray(R("r_defl$R"), dtype=float))


@pytest.mark.r_oracle
def test_nipals_and_imputation_match_live_r():
    ro, R = _r_runtime()
    reference = FIXTURE["nipals"]
    X = _matrix(reference["X"])
    X_missing = _matrix(reference["X_missing"])
    _assign_matrix(ro, R, "N", X, list(range(1, X.shape[0] + 1)), list(range(1, X.shape[1] + 1)))
    _assign_matrix(ro, R, "Nna", X_missing, list(range(1, X.shape[0] + 1)), list(range(1, X.shape[1] + 1)))

    for name, py_data in (("N", X), ("Nna", X_missing)):
        R(f"r_nipals <- nipals({name}, ncomp=2)")
        py_result = nipals(py_data, ncomp=2)
        _assert_close(py_result["eig"], np.asarray(R("r_nipals$eig"), dtype=float))
        _assert_close(py_result["t"], np.asarray(R("r_nipals$t"), dtype=float))
        _assert_close(py_result["p"], np.asarray(R("r_nipals$p"), dtype=float))

    R("r_imputed <- impute.nipals(Nna, ncomp=2)")
    with pytest.warns(UserWarning, match="consider high 'ncomp'"):
        py_imputed = impute_nipals(X_missing, ncomp=2)
    _assert_close(py_imputed, np.asarray(R("r_imputed"), dtype=float))
