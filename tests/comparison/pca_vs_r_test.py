# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Live comparison of the PCA implementation against mixOmics."""

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import (
    load_diverse_16S,
    load_linnerud,
    load_liver_toxicity,
    load_multidrug,
    load_nutrimouse,
)
from pythomics.tools import impute_nipals, pca

ATOL = 1e-6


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


def _fit_in_r(ro, R, name, values, row_names, col_names, call):
    _assign_matrix(ro, R, name, values, row_names, col_names)
    R(f"fit <- {call}")


def _compare(result, R, sign_flips=None):
    """Compare a Python fit with the R object ``fit``."""
    sign_flips = sign_flips or {}
    for block, key in (("loadings", "loadings"), ("variates", "variates")):
        expected = np.asarray(R(f"as.matrix(fit${key}$X)"), dtype=float)
        actual = np.asarray(getattr(result, block)["X"], dtype=float)
        signs = np.ones(actual.shape[1], dtype=float)
        signs[np.asarray(sign_flips.get(block, []), dtype=int) - 1] = -1.0
        np.testing.assert_allclose(
            actual * signs, expected, atol=ATOL, rtol=0
        )
    np.testing.assert_allclose(
        np.asarray(result.sdev, dtype=float),
        np.asarray(R("as.numeric(fit$sdev)"), dtype=float),
        atol=ATOL,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.asarray(result.prop_expl_var["X"], dtype=float),
        np.asarray(R("as.numeric(fit$prop_expl_var$X)"), dtype=float),
        atol=ATOL,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.asarray(result.cum_var, dtype=float),
        np.asarray(R("as.numeric(fit$cum.var)"), dtype=float),
        atol=ATOL,
        rtol=0,
    )
    assert result.var_tot == pytest.approx(
        float(np.asarray(R("as.numeric(fit$var.tot)"), dtype=float)[0]),
        abs=1e-6,
        rel=1e-9,
    )


@pytest.mark.r_oracle
def test_complete_data_matches_live_r():
    """A complete-data fit matches the live R object."""
    ro, R = _r_runtime()
    dataset = load_linnerud()
    values = dataset.exercise.to_numpy(dtype=float)

    _fit_in_r(
        ro,
        R,
        "Xlive",
        values,
        list(dataset.exercise.index),
        list(dataset.exercise.columns),
        "pca(Xlive, ncomp=3)",
    )
    result = pca(dataset.exercise, ncomp=3)

    _compare(result, R)
    np.testing.assert_array_equal(
        np.asarray(result.names["X"], dtype=str),
        np.asarray(R("fit$names$X"), dtype=str),
    )


@pytest.mark.r_oracle
def test_scaled_fit_matches_live_r():
    """Scaling the columns matches the live R object."""
    ro, R = _r_runtime()
    dataset = load_linnerud()
    values = dataset.exercise.to_numpy(dtype=float)

    _fit_in_r(
        ro,
        R,
        "Xlive",
        values,
        list(dataset.exercise.index),
        list(dataset.exercise.columns),
        "pca(Xlive, ncomp=3, scale=TRUE)",
    )
    result = pca(dataset.exercise, ncomp=3, scale=True)

    _compare(result, R)
    np.testing.assert_allclose(
        np.asarray(result.scale, dtype=float),
        np.asarray(R("as.numeric(fit$scale)"), dtype=float),
        atol=ATOL,
        rtol=0,
    )


@pytest.mark.r_oracle
def test_nipals_branch_matches_live_r():
    """The NIPALS branch matches the live R object."""
    ro, R = _r_runtime()
    dataset = load_multidrug()
    values = dataset.ABC_trans.to_numpy(dtype=float)

    _fit_in_r(
        ro,
        R,
        "Xlive",
        values,
        list(dataset.ABC_trans.index),
        list(dataset.ABC_trans.columns),
        "pca(Xlive, ncomp=4, scale=TRUE)",
    )
    result = pca(dataset.ABC_trans, ncomp=4, scale=True)

    _compare(result, R)


@pytest.mark.r_oracle
def test_nipals_branch_with_injected_missing_values_matches_live_r():
    """Missing values injected with the R seed match the live R object."""
    ro, R = _r_runtime()
    dataset = load_nutrimouse()
    values = dataset.lipid.to_numpy(dtype=float)
    R("data(nutrimouse, package='mixOmics')")
    R("set.seed(42)")
    R(
        "nutri_lipid <- as.matrix(nutrimouse$lipid); "
        "na_index <- sample(seq_along(nutri_lipid), size=20); "
        "nutri_lipid[na_index] <- NA"
    )
    r_values = np.asarray(R("as.matrix(nutri_lipid)"), dtype=float)
    _assign_matrix(
        ro,
        R,
        "Xlive",
        r_values,
        list(dataset.lipid.index),
        list(dataset.lipid.columns),
    )
    R("fit <- pca(Xlive, ncomp=2, scale=TRUE)")
    result = pca(
        pd.DataFrame(r_values, index=dataset.lipid.index, columns=dataset.lipid.columns),
        ncomp=2,
        scale=True,
    )

    _compare(result, R)


@pytest.mark.r_oracle
def test_imputed_branch_matches_live_r():
    """The imputed data produce the same fit in R and Python."""
    ro, R = _r_runtime()
    dataset = load_nutrimouse()
    R("data(nutrimouse, package='mixOmics')")
    R("set.seed(42)")
    R(
        "nutri_lipid <- as.matrix(nutrimouse$lipid); "
        "na_index <- sample(seq_along(nutri_lipid), size=20); "
        "nutri_lipid[na_index] <- NA; "
        "nutri_imputed <- impute.nipals(nutri_lipid, ncomp=10)"
    )
    r_values = np.asarray(R("as.matrix(nutri_imputed)"), dtype=float)
    _assign_matrix(
        ro,
        R,
        "Xlive",
        r_values,
        list(dataset.lipid.index),
        list(dataset.lipid.columns),
    )
    R("fit <- pca(Xlive, ncomp=2, scale=TRUE)")
    result = pca(
        pd.DataFrame(r_values, index=dataset.lipid.index, columns=dataset.lipid.columns),
        ncomp=2,
        scale=True,
    )

    _compare(result, R)


@pytest.mark.r_oracle
def test_clr_branch_matches_live_r():
    """The CLR branch matches the live R object."""
    ro, R = _r_runtime()
    dataset = load_diverse_16S()
    values = dataset.data_TSS.to_numpy(dtype=float)

    _fit_in_r(
        ro,
        R,
        "Xlive",
        values,
        list(dataset.data_TSS.index),
        list(dataset.data_TSS.columns),
        "pca(Xlive, ncomp=3, logratio='CLR')",
    )
    result = pca(dataset.data_TSS, ncomp=3, logratio="CLR")

    _compare(result, R)


@pytest.mark.r_oracle
def test_multilevel_branch_matches_live_r():
    """The multilevel branch matches the live R object."""
    ro, R = _r_runtime()
    dataset = load_diverse_16S()
    values = dataset.data_TSS.to_numpy(dtype=float)
    design = dataset.sample.to_numpy()

    R.assign("multilevel_live", ro.IntVector([int(value) for value in design]))
    _fit_in_r(
        ro,
        R,
        "Xlive",
        values,
        list(dataset.data_TSS.index),
        list(dataset.data_TSS.columns),
        "pca(Xlive, ncomp=3, logratio='CLR', multilevel=multilevel_live)",
    )
    result = pca(
        dataset.data_TSS, ncomp=3, logratio="CLR", multilevel=design
    )

    _compare(result, R, sign_flips={"loadings": [2, 3], "variates": [2, 3]})
    np.testing.assert_array_equal(
        result.design["multilevel"].to_numpy(),
        np.asarray(R("as.numeric(fit$design$multilevel)"), dtype=int),
    )


@pytest.mark.r_oracle
def test_ilr_branch_matches_live_r():
    """The ILR branch matches the live R object."""
    ro, R = _r_runtime()
    values = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 5.0, 7.0],
            [4.0, 1.0, 9.0, 2.0],
            [3.0, 8.0, 2.0, 5.0],
            [6.0, 2.0, 4.0, 9.0],
            [8.0, 5.0, 1.0, 3.0],
        ]
    )
    _fit_in_r(
        ro,
        R,
        "Xlive",
        values,
        [f"s{index + 1}" for index in range(values.shape[0])],
        [f"c{index + 1}" for index in range(values.shape[1])],
        "pca(Xlive, ncomp=2, logratio='ILR')",
    )
    result = pca(values, ncomp=2, logratio="ILR")

    _compare(result, R)


@pytest.mark.r_oracle
def test_liver_toxicity_matches_live_r():
    """A large complete dataset matches the live R object."""
    ro, R = _r_runtime()
    dataset = load_liver_toxicity()
    values = dataset.gene.to_numpy(dtype=float)

    _fit_in_r(
        ro,
        R,
        "Xlive",
        values,
        list(dataset.gene.index),
        list(dataset.gene.columns),
        "pca(Xlive, ncomp=3, scale=TRUE)",
    )
    result = pca(dataset.gene, ncomp=3, scale=True)

    _compare(result, R, sign_flips={"loadings": [2], "variates": [2]})


@pytest.mark.r_oracle
def test_select_var_matches_live_r():
    """``selectVar`` returns the same variables and values as R."""
    ro, R = _r_runtime()
    dataset = load_linnerud()
    values = dataset.exercise.to_numpy(dtype=float)

    _fit_in_r(
        ro,
        R,
        "Xlive",
        values,
        list(dataset.exercise.index),
        list(dataset.exercise.columns),
        "pca(Xlive, ncomp=3)",
    )
    R("r_selected <- selectVar(fit, comp=1)")
    result = pca(dataset.exercise, ncomp=3)
    selected = result.select_var(comp=1)

    np.testing.assert_array_equal(
        np.asarray(selected["name"], dtype=str),
        np.asarray(R("r_selected$name"), dtype=str),
    )
    np.testing.assert_allclose(
        selected["value"]["value.var"].to_numpy(),
        np.asarray(R("as.numeric(r_selected$value$value.var)"), dtype=float),
        atol=ATOL,
        rtol=0,
    )


@pytest.mark.r_oracle
@pytest.mark.parametrize(
    ("call", "arguments", "message"),
    (
        ("pca(Xlive, ncomp=-1)", {}, "invalid value for 'ncomp'."),
        ("pca(Xlive, ncomp=99)", {}, "use smaller 'ncomp'"),
        ("pca(Xlive, max.iter=0)", {}, "invalid value for 'max.iter'."),
        ("pca(Xlive, tol=-1)", {}, "invalid value for 'tol'."),
        (
            "pca(Xlive, center='a')",
            {},
            "'center' should be either a logical value or a numeric vector of "
            "length equal to the number of columns of 'X'.",
        ),
        (
            "pca(Xlive, scale='a')",
            {},
            "'scale' should be either a logical value or a numeric vector of "
            "length equal to the number of columns of 'X'.",
        ),
        (
            "pca(Xlive, logratio='bad')",
            {},
            "'arg' should be one of \"none\", \"CLR\", \"ILR\"",
        ),
        (
            "pca(Xlive - 100, logratio='CLR')",
            {},
            "'X' contains negative values, you can not log-transform your data",
        ),
        (
            "pca(Xconst, scale=TRUE)",
            {},
            "columns with zero variance in 'X': 2. Remove these columns before "
            "scaling.\n",
        ),
        (
            "pca(Xlive, multilevel=c(1,2))",
            {},
            "unequal number of rows in 'X' and 'multilevel'.",
        ),
        (
            "pca(Xlive, multilevel=data.frame(a=1:20,b=1:20))",
            {},
            "'multilevel' should have a single column for the repeated "
            "measurements.",
        ),
    ),
)
def test_validation_errors_match_live_r(call, arguments, message):
    """The validation errors carry the mixOmics messages."""
    ro, R = _r_runtime()
    dataset = load_linnerud()
    values = dataset.exercise.to_numpy(dtype=float)

    _assign_matrix(
        ro,
        R,
        "Xlive",
        values,
        list(dataset.exercise.index),
        list(dataset.exercise.columns),
    )
    R("Xconst <- Xlive; Xconst[,2] <- 3")
    r_message = str(
        R(
            f"tryCatch({{ {call}; 'NO ERROR' }}, "
            "error=function(e) conditionMessage(e))"
        )[0]
    )
    assert r_message == message

    X = dataset.exercise
    if call.startswith("pca(Xconst"):
        constant = X.copy()
        constant.iloc[:, 1] = 3.0
        X = constant
    with pytest.raises(ValueError) as exc_info:
        if call == "pca(Xlive, ncomp=-1)":
            pca(X, ncomp=-1)
        elif call == "pca(Xlive, ncomp=99)":
            pca(X, ncomp=99)
        elif call == "pca(Xlive, max.iter=0)":
            pca(X, max_iter=0)
        elif call == "pca(Xlive, tol=-1)":
            pca(X, tol=-1)
        elif call == "pca(Xlive, center='a')":
            pca(X, center="a")
        elif call == "pca(Xlive, scale='a')":
            pca(X, scale="a")
        elif call == "pca(Xlive, logratio='bad')":
            pca(X, logratio="bad")
        elif call.startswith("pca(Xlive - 100"):
            pca(X - 100, logratio="CLR")
        elif call.startswith("pca(Xconst"):
            pca(X, scale=True)
        elif call.startswith("pca(Xlive, multilevel=c(1,2))"):
            pca(X, multilevel=[1, 2])
        else:
            pca(X, multilevel=np.ones((X.shape[0], 2), dtype=int))
    assert str(exc_info.value) == message


@pytest.mark.r_oracle
def test_impute_nipals_matches_live_r():
    """The imputation helper matches the live R output."""
    ro, R = _r_runtime()
    dataset = load_nutrimouse()
    values = dataset.lipid.to_numpy(dtype=float)
    R("set.seed(42)")
    R(
        "nutri_lipid <- as.matrix(nutrimouse$lipid); "
        "na_index <- sample(seq_along(nutri_lipid), size=20); "
        "nutri_lipid[na_index] <- NA"
    )
    r_values = np.asarray(R("as.matrix(nutri_lipid)"), dtype=float)
    R("r_imputed <- impute.nipals(nutri_lipid, ncomp=10)")
    r_imputed = np.asarray(R("as.matrix(r_imputed)"), dtype=float)

    imputed = impute_nipals(r_values, ncomp=10)

    np.testing.assert_allclose(imputed, r_imputed, atol=ATOL, rtol=0)

    R("r_imputed_low <- impute.nipals(nutri_lipid, ncomp=2)")
    r_imputed_low = np.asarray(R("as.matrix(r_imputed_low)"), dtype=float)
    with pytest.warns(UserWarning, match="consider high 'ncomp'"):
        imputed_low = impute_nipals(r_values, ncomp=2)
    np.testing.assert_allclose(imputed_low, r_imputed_low, atol=ATOL, rtol=0)
