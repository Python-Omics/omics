# `pythomics.models.pls`

**Partial Least Squares (PLS)** is a family of latent-variable methods for
relating two blocks of variables measured on the same samples: `X` of shape
`(n, p)` and `Y` of shape `(n, q)`. `pythomics` implements the two-block
mixOmics workflows:

| R (mixOmics) | Python (`pythomics.models`) |
| --- | --- |
| `pls(X, Y, ...)` | `pls(X, Y, ...)` |
| `spls(X, Y, keepX=, keepY=, ...)` | `spls(X, Y, keep_x=, keep_y=, ...)` |
| `plsda(X, Y, ...)` | `plsda(X, Y, ...)` |
| `splsda(X, Y, keepX=, ...)` | `splsda(X, Y, keep_x=, ...)` |
| `predict(object, newdata)` | `PLSResult.predict(newdata)` |
| `selectVar(object, comp)` | `PLSResult.select_var(comp)` / `selectVar(comp)` |
| `plotIndiv(object, ...)` | `plot_indiv(model, ...)` |
| `plotVar(object, ...)` | `plot_var(model, ...)` |
| `plotLoadings(object, ...)` | `plot_loadings(model, ...)` |
| `vip(object)` | `PLSResult.vip()` |
| `summary(object)` | `PLSResult.summary()` |
| `print(object)` | `print(result)` / `result.print()` |
| `perf(object, ...)` | `PLSResult.perf(...)` / `pythomics.tools.perf_pls` |
| `auroc(object, ...)` | `PLSResult.auroc(...)` / `pythomics.tools.auroc` |
| `tune.pls`, `tune.spls`, `tune.plsda`, `tune.splsda` | `pythomics.tools.tune_pls`, `tune_spls`, `tune_plsda`, `tune_splsda` |

The functions return a `PLSResult`. DA models (`plsda`, `splsda`) use the same
result class with `is_da == True`.

The cross-validation utilities (`perf`, `tune`) are documented in
[`docs/perf_tune.md`](perf_tune.md).

---

## Contents

- [Installation and import](#installation-and-import)
- [Quick start](#quick-start)
- [API reference](#api-reference)
  - [`pls` and `spls`](#pls-and-spls)
  - [`plsda` and `splsda`](#plsda-and-splsda)
  - [`PLSResult`](#plsresult)
  - [Result methods](#plsresult-methods)
- [Utility functions](#utility-functions)
- [Performance and tuning](#performance-and-tuning)
- [Algorithm and R compatibility](#algorithm-and-r-compatibility)
- [Equivalence matrix](#equivalence-matrix)
- [Missing values](#missing-values)
- [Verification](#verification)
- [Limitations and out of scope](#limitations-and-out-of-scope)
- [Common errors](#common-errors)
- [References](#references)

---

## Installation and import

```python
from pythomics.models import (
    ClassIndicator,
    NearZeroVarResult,
    PLSResult,
    logratio_transfo,
    map_classes,
    near_zero_var,
    pls,
    plsda,
    spls,
    splsda,
    unmap,
)
from pythomics.tools import impute_nipals, nipals
```

The core computation requires only `numpy` and `pandas`.

---

## Quick start

```python
import numpy as np
from sklearn.datasets import load_linnerud

from pythomics.models import pls, spls

data = load_linnerud()
X = data["data"].astype(float)       # (20, 3)
Y = data["target"].astype(float)     # (20, 3)

fit = pls(X, Y, ncomp=2)

print(fit.variates["X"].shape)       # (20, 2)
print(fit.loadings["X"].shape)       # (3, 2)
print(fit.prop_expl_var["X"])        # variance explained per component

# Sparse variant: keep 2 and 1 X variables on components 1 and 2
sparse = spls(X, Y, ncomp=2, keep_x=[2, 1], keep_y=[3, 2])
print(sparse.select_var(comp=1)["X"]["name"])
print(sparse.vip())

# Prediction
new = X[:5]
predicted = fit.predict(new)
print(predicted["predict"].shape)    # (5, 3, 2)
print(predicted["variates"].shape)   # (5, 2)
print(predicted["B.hat"].shape)      # (3, 3, 2)
```

PLS-DA:

```python
import numpy as np

from pythomics.models import plsda

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 10))
y = np.repeat(["a", "b", "c"], 20)

fit = plsda(X, y, ncomp=2)
print(fit.classes[:5])
print(fit.ind_mat.shape)             # (60, 3)
print(fit.predict(X[:4])["class"]["max.dist"].shape)
```

---

## API reference

### `pls` and `spls`

```python
pls(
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
)

spls(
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
)
```

Fits a two-block PLS model. `mode` is one of `"regression"`, `"canonical"`,
`"invariant"` or `"classic"`. `X` and `Y` can be NumPy arrays or pandas
DataFrames; DataFrame row/column names are preserved in `result.names`.

Sparse PLS. `keep_x` and `keep_y` are vectors of length `ncomp` (or a scalar);
missing components are filled with all variables, matching R. If `keep_x` is
`None`, all X variables are kept.

### `plsda` and `splsda`

```python
plsda(
    X,
    Y,
    ncomp=2,
    scale=True,
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    logratio="none",
    all_outputs=True,
)

splsda(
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
)
```

`Y` must be a class vector or factor-like sequence. The indicator matrix is
built with `unmap`; classes are stored in `result.classes`.

### `PLSResult`

Important attributes:

| Attribute | Meaning |
| --- | --- |
| `X`, `Y` | Processed (centered/scaled) matrices. For DA, `Y` contains the original class labels. |
| `input_X` | X after `near_zero_var` filtering, before `logratio` and scaling (R `input.X`). |
| `input_Y` | Raw Y matrix for regression, raw indicator matrix for DA. |
| `ind_mat` | Processed indicator matrix for DA (`None` otherwise). |
| `classes` | Original class labels for DA (`None` otherwise). |
| `ncomp`, `mode`, `tol`, `max_iter`, `iter` | Model settings and per-component iterations. |
| `variates` | Dict with keys `"X"` and `"Y"`. |
| `loadings` | Dict with keys `"X"` and `"Y"`. |
| `loadings_star` / `loadings_stars` | Deflated-projected loadings; `None` when `all_outputs=False`. |
| `prop_expl_var` | Dict with keys `"X"` and `"Y"`; `None` when `all_outputs=False`. |
| `mat_c` | Internal regression coefficients used by `predict`. |
| `nzv` | 0-based positions removed by `near_zero_var`, or `None`. |
| `names` | `sample`, `colnames` (`X`, `Y`) and `blocks`. |
| `keep_x`, `keep_y` | Expanded selection sizes per component. |
| `AVE` | Average variance extracted, when available. |
| `call` | Python call arguments. |

`is_da` is `True` when the model is discriminant analysis.

### `PLSResult` methods

#### `predict`

```python
result.predict(newdata, dist="all", newdata_scale=None)
```

Returns a dict with:

- `predict`: predicted responses, shape `(n_new, q, ncomp)`.
- `variates`: predicted X variates, shape `(n_new, ncomp)`.
- `B.hat`: regression coefficients, shape `(p, q, ncomp)`.
- `names`: sample and variable names.
- DA only: `class` (dict by distance), `MajorityVote`, `centroids`, `dist`.

`dist` accepts `"all"`, `"max.dist"`, `"centroids.dist"` and
`"mahalanobis.dist"` (or a sequence of them). For DA, `class[name]` is an
object array of shape `(n_new, ncomp)`.

When `newdata` has the original number of columns and the model used
`near_zero_var`, the same columns are removed automatically. `newdata_scale`
can be supplied when the data are already scaled; in that case no centering,
scaling or log-ratio transformation is performed.

#### `select_var` / `selectVar`

```python
result.select_var(comp=1, block=None)
```

Returns non-zero loadings for one component, ordered by absolute value. For
non-DA models both `"X"` and `"Y"` are returned by default. `block` can be a
name or a 1-based block index. For DA models only `"X"` is selected by default
and the output is flattened to `{"name": ..., "value": ..., "comp": comp}`.

The sample, variable and loading plots of the PLS family are documented in
[`docs/plots.md`](plots.md).

#### `vip`

```python
result.vip()
```

Returns a pandas DataFrame of VIP values with variables as rows and components
as columns.

#### `perf`

```python
result.perf(**kwargs)
```

Cross-validates the model and returns the performance measures of mixOmics
(`MSEP`, `RMSEP`, `R2`, `Q2`, `Q2.total`, `RSS`, `PRESS`, ...) for the
regression models, or the cross-validated error rates for the discriminant
ones. See [`docs/perf_tune.md`](perf_tune.md).

#### `auroc`

```python
result.auroc(newdata=None, outcome_test=None, **kwargs)
```

Returns the ROC curves and the AUC of the model, per class and component. See
[`docs/perf_tune.md`](perf_tune.md).

#### `summary`

```python
result.summary(
    what=("all", "communalities", "redundancy", "VIP"),
    digits=4,
    keep_var=False,
)
```

Returns a `PLSSummary` with `Cm` (communalities), `Rd` (redundancy), `VIP`,
`keep_var`, `method` and the selection sizes. `summary.Cm["X"]["own"]` and
similar entries are pandas DataFrames indexed by variable name.

#### `print` / `__str__`

```python
print(result)
result.print()
```

Both produce R-like reporting text. The `Call:` line is a Python rendering of
the arguments rather than R's `deparse()` output.

---

## Utility functions

### `unmap`

```python
unmap(classification, groups=None, noise=None) -> ClassIndicator
```

Converts a class vector into a 0/1 indicator matrix. The result is a
`ClassIndicator` NumPy subclass with `levels` and optional `sample_names`
attributes. For categorical inputs, observed indicator columns follow the
categorical level order, matching R factors; unused levels are omitted. For
ordinary arrays and non-categorical Series, classes use sorted unique order.

### `map_classes`

```python
map_classes(Y) -> np.ndarray
```

Returns the 1-based column index of the row maximum. This is the counterpart
of `mixOmics::map` (not to be confused with `unmap`).

### `near_zero_var`

```python
near_zero_var(x, freq_cut=19.0, unique_cut=10.0) -> NearZeroVarResult
```

Returns:

- `position`: 0-based column indices flagged as zero/near-zero variance.
- `metrics`: DataFrame with `freqRatio` and `percentUnique`.
- `freq_ratio`, `percent_unique`, `zero_var`, `nzv`: full-length arrays.

The detection follows R's `nearZeroVar`; tie handling uses the largest and
second-largest frequency counts.

### `logratio_transfo`

```python
logratio_transfo(X, logratio="none", offset=0)
```

Supports `"none"` and `"CLR"`. CLR is computed row-wise after adding `offset`.
Input must be non-negative without missing values. A single-column matrix
returns zeros.

### `nipals` and `impute_nipals`

```python
from pythomics.tools import impute_nipals, nipals

decomposition = nipals(X, ncomp=2)
completed = impute_nipals(X, ncomp=2)
```

`nipals` returns a dictionary with `eig`, `t`, and `p`, and accepts partially
missing numeric matrices. `impute_nipals` reconstructs the matrix from those
components and replaces only the NaN entries. If X has no NaNs it logs the
mixOmics message and returns an unchanged copy. Entirely missing rows or columns
are rejected, matching `mixOmics::nipals`.

---

## Performance and tuning

The cross-validation utilities of the PLS family live in
`pythomics.tools`:

```python
from pythomics.tools import perf_pls, perf_plsda, tune_pls, tune_spls
from pythomics.tools import tune_plsda, tune_splsda
```

A fitted model exposes the assessment directly:

```python
model = pls(dataset.exercise, dataset.physiological, ncomp=2)
assessment = model.perf(folds=4, seed=42)
print(assessment.measures.head())
```

The sparse tuning selects the number of variables of every component with a
grid search that reuses the variables of the previous components, as
`mixOmics::tune.spls` and `mixOmics::tune.splsda` do:

```python
selection = tune_spls(
    dataset.exercise, dataset.physiological, ncomp=2,
    keep_x_grid=[1, 2, 3], keep_y_grid=[1, 2, 3],
)
print(selection.choice_keep_x, selection.choice_keep_y, selection.choice_ncomp)
```

The full description of the measures, of the selection criteria, of the
equivalence matrix and of the intentional differences with mixOmics is in
[`docs/perf_tune.md`](perf_tune.md).

---

## Algorithm and R compatibility

The implementation calls the shared two-block `internal_mint_block` engine with
design `[[0, 1], [1, 0]]`, the Horst scheme, and `init="svd"`. PLS sets
`normalize_svd_sign=False`; it does not force a deterministic sign convention.
Regression/DA leaves the response block un-deflated, while canonical, classic,
and invariant modes apply their corresponding deflation rules. `scale=True`
centers and divides each column by its sample standard deviation (`ddof=1`).

For `init="svd"`, R forms `crossprod(X, Y)` and calls `rARPACK::svds` when the
cross-product has more than three columns. Python uses NumPy's full SVD
(`gesdd`). Singular-vector signs are mathematically arbitrary, so signed
variates, loadings, `loadings.star`, and `mat.c` can differ even when the fitted
subspaces and predictions agree. See [Verification](#verification) for the
measured nutrimouse example and driver-level diagnostics.

### R argument mapping

| R | Python |
| --- | --- |
| `keepX` | `keep_x` |
| `keepY` | `keep_y` |
| `max.iter` | `max_iter` |
| `near.zero.var` | `near_zero_var` |
| `all.outputs` | `all_outputs` |
| `logratio` | `logratio` |
| `newdata.scale` | `newdata_scale` |
| `what`, `keep.var` | `what`, `keep_var` |

### Intentional differences

- `result.nzv` is a 0-based position array. R exposes a list with `Position`
  and `Metrics`.
- `loadings_star` is a dict keyed by `"X"`/`"Y"`; R uses an unnamed list.
- `ind_mat` is a `ClassIndicator` with metadata, not a plain matrix.
- `summary` returns Python containers instead of an R `summary` list.
- `predict(newdata)` accepts either the original feature count or the already
  filtered feature count when `near_zero_var` was used.
- DA `summary` is available in Python; R's `summary.plsda` errors because
  `object$Y` is a factor.

---

## Equivalence matrix

| Feature | Status | Verified behavior or boundary |
|---|---|---|
| `pls` regression/canonical/classic/invariant modes | Verified | Both scaling settings, multiple component counts, and fitted outputs. |
| `spls` modes and component-wise `keep_x`/`keep_y` | Verified | Multiple sparsity patterns and component counts. |
| `plsda` and `splsda` | Verified | `nutrimouse` and full `srbct`; factor level order is preserved. |
| `predict` for PLS/sPLS and DA `dist="all"` | Verified | Fixture predictions include responses, variates, coefficients, centroids, and class labels. |
| `select_var`, `vip`, `print`, regression `summary` | Verified | Compared to R fixtures and live R tests. |
| Near-zero variance filtering and CLR | Verified | `linnerud` NZV case and real compositional `diverse.16S` data. |
| Numeric NaN in two-block PLS/sPLS and NaN in prediction data | Verified | R-compatible centering/scaling, masked projections, prediction, and output behavior; see the NaN contract below. |
| PLS-DA/sPLS-DA with NaN predictors | Verified | Finite latent outputs; class vectors with missing labels are rejected with R's message. |
| `nipals` and `impute_nipals` | Verified | Decomposition and imputed entries agree with the live R oracle within `1e-6`. |
| Python DA `summary()` | Extension | Python returns `PLSSummary`; R `summary.plsda` errors with `argument of length 0`. |
| Python result containers and 0-based NZV positions | Extension | Python dictionaries, arrays, DataFrames, and 0-based positions expose equivalent values with Python-native structure. |
| `keep_y` for DA models | Not applicable | DA response is a class vector converted to its indicator matrix; `splsda` exposes `keep_x`. |
| Multilevel, plotting, tuning/performance, block/MINT/DIABLO, ILR | Out of scope | Not implemented in this two-block PLS family. |

---

## Missing values

This table is the contract for deterministic NaN fixtures and live R-oracle
tests. The numeric matrices use the patterns
`((i * 7 + j * 13) % 17) == 0` (about 5%) and
`((i * 7 + j * 13) % 5) == 0` (20%), with one-based R row/column indices. The
fixtures set the R random seed to 2025 for each fit.

| Case | Observed behavior in R/mixOmics 6.39.0 | Python verification |
|---|---|---|
| `pls`/`spls`: NaN in numeric X, numeric Y, or both; about 5%/20%; `scale=TRUE/FALSE` | Fit succeeds. X/Y and `input.X` retain the original missing positions. Iterative variates and loadings are finite for the tested patterns. | 12 deterministic cases plus mode/sparse variants in `pls_nan_fixtures.json`; equal-NaN numerical comparison. |
| Entirely NaN row in X or Y | Fit succeeds; missing row is represented by zero during iterative products, and variates/loadings remain finite in the tested case. | `pls_X_all_nan_row`, `pls_Y_all_nan_row`. |
| Entirely NaN column in X | Fit succeeds; the X column remains missing and has zero effective loading. `mat.c` is NaN for that predictor on each component because its observed-score denominator is zero. | `pls_X_all_nan_column`; NaN positions are compared explicitly. |
| Entirely NaN column in numeric Y | Fit succeeds; Y preserves the missing column. The measured R fixture has one sign reversal (component 1 in X and Y); other outputs are compared after only that declared sign adjustment. | `pls_Y_all_nan_column`. |
| Constant X variable with one NaN | With `scale=TRUE`, R warns `the standard deviation is zero` and sets the processed column to zero while retaining the NaN in `input.X`. With `scale=FALSE`, the NaN remains in processed X. | `pls_constant_one_na` and `pls_constant_one_na_no_scale`. |
| `near.zero.var=TRUE` with the constant/missing feature | `nearZeroVar` removes the feature and reports its one-based position; the model warns about resetting predictors. An all-NaN column is also classified as zero variance. | `pls_constant_one_na_nzv`; Python positions are zero-based. |
| `ncomp=10` with six X variables and 20 samples | R warns `Reset maximum number of variates 'ncomp' to ncol(X) = 6.` and fits six components. | `test_high_ncomp_with_nan_matches_live_r_clamping`. |
| `plsda`/`splsda` with NaN X and valid classes | Fit succeeds; class indicator Y is complete and score/loadings outputs are finite for the deterministic case. | `plsda_X_5`, `splsda_X_5`. |
| NaN in the DA class vector | R errors: `Unmapped Y contains samples with no associated class. May be caused by NAs in input Y vector`. | Same Python error tested for both `plsda` and `splsda`. |
| CLR input containing NaN | R errors: `For CLR transformation, data must be non-negative with no missing values` (with surrounding newlines). | Same error is asserted. |
| NaN in `predict` newdata, with or without NaN in training X | R accepts the input; after training centering/scaling the missing entries are set to zero for matrix products. Returned prediction/variates/coefficients are finite for the tested data. | Regression and DA fixtures compare predictions directly; DA covers `dist="all"` and each individual distance. |
| `vip`, `selectVar`, and `summary` on regression models fitted with NaN | R methods execute; VIP/selected loading values and pairwise-complete communalities/redundancy are finite for the tested partial-missing pattern. | Compared with live R in `test_nan_vip_select_var_and_summary_match_live_r`. |
| `summary(plsda)` on an X-NaN model | R errors with `argument of length 0`; this is the same existing DA-summary limitation as complete data. | Python `summary()` remains available as an extension. |
| `nipals` with complete or partially missing data | Returns `eig`, `t`, and `p`; partial NaNs are handled without pre-imputation. Entirely missing rows or columns error: `some rows or columns are entirely missing. Remove those before running pca.` | Unit and fixture/live tests compare all decomposition outputs. |
| `impute.nipals` with no missing data | Prints `no missing values in 'X' to impute` and returns X unchanged. | Python returns an equal copy and logs the corresponding message. |
| `impute.nipals` with NaN and low `ncomp` | Emits message `consider high 'ncomp' for more accurate imputation of the missing values.` and still imputes. For the deterministic 5×4 example, cell `(2,3)` with `ncomp=2` becomes `5.001201817` in R. | Imputed values and positions match R within `1e-6`; the `ncomp=4` fixture is also compared. |

For `nearZeroVar`, missing observations are omitted when computing frequencies
and unique values, while `percentUnique` uses the full row count. The motor
replaces missing residual entries with zero for iteration but retains the
original missing values in the exposed processed/input matrices.

---

## Verification

- Fixed R reference: `mixOmics` 6.39.0, commit
  `b46a71a431d95435da6578ea4652b5e7dec69132`; R 4.6.1. The repository and
  reference commit were checked before implementation.

### Part A — Complete: Yes

- `A0`: model/utility implementation committed as `ad5b85c`.
- `A1`: method tests moved to `tests/pls_methods_test.py`, commit `62307b6`.
- `A2`: 24 R fixture cases span `linnerud`, `nutrimouse`, `srbct`, and
  `diverse16S`; see commits `85325db`, `1921002`, and `c2f2bb7`. DA predictions
  use `dist="all"`; the complete `srbct`/`diverse.16S` matrices are exercised
  by live R tests.
- `A3`: signs are measured before alignment and asserted case-by-case; commits
  `a119a42`, `bff03c0`, and `f160b19`.
- `A4`: comparison script/notebook created and notebook executed; commits
  `b5893bb` and `d112257`. Plots/tables are written under
  `results/pls_r_vs_python/`.
- `A5`: compatibility table and README PLS section committed in `deffba3`.
- Prior measured PLS fixture maximum after only declared sign adjustments:
  `1.14e-13`, below `atol=1e-6`, `rtol=0`.

### Part B — Complete: Yes

- `B0`: the preceding [Missing values](#missing-values) table records executed
  R outcomes/errors and is the contract for the fixtures.
- `B1`: commit `b5beeea` adds mask-aware, single-study two-block iteration,
  projections, deflation, `mat.c`, and `all_outputs` handling. `handle_missing`
  is enabled only by the PLS path; no-NaN PLS fixture values still match their
  references, and the MINT unit suite remained green.
- `B2–B3`: commit `5bd8b2f` aligns DA class-NA errors, NaN training/newdata
  prediction, and `vip`/`select_var`/`summary` behavior.
- `B4`: commit `65f4ef1` adds `nipals` and `impute_nipals`; no-NaN NIPALS outputs
  and deterministic imputation agree with R.
- `B5`: 28 deterministic model cases plus NIPALS/imputation references are
  generated by `tests/comparison/r_reference/generate_pls_nan_fixtures.R`;
  R seed 2025 is reset per model fit. `pls_nan_fixtures.json` is 400,145 bytes.
  Fixture/live tests, the notebook's Missing values section, and this contract
  are committed in `e4435ed`; the R generator SPDX header is in `8da98bf`.
- MINT multi-study, block/MINT/DIABLO, RCC, and PCA behavior was not changed.

### Maximum absolute differences by output

PLS-family fixture outputs are compared after applying only declared component
sign flips. Missing-value outputs use `equal_nan=True`; all numeric comparisons
use `atol=1e-6`, `rtol=0`.

| Part A output | Max `|R − Python|` |
|---|---:|
| `predict_variates` | `1.14e-13` |
| `variates_Y` | `4.98e-14` |
| `loadings_X` | `4.13e-14` |
| `variates_X` | `3.75e-14` |
| `X` | `3.69e-14` |
| `loadings_star_X` | `2.96e-14` |
| `predict` | `2.85e-14` |
| `predict_centroids` | `6.67e-15` |
| `mat.c` | `2.00e-15` |
| `prop_expl_var_Y` | `2.00e-15` |
| `loadings_Y` | `1.92e-15` |
| `loadings_star_Y` | `1.89e-15` |
| `predict_B.hat` | `1.69e-15` |
| `ind.mat` | `6.67e-16` |
| `prop_expl_var_X` | `5.56e-16` |
| `Y` | `0` |

| Part B output | Max `|R − Python|` |
|---|---:|
| `variates_Y` | `2.63e-14` |
| `imputed_matrix` | `7.11e-15` |
| `prop_expl_var_Y` | `1.84e-15` |
| `variates_X` | `1.78e-15` |
| `predict_variates` | `1.56e-15` |
| `X`, `mat.c` | `8.89e-16` |
| `loadings_star_X`, `nipals_p` | `7.78e-16` |
| `Y` | `6.67e-16` |
| `loadings_X` | `6.67e-16` |
| `loadings_Y`, `loadings_star_Y` | `5.84e-16` |
| `predict_centroids` | `5.56e-16` |
| `nipals_t` | `4.45e-16` |
| `predict_B.hat` | `3.96e-16` |
| `prop_expl_var_X` | `3.34e-16` |
| `predict` | `2.78e-16` |
| `input_X`, `input_Y`, `ind.mat`, `nipals_eig` | `0` |

### Sign flips measured before alignment

- Part A fixtures: all cases have zero flips except `nutrimouse/plsda`, where
  X and Y component 2 flip. Complete-data live `srbct/plsda` also flips
  component 2 in X and Y; its deterministic 40-gene fixture subset does not.
- Part B fixtures: all 28 PLS-family cases have one flip in both X and Y on
  component 2, except `pls_Y_all_nan_column`, which flips component 1 in both
  blocks. `nipals`/imputation fixtures have zero sign flips.
- The SVD diagnosis for Part A `nutrimouse/plsda`: first and second R/Python
  residual cross-products differ by at most `1.42e-14` and `2.49e-14`. R uses
  `rARPACK::svds` for cross-products with more than three columns. On the second
  residual its U/V signs have dot products `−1` against R full `svd` and SciPy
  `gesdd`/`gesvd`; that iterative-SVD sign choice accounts for the observed
  component-2 reversal. The pinned run does not reproduce the component-1
  inversion mentioned in an earlier review. PLS keeps `normalize_svd_sign=False`.
- Paired sign reversals leave predictions/class labels, VIP, explained-variance
  magnitudes, and communalities/redundancy invariant. Variates, loadings,
  `loadings.star`, `mat.c`, selected loading values, prediction variates, and
  centroids are sign-sensitive.

### Test and artifact evidence

- `pytest tests -q -m "not r_oracle and not timing"`: 489 passed, 75 deselected,
  1 xfailed.
- `pytest -m r_oracle -q`: 73 passed, 491 deselected, 1 xfailed.
- `compileall` and SPDX header checks passed for the new Python files.
- No-NaN regression checks: 24 Part A fixture cases and 98 MINT tests passed;
  the PCA tests passed (2 tests).
- Focused NaN checks: 30 fixture cases, 41 live NaN-oracle checks, 21 model
  unit tests, 43 methods tests, and 6 NIPALS unit tests passed.
- Required commands:

  ```bash
  pytest tests -q -m "not r_oracle and not timing"
  pytest -m r_oracle -q
  python -m compileall -q pythomics tests
  ```

- SPDX scan checked all 18 changed Python files; every file has the
  `AGPL-3.0-only` identifier. (`reuse lint` is not installed in this runtime.)
- Complete R dataset dimensions: `linnerud` X/Y 20×3, `nutrimouse` genes
  40×120, `srbct` genes 63×2308, and `diverse.16S` TSS 162×1674.
- Notebook:
  [`pls_r_vs_python.ipynb`](../tests/comparison/pls_r_vs_python.ipynb), executed
  using `jupyter nbconvert --execute --inplace`.

---

## Limitations and out of scope

The following mixOmics features are not implemented for PLS:

- multilevel decomposition (`multilevel`);
- the remaining PLS visualizations `cim` and `network` (`plotIndiv`, `plotVar`
  and `plotLoadings` are implemented, see [`docs/plots.md`](plots.md));
- NaN handling in MINT multi-study, DIABLO, block PLS, or MINT PLS; NaN support
  is scoped to the single-study two-block PLS family;
- ILR and other log-ratio transformations beyond CLR.
- packaging changes to `requires-python` and CI changes.

The performance assessment (`perf`) and the model selection (`tune`) are
implemented; see [`docs/perf_tune.md`](perf_tune.md).

---

## Common errors

- `'X' must be a numeric matrix.` — pass a 2-D numeric array or DataFrame.
- `'Y' should be a factor or a class vector.` — DA expects a 1-D vector.
- `'Y' should be a factor with more than one level` — DA needs at least two
  classes.
- `For 'canonical mode', 'ncomp' needs to be lower than ncol(Y)` — canonical
  mode is bounded by the number of Y variables.
- `'newdata' must include all the variables of 'object$X'` — column names do
  not match the training data.
- CLR errors — input contains zeros or negative values; add a positive offset
  before fitting.

---

## References

1. Wold, S., Sjöström, M., Eriksson, L. (2001). *PLS-regression: a basic tool
   of chemometrics.* Chemometrics and Intelligent Laboratory Systems, 58(2),
   109–130.
2. Barker, M., Rayens, W. (2003). *Partial least squares for discrimination.*
   Journal of Chemometrics, 17(3), 166–173.
3. Rohart, F., Gautier, B., Singh, A., Lê Cao, K.-A. (2017). *mixOmics: An R
   package for 'omics feature selection and multiple data integration.* PLOS
   Computational Biology, 13(11), e1005752.
4. mixOmics source: `pls`, `spls`, `plsda`, `splsda`,
   `internal_wrapper.mint`, `internal_mint.block`, and
   `internal_mint.block_helpers.R`, pinned at commit
   `b46a71a431d95435da6578ea4652b5e7dec69132`.
