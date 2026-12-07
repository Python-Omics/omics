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
| `vip(object)` | `PLSResult.vip()` |
| `summary(object)` | `PLSResult.summary()` |
| `print(object)` | `print(result)` / `result.print()` |

The functions return a `PLSResult`. DA models (`plsda`, `splsda`) use the same
result class with `is_da == True`.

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
- [Algorithm and R compatibility](#algorithm-and-r-compatibility)
- [Equivalence matrix](#equivalence-matrix)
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

#### `vip`

```python
result.vip()
```

Returns a pandas DataFrame of VIP values with variables as rows and components
as columns.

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
| Python DA `summary()` | Extension | Python returns `PLSSummary`; R `summary.plsda` errors with `argument of length 0`. |
| Python result containers and 0-based NZV positions | Extension | Python dictionaries, arrays, DataFrames, and 0-based positions expose equivalent values with Python-native structure. |
| `keep_y` for DA models | Not applicable | DA response is a class vector converted to its indicator matrix; `splsda` exposes `keep_x`. |
| Multilevel, plotting, tuning/performance, block/MINT/DIABLO, ILR | Out of scope | Not implemented in this two-block PLS family. |

---

## Verification

- R reference: `mixOmics` 6.39.0, commit
  `b46a71a431d95435da6578ea4652b5e7dec69132`; R 4.6.1.
- Fixtures are generated by
  `tests/comparison/r_reference/generate_pls_fixtures.R` into one JSON file per
  dataset. Large datasets use deterministic feature subsets in fixtures:
  40 of 2308 `srbct` genes and 60 of 1674 `diverse.16S` TSS features. Live
  `r_oracle` tests use complete datasets.
- Regenerate fixtures:

  ```bash
  Rscript tests/comparison/r_reference/generate_pls_fixtures.R \
    tests/comparison/r_reference
  ```

- Fixture coverage: 24 fitted cases across `linnerud`, `nutrimouse`, `srbct`,
  and `diverse16S`, including PLS/sPLS modes and scales, DA predictions with
  `dist="all"`, near-zero variance, and CLR.
- Before sign adjustment, one component differs in `nutrimouse/plsda`: the
  second component of both X and Y variates. All other fixture cases have zero
  sign-flipped columns. This pinned run measures component 2; it does not
  reproduce the component-1 inversion reported in an earlier review.
- The complete-data live oracle also measures one sign-flipped component in
  `srbct/plsda` (component 2 in both X and Y); the deterministic 40-gene fixture
  subset has no sign flip for this case.
- SVD diagnosis for `nutrimouse/plsda`: the first R/Python cross-product
  matrices differ by at most `1.42e-14`; the second residual matrices differ by
  at most `2.49e-14`. On the first residual, R `svds` and SciPy `gesdd`/`gesvd`
  singular vectors have dot products `+1` for both U and V. On the second
  residual, R `svds` has dot products `-1` for U and V relative to R full `svd`
  and SciPy `gesdd`/`gesvd`; this iterative-SVD sign choice accounts for the
  measured component-2 sign reversal. No global deterministic sign rule is
  applied in the PLS path.
- The paired sign reversal leaves predicted responses/class labels, VIP,
  explained-variance magnitudes, and communalities/redundancy invariant. Signed
  variates, loadings, `loadings.star`, `mat.c`, selected loading values,
  prediction variates, and centroids are sign-sensitive.
- Maximum fixture absolute difference after applying only the declared sign
  flip: `1.14e-13` (tolerance `atol=1e-6`, `rtol=0`). Full dataset dimensions
  are `linnerud` 20×3/20×3, `nutrimouse` genes 40×120, `srbct` 63×2308, and
  `diverse.16S` TSS 162×1674.
- Verification run: 24 fixture comparisons passed; the non-`r_oracle`,
  non-timing suite reported 425 passed and 1 xfailed; the live `r_oracle` suite
  reported 32 passed and 1 xfailed. The environment-sensitive timing marker
  passed once, then failed twice on the unrelated `time_gram_form` slope
  threshold (measured 1.387 and 1.385; required `>1.5`).
- The comparison notebook writes tables and plots to
  `results/pls_r_vs_python/`:
  [`pls_r_vs_python.ipynb`](../tests/comparison/pls_r_vs_python.ipynb).
- Test commands:

  ```bash
  python -m pytest -m "not r_oracle and not timing" -q
  python -m pytest -m r_oracle -q
  python -m pytest -m timing -q
  python -m pytest tests/comparison/pls_vs_r_fixture_test.py -q
  ```

---

## Limitations and out of scope

The following mixOmics features are not implemented for PLS:

- missing-value (`NaN`) handling;
- multilevel decomposition (`multilevel`);
- PLS visualization (`plotIndiv`, `plotVar`, `plotLoadings`, `cim`, `network`);
- tuning and performance (`perf`, `tune`, `auroc`, `confusion`);
- block/mint/DIABLO integration (`block.pls`, `mint.pls`, `wrapper.mint`);
- ILR and other log-ratio transformations beyond CLR.

The two-block PLS engine is shared with MINT; this module does not modify MINT
behavior.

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
