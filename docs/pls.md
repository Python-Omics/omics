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

### `pls`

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
```

Fits a two-block PLS model. `mode` is one of `"regression"`, `"canonical"`,
`"invariant"` or `"classic"`. `X` and `Y` can be NumPy arrays or pandas
DataFrames; DataFrame row/column names are preserved in `result.names`.

### `spls`

```python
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
attributes. Factor/categorical level order is preserved in `levels`; indicator
columns follow the sorted class order (as in R's `unmap`).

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

The implementation uses the same two-block MINT engine used by the rest of
`pythomics`:

- design `[[0, 1], [1, 0]]`, Horst scheme, SVD initialization;
- NIPALS deflation, with Y not deflated for regression/DA;
- `scale=True` centers and divides by the sample standard deviation (`ddof=1`);
- SVD signs are not normalized, matching the LAPACK behavior used by R for
  these sizes. Component signs can still differ in some cases; align signs
  before comparing matrices.

Verified against `mixOmics` 6.39.0 (commit
`b46a71a431d95435da6578ea4652b5e7dec69132`) on `linnerud` and `nutrimouse`.
Variates, loadings, `loadings.star`, `mat.c`, `prop_expl_var`, VIP,
`selectVar`, `summary` communicabilities/redundancy and `predict` outputs match
to floating-point precision. DA predictions match after aligning component
signs.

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

## Limitations and out of scope

The following mixOmics features are not implemented for PLS:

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
