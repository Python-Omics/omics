# `pythomics.models.rcc`

**RCC** (*Regularized Canonical Correlation Analysis*) is a symmetric method for
studying the association between two blocks of variables measured on the same
samples: `X` of shape `(n, p)` and `Y` of shape `(n, q)`.

Unlike classical CCA, RCC regularizes the covariance matrices `Cov(X)` and
`Cov(Y)` by adding a multiple of the identity (ridge) or by estimating a
shrinkage intensity (shrinkage), which makes it usable with collinear data or
with more variables than samples. `pythomics` implements the algorithm of
`mixOmics::rcc` and `mixOmics::tune.rcc`, and exposes the result as an
`RCCResult` object with S3-like properties and methods.

> `rcc` is a **function**, not a scikit-learn estimator. `tune_rcc` lives in
> `pythomics.tools` and returns a `TuneRCCResult`.

The generic sample, variable and loading plots of every model, including the
canonical ones, are documented in [`docs/plots.md`](plots.md).

---

## Contents

- [Installation and import](#installation-and-import)
- [Quick start](#quick-start)
- [API reference](#api-reference)
  - [`rcc`](#rcc)
  - [Hyperparameters](#hyperparameters)
  - [`RCCResult`](#rccresult)
  - [R-style properties](#r-style-properties)
  - [`RCCResult` methods](#rccresult-methods)
  - [`tune_rcc`](#tune_rcc)
  - [`TuneRCCResult`](#tunercresult)
  - [`tune` (generic)](#tune-generic)
  - [`explained_variance`](#explained_variance)
- [Algorithm details](#algorithm-details)
- [scikit-learn compatibility](#scikit-learn-compatibility)
- [R compatibility](#r-compatibility)
- [Cambios de comportamiento](#cambios-de-comportamiento)
- [Verification](#verification)
- [Limitations and notes](#limitations-and-notes)
- [Common errors](#common-errors)
- [References](#references)

---

## Installation and import

RCC is part of `pythomics`. The core computation only requires `numpy` and
`pandas`; `joblib` is used by `tune_rcc` and `matplotlib` by the visualization
methods.

```python
from pythomics.models import RCCResult, explained_variance, rcc
from pythomics.tools import TuneRCCResult, tune, tune_rcc
```

Related general visualizations:

```python
from pythomics.visualizations import image_tune_rcc, img_cor, plot_tune_rcc
```

Optional dependencies:

```bash
pip install matplotlib joblib   # plots and parallel tuning
```

---

## Quick start

```python
import numpy as np
from sklearn.datasets import load_linnerud

from pythomics.models import rcc
from pythomics.tools import tune_rcc

data = load_linnerud()
X = data["data"].astype(float)        # exercise, (20, 3)
Y = data["target"].astype(float)      # physiological, (20, 3)

# 1. RCC with default parameters (ridge, lambda1=lambda2=0)
model = rcc(X, Y, ncomp=2, method="ridge")
print(model.cor_named)                # canonical correlations, indexed "1".."k"
print(model.prop_expl_var)            # {"X": Series, "Y": Series}

# 2. Tune lambda1/lambda2 by cross-validation
cv = tune_rcc(X, Y, validation="loo")
# or validation="Mfold", folds=10, seed=20
print(cv.opt_lambda1, cv.opt_lambda2, cv.opt_score)
print(cv.mat.shape)                   # (len(grid1), len(grid2))

# 3. Final RCC with the optimal hyperparameters
final = rcc(
    X, Y, ncomp=2, method="ridge",
    lambda1=cv.opt_lambda1, lambda2=cv.opt_lambda2,
)

# 4. Outputs and S3-like methods
final.print()
summary = final.summary(cutoff=0.5)
fig, ax = final.plot()                                  # correlation scree plot
fig, ax = final.plot_indiv(rep_space="XY-variate")      # samples
fig, ax = final.plot_var()                              # correlation circle
fig, ax = final.cim(comp=(1, None))                     # X vs Y map

# 5. Shrinkage: lambdas estimated automatically
shrunk = rcc(X, Y, ncomp=2, method="shrinkage")
print(shrunk.lambda_)
```

---

## API reference

### `rcc`

```python
rcc(X, Y, ncomp=2, method="ridge", lambda1=0.0, lambda2=0.0)
```

Fits an RCC model and returns an [`RCCResult`](#rccresult).

#### `X`, `Y`

Numeric matrices of shape `(n, p)` and `(n, q)` with the **same number of
rows**. `numpy.ndarray`, `pandas.DataFrame` and, in general, any array-like
convertible to `float` are accepted.

- `NaN` values are allowed with `method="ridge"` and handled through
  pairwise-complete covariances.
- Infinite values are always rejected.
- If `X`/`Y` are `DataFrame`s, their columns and index are used as variable and
  sample names.
- If they are arrays, variable names are generated as `X1..Xp` and `Y1..Yq`,
  and samples as `0..n-1`.

#### `ncomp`

Number of canonical components. It is rounded to the nearest integer and must
satisfy `1 <= ncomp <= min(p, q)`; exceeding it raises `ValueError` (R also
requires `comp <= min(p, q)`).

#### `method`

- `"ridge"` (default): ridge regularization with `lambda1`/`lambda2`.
- `"shrinkage"`: estimates the intensities with the Schafer–Strimmer formula
  (implemented in `rcc_utilities.cov_shrink`). In this mode `NaN` values and
  `n < 3` are not allowed.

Any other value raises `ValueError`.

#### `lambda1`, `lambda2`

Non-negative ridge penalties for `X` and `Y`. They must be finite and `>= 0`.
They are ignored with `method="shrinkage"`, where they are replaced by the
estimated values.

---

### Hyperparameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `X` | array-like, `(n, p)` | required | First block. |
| `Y` | array-like, `(n, q)` | required | Second block. |
| `ncomp` | `int` | `2` | Canonical components, `1..min(p, q)`. |
| `method` | `{"ridge", "shrinkage"}` | `"ridge"` | Regularization type. |
| `lambda1` | `float` | `0.0` | Ridge for `Cov(X)`; ignored with shrinkage. |
| `lambda2` | `float` | `0.0` | Ridge for `Cov(Y)`; ignored with shrinkage. |

---

### `RCCResult`

Result container with the model computations and compatibility with the R `rcc`
object.

| Attribute | Type | Description |
|---|---|---|
| `cor` | `np.ndarray` | Canonical correlations (length `min(p, q)`). |
| `xcoef` | `np.ndarray`, `(p, ncomp)` | `X` coefficients (loadings). |
| `ycoef` | `np.ndarray`, `(q, ncomp)` | `Y` coefficients (loadings). |
| `variates_x` | `np.ndarray`, `(n, ncomp)` | `X` variates. |
| `variates_y` | `np.ndarray`, `(n, ncomp)` | `Y` variates. |
| `lambda1`, `lambda2` | `float` | Lambdas used (input or estimated). |
| `ncomp` | `int` | Requested components. |
| `method` | `str` | `"ridge"` or `"shrinkage"`. |
| `x_names`, `y_names` | `list[str]` | Variable names. |
| `prop_expl_var_x`, `prop_expl_var_y` | `pandas.Series` | Explained variance per component (`comp1..compK`). |
| `X`, `Y` | `np.ndarray` | Original data used in the fit. |
| `sample_names` | `list` | Sample names (strings for `DataFrame`; `0..n-1` without an index). |
| `cor_named` | `pandas.Series` | `cor` indexed by `"1".."k"` (Python API). |
| `call` | `dict` | Parameters used: `ncomp`, `method`, `lambda1`, `lambda2`. |

#### R-style properties

| Property | R equivalent | Content |
|---|---|---|
| `loadings` | `object$loadings` | `{"X": xcoef, "Y": ycoef}` |
| `variates` | `object$variates` | `{"X": variates_x, "Y": variates_y}` |
| `lambda_` | `object$lambda` | `{"lambda1": ..., "lambda2": ...}` |
| `prop_expl_var` | `object$prop_expl_var` | `{"X": ..., "Y": ...}` |
| `names` | `object$names` | `{"sample", "colnames", "X", "Y"}` |

---

### `RCCResult` methods

#### `print()` and `str()`

`print()` prints and returns the compact `print.rcc` text (call, components,
lambdas and `X`/`Y` dimensions). `str(model)` / `format_rcc(model)` return the
same text without printing.

```python
model.print()
text = str(model)
```

#### `summary(cutoff=None, digits=4, what=None)`

Computes and returns an `RCCSummary` with canonical correlations, communalities
and redundancy. Unlike older `pythomics` releases, it never prints. `cutoff`
keeps variables with at least one `|corr| > cutoff` against the bisect
`variates_X + variates_Y`, using a strict `>` as R does. When no variable is
kept in either block, it raises the R message
`"Cutoff value very high for the components 1:ncomp. ..."`.

`what` accepts `"all"`, `"communalities"`, `"redundancy"` or unique prefixes
(the latter is a Python convenience; R requires exact values). R's
`summary.rcc` has no `ncomp` argument, so the number of components is always
`result.ncomp`.

```python
summary = model.summary(cutoff=0.5, what="comm")
print(summary.cor, summary.can_cor, summary.keep)
print(summary.communalities["Cm.X"]["own"])
```

`RCCSummary` contains `ncomp`, `cor`, `cutoff`, `communalities`, `redundance`,
`digits`, `can_cor`, `keep`, `what` and `method`. Communalities and redundancy
are labelled DataFrames (`comp 1`, `comp 2`, ...), not arrays. `str(summary)`
renders a `print.summary.rcc`-like text; the duplicated `Rd.Y$opp` label in R's
printer is corrected to `own`/`opp`. `NaN` in the "own" communalities is
preserved when a canonical correlation is zero, as in R.

#### `plot(type="barplot", **kwargs)`

Canonical-correlation plot analogous to R `plot.rcc`. It uses the **full**
`result.cor` vector (not only `ncomp`). `barplot` draws bars; `p`, `l`, `b`,
`o`, `h` and `s` map to matplotlib line styles; `"point"` is accepted as an
alias of `"p"`. `ylim=(0, 1)`, xlabel `"Dimension"` and ylabel
`"Canonical correlation"`. Passing the deprecated `scree_type` raises
`"'scree.type' has been replaced by 'type'"`. Returns `(fig, ax)`.

#### `plot_indiv(comp=(1, 2), rep_space="multi", ind_names=True, group=None, legend=True, **kwargs)`

Sample plot analogous to R `plotIndiv.rcc`. The default is now `"multi"` (two
X/Y panels), matching R; older releases defaulted to `"XY-variate"`.
`rep_space` also accepts `"X-variate"`, `"Y-variate"` and `"XY-variate"`, where
the latter is `(variates_X + variates_Y) / 2`. Unique prefixes resolve like R's
`match.arg`; `"X"` is ambiguous between `"XY-variate"` and `"X-variate"`.

- `comp`: component pair `(i, j)` or a single integer (uses `i, i+1`).
- `group`: optional labels used to color points and build a legend.
- `ind_names`: annotates sample names.
- `ax`: only valid with a single panel; passing it together with `"multi"`
  raises `ValueError`.
- Blocks are labelled `"Block: X"`, `"Block: Y"` or `"PlotIndiv"`, as in R's
  returned data frame.

Alias: `plotIndiv()`. Pass `ellipse=True` to draw per-group confidence
ellipses with R's `coord.ellipse` formula; `ellipse_level` defaults to `0.95`.
Ellipses require `group` and are skipped for groups with fewer than two samples.

#### `plot_var(comp=(1, 2), cutoff=None, rad_in=0.5, **kwargs)`

Variable correlation circle analogous to `plotVar.rcc`. Coordinates are
`cor(block, orthogonalised_bisect)`, where
`bisect = variates_X[, comp] + variates_Y[, comp]` and the orthogonalisation
follows R `mixOmics:::.cor_orthogonalised`; the old raw-variate correlation is
no longer used. `cutoff` keeps points with `|x| > cutoff` **or** `|y| > cutoff`;
if nothing remains, it raises `"Cutoff value very high ... No variable was
selected."`. `rad_in` must lie in `[0, 1]`. X uses a blue circle and Y an orange
triangle (`color.mixo` defaults). Returns `(fig, ax)`. Alias: `plotVar()`.
`plot_loadings()` / `plotLoadings()` are separate loading plots (see below).

#### `cim(comp=None, cutoff=0.0, mapping="XY", cluster="none", dist_method="euclidean", clust_method="complete", return_order=False, **kwargs)`

Clustered image map analogous to R `cim.rcc`. For `mapping="XY"` the matrix is
`cor(X, bisect) @ t(cor(Y, bisect))`, with
`bisect = variates_X[, comp] + variates_Y[, comp]`. Selected components are
**summed**, not averaged. `comp` accepts `None` (all components), an integer, a
sequence, or the legacy `(k, None)` form for components `1..k`.
`mapping="X"`/`"Y"` return the column-centred input block, following R's
`scale(..., center=TRUE, scale=FALSE)`; `cutoff` is ignored there as in R.
`cutoff` applies only to `"XY"`, first to rows then to columns, and raises
`"cutoff value very high. No variable was selected."` if empty. `cluster`
defaults to `"none"` and also accepts `"row"`, `"column"` and `"both"`.
`dist_method` accepts `"euclidean"`, `"correlation"`, `"maximum"`,
`"manhattan"`, `"canberra"`, `"binary"` and `"minkowski"`; `clust_method`
accepts `"ward.D"`, `"single"`, `"complete"`, `"average"`, `"mcquitty"`,
`"median"` and `"centroid"`. Dendrogram leaves are reordered with R's
`reorder(ddr, rowMeans)` rule. `"ward.D"` has no exact SciPy equivalent and
raises `NotImplementedError`. With `return_order=True`, returns
`(fig, ax, {"row": 0-based order or None, "column": ...})`.

#### Pure helpers

The following helpers return values without plotting or printing:

| Helper | R equivalent | Returns |
|---|---|---|
| `format_rcc(result)` | `print.rcc` text | `str` |
| `var_coordinates_rcc(result, comp=(1, 2))` | `plotVar.rcc` coordinates | `variable`, `block`, `x`, `y` DataFrame |
| `indiv_coordinates_rcc(result, comp=(1, 2), rep_space="multi")` | `plotIndiv.rcc` coordinates | `sample`, `block`, `x`, `y` DataFrame |
| `ellipse_coordinates(x, y, level=0.95, npoints=100)` | `coord.ellipse` | `(100, 2)` ellipse coordinates |
| `cim_rcc_matrix(result, comp=None, mapping="XY", cutoff=0.0)` | `cim.rcc` matrix | labelled DataFrame |
| `dendrogram_order(data, weights=None, dist_method="euclidean", clust_method="complete")` | `cim.rcc` reordered leaves | 0-based index array |
| `loadings_rcc(result, block="X", comp=1, ndisplay=None)` | `selectVar`/`get.name.and.value` | `variable`, `value` DataFrame sorted by decreasing `abs(value)` |
| `plot_loadings_rcc(...)` | `plotLoadings.rcc` | `(fig, ax)` ordered bars |

`RCCResult` exposes `variable_coordinates()`, `individual_coordinates()`,
`cim_matrix()` and `loadings_rcc()` wrappers. In mixOmics 6.39.0,
`plotLoadings.rcc` itself errors because `selectVar.rcc` is not registered; the
Python helper implements the underlying `selectVar.mixo_pls` ordering. See
[`upstream_issue_plotLoadings_rcc.md`](upstream_issue_plotLoadings_rcc.md).

---

### `tune_rcc`

```python
tune_rcc(
    X, Y,
    grid1=None, grid2=None,
    validation="loo",
    folds=10,
    folds_list=None,
    normalize_sign=False,
    n_jobs=1,
    seed=None,
)
```

Selects `lambda1`/`lambda2` by cross-validation, analogous to
`mixOmics::tune.rcc`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `X`, `Y` | array-like | required | Blocks with the same number of rows. |
| `grid1`, `grid2` | array-like | `np.linspace(0.001, 1, 5)` | Penalty grids. |
| `validation` | `{"loo", "Mfold"}` | `"loo"` | CV scheme; unambiguous prefixes are accepted (`"l"`, `"M"`). |
| `folds` | `int` | `10` | Number of folds for `Mfold`; must be in `2..n`. |
| `folds_list` | sequence of arrays | `None` | Explicit 0-based partitions; only with `Mfold`. |
| `normalize_sign` | `bool` | `False` | Fixes the X loading sign per fold (largest `|xcoef|` component positive). |
| `n_jobs` | `int` | `1` | `joblib` jobs; `-1` uses all CPUs. |
| `seed` | `int` or `None` | `None` | Seed used to generate `Mfold` folds. |

Notes:

- `grid1` varies fastest (`expand.grid`); `mat[i, j]` corresponds to
  `(grid1[i], grid2[j])`.
- In `Mfold` the split is interleaved: `perm[i::M]`, equivalent to R's
  `split(sample(n), rep(1:M, length=n))`. R and NumPy RNG streams differ for the
  same seed; pass `folds_list` for exact parity.
- Folds are generated **once**, so `n_jobs=1` and `n_jobs>1` produce the same
  result.
- If all cells are `NaN`, a `ValueError` is raised; individual `NaN` cells are
  ignored when choosing the optimum.
- Ties select the first cell in `expand.grid` order.

---

### `TuneRCCResult`

| Attribute | Type | Description |
|---|---|---|
| `opt_lambda1`, `opt_lambda2` | `float` | Optimal lambdas. |
| `opt_score` | `float` | Best CV score. |
| `grid1`, `grid2` | `np.ndarray` | Evaluated grids. |
| `mat` | `np.ndarray` | Score matrix `(len(grid1), len(grid2))`. |
| `call` | `dict` | `validation`, `folds`, `folds_list`, `normalize_sign`, `n_jobs`, `seed`, `n_obs`. |

Methods: `print()` and `summary()` (dict with optima, grids, matrix and call).

---

### `tune` (generic)

```python
tune(X, Y, method="rcc", **kwargs)
```

Dispatcher analogous to R's `tune`. The methods `"rcc"`, `"pls"`, `"spls"`,
`"plsda"` and `"splsda"` are implemented; `"rcc"` delegates to `tune_rcc` and
the PLS methods to the routines of [`docs/perf_tune.md`](perf_tune.md). Any
other method raises `NotImplementedError`.

---

### `explained_variance`

```python
explained_variance(data, variates, ncomp)
```

Helper used by `rcc` to compute the proportion of explained variance. It
replicates `mixOmics:::explained_variance`:

- Replaces `NaN` with `0` in `data`.
- Computes `||dataᵀ t_h||² / (||t_h||² · ||data||_F²)` per component.
- Returns a `pandas.Series` indexed `comp1..compK`.

---

## Algorithm details

### Preprocessing

`rcc` column-centers `X` and `Y` to compute the variates:

```
Xc = X - nanmean(X, axis=0)    (NaN -> 0)
Yc = Y - nanmean(Y, axis=0)    (NaN -> 0)
variates_x = Xc @ xcoef
variates_y = Yc @ ycoef
```

Explained variance is computed on the **original** data (`X`, `Y`), not on the
centered data, replacing `NaN` with 0.

### Ridge covariances

With `method="ridge"`:

```
Cxx = Cov_pairwise(X) + lambda1 * I_p
Cyy = Cov_pairwise(Y) + lambda2 * I_q
Cxy = Cov_pairwise(X, Y)
```

`cov_pairwise` uses, for each variable pair, only the rows where both are
observed, centering by that subset mean (equivalent to R's
`var(..., use="pairwise")`/`cov(..., use="pairwise")`).

### Shrinkage covariances

With `method="shrinkage"`:

1. The variance intensity (`estimate_lambda_var`) is estimated with the target
   set to the median of the empirical variances.
2. The correlation intensity (`estimate_lambda_cor`) is estimated with the
   identity as target.
3. `Cxx`/`Cyy` are built from the shrunk standard deviations (`sc`) and the
   shrunk correlation.
4. The cross-covariance is scaled by
   `sqrt((1 - lambda_x)(1 - lambda_y))` and the `sc` of each block.

Both intensities are stored as `lambda1`/`lambda2` in the result.

### Decomposition

```
Lx = chol(Cxx)        # upper triangular in R; NumPy uses the lower factor
Ly = chol(Cyy)
M  = Lx⁻¹ · Cxy · Ly⁻ᵀ
SVD(M) = U · diag(cor) · Vᵀ
xcoef = Lx⁻ᵀ · U[:, :ncomp]
ycoef = Ly⁻ᵀ · V[:, :ncomp]
```

If `p < q`, the SVD is applied to `Mᵀ` and the coefficients are swapped, as in
R. `cor` has full length `min(p, q)`; `xcoef`/`ycoef` and the variates are
truncated to `ncomp`.

### Sign convention

R (LAPACK) and NumPy (OpenBLAS) may choose opposite signs for a pair of
singular vectors. Correlations, loadings and variates are **equivalent up to
sign** per component. In `tune_rcc` this can affect the CV score because scores
from all folds are concatenated without centering, so each fold's sign affects
the global mean. `normalize_sign=True` fixes the sign deterministically in each
fold; it is off by default to preserve R's behavior.

### Cross-validation (`Mfold`)

For each fold, `rcc(ncomp=1)` is fitted on the training rows and the omitted
rows are projected **without subtracting the training mean**, as in R. `NaN`
values in the omitted rows are replaced by 0 **permanently on a local copy**, so
later folds train on those already-imputed rows (a real R quirk). The score is
the pairwise-complete Pearson correlation between the concatenated `X` and `Y`
scores.

### Parallelism

`joblib` replaces `BiocParallel`. Parallelization is over grid cells; folds are
generated once beforehand, so serial and parallel runs produce the same result.
On Windows/loky, guard your own scripts with `if __name__ == "__main__":`.

---

## scikit-learn compatibility

`rcc` follows mixOmics' functional style, not a scikit-learn estimator:

- It does not inherit from `BaseEstimator`/`TransformerMixin` and does not
  implement `fit`/`transform`/`get_params`.
- Inputs are two matrices `X` and `Y`; the output is an `RCCResult`.
- `tune_rcc` returns a `TuneRCCResult`, not a model.

For estimator-style workflows, use `MINT` (which exposes `fit`, `transform`,
`get_params`, `clone`). RCC and MINT solve different problems: two symmetric
blocks (RCC) versus multi-block/multi-study integration (MINT).

---

## R compatibility

| `pythomics` | `mixOmics` / R |
|---|---|
| `rcc(...)` | `rcc(...)` |
| `RCCResult.cor_named` | `object$cor` (names `1..k`) |
| `RCCResult.loadings` | `object$loadings` |
| `RCCResult.variates` | `object$variates` |
| `RCCResult.lambda_` | `object$lambda` |
| `RCCResult.prop_expl_var` | `object$prop_expl_var` |
| `RCCResult.names` | `object$names` |
| `result.print()` | `print.rcc` |
| `result.summary()` | `summary.rcc` |
| `result.plot()` | `plot.rcc` |
| `result.plot_indiv()` | `plotIndiv.rcc` |
| `result.plot_var()` | `plotVar.rcc` |
| `result.plot_loadings()` | `plotLoadings.rcc` (see note) |
| `result.cim()` | `cim.rcc` |
| `tune_rcc(...)` | `tune.rcc(...)` |
| `tune(..., method="rcc")` | `tune(..., method="rcc")` |
| `explained_variance(...)` | `mixOmics:::explained_variance` |

Notable differences:

- `verbose.call` is not implemented; `call` is a `dict` with the parameters.
- `cor` remains an `np.ndarray` for compatibility; the `1..k` names are in
  `cor_named`.
- `print`/`summary`/`plot`/`cim` are Python approximations of R's output and
  plots, not byte-for-byte replicas. The numerical summary/cim/plotVar/
  plotIndiv values do match the R fixtures.
- `summary(what=...)` accepts unique prefixes, while R compares exact strings.
  R's `what="comm"` therefore silently returns no communalities; Python resolves
  it to `"communalities"`.
- R `summary.rcc` has no `ncomp` argument; Python also uses `result.ncomp`.
- R's `print.summary.rcc` repeats the `Rd.Y$opp` label twice; Python prints one
  `own` and one `opp`.
- R's `cim.rcc` has no `plot` argument. Use `cim_rcc_matrix()` to obtain values
  without opening a device.
- `plotLoadings.rcc` errors in mixOmics 6.39.0 because `selectVar.rcc` is not
  registered. Python implements the equivalent `selectVar.mixo_pls` ordering;
  registering that method in R makes `selectVar()` and `plotLoadings()` work.
  See [`upstream_issue_plotLoadings_rcc.md`](upstream_issue_plotLoadings_rcc.md).
- `cim` clustering reproduces R's distance/linkage and
  `reorder(ddr, rowMeans)` leaf order. `"ward.D"` is the only unsupported
  method because SciPy has no exact counterpart.
- `plot_indiv(ellipse=True)` matches R's `coord.ellipse` coordinates to
  `atol=1e-6`; the ellipse path itself is matplotlib, not R graphics.
- Array inputs still use `0..n-1` sample names and `X1..Xp`/`Y1..Yq` variable
  names, whereas R defaults to `1..n` and `1..p`/`1..q`. Pass DataFrames to
  align names.

### Final equivalence matrix

| Area | `pythomics` entry point | R reference | Status | Evidence |
|---|---|---|---|---|
| Core fit | `rcc` | `rcc` | Exact numerics after per-component sign alignment | `tests/comparison/rcc_vs_r_test.py` |
| Print / summary | `format_rcc`, `RCCSummary` | `print.rcc`, `summary.rcc` | Values exact; text approximate by design | `rcc_methods_test.py`, fixture tests |
| Canonical-correlation plot | `plot` | `plot.rcc` | Visual approximation; same data | `rcc_methods_test.py` |
| Individual coordinates | `indiv_coordinates_rcc` | `plotIndiv.rcc` | Exact | Fixture and live R tests |
| Individual ellipses | `ellipse_coordinates` | `coord.ellipse` in `plotIndiv.rcc` | Exact at `atol=1e-6` | Fixture tests |
| Variable coordinates | `var_coordinates_rcc` | `plotVar.rcc` | Exact | Fixture and live R tests |
| CIM matrix / cutoff | `cim_rcc_matrix` | `cim.rcc` | Exact | Fixture and live R tests |
| CIM clustering / order | `dendrogram_order`, `cim` | `cim.rcc` | Exact leaf order for all supported distances/linkages | Fixture and unit tests |
| Loadings | `loadings_rcc` | `selectVar.mixo_pls` / `get.name.and.value` | Exact order and values | Fixture and live R tests |
| Loading plot | `plot_loadings_rcc` | `plotLoadings.rcc` | R method missing; Python equivalent, verified after registration | Live R oracle |
| Tuning | `tune_rcc` | `tune.rcc` | Grid/LOO exact; `Mfold` RNG differs by design | `tune_rcc` tests |
| Generic dispatcher | `tune` | `tune` | `method="rcc"`, `"pls"`, `"spls"`, `"plsda"`, `"splsda"` | `tune_rcc_test.py`, `tune_pls_test.py` |
| Explained variance | `explained_variance` | `mixOmics:::explained_variance` | Exact | `rcc_methods_test.py` |
| Network / arrow plots | `network`, `plot_arrow` | `network`, `plotArrow` | Similarity matrix, edges and coordinates exact; the layout of the graph differs | Fixture and live R tests |

---

## Cambios de comportamiento

- `plot_indiv()` now defaults to `rep_space="multi"` and returns two axes;
  previously it defaulted to `"XY-variate"`. Pass `rep_space="XY-variate"` for
  the old single-panel view.
- `summary()` no longer prints; use `print(summary)` or `str(summary)` for the
  rendered text. `what` accepts unique prefixes and the corrected `own`/`opp`
  redundancy labels.
- `cim()` now sums the selected components instead of averaging them,
  defaults to `comp=None` (all components), and keeps `(k, None)` as a legacy
  alias for `1..k`. `mapping` supports `"XY"`, `"X"` and `"Y"`, and `cluster`
  defaults to `"none"`. New `dist_method`, `clust_method` and `return_order`
  options follow R's clustering choices and expose the exact 0-based leaf order.
- `plot_indiv()` gained `ellipse`/`ellipse_level`; ellipses are opt-in so the
  default rendering is unchanged.
- `plot_var()` now uses the orthogonalised bisect and the R cutoff rule
  `|x| > cutoff or |y| > cutoff`; the previous raw-variate coordinates and
  filter are removed.
- `plot_loadings()` now draws ordered loading bars. It is no longer an alias of
  `plot_var()`; `plot_var()` and `plotVar()` remain variable plots.
- `plot()` uses the full `cor` vector, accepts `p/l/b/o/h/s` (and `"point"` as
  an alias of `p`), and rejects the deprecated `scree_type` argument.

---

## Verification

- R reference: `mixOmics` commit
  `b46a71a431d95435da6578ea4652b5e7dec69132` (`Version 6.39.0`), R 4.6.1 (ucrt),
  LAPACK 3.12.1.
- Versioned fixtures:
  `tests/comparison/r_reference/rcc_fixtures.json`, generated by
  `tests/comparison/r_reference/generate_rcc_fixtures.R`; `meta` includes
  `mixomics_version` and `mixomics_commit`.
- Regenerate fixtures:

  ```bash
  Rscript tests/comparison/r_reference/generate_rcc_fixtures.R \
    tests/comparison/r_reference/rcc_fixtures.json
  ```

- Tests without R (fixtures): `tests/comparison/rcc_vs_r_test.py`,
  `tests/comparison/rcc_methods_vs_r_fixture_test.py` (including ellipses and
  CIM clustering), `tests/comparison/tune_rcc_vs_r_test.py`,
  `tests/comparison/tune_rcc_vs_r_fixture_test.py`.
- Public API surface: `tests/rcc_api_surface_test.py`.
- Live tests with R (rpy2 + mixOmics), marked `r_oracle`:
  `tests/comparison/rcc_methods_vs_r_test.py` plus the existing `rcc`/`tune`
  tests.

  ```bash
  pytest -m "not r_oracle and not timing" -q
  pytest -m r_oracle -q
  pytest -m timing -q
  ```

- Numerical results: see
  [`docs/rcc_verification_report.md`](rcc_verification_report.md).

---

## Limitations and notes

- **Signs:** loadings/variates may appear flipped per component relative to R.
  Use `normalize_sign=True` in `tune_rcc` for a deterministic convention.
- **`verbose.call`:** not supported; the original R call is not stored.
- **`method="shrinkage"`:** does not accept `NaN` and requires `n >= 3`.
- **`lambda1=lambda2=0`:** the Cholesky decomposition may fail if
  `Cov(X)`/`Cov(Y)` are not positive definite (e.g. `nutrimouse`); the same
  happens in R.
- **`ncomp`:** validated against `min(p, q)`; it is not silently clipped.
- **Sample names:** `DataFrame` inputs use string index values; without an index
  the values are integers `0..n-1` (R defaults to `1..n`).
- **`summary`:** values match the R fixtures, but the rendered text is not
  byte-identical; unique-prefix `what` and corrected `own`/`opp` labels are
  intentional Python differences.
- **`cim`:** the matrix, cutoff selection, distances, linkages and leaf order
  match R. `"ward.D"` raises `NotImplementedError`; plotting a cutoff-filtered
  R `cim` can emit an internal R label-length error while still returning the
  matrix, so no `plot` argument is used in the fixtures.
- **`plotLoadings`:** R 6.39.0 errors for `rcc` unless `selectVar.rcc` is
  registered; Python follows the underlying loading ordering instead.
- **Plots:** return matplotlib `(fig, ax)`; they do not replicate mixOmics'
  `lattice`/`ggplot2` styles. Confidence ellipses (`plot_indiv(ellipse=True)`)
  use R's exact coordinates but are drawn with matplotlib.
- **Network:** `network()` reproduces the similarity matrix, the edges and
  their weights of `mixOmics::network`, but the layout of the graph is the
  spring layout of `networkx` and not the one of `igraph`; the colours of the
  edges use the same ramp, and a channel can differ by one unit.
- **Arrows:** `plot_arrow()` reproduces the coordinates of
  `mixOmics::plotArrow`; the arrows are drawn with matplotlib.
- **`Mfold` RNG:** with the same seed, R and NumPy permutations differ; pass
  0-based `folds_list` to compare against R.
- **`tune_rcc`:** ties select the first `expand.grid` cell; R would return a
  vector of tied optima. `NaN` cells are ignored with `nanargmax`, while R's
  `max()` propagates `NA`.
- **Parallelism:** `joblib`/loky uses spawn on Windows; guard your scripts with
  `if __name__ == "__main__":`.

---

## Common errors

| Error | Typical cause | Fix |
|---|---|---|
| `ValueError: Method needs to be 'ridge' or 'shrinkage'.` | Invalid `method`. | Use `"ridge"` or `"shrinkage"`. |
| `ValueError: 'X' must be a numeric matrix.` | Non-numeric or non-2D data. | Convert to a numeric 2-D array/`DataFrame`. |
| `ValueError: infinite values in 'X'.` | `inf`/`-inf` in the data. | Clean or impute infinities. |
| `ValueError: missing values in 'X' matrix. NAs not allowed if method = 'shrinkage'.` | `NaN` with shrinkage. | Use `method="ridge"` or impute first. |
| `ValueError: X and Y need to have same number of rows.` | Misaligned blocks. | Ensure the same `n` and sample order. |
| `ValueError: Invalid value for 'ncomp'.` | `ncomp` is null, non-finite or `< 1`. | Use an integer `>= 1`. |
| `ValueError: 'ncomp' must be between 1 and min(p, q).` | Too many components. | Reduce `ncomp` to `min(p, q)`. |
| `ValueError: 'lambda1' must be a non-negative value.` | Negative lambda. | Use `lambda >= 0`. |
| `ValueError: Cutoff value very high for the components 1:ncomp. ...` | `summary(cutoff=...)` keeps no variable in X or Y. | Lower `cutoff`. |
| `ValueError: cutoff value very high. No variable was selected.` | `cim(..., cutoff=...)` filters all rows/columns. | Lower `cutoff` or use `mapping="X"`/`"Y"`. |
| `ValueError: 'what' is ambiguous: ...` | Prefix matches several choices. | Use `"all"`, `"communalities"` or `"redundancy"`. |
| `ValueError: rep_space='multi' requires two axes; do not pass 'ax'` | `plot_indiv(ax=...)` with the default multi view. | Use `rep_space="XY-variate"` or omit `ax`. |
| `ValueError: 'scree.type' has been replaced by 'type'. ...` | Deprecated R argument. | Use `type=...`. |
| `ValueError: All CV scores are NaN; cannot determine the optimum.` | All CV scores are `NaN`. | Check data/regularization; try other lambdas. |
| `ValueError: Invalid number of folds.` | `folds < 2` or `folds > n`. | Use `2 <= folds <= n`. |
| `ValueError: 'folds_list' is only valid with validation='Mfold'.` | `folds_list` with `loo`. | Remove `folds_list` or use `Mfold`. |
| `ValueError: 'folds_list' folds must be disjoint and have no duplicates.` | Overlapping folds or repeated indices. | Build disjoint 0-based partitions. |
| `NotImplementedError: tune(method=...)` | Method other than `"rcc"`. | Use `method="rcc"`. |
| `ValueError: Sample size too small.` | `n < 3` with shrinkage. | Use more samples or `method="ridge"`. |
| `numpy.linalg.LinAlgError` (Cholesky) | Covariance is not positive definite (e.g. `lambda=0`). | Increase `lambda1`/`lambda2` or use `tune_rcc`. |

---

## References

1. González, I., Déjean, S., Martin, P. G., Baccini, A. (2008). *CCA: An R
   package to extend canonical correlation analysis.* Journal of Statistical
   Software, 23(12), 1–14.
2. González, I., Déjean, S., Martin, P., Goncalves, O., Besse, P., Baccini, A.
   (2009). *Highlighting relationships between heterogeneous biological data
   through graphical displays based on regularized canonical correlation
   analysis.* Journal of Biological Systems, 17(02), 173–199.
3. Leurgans, S. E., Moyeed, R. A., Silverman, B. W. (1993). *Canonical
   correlation analysis when the data are curves.* Journal of the Royal
   Statistical Society, Series B, 55, 725–740.
4. Vinod, H. D. (1976). *Canonical ridge and econometrics of joint production.*
   Journal of Econometrics, 6, 129–137.
5. Schäfer, J., Strimmer, K. (2005). *A shrinkage approach to large-scale
   covariance estimation and implications for functional genomics.*
   Statistical Applications in Genetics and Molecular Biology, 4, 32.
6. mixOmics R package: `rcc()`, `tune.rcc()`, `plot.rcc()`, `plotIndiv()`,
   `plotVar()`, `cim()`, `summary.rcc()`.
