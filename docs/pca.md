# `pythomics.tools.pca`

**Principal Component Analysis (PCA)** decomposes a single data matrix `X` of
shape `(n, p)` into orthogonal components. `pythomics` implements the
`mixOmics::pca()` workflow: complete data are decomposed with a singular value
decomposition, and data with missing values use the iterative NIPALS
algorithm. Log-ratio transformations for compositional data and the multilevel
(within-variation) decomposition are applied before the analysis.

| R (mixOmics) | Python (`pythomics.tools`) |
| --- | --- |
| `pca(X, ncomp=, center=, scale=, ...)` | `pca(X, ncomp=, center=, scale=, ...)` |
| `nipals(X, ncomp=, max.iter=, tol=)` | `nipals(X, ncomp=, max_iter=, tol=)` |
| `impute.nipals(X, ncomp=)` | `impute_nipals(X, ncomp=)` |
| `selectVar(object, comp)` | `PCAResult.select_var(comp)` / `selectVar(comp)` |
| `plotIndiv`, `plotVar`, `plotLoadings` | `plot_indiv(model, ...)`, `plot_var(model, ...)`, `plot_loadings(model, ...)` (see [`docs/plots.md`](plots.md)) |
| `print(object)` | `print(result)` / `result.print()` |
| `plot(object, type="barplot")` | `result.plot(type="barplot")` |
| `object$loadings$X`, `object$variates$X` | `result.loadings["X"]`, `result.variates["X"]` |
| `object$prop_expl_var$X`, `object$cum.var` | `result.prop_expl_var["X"]`, `result.cum_var` |
| `object$rotation`, `object$x` | `result.rotation`, `result.x` |
| `object$var.tot`, `object$nzv` | `result.var_tot`, `result.nzv` (not applicable) |
| `spca`, `ipca`, `sipca`, `tune.pca`, `tune.spca` | `spca`, `ipca`, `sipca`, `tune_pca`, `tune_spca` (see [`docs/pca_family.md`](pca_family.md)) |

`pca()` returns a `PCAResult`; `NipalsPCA` is the scikit-learn compatible
estimator built on the same engine.

---

## Contents

- [Installation and import](#installation-and-import)
- [Quick start](#quick-start)
- [API reference](#api-reference)
  - [`pca`](#pca)
  - [`NipalsPCA`](#nipalspca)
  - [`PCAResult`](#pcaresult)
  - [Result methods](#result-methods)
  - [`nipals` and `impute_nipals`](#nipals-and-impute_nipals)
  - [Datasets](#datasets)
- [Algorithm and R compatibility](#algorithm-and-r-compatibility)
  - [R argument mapping](#r-argument-mapping)
  - [Intentional differences](#intentional-differences)
- [Equivalence matrix](#equivalence-matrix)
- [Missing values](#missing-values)
- [Verification](#verification)
- [Limitations and out of scope](#limitations-and-out-of-scope)
- [Common errors](#common-errors)
- [References](#references)

---

## Installation and import

PCA is part of `pythomics`. The core computation only requires `numpy` and
`pandas`; `matplotlib` is used by the scree plot.

```python
from pythomics.tools import NipalsPCA, impute_nipals, nipals, pca
```

Optional dependencies:

```bash
pip install matplotlib   # scree plot
```

---

## Quick start

```python
from pythomics.datasets import load_linnerud
from pythomics.tools import pca

dataset = load_linnerud()
result = pca(dataset.exercise, ncomp=3)

print(result.sdev)                       # PC1..PC3 standard deviations
print(result.loadings["X"].head())       # variable loadings
print(result.variates["X"].head())       # sample scores
print(result.prop_expl_var["X"])        # variance explained per component

# Sparse or standardized decompositions
scaled = pca(dataset.exercise, ncomp=2, scale=True)

# Missing values activate the NIPALS algorithm
data = dataset.exercise.copy()
data.iloc[0, 0] = float("nan")
imputed = pca(data, ncomp=2)

# Scree plot
figure, axes = result.plot()
```

The scikit-learn estimator exposes the usual attributes:

```python
from pythomics.tools import NipalsPCA

estimator = NipalsPCA(n_components=3).fit(dataset.exercise)
print(estimator.explained_variance_ratio_)
projected = estimator.transform(dataset.exercise)
```

---

## API reference

### `pca`

```python
pca(
    X,
    ncomp=2,
    center=True,
    scale=False,
    max_iter=500,
    tol=1e-9,
    logratio="none",
    ilr_offset=0.001,
    V=None,
    multilevel=None,
) -> PCAResult
```

Performs a principal component analysis.

#### `X`

Numeric matrix of shape `(n, p)`, possibly containing `NaN` values. A
`pandas.DataFrame` keeps its row and column names in the result.

#### `ncomp`

Number of components. `None` selects `min(n_samples, n_features)`. The value is
rounded, as in R. A value larger than the smallest matrix dimension raises
`ValueError("use smaller 'ncomp'")`.

#### `center`, `scale`

`center=True` subtracts the column means and `scale=True` divides by the
column standard deviations. Both accept a numeric vector with one value per
column, which is passed to the model as an explicit centering or scaling
vector. `scale=False` returns `False` in `result.scale`, and `center=False`
returns `False` in `result.center`, matching R.

#### `max_iter`, `tol`

Maximum number of NIPALS iterations and its convergence tolerance. R accepts
`tol = 0`; the value is forwarded unchanged.

#### `logratio`, `ilr_offset`, `V`

`logratio` selects `"none"`, `"CLR"` or `"ILR"`. The match follows R's
`pmatch` semantics: it is case-sensitive and accepts unambiguous prefixes.
`ilr_offset` is the offset used by the ILR transformation. `V` is the optional
CLR back-transformation basis used to map the ILR loadings back to CLR space.

#### `multilevel`

Optional vector of repeated-measurement identifiers. The within matrix
`X - Xb` is computed from the subject means and used in place of `X`.

---

### `NipalsPCA`

```python
NipalsPCA(
    n_components=2,
    center=True,
    scale=False,
    max_iter=500,
    tol=1e-9,
    logratio="none",
    ilr_offset=0.001,
    V=None,
    multilevel=None,
)
```

Scikit-learn compatible estimator that shares the engine of `pca()`. After
`fit()` it exposes `components_`, `loadings_`, `variates_`, `sdev_`,
`explained_variance_`, `explained_variance_ratio_`, `singular_values_`,
`cum_var_`, `total_variance_`, `mean_`, `scale_` and `Xw_`. `transform()`
projects new samples and `inverse_transform()` maps them back.

---

### `PCAResult`

| Attribute | Type | Description |
| --- | --- | --- |
| `X` | `numpy.ndarray` | The centered (and optionally scaled) matrix used for the fit. |
| `ncomp` | `int` | Number of components. |
| `center` | `numpy.ndarray` or `bool` | Centering values, or `False` when centering is disabled. |
| `scale` | `numpy.ndarray` or `bool` | Scaling values, or `False` when scaling is disabled. |
| `names` | `dict` | `"X"` holds the feature names and `"sample"` the sample names. |
| `sdev` | `pandas.Series` | Standard deviations per component, indexed `PC1..PCn`. |
| `loadings` | `dict` | `{"X": DataFrame}` of variable loadings, shape `(p, ncomp)`. |
| `variates` | `dict` | `{"X": DataFrame}` of sample scores, shape `(n, ncomp)`. |
| `prop_expl_var` | `dict` | `{"X": array}` with the proportion of variance explained. |
| `var_tot` | `float` | Total variance of the centered (and scaled) matrix. |
| `cum_var` | `numpy.ndarray` | Cumulative explained variance. |
| `rotation` | `pandas.DataFrame` | Alias of the loadings matrix, as in R. |
| `x` | `pandas.DataFrame` | Alias of the variates matrix, as in R. |
| `Xw` | `numpy.ndarray` or `None` | Within-variation matrix when `multilevel` was used. |
| `design` | `pandas.DataFrame` or `None` | The multilevel design with its integer codes. |
| `call` | `dict` | Arguments used for the fit. |
| `is_multilevel` | `bool` | Whether the fit used a multilevel decomposition. |

---

### Result methods

#### `print()` and `__str__`

Produce the `print.pca` report: the eigenvalues of the first components, the
proportion and the cumulative proportion of explained variance, and the list of
related mixOmics functions. `print(result)` and `result.print()` return the
same text.

#### `select_var(comp=1, block=None)` and `selectVar`

Return the variables with a non-zero loading on `comp`, ordered by decreasing
absolute loading, as `{"name": ..., "value": ..., "comp": comp}`. The default
block is the single `"X"` block of a PCA; requesting `block="X"` nests the
selection under the `"X"` key.

#### `plot(ncomp=None, type="barplot")`

Draw the scree plot of the explained variance and return the matplotlib
`(figure, axes)` pair. `type="barplot"` draws bars, any other value draws a
line.

---

### `nipals` and `impute_nipals`

```python
from pythomics.tools import impute_nipals, nipals

decomposition = nipals(X, ncomp=2)
completed = impute_nipals(X, ncomp=10)
```

`nipals` returns a dictionary with the `eig` pseudo-singular values, the `t`
scores and the `p` loadings. `impute_nipals` reconstructs the matrix from those
components and replaces only the missing entries. Without missing values it
logs the mixOmics message and returns an unchanged copy; with a low `ncomp` it
warns that more components would impute more accurately.

---

### Datasets

`pythomics.datasets` packages the example datasets distributed with mixOmics
and keeps the R row and column names.

| Loader | Contents |
| --- | --- |
| `load_linnerud()` | `exercise` and `physiological`, 20 subjects. |
| `load_nutrimouse()` | `gene`, `lipid`, `diet` and `genotype`. |
| `load_multidrug()` | `ABC_trans`, `compound`, `cell_line` and `comp_name`. |
| `load_liver_toxicity()` | `gene`, `clinic` and `treatment`. |
| `load_diverse_16S()` | `data_TSS`, `data_raw`, `taxonomy`, `indiv`, `bodysite` and `sample`. |
| `load_srbct()` | `gene` and `class`. |

```python
from pythomics.datasets import load_srbct

dataset = load_srbct()
print(dataset.gene.shape, list(dataset.class_.cat.categories))
```

The datasets are the ones shipped with mixOmics and are redistributed under the
same AGPL-3.0-only terms; see the `NOTICE` file. They are distributed with the
project: the compressed payloads live in `pythomics/datasets/data` and are
included in the wheel and the sdist. They are exported from the upstream `.rda`
files by `scripts/export_mixomics_datasets.R`, which writes every numeric value
with 17 significant digits so that the R → CSV → pandas round-trip is exact;
`tests/datasets_test.py` verifies that against live R.

---

## Algorithm and R compatibility

`pca()` reproduces the sequence of `mixOmics::pca()`:

1. Validate the numeric matrix, the component count and the `center`/`scale`
   options.
2. Apply the log-ratio transformation (`CLR` or `ILR`).
3. Apply the within-variation decomposition when `multilevel` is given.
4. Reject constant columns when scaling is requested.
5. Center and scale the matrix.
6. Decompose with a singular value decomposition for complete data, or with
   NIPALS when missing values are present.
7. Derive `sdev`, `loadings`, `variates`, `prop_expl_var`, `cum_var` and
   `var_tot`.

### R argument mapping

| R | Python |
| --- | --- |
| `ncomp` | `ncomp` |
| `center` | `center` |
| `scale` | `scale` |
| `max.iter` | `max_iter` |
| `tol` | `tol` |
| `logratio` | `logratio` |
| `ilr.offset` | `ilr_offset` |
| `V` | `V` |
| `multilevel` | `multilevel` |
| `verbose.call` | not supported; the call is always recorded in `result.call`. |

### Intentional differences

- `PCAResult` exposes the loadings and variates as `pandas` objects with
  names, while R stores them as named matrices inside lists. `result.rotation`
  and `result.x` mirror R's `object$rotation` and `object$x`.
- Python always labels the rows and columns of the processed matrix, so an
  unnamed array receives the `V1..Vp` feature names and the `1..n` sample
  names that R also generates, but R leaves the row names of `loadings` and
  `variates` empty in that case.
- The `nzv` slot of the R object has no PCA counterpart; Python exposes
  `result.nzv` only through the utilities of `pythomics.models`.
- R reports the NIPALS orthogonality notes and the iteration limit through
  `message()`; Python raises `UserWarning` for the same conditions.
- `pca()` does not accept `verbose.call`; the arguments used are always stored
  in `result.call`.

---

## Equivalence matrix

The audit compared `pythomics/tools/pca.py` with `mixOmics::pca()` line by
line and confirmed every difference against the live R package.

| Feature | Status | Evidence and correction |
| --- | --- | --- |
| Complete data (SVD branch) | Verified | `sdev`, loadings, variates and explained variance match R; corrected the loadings to the right singular vectors of the scaled matrix. |
| Missing data (NIPALS branch) | Verified | Matches R for the `multidrug` ABC matrix and for 20 injected missing values in the `nutrimouse` lipid matrix. |
| `scale=TRUE` with missing values | Corrected | R's `base::scale` derives the scale factor from the observed values of each column, `sqrt(sum(v^2)/(n_observed-1))`; the previous implementation divided by the global row count. Verified with a column holding one missing value. |
| Zero-variance columns | Corrected | R stops with `columns with zero variance in 'X': 2. Remove these columns before scaling.`; the previous implementation raised a different message and only when scaling was logical. |
| Variance convention | Corrected | R uses `n-1`: `var.tot = sum(X^2)/(n-1)` and `sdev = d/sqrt(n-1)`. The `NipalsPCA` docstring claimed that mixOmics used the population variance, which was wrong. |
| `withinVariation` | Corrected | R computes `Xw = X - Xb` from the subject means and adds no global mean; the previous implementation added the global mean back. |
| ILR transformation | Corrected | R's `ilr.transfo` builds the log-ratio coordinates with the sequential formula and back-transforms the loadings with `clr.backtransfo`; the previous implementation used a CLR plus a Helmert basis, which is a different geometry. The basis is now the orthonormal `clr.backtransfo` matrix of mixOmics. |
| ILR `sdev` | Corrected | R divides the singular values by `sqrt(n-1)` twice, once in the ILR branch and once in `.add_sdev_loadings_and_variates`; the implementation now reproduces the double division. |
| CLR branch | Verified | Matches R for the `diverse.16S` TSS matrix. |
| Multilevel branch | Verified | Matches R for the CLR plus multilevel case, including the integer design codes. |
| `ncomp=NULL` | Verified | Selects `min(n_samples, n_features)`, as in R. |
| `center` and `scale` vectors | Verified | Applied as explicit vectors and reported in `result.center` and `result.scale`. |
| Validation messages | Corrected | `ncomp`, `max.iter`, `tol`, `center`, `scale`, `logratio`, negative values, constant columns and the multilevel design now raise the exact R messages. |
| `logratio` matching | Corrected | R uses the case-sensitive `pmatch` against `c('CLR', 'ILR', 'none')`; the previous implementation accepted any case. |
| `nipals` and `impute.nipals` | Verified | Decomposition and imputed values match the live R output. |
| Python containers and DataFrames | Extension | `PCAResult` is a dataclass with named `pandas` outputs instead of an R list of named matrices. |
| `NipalsPCA` sklearn attributes | Extension | `components_`, `explained_variance_` and friends are provided for scikit-learn interoperability. |
| `spca`, `ipca`, `sipca`, `tune.pca`, `tune.spca` | Implemented | They live in [`docs/pca_family.md`](pca_family.md) and are compared with mixOmics in the fixtures and in the live R tests. |

---

## Missing values

`pca()` accepts missing values and routes them to the NIPALS algorithm.

| Situation | Behavior |
| --- | --- |
| NaN in `X` | The processed matrix keeps the NaN entries; the decomposition uses the observed values only and returns finite scores and loadings. |
| Missing values in the training matrix | NIPALS replaces them by zero in the working copies, exactly like mixOmics. |
| Missing values in `newdata` | Not applicable: PCA has no `predict` method; use `NipalsPCA.transform()`, which also ignores the missing values. |
| Entirely missing row or column | Rejected by `nipals` with `some rows or columns are entirely missing. Remove those before running pca.` |
| `impute_nipals` | Fills the missing entries with the reconstruction `t %*% diag(eig) %*% t(p)`, and warns that more components would impute more accurately. |
| Multilevel design with missing values | The subject means are computed over the observed values only. |

---

## Verification

- Fixed R reference: `mixOmics` 6.39.0, commit
  `b46a71a431d95435da6578ea4652b5e7dec69132`; R 4.6.1. The repository and the
  reference commit were checked before implementing anything.
- Fixtures: `tests/comparison/r_reference/pca_fixtures_<group>.json`, produced
  by `tests/comparison/r_reference/generate_pca_fixtures.R`. The `meta` block
  records `mixomics_version`, `mixomics_commit`, the R version and the seed
  (`42`). Every file stays below 1 MB; large processed matrices are stored as a
  numeric digest.
- Regenerate the fixtures:

  ```bash
  Rscript tests/comparison/r_reference/generate_pca_fixtures.R \
    tests/comparison/r_reference
  ```

- Tests without R (fixtures): `tests/comparison/pca_vs_r_fixture_test.py`,
  covering 13 fitted cases and 12 validation errors.
- Live tests with R (rpy2 + mixOmics), marked `r_oracle`:
  `tests/comparison/pca_vs_r_test.py`, covering the complete-data, scaled,
  uncentered, NIPALS, imputed, CLR, multilevel, ILR and liver-toxicity branches,
  the validation errors and `impute_nipals`.
- Unit and method tests: `tests/pca_test.py` and `tests/pca_methods_test.py`.
- Comparison notebook: `tests/comparison/pca_r_vs_python.ipynb`, executed with
  `jupyter nbconvert --execute --inplace`. Tables and plots are written under
  `results/pca_r_vs_python/`.

### Maximum absolute differences by output

Tolerance `atol=1e-6`, `rtol=0`, measured over the 12 live cases after
applying only the declared component sign flips.

| Output | Max `|R − Python|` |
| --- | ---: |
| `var_tot` | `9.09e-13` |
| `sdev` | `5.68e-14` |
| `variates` | `1.95e-13` |
| `loadings` | `8.78e-15` |
| `prop_expl_var` | `1.61e-15` |
| `cum_var` | `1.61e-15` |

### Sign flips measured before alignment

| Case | Flipped components |
| --- | --- |
| `diverse16S/clr_multilevel` | Loadings and variates: components 2 and 3. |
| `liver_toxicity/scaled` | Loadings and variates: component 2. |
| All other cases | None. |

The flips come from the arbitrary sign of the singular vectors: R computes the
decomposition with LAPACK `dgesdd` through `svd()`, and NumPy uses the same
routine, but the sign of a singular vector is not determined by the algorithm.
The comparisons therefore measure the sign differences first and then apply
only the flips declared in `EXPECTED_SIGN_FLIPS`; the test fails if the
measured flips change.

### Test evidence

```bash
pytest tests -q -m "not r_oracle and not timing"
pytest -m r_oracle -q
python -m compileall -q pythomics tests
```

---

## Limitations and out of scope

The following mixOmics features are not implemented for PCA:

- the `biplot` visualization (`plotIndiv`, `plotVar` and `plotLoadings` are
  implemented for PCA, see [`docs/plots.md`](plots.md));
- the sparse, the independent and the sparse independent decompositions and
  their model selection are implemented in
  [`docs/pca_family.md`](pca_family.md), and the `logratio` transformation
  of the independent models does not exist in mixOmics;
- `perf`, `auroc`, `get.BER` and `get.confusion_matrix`;
- multilevel decompositions with two factors (only the one-factor design of
  `pca()` is supported);
- the `ilr.transfo` non-fast path.

---

## Common errors

| Error | Typical cause | Fix |
| --- | --- | --- |
| `invalid value for 'ncomp'.` | `ncomp` is zero, negative or not finite. | Use a positive integer. |
| `use smaller 'ncomp'` | `ncomp` exceeds `min(n_samples, n_features)`. | Reduce `ncomp` or use `ncomp=None`. |
| `invalid value for 'max.iter'.` | `max_iter` is below one. | Use a positive integer. |
| `invalid value for 'tol'.` | `tol` is negative or not finite. | Use a non-negative tolerance. |
| `'center' should be either a logical value or a numeric vector of length equal to the number of columns of 'X'.` | The centering vector has the wrong length or type. | Provide one value per column. |
| `'scale' should be either a logical value or a numeric vector of length equal to the number of columns of 'X'.` | The scaling vector has the wrong length or type. | Provide one value per column. |
| `'arg' should be one of "none", "CLR", "ILR"` | The log-ratio name does not match. | Use `"none"`, `"CLR"` or `"ILR"`. |
| `'X' contains negative values, you can not log-transform your data` | Negative values with a log-ratio transformation. | Shift the data or use `logratio="none"`. |
| `columns with zero variance in 'X': 2. Remove these columns before scaling.` | A constant column blocks the scaling. | Remove the constant columns. |
| `unequal number of rows in 'X' and 'multilevel'.` | The design does not match the number of samples. | Provide one identifier per sample. |
| `'multilevel' should have a single column for the repeated measurements.` | The design has more than one column. | Use a single vector of identifiers. |
| `some rows or columns are entirely missing. Remove those before running pca.` | A row or column without any observation reaches NIPALS. | Drop those rows or columns. |

---

## References

1. Jolliffe, I. T., Cadima, J. (2016). *Principal component analysis: a review
   and recent developments.* Philosophical Transactions of the Royal Society A,
   374(2036), 20150202.
2. Wold, H. (1966). *Estimation of principal components by iterative least
   squares.* In J. Krishnaiah (Ed.), *Proceedings of the Symposium on
   Multivariate Analysis*, 385–402.
3. Wold, H., Sjöström, M., Eriksson, L. (2001). *PLS-regression: a basic tool of
   chemometrics.* Chemometrics and Intelligent Laboratory Systems, 58(2),
   109–130.
4. Filzmoser, P., Hron, K., Reimann, C. (2009). *Principal component analysis
   for compositional data with outliers.* Environmetrics, 20(6), 621–632.
5. Liquet, B., Lê Cao, K.-A., Hocini, H., Thiebaut, R. (2012). *A novel approach
   for biomarker selection and the integration of repeated measurements
   experiments from two assays.* BMC Bioinformatics, 13:325.
6. mixOmics source: `pca`, `nipals`, `impute.nipals`, `internal_mint.block`,
   `internal_mint.block_helpers`, `withinVariation` and
   `logratio-transformations`, pinned at commit
   `b46a71a431d95435da6578ea4652b5e7dec69132`.
