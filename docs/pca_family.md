# `pythomics.tools` PCA family

The PCA family of mixOmics adds the sparse, the independent and the sparse
independent decompositions, and the model selection that goes with them:

| R (mixOmics) | Python (`pythomics.tools`) |
| --- | --- |
| `spca(X, ncomp=, keepX=, ...)` | `spca(X, ncomp=, keep_x=, ...)` |
| `ipca(X, ncomp=, mode=, fun=, ...)` | `ipca(X, ncomp=, mode=, fun=, ...)` |
| `sipca(X, ncomp=, keepX=, ...)` | `sipca(X, ncomp=, keep_x=, ...)` |
| `tune.pca(X, ncomp=, ...)` | `tune_pca(X, ncomp=, ...)` |
| `tune.spca(X, ncomp=, test.keepX=, ...)` | `tune_spca(X, ncomp=, test_keep_x=, ...)` |
| `print.spca`, `print.ipca`, `print.sipca` | `SPCAResult.print()`, `IPCAResult.print()`, `SIPCAResult.print()` |
| `print.tune.pca`, `print.tune.spca` | `TunePCAResult.print()`, `TuneSPCAResult.print()` |
| `selectVar(object, comp)` | `result.select_var(comp)` / `result.selectVar(comp)` |
| `plot(object, type="barplot")` | `result.plot()` |
| `plot(object)` of a `tune.spca` | `TuneSPCAResult.plot()` |
| `plotIndiv`, `plotVar`, `plotLoadings` | `result.plot_indiv()`, `result.plot_var()`, `result.plot_loadings()` |

The functions build on the engine of `pca()` and on the cross-validation
helpers of `pythomics.tools._cv`, and they reuse the plots of
[`docs/plots.md`](plots.md).

---

## Contents

- [Installation and import](#installation-and-import)
- [Quick start](#quick-start)
- [API reference](#api-reference)
  - [`spca`](#spca)
  - [`ipca`](#ipca)
  - [`sipca`](#sipca)
  - [`tune_pca`](#tune_pca)
  - [`tune_spca`](#tune_spca)
  - [Result attributes](#result-attributes)
- [Algorithm and R compatibility](#algorithm-and-r-compatibility)
  - [Equivalence matrix](#equivalence-matrix)
  - [Intentional differences](#intentional-differences)
- [Missing values](#missing-values)
- [Verification](#verification)
- [Limitations and out of scope](#limitations-and-out-of-scope)
- [Common errors](#common-errors)
- [References](#references)

---

## Installation and import

```bash
pip install -e ".[viz]"
```

```python
from pythomics.tools import (
    IPCAResult,
    SPCAResult,
    SIPCAResult,
    TunePCAResult,
    TuneSPCAResult,
    ipca,
    spca,
    sipca,
    tune_pca,
    tune_spca,
)
```

The core computation requires only `numpy`, `pandas` and `scipy`; the plots
require `matplotlib`.

---

## Quick start

```python
from pythomics.datasets import load_liver_toxicity
from pythomics.tools import ipca, spca, sipca, tune_spca

dataset = load_liver_toxicity()
genes = sorted(set(list(range(1, 61)) + list(range(500, 561))))
block = dataset.gene.iloc[:, [gene - 1 for gene in genes]]

# Sparse PCA: five variables on the first component, five on the second one.
sparse = spca(block, ncomp=2, keep_x=[10, 5])
print(sparse.keepX)                       # the number of variables of R
print(sparse.prop_expl_var["X"])          # the explained variance
print(sparse.select_var(comp=1)["name"]) # the selected variables

# Independent components, with the kurtosis of every component.
independent = ipca(block, ncomp=2)
print(independent.kurtosis)

# Sparse independent components.
sparse_independent = sipca(block, ncomp=2, keep_x=[10, 5])
print(sparse_independent.loadings["X"].head())

# Model selection of the sparse model.
selection = tune_spca(
    block, ncomp=2, nrepeat=3, folds=4, test_keep_x=[5, 10, 20, 30], seed=42
)
print(selection.choice_keep_x)
for name, frame in selection.cor_comp.items():
    print(name)
    print(frame)
```

---

## API reference

### `spca`

```python
spca(
    X,
    ncomp=2,
    center=True,
    scale=True,
    keepX=None,
    max_iter=500,
    tol=1e-6,
    logratio="none",
    multilevel=None,
    verbose_call=False,
)
```

Fits a sparse principal component analysis, as `mixOmics::spca` does.

- `keepX`: the number of variables that are kept on every component; every
  variable is kept by default.
- `max_iter` and `tol`: the maximum number of iterations of every component
  and the tolerance of the iterations.
- `logratio`: `"none"` or `"CLR"`.
- `multilevel`: the repeated-measurement design of the within-variation
  decomposition.

The result is a `SPCAResult`, with the slots `keepX` and `iter` of R in
addition to the ones of `PCAResult`.

### `ipca`

```python
ipca(
    X,
    ncomp=2,
    mode="deflation",
    fun="logcosh",
    scale=False,
    w_init=None,
    max_iter=200,
    tol=1e-4,
)
```

Fits an independent component analysis, as `mixOmics::ipca` does.

- `mode`: `"deflation"` or `"parallel"`.
- `fun`: `"logcosh"` or `"exp"`.
- `w_init`: the initial unmixing matrix; the deterministic default of R,
  `1 / sqrt(ncomp)` for every entry, is used when it is not given.

The result is an `IPCAResult`, with the slots `kurtosis`, `unmixing` and
`mixing` of R.

### `sipca`

```python
sipca(
    X,
    ncomp=3,
    mode="deflation",
    fun="logcosh",
    scale=False,
    max_iter=200,
    tol=1e-4,
    keepX=None,
    w_init=None,
)
```

Fits a sparse independent component analysis, as `mixOmics::sipca` does. The
independent components are computed as in `ipca` and then sparsified with the
same soft thresholding as `spca`. The result is a `SIPCAResult`, with the slot
`keepX` of R.

### `tune_pca`

```python
tune_pca(
    X,
    ncomp=None,
    center=True,
    scale=True,
    max_iter=100,
    tol=1e-9,
    logratio="none",
    V=None,
    multilevel=None,
)
```

Fits a PCA and returns it with the class of the R object, as
`mixOmics::tune.pca` does; the result is a `TunePCAResult` and its scree
plot is drawn with `result.plot()`.

### `tune_spca`

```python
tune_spca(
    X,
    ncomp=2,
    nrepeat=1,
    folds=5,
    test_keepX=None,
    center=True,
    scale=True,
    seed=None,
    folds_list=None,
    n_jobs=1,
)
```

Selects the number of variables of a sparse PCA, as `mixOmics::tune.spca`
does. Every candidate is cross-validated: the model is fitted on the training
rows of every fold, and the correlation between the component that is
predicted for the test rows and the component of the full model is measured.

- `folds`: the number of folds; it must be greater than two and not greater
  than `n_samples // 3`.
- `test_keepX`: the candidates of the number of variables.
- `folds_list`: the test folds of every component, candidate and repetition,
  as a list of lists of lists of index arrays with 0-based indices. It makes
  the comparison against R exact, because the random streams of R and of NumPy
  differ. The folds of R are captured with a trace of `spca` in the generator
  of the fixtures.
- `n_jobs`: the number of jobs of the candidates; the result does not depend
  on it.

The result is a `TuneSPCAResult`, with the slots `choice_keep_x` and
`cor_comp` of R, and its plot is drawn with `result.plot()`.

### Result attributes

`SPCAResult`:

| Attribute | Description |
| --- | --- |
| `keepX` | Number of variables that are kept on every component. |
| `iter` | Number of iterations of every component. |
| `loadings`, `variates` | Loadings and variates of the model. |
| `prop_expl_var`, `cum_var` | Explained variance and its cumulative sum. |

`IPCAResult` and `SIPCAResult`:

| Attribute | Description |
| --- | --- |
| `kurtosis` | Kurtosis of every component. |
| `unmixing`, `mixing` | Unmixing and mixing matrices. |
| `loadings`, `variates` | Independent loadings and components. |

`TuneSPCAResult`:

| Attribute | Description |
| --- | --- |
| `choice_keep_x` | Number of variables that is selected on every component. |
| `cor_comp` | Correlation of every candidate, one data frame per component. |

---

## Algorithm and R compatibility

- **Sparse PCA.** The components are computed with the same iteration as R: the
  loadings of the component are the projection of the data on the current
  variate, they are soft thresholded, they are normalised and the variate is
  computed again. The component is deflated with the regression coefficient of
  the variate, and the explained variance of every component is the squared
  norm of the reconstruction of the data.
- **Soft thresholding.** The `n_features - keepX` smallest loadings are set to
  zero and the others are shrunk by the largest of them. The ties follow the
  `rank(..., ties.method = "max")` of R, so that the number of variables that
  are kept can be smaller than `keepX` when there are ties.
- **Orthogonality.** The sparse algorithm measures the lack of orthogonality of
  the components and warns when it is larger than the thresholds of R, that is
  `0.01` and `0.1`.
- **Independent components.** The data are centred, the right singular
  vectors are scaled and the first `ncomp` of them are the space of the
  algorithm. The unmixing matrix is computed with the deflation or the
  parallel flavour of mixOmics, the components are ordered by decreasing
  kurtosis and their rows are normalised with the squared norm, as in R.
- **Sparse independent components.** The independent components are sparsified
  with the soft thresholding of R, and the scores are the residuals of the
  least squares fit on the previous components.
- **Model selection.** The correlation of every candidate is the mean of the
  absolute correlations of its folds; the selected candidate is the one of the
  one-sided t-test of mixOmics when the tuning was repeated at least three
  times, and the one with the largest mean otherwise.

### Equivalence matrix

| Function | Output | R reference | Status | Evidence |
|---|---|---|---|---|
| `spca` | `keepX`, `iter` | `spca()` | Exact | Fixture and live R tests |
| `spca` | `loadings`, `variates` | `spca()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `spca` | `prop_expl_var`, `cum.var` | `spca()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `ipca` | `kurtosis` | `ipca()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `ipca` | `unmixing`, `mixing` | `ipca()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `ipca` | `loadings`, `variates` | `ipca()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `sipca` | `loadings`, `variates` | `sipca()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `tune_pca` | `prop_expl_var`, `cum.var`, `sdev` | `tune.pca()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `tune_spca` | `cor.comp` | `tune.spca()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `tune_spca` | `choice.keepX` | `tune.spca()` | Exact | Fixture and live R tests |
| `plotIndiv`, `plotVar`, `plotLoadings` | the data of the plots | the plots of R | Exact at `atol=1e-6` | Fixture and live R tests |

### Intentional differences

- **Names of the arguments.** The arguments of R that contain a dot use an
  underscore in Python: `keepX` is `keep_x` and `test.keepX` is
  `test_keep_x`. The names of the arguments of `ipca` and `sipca` are the
  ones of R, except for `w.init`, which is `w_init`.
- **Explicit folds.** `folds_list` is a Python addition; it makes the
  comparison against R exact, because the random streams of R and of NumPy
  differ. `mixOmics::tune.spca()` does not accept an explicit list of folds.
- **Names of the components.** The independent components are named `IPC1`,
  `IPC2`, … and the sparse ones `IPC 1`, `IPC 2`, …, with the space that R
  uses in `sipca`.
- **Names of the variables.** The names of the slots of R are kept, and the
  `"X"` key of `names` is added to the independent models, whose R object
  uses `"var"`, so that the plots of the package find the names of the
  variables.
- **Accumulated variance.** The sparse model returns the `cum.var` of R, that
  is the ratio between the variance of the reconstruction of every component
  and the total variance; the dense models return the cumulative sum of the
  explained variance, as `pca()` does.
- **Rendering.** The figures are drawn with `matplotlib`, so the axes, the
  legends and the annotations are not identical to the ones of R; the data
  that were drawn are identical.

---

## Missing values

- `spca` accepts missing values: they are set to zero for the fit, and the
  warning of R is raised when the data are not centred.
- `ipca` and `sipca` reject the missing values with the message of R,
  `"missing values in 'X'."`.
- `tune_spca` sets the missing values to zero and warns, as R does.
- `tune_pca` accepts the missing values, as `pca()` does.

---

## Verification

The reference values come from mixOmics 6.39.0 (commit
`b46a71a431d95435da6578ea4652b5e7dec69132`) with R 4.6.1. The tolerance is
`atol=1e-6` and `rtol=0`.

```bash
pytest tests/comparison/pca_family_vs_r_fixture_test.py -q
pytest tests/comparison/pca_family_vs_r_test.py -q -m r_oracle
```

The fixtures are produced by
`tests/comparison/r_reference/generate_pca_family_fixtures.R`, one file per
dataset, and the folds of the cross-validation of `tune.spca` are captured
with a trace of `spca`.

### Maximum difference per dataset, model and output

| Dataset | Model | Output | Maximum difference |
| --- | --- | --- | --- |
| `multidrug` | `spca` | `prop_expl_var` | 2.8e-17 |
| `multidrug` | `spca` | `loadings` | 5.6e-16 |
| `multidrug` | `spca` | `variates` | 1.3e-15 |
| `multidrug` | `spca` | `cum_var` | 4.9e-17 |
| `multidrug` | `tune_pca` | `prop_expl_var` | 8.3e-17 |
| `multidrug` | `tune_pca` | `cum_var` | 8.3e-17 |
| `multidrug` | `tune_pca` | `sdev` | 8.9e-16 |
| `nutrimouse` | `spca` | `prop_expl_var` | 5.6e-17 |
| `nutrimouse` | `spca` | `loadings` | 4.2e-16 |
| `nutrimouse` | `spca` | `variates` | 1.3e-15 |
| `nutrimouse` | `spca` | `cum_var` | 1.7e-16 |
| `nutrimouse` | `tune_pca` | `prop_expl_var` | 1.1e-16 |
| `nutrimouse` | `tune_pca` | `cum_var` | 5.6e-17 |
| `nutrimouse` | `tune_pca` | `sdev` | 6.7e-16 |
| `srbct` | `spca` | `prop_expl_var` | 6.9e-17 |
| `srbct` | `spca` | `loadings` | 7.2e-16 |
| `srbct` | `spca` | `variates` | 3.1e-15 |
| `srbct` | `spca` | `cum_var` | 6.9e-18 |
| `liver.toxicity` | `spca` | `prop_expl_var` | 1.9e-16 |
| `liver.toxicity` | `spca` | `loadings` | 3.4e-15 |
| `liver.toxicity` | `spca` | `variates` | 8.7e-15 |
| `liver.toxicity` | `spca` | `cum_var` | 4.2e-17 |
| `liver.toxicity` | `ipca` | `prop_expl_var` | 2.2e-16 |
| `liver.toxicity` | `ipca` | `loadings` | 4.6e-17 |
| `liver.toxicity` | `ipca` | `variates` | 3.3e-16 |
| `liver.toxicity` | `ipca` | `kurtosis` | 2.1e-14 |
| `liver.toxicity` | `sipca` | `prop_expl_var` | 5.6e-17 |
| `liver.toxicity` | `sipca` | `loadings` | 3.5e-17 |
| `liver.toxicity` | `sipca` | `variates` | 6.2e-16 |
| `liver.toxicity` | `sipca` | `kurtosis` | 3.9e-14 |
| `liver.toxicity` | `tune_pca` | `prop_expl_var` | 2.2e-16 |
| `liver.toxicity` | `tune_pca` | `cum_var` | 3.3e-16 |
| `liver.toxicity` | `tune_pca` | `sdev` | 3.6e-15 |
| `liver.toxicity` | `tune_spca` | `cor.mean` | 3.3e-16 |
| `liver.toxicity` | `tune_spca` | `cor.sd` | 1.3e-16 |
| `liver.toxicity` | `tune_spca` | `choice_keepX` | Exact |
| `liver.toxicity` | `spca` (`scale=FALSE`) | loadings, variates | 3.3e-16 |
| `liver.toxicity` | `spca` (`multilevel`) | loadings, variates | 9.2e-15 |
| `liver.toxicity` | `ipca` (`mode="parallel"`) | loadings, variates | 9.2e-14 |
| `liver.toxicity` | `ipca` (`fun="exp"`) | loadings, variates | 1.4e-14 |
| `liver.toxicity` | `ipca` (`ncomp=3`) | loadings, variates | 2.1e-14 |
| `liver.toxicity` | `sipca` (`mode="parallel"`) | loadings, variates | 7.2e-13 |
| `liver.toxicity` | `sipca` (`fun="exp"`) | loadings, variates | 8.0e-15 |
| `liver.toxicity` | `sipca` (`ncomp=3`) | loadings, variates | 3.9e-14 |
| `diverse.16S` | `spca` (`logratio="CLR"`) | loadings, variates | 6.5e-13 |

The largest difference of the whole family is `7.2e-13`, the variates of the
sparse independent model with the parallel flavour of the algorithm.

### Sign differences

The comparison is done **without** aligning the signs: every value is
compared with the value of R as it is. **No sign flip was measured** on any of
the models, on any of the five datasets, with any of the flavours of the
algorithms. The singular value decomposition of the sparse model and the
deterministic initialisation of the independent one give the same signs as the
ones of mixOmics.

### The executed notebook

[`pca_family_r_vs_python.ipynb`](../tests/comparison/pca_family_r_vs_python.ipynb)
reports the maximum absolute difference of every dataset, model and output,
measures the sign differences, and shows the figures of R next to the figures
of Python.

```bash
python tests/comparison/pca_family_r_vs_python.py
jupyter nbconvert --to notebook --execute --inplace tests/comparison/pca_family_r_vs_python.ipynb
```

---

## Limitations and out of scope

- The multilevel decomposition of mixOmics is supported by `spca`, and the
  results of the model are compared with the ones of R; the within-variation
  matrix itself is internal to R and is not returned.
- The `logratio` transformation of `ipca` and `sipca` does not exist in R and
  is not implemented.
- `tune_spca` computes the candidates with `joblib`, and not with the
  parallel engine of `BiocParallel`; the result does not depend on the number
  of jobs.
- The `biplot` of mixOmics is not implemented.
- The sparse models of the PLS family are not affected by these functions.

---

## Common errors

| Error | Typical cause | Fix |
| --- | --- | --- |
| `use smaller 'ncomp'` | The number of components is larger than the data. | Reduce `ncomp`. |
| `length of 'keepX' must be equal to 2.` | The number of variables does not match the number of components. | Give one value per component. |
| `each component of 'keepX' must be no greater than 121.` | A candidate has more variables than the block. | Reduce `keepX`. |
| `cannot rescale a constant/zero column to unit variance.` | A column without variance. | Remove the column. |
| `missing values in 'X'.` | The independent models do not accept missing values. | Impute them. |
| `'w.init' is not a matrix or is the wrong size` | The initial unmixing matrix has the wrong size. | Give a `ncomp x ncomp` matrix. |
| `'folds' must be an integer > 2 and <= floor(nrow(X)/3)=21` | The number of folds is not valid. | Use fewer folds. |
| `'nrepeat' must be a positive integer` | The number of repetitions is not positive. | Use at least one repetition. |
| `'test.keepX' values should be positive whole numbers < ncol(X) = 121` | A candidate is not a valid number of variables. | Reduce `test_keep_x`. |

---

## References

1. mixOmics R package: `spca()`, `ipca()`, `sipca()`, `tune.pca()`,
   `tune.spca()`, `print.spca()`, `print.ipca()`, `print.sipca()`,
   `print.tune.pca()`, `print.tune.spca()` and `plot.tune.spca()`.
2. mixOmics vignettes: *Integrating multiple data sets with the `mixOmics`
   package*.
3. mixOmics source: `R/spca.R`, `R/ipca.R`, `R/sipca.R`, `R/ica.def.R`,
   `R/ica.par.R`, `R/tune.pca.R` and `R/tune.spca.R`.
4. A. Hyvärinen and E. Oja, *Independent Component Analysis: Algorithms and
   Applications*.
5. The independent component routines of mixOmics follow the fastICA
   reference implementation of A. J. Ahnsorge, T. W. Lee and M. E. Timme
   (*Fast computation of the independent component analysis*); the Python
   implementation follows the routines of mixOmics, which are distributed under
   the same terms as the rest of the package.
