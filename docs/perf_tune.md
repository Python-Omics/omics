# `pythomics.tools.perf` and `pythomics.tools.tune_pls`

Cross-validation utilities for the PLS family: performance assessment
(`perf`) and model selection (`tune`).

| R (mixOmics) | Python (`pythomics`) |
| --- | --- |
| `perf(object, validation=, folds=, nrepeat=)` | `perf_pls(result, ...)`, `perf_plsda(result, ...)` |
| `tune.pls(X, Y, ...)` | `tune_pls(X, Y, ...)` |
| `tune.spls(X, Y, ...)` | `tune_spls(X, Y, ...)` |
| `tune.plsda(X, Y, ...)` | `tune_plsda(X, Y, ...)` |
| `tune.splsda(X, Y, ...)` | `tune_splsda(X, Y, ...)` |
| `tune.rcc(X, Y, ...)` | `tune_rcc(X, Y, ...)` |
| `perf(object, ...)` (method of the model) | `PLSResult.perf(...)` |
| `auroc(object, ...)` | `PLSResult.auroc(...)`, `auroc(scores, outcome)` |
| `get.confusion_matrix(truth, predicted)` | `get_confusion_matrix(truth, predicted=...)` |
| `get.BER(confusion)` | `get_BER(confusion)` |
| `MCV.spls`, `MCVfold.spls` | internal, shared by `tune_spls` and `tune_splsda` |

The reference implementation is mixOmics **6.39.0**, commit
`b46a71a431d95435da6578ea4652b5e7dec69132`.

---

## Contents

- [Installation and import](#installation-and-import)
- [Quick start](#quick-start)
- [Cross-validation helpers](#cross-validation-helpers)
- [Performance assessment](#performance-assessment)
  - [`perf_pls`](#perf_pls)
  - [`perf_plsda`](#perf_plsda)
  - [Result attributes](#result-attributes)
- [Model selection](#model-selection)
  - [`tune_pls`](#tune_pls)
  - [`tune_spls`](#tune_spls)
  - [`tune_plsda`](#tune_plsda)
  - [`tune_splsda`](#tune_splsda)
  - [`tune`](#tune)
- [Metrics](#metrics)
  - [`get_confusion_matrix`](#get_confusion_matrix)
  - [`get_BER`](#get_ber)
  - [`auroc`](#auroc)
- [Intentional differences](#intentional-differences)
- [Verification](#verification)
- [Limitations and out of scope](#limitations-and-out-of-scope)
- [Common errors](#common-errors)
- [References](#references)

---

## Installation and import

```python
from pythomics.tools import (
    auroc,
    get_BER,
    get_confusion_matrix,
    perf_pls,
    perf_plsda,
    tune,
    tune_pls,
    tune_plsda,
    tune_rcc,
    tune_spls,
    tune_splsda,
)
```

The core computation requires only `numpy` and `pandas`. `joblib` is used
when `n_jobs` is greater than one.

---

## Quick start

```python
import numpy as np

from pythomics.datasets import load_linnerud, load_nutrimouse
from pythomics.models import pls, plsda
from pythomics.tools import perf_pls, perf_plsda, tune_splsda

# Regression: cross-validated performance of a PLS model.
dataset = load_linnerud()
model = pls(dataset.exercise, dataset.physiological, ncomp=2)
assessment = perf_pls(model, folds=4, seed=42)
print(assessment.measures.head())

# Discrimination: cross-validated error rates of a PLS-DA model.
mouse = load_nutrimouse()
da_model = plsda(mouse.lipid, mouse.diet.astype(str), ncomp=2)
da_assessment = perf_plsda(da_model, folds=4, seed=42)
print(da_assessment.error_rate)

# Selection of the number of variables of an sPLS-DA model.
folds = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30), np.arange(30, 40)]
selection = tune_splsda(
    mouse.lipid,
    mouse.diet.astype(str),
    ncomp=2,
    folds_list=folds,
    keep_x_grid=[3, 5, 8, 10],
)
print(selection.choice_keep_x)
print(selection.choice_ncomp)
```

---

## Cross-validation helpers

The fold generation and the parallel execution live in
`pythomics.tools._cv` and are shared by the performance, tuning and RCC
routines.

| Helper | Description |
| --- | --- |
| `make_folds(validation, folds, n, seed, folds_list, labels)` | Build the folds of one repetition. |
| `make_repeated_folds(validation, folds, n, nrepeat, seed, labels)` | Build the folds of every repetition. |
| `validate_folds_list(folds, n)` | Check an explicit list of folds. |
| `run_parallel(function, items, n_jobs)` | Map a function over the items. |
| `match_arg(value, choices, name)` | Match an argument as R's `match.arg`. |

`validation` accepts `"Mfold"` and `"loo"`; the abbreviations `"M"` and
`"l"` are accepted, as in R. `folds_list` is a sequence of index arrays with
0-based indices; it takes precedence over `folds` and `seed`, and is rejected
for the leave-one-out scheme.

The `Mfold` folds are built with `numpy.random.default_rng(seed)` and
distributed as `perm[i::M]`, the same interleaving as R's
`split(sample(1:n), rep(1:M, length = n))`. The random streams differ, so the
same seed does not give the same permutation in R and in Python; pass
`folds_list` to compare against R exactly. The leave-one-out scheme is
deterministic.

When `labels` is given, the folds are stratified: every fold contains one
sample of each class.

---

## Performance assessment

### `perf_pls`

```python
perf_pls(
    result,
    validation="Mfold",
    folds=10,
    nrepeat=1,
    seed=None,
    folds_list=None,
    n_jobs=1,
)
```

Cross-validate a regression or classic PLS model and return a
`PerfPLSResult`.

The measures of mixOmics are reproduced with their original names:

| Measure | Description |
| --- | --- |
| `MSEP` | Mean squared error of prediction, per Y variable and component. |
| `RMSEP` | Root mean squared error of prediction. |
| `R2` | Coefficient of determination of the training data. |
| `Q2` | Cross-validated `1 - PRESS / RSS` per component. |
| `Q2.total` | Cross-validated `1 - sum(PRESS) / sum(RSS)` per component. |
| `RSS` | Residual sum of squares of the training data, per variable. |
| `PRESS` | Predicted residual sum of squares, per variable. |
| `cor.tpred`, `cor.upred` | Correlations of the training and test predictions. |
| `RSS.tpred`, `RSS.upred` | Residual sums of squares of the training and test predictions. |

The measures are stored in a long `pandas.DataFrame` with the columns
`measure`, `feature`, `comp`, `value` and `nrep`, which is the shape of the
`measures` element of the mixOmics object.

The `"invariant"` mode is not supported by `perf()` in mixOmics and raises an
error here as well.

### `perf_plsda`

```python
perf_plsda(
    result,
    dist="all",
    validation="Mfold",
    folds=10,
    nrepeat=1,
    auc=False,
    seed=None,
    folds_list=None,
    signif_threshold=0.01,
)
```

Cross-validate a discriminant PLS model (`plsda` or `splsda`) and return a
`PerfPLSDAResult`.

The distances are `"max.dist"`, `"centroids.dist"` and `"mahalanobis.dist"`,
as in mixOmics. Every fold trains a model on the training rows, classifies the
test rows and the confusion matrices are aggregated over the folds, which is
the protocol of the internal `MCVfold` routine.

The number of components is selected with the one-sided t-test of mixOmics
(`t.test.process`), which is applied when more than two repetitions are
requested; with fewer repetitions the component with the lowest mean error
rate is selected.

### Result attributes

`PerfPLSResult`:

| Attribute | Description |
| --- | --- |
| `measures` | Long table of the measures. |
| `features` | Stability of the selected variables, for the sparse models. |
| `call` | Arguments used for the assessment. |

`PerfPLSDAResult`:

| Attribute | Description |
| --- | --- |
| `error_rate` | Mean error rate per component (rows) and distance (columns). |
| `error_rate_sd` | Standard deviation of the error rate. |
| `error_rate_all` | Error rate of every repetition. |
| `error_rate_class` | Mean per-class error rate. |
| `error_rate_class_all` | Per-class error rate of every repetition. |
| `predict` | Predicted scores per component. |
| `classes` | Predicted classes per distance. |
| `choice_ncomp` | Selected number of components per distance. |
| `auc` | Mean AUC per component, when `auc=True`. |
| `features` | Stability of the selected variables. |
| `call` | Arguments used for the assessment. |

---

## Model selection

### `tune_pls`

```python
tune_pls(X, Y, ncomp=2, validation="Mfold", folds=10, nrepeat=1, seed=None, folds_list=None, mode="regression", scale=True)
```

Fit a PLS model and return its cross-validated performance measures. This is
the Python equivalent of `mixOmics::tune.pls`, which returns the object of a
`perf()` call.

### `tune_spls`

```python
tune_spls(X, Y, ncomp=2, ..., keep_x_grid=None, keep_y_grid=None)
```

Select the number of variables of every component of an sPLS model. The
candidates of `keep_x_grid` are cross-validated and the candidate with the
best criterion is kept; the criterion is the mean of
`1 - PRESS / RSS` over the folds, as in mixOmics. The number of components is
selected with the same criterion.

The result reports `choice_keep_x`, `choice_keep_y`, `choice_ncomp` and the
criterion of every candidate in `error_rate`.

### `tune_plsda`

```python
tune_plsda(X, Y, ncomp=2, dist="all", validation="Mfold", folds=10, nrepeat=1, seed=None, folds_list=None, signif_threshold=0.01)
```

Select the number of components of a PLS-DA model. Every component is
evaluated with the cross-validated error rate of the requested distances and
the number of components is selected with the one-sided t-test of mixOmics.
The dense model keeps every variable, so `choice_keep_x` is `None`.

### `tune_splsda`

```python
tune_splsda(X, Y, ncomp=2, dist="all", ..., keep_x_grid=None)
```

Select the number of variables and components of an sPLS-DA model. The
number of variables of every component is chosen with a grid search on the
cross-validated error rate; the selection is reported per distance in
`choice_keep_x`.

### `tune`

```python
tune(X, Y, method="rcc", **kwargs)
```

Generic entry point that dispatches to the routine of the requested method:
`"rcc"`, `"pls"`, `"spls"`, `"plsda"` and `"splsda"`. Any other value raises
`NotImplementedError`.

---

## Metrics

### `get_confusion_matrix`

```python
get_confusion_matrix(truth, all_levels=None, predicted=None)
```

Return the confusion matrix as a `pandas.DataFrame`: the rows are the true
classes and the columns are the predicted classes, prefixed with
`predicted.as.`. A `predicted.as.NA` column is added when the predictions
contain missing values.

### `get_BER`

```python
get_BER(confusion)
```

Return the Balanced Error Rate of a confusion matrix: the mean of the error
proportions of the classes.

### `auroc`

```python
auroc(scores, outcome, components=None, plot=False)
```

Return the ROC curves and the AUC of a discriminant model. The result
exposes `roc` (the coordinates of the curves), `auc` (the area per class and
component) and `comp` (the class of every component).

The thresholds are the midpoints between consecutive scores and the AUC is
computed with the trapezoidal rule, as in the internal `statauc` routine of
mixOmics.

---

## Intentional differences

- **Explicit folds.** `folds_list` is a Python addition; it makes the
  comparison against R exact, because the random streams of R and of NumPy
  differ. `mixOmics::perf()` accepts a list of folds for the regression
  models only.
- **Discriminant folds.** `mixOmics::perf()` does not accept an explicit list
  of folds for the discriminant models; the internal `MCVfold` routine
  generates them at random. The Python implementation evaluates the models
  fold by fold, as the internal routine does.
- **Grid search of the sparse tuning.** The number of variables is selected
  with a direct grid search on the cross-validated error rate, instead of the
  nested cross-validation of `MCV.spls.R`.
- **Number of components.** The t-test that selects the number of components
  needs more than two repetitions; with fewer repetitions the component with
  the lowest mean error rate is selected.
- **Parallelism.** `joblib` replaces `BiocParallel`; the results do not depend
  on the number of jobs.

---

## Verification

The reference values come from mixOmics 6.39.0 (commit
`b46a71a431d95435da6578ea4652b5e7dec69132`) with R 4.6.1. The tolerance is
`atol=1e-6` and `rtol=0`.

| Case | Comparison | Maximum absolute difference |
| --- | --- | --- |
| `linnerud`, 2 components, 4 folds | `perf()` against `perf_pls` | `2.1e-14` |
| `linnerud`, 3 components, 5 folds | `perf()` against `perf_pls` | `2.5e-14` |
| `nutrimouse`, dense model | per-fold protocol against `perf_plsda` | `0.0` |
| `nutrimouse`, dense tuning | per-fold protocol against `tune_plsda` | `0.0` |
| `nutrimouse`, sparse tuning | per-fold protocol against `tune_splsda` | `0.0` |

Evidence:

- `tests/comparison/r_reference/generate_perf_tune_fixtures.R` generates the
  fixtures `tests/comparison/r_reference/perf_tune_fixtures.json`.
- `tests/comparison/perf_tune_vs_r_fixture_test.py` compares the Python
  results with the fixtures, without needing R.
- `tests/comparison/perf_tune_vs_r_test.py` compares the Python results with
  a live R session (`pytest -m r_oracle`).
- `tests/comparison/perf_tune_r_vs_python.py` and its notebook
  `tests/comparison/perf_tune_r_vs_python.ipynb` run both implementations and
  write the comparison tables and plots to
  `results/perf_tune_r_vs_python/`.
- `tests/cv_test.py`, `tests/perf_test.py` and `tests/tune_pls_test.py` cover
  the helpers, the assessment and the selection.

---

## Limitations and out of scope

- The multilevel decomposition of mixOmics is not supported; the folds are
  always over the samples.
- The `invariant` mode is not supported by the performance assessment, as in
  mixOmics.
- The tuning routines do not return the graphical outputs of mixOmics
  (`plot` methods).
- The `nrepeat` repetitions use consecutive seeds of the fold generator.

---

## Common errors

- `'X' must be a numeric matrix.` - pass a 2-D numeric array or DataFrame.
- `missing data in 'X' and/or 'Y'. Use 'nipals' for dealing with NAs.` - the
  performance assessment does not impute the missing values.
- `'folds_list' is only valid with validation='Mfold'` - the leave-one-out
  scheme has no explicit folds.
- `'folds_list' folds must be disjoint and have no duplicates.` - the explicit
  folds share a sample.
- `only a single associated sample` - a class of the discriminant model has a
  single sample and cannot be cross-validated.

---

## References

1. Rohart, F., Gautier, B., Singh, A., Lê Cao, K.-A. (2017). *mixOmics: An R
   package for 'omics feature selection and multiple data integration.* PLOS
   Computational Biology, 13(11), e1005752.
2. Stone, G. (1974). *Cross-validatory choice and assessment of statistical
   predictions.* Journal of the Royal Statistical Society, 36(2), 111-147.
3. mixOmics source: `perf.R`, `MCV.spls.R`, `MCV.block.splsda.R`,
   `tune.pls.R`, `tune.spls.R`, `tune.plsda.R`, `tune.splsda.R`,
   `t.test.process.R`, `get.confusion_matrix.R` and `roc_utils.R`, pinned at
   commit `b46a71a431d95435da6578ea4652b5e7dec69132`.
