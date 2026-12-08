# `pythomics.tools.perf` and `pythomics.tools.tune_pls`

Cross-validation utilities for the PLS family: performance assessment
(`perf`) and model selection (`tune`).

| R (mixOmics) | Python (`pythomics`) |
| --- | --- |
| `perf(object, validation=, folds=, nrepeat=)` | `perf_pls(result, ...)`, `perf_plsda(result, ...)` |
| `perf(object, ...)` (method of the model) | `PLSResult.perf(...)` |
| `tune.pls(X, Y, ...)` | `tune_pls(X, Y, ...)` |
| `tune.spls(X, Y, ...)` | `tune_spls(X, Y, ...)` |
| `tune.plsda(X, Y, ...)` | `tune_plsda(X, Y, ...)` |
| `tune.splsda(X, Y, ...)` | `tune_splsda(X, Y, ...)` |
| `tune.rcc(X, Y, ...)` | `tune_rcc(X, Y, ...)` |
| `tune(X, Y, method=)` | `tune(X, Y, method=)` |
| `auroc(object, ...)` | `PLSResult.auroc(...)`, `auroc(scores, outcome)` |
| `get.confusion_matrix(truth, predicted)` | `get_confusion_matrix(truth, predicted=...)` |
| `get.BER(confusion)` | `get_BER(confusion)` |
| `MCV.spls`, `MCVfold.spls` | internal, shared by `tune_spls` and `tune_splsda` |
| `stratified.subsampling` | `pythomics.tools._cv.stratified_folds` |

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
- [Graphical outputs](#graphical-outputs)
- [Algorithm and R compatibility](#algorithm-and-r-compatibility)
  - [Equivalence matrix](#equivalence-matrix)
  - [Intentional differences](#intentional-differences)
- [Verification](#verification)
  - [Compared against the real functions of mixOmics](#compared-against-the-real-functions-of-mixomics)
  - [What is not compared](#what-is-not-compared)
  - [Test and artifact evidence](#test-and-artifact-evidence)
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
| `resolve_folds(spec, n, shape, counts)` | Resolve a nested specification of folds. |
| `stratified_folds(labels, folds, rng)` | Stratify the folds as `stratified.subsampling` does. |
| `run_parallel(function, items, n_jobs)` | Map a function over the items. |
| `match_arg(value, choices, name)` | Match an argument as R's `match.arg`. |

`validation` accepts `"Mfold"` and `"loo"`; the abbreviations `"M"` and
`"l"` are accepted, as in R.

The folds are generated as in mixOmics:

* the regression models use `split(sample(seq_len(n)), rep(seq_len(M),
  length = n))`, that is a random permutation that is distributed in `M`
  groups;
* the discriminant models use the internal `stratified.subsampling` routine,
  which permutes the samples of every level, splits them in groups and
  shuffles the order of the groups.

The random streams of R and of NumPy differ, so the same seed does not give
the same permutation. The `folds_list` argument makes the comparison
against R exact:

* a flat list of partitions is reused by every repetition and component;
* a nested list gives the folds of every repetition
  (`[[repetition][fold]]`), of every component and repetition
  (`[[component][repetition][fold]]`) or of every component, candidate and
  repetition (`[[component][candidate][repetition][fold]]`), which is the
  structure that mixOmics uses when it draws new folds for every component.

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
rate is selected, as in mixOmics.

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
| `error_rate` | Mean overall error rate per component and distance. |
| `error_rate_ber` | Mean Balanced Error Rate per component and distance. |
| `error_rate_sd` | Standard deviation of the error rate. |
| `error_rate_ber_sd` | Standard deviation of the balanced error rate. |
| `error_rate_all` | Error rate of every repetition, per distance. |
| `error_rate_ber_all` | Balanced error rate of every repetition, per distance. |
| `error_rate_class` | Mean per-class error rate, per distance. |
| `error_rate_class_all` | Per-class error rate of every repetition. |
| `predict` | Predicted scores per component. |
| `classes` | Predicted classes per distance. |
| `choice_ncomp` | Selected number of components per measure and distance. |
| `auc` | Mean and standard deviation of the AUC per component. |
| `features` | Feature stability per component, for sparse models. |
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
tune_spls(X, Y, ncomp=2, ..., keep_x_grid=None, keep_y_grid=None, measure="cor")
```

Select the number of variables and components of an sPLS model. The algorithm
is the one of `mixOmics::tune.spls`:

* the components are tuned one after the other and every component reuses
  the variables that were already selected;
* every candidate of the joint grid of `keep_x_grid` and `keep_y_grid` is
  cross-validated and the criterion of the candidate is compared with the
  current optimum;
* the comparison uses a one-sided t-test with a significance level of 0.05
  when more than two repetitions are available and the means otherwise; the
  variables that are tied are broken as in mixOmics;
* the number of components is selected with the total Q2 and the threshold
  0.0975 of mixOmics.

The result reports `choice_keep_x`, `choice_keep_y`, `choice_ncomp` and the
criterion of every candidate in `measure_pred`, with the columns `comp`,
`keepX`, `keepY`, `V`, `measure`, `optimum.keepA`, `mean`, `sd` and
`value.Q2.total`.

### `tune_plsda`

```python
tune_plsda(X, Y, ncomp=2, dist="all", validation="Mfold", folds=10, nrepeat=1, seed=None, folds_list=None, signif_threshold=0.01)
```

Select the number of components of a PLS-DA model. The routine is the
performance assessment of the model, exactly as `mixOmics::tune.plsda` does,
and returns a `PerfPLSDAResult`.

### `tune_splsda`

```python
tune_splsda(X, Y, ncomp=2, dist="all", ..., keep_x_grid=None, measure="BER")
```

Select the number of variables and components of an sPLS-DA model. The
algorithm is the one of `mixOmics::tune.splsda`:

* the components are tuned one after the other and every component reuses
  the variables that were already selected;
* the candidates of `keep_x_grid` are cross-validated together and the
  candidate with the lowest mean error rate is selected, the smallest one
  when several are tied;
* the number of components is selected with the one-sided t-test of mixOmics
  when more than two repetitions are available; mixOmics does not select it
  otherwise and the routine returns `None`.

The result reports `choice_keep_x` and `choice_ncomp` per distance, and the
error rates of every candidate in `error_rate`, `error_rate_sd`,
`error_rate_all`, `error_rate_class` and `error_rate_class_all`.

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

## Graphical outputs

The `plot` methods of the assessment and of the tuning of mixOmics are
implemented in [`docs/plots.md`](plots.md):

```python
from pythomics.visualizations import plot_perf, plot_tune

assessment = perf_pls(model, folds=4, nrepeat=3, seed=42)
outcome = assessment.plot(criterion="Q2")     # the same as plot_perf(assessment)

tuning = tune_splsda(X, y, ncomp=2, keep_x_grid=[3, 5, 8, 10], measure="BER")
outcome = tuning.plot()                       # the same as plot_tune(tuning)
```

- `plot_perf` draws the mean of every measure of the assessment and its
  deviation, one panel per feature, and the error rate of every measure and
  distance of a discriminant model.
- `plot_tune` draws the error rate of every candidate of a discriminant
  tuning and the criterion of every candidate of a regression tuning.

The tuning of the canonical models has its own image, `image_tune_rcc`, which
draws the grid of the regularisation parameters and not the criterion of the
candidates; see [`docs/rcc.md`](rcc.md).

The values that the figures draw are the ones of the result objects, and they
are compared with the summaries of mixOmics in
[`docs/plots.md`](plots.md#verification).

---

## Algorithm and R compatibility

### Equivalence matrix

| Function | Output | R reference | Status | Evidence |
|---|---|---|---|---|
| `perf_pls` | `MSEP`, `RMSEP`, `R2`, `Q2`, `Q2.total`, `RSS`, `PRESS`, `cor.tpred`, `cor.upred`, `RSS.tpred`, `RSS.upred` | `perf()` on `pls` and `spls` | Exact, `atol=1e-6` (maximum difference `4.6e-14`) | `perf_tune_vs_r_fixture_test.py`, `perf_tune_vs_r_test.py` |
| `perf_pls` | `features` (stability of the variables) | `perf()$features` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `perf_plsda` | `error_rate` (overall) | `perf()$error.rate$overall` | Exact, `atol=1e-6` (maximum difference `5.6e-17`) | `perf_tune_vs_r_fixture_test.py`, `perf_tune_vs_r_test.py` |
| `perf_plsda` | `error_rate_ber` | `perf()$error.rate$BER` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `perf_plsda` | `error_rate_all` | `perf()$error.rate.all` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `perf_plsda` | `error_rate_class` | `perf()$error.rate.class` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `perf_plsda` | `choice_ncomp` | `perf()$choice.ncomp` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py`, `perf_tune_vs_r_test.py` |
| `perf_plsda` | `auc` | `perf()$auc` | Exact up to the rounding to four significant digits of mixOmics (`atol=1e-4`) | `perf_tune_vs_r_fixture_test.py` |
| `perf_plsda` | `features` (stability) | `perf()$features$stable` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `perf_plsda` | `error_rate`, `error_rate_ber`, `choice_ncomp` with missing values | `perf()` with missing values | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `perf_splsda` | `error_rate`, `error_rate_ber`, `choice_ncomp` with missing values | `perf()` with missing values | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `tune_splsda` | `error_rate` with missing values | `tune.splsda()` with missing values | Compared with a tolerance of `0.05` (the sign of the second latent variable, see below) | `perf_tune_vs_r_fixture_test.py` |
| `tune_pls` | measures | `tune.pls()` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py`, `perf_tune_vs_r_test.py` |
| `tune_plsda` | `error_rate` | `tune.plsda()` | Exact, `atol=1e-6` | `perf_tune_vs_r_test.py` |
| `tune_splsda` | `choice_keep_x` | `tune.splsda()$choice.keepX` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py`, `perf_tune_vs_r_test.py` |
| `tune_splsda` | `error_rate`, `error_rate_all`, `error_rate_class` | `tune.splsda()` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `tune_splsda` | `choice_ncomp` | `tune.splsda()$choice.ncomp` | Exact: the t-test of mixOmics when more than two repetitions are used, `None` otherwise | `perf_tune_vs_r_fixture_test.py` |
| `tune_spls` | `choice_keep_x`, `choice_keep_y` | `tune.spls()$choice.keepX`, `$choice.keepY` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py`, `perf_tune_vs_r_test.py` |
| `tune_spls` | `measure_pred` (criterion of the candidates) | `tune.spls()$measure.pred` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py` |
| `tune_spls` | `choice_ncomp` | `tune.spls()$choice.ncomp` | Exact, `atol=1e-6` | `perf_tune_vs_r_fixture_test.py`, `perf_tune_vs_r_test.py` |
| `tune` | dispatch | `tune()` | Exact | `tests/tune_rcc_test.py`, `tests/tune_pls_test.py` |
| `get_confusion_matrix` | confusion matrix | `get.confusion_matrix()` | Exact | `tests/metrics_test.py` |
| `get_BER` | Balanced Error Rate | `get.BER()` | Exact | `tests/metrics_test.py` |
| `auroc` | ROC and AUC | `mixOmics::auroc()` | Exact up to the rounding of mixOmics (`atol=1e-4`) | `tests/metrics_test.py`, `perf_tune_vs_r_test.py` |

### Intentional differences

- **Explicit folds.** `folds_list` is a Python addition; it makes the
  comparison against R exact, because the random streams of R and of NumPy
  differ. `mixOmics::perf()` accepts a list of folds for the regression
  models only.
- **Discriminant folds.** `mixOmics::perf()` and `mixOmics::tune.splsda()`
  do not accept an explicit list of folds; the internal `MCVfold` routine
  generates them at random. The Python implementation evaluates the models
  fold by fold, as the internal routine does, and accepts the folds that
  mixOmics used.
- **Number of components of the sparse tuning.** `mixOmics::tune.splsda()`
  returns `NULL` when fewer than three repetitions are used; the Python
  routine returns `None` in the same case.
- **Sparse models fitted with missing values.** The dense models fitted with
  missing values are exactly the ones of mixOmics: the variates of the
  training data, the centroids of the classes, the predicted variates and the
  predicted scores of a fold agree up to `4.4e-15`
  (`tests/comparison/analyse_nan_prediction.py`). The sparse models select
  the same variables as mixOmics, but the sign of their second latent
  variable can differ, because the sign of the singular vectors of the
  initialisation is arbitrary; the magnitudes agree up to `1.8e-15` and only
  the sign differs. The error rates of the candidates of the sparse tuning
  with missing values are therefore compared with a tolerance of `0.05`, and
  the per-class error rates are not compared.
- **Parallelism.** `joblib` replaces `BiocParallel`; the results do not depend
  on the number of jobs.
- **Rounding of the AUC.** `mixOmics` rounds the AUC and the p-value to four
  significant digits in the annotations of the ROC plot.

---

## Verification

The reference values come from mixOmics 6.39.0 (commit
`b46a71a431d95435da6578ea4652b5e7dec69132`) with R 4.6.1. The tolerance is
`atol=1e-6` and `rtol=0`, except for the outputs that mixOmics rounds.

### Compared against the real functions of mixOmics

The fixtures are produced by
`tests/comparison/r_reference/generate_perf_tune_fixtures.R`, which calls the
real functions of mixOmics and records the cross-validation folds that they
used with `trace()`:

* the discriminant models call the internal `stratified.subsampling`
  routine, whose output is the list of folds of every repetition;
* the regression models call the internal `.perf.mixo_pls_cv` routine, whose
  local variable `folds` holds the folds of the cross-validation pass.

The folds are stored with 0-based indices and are given to the Python
implementation, so that both implementations split the samples in exactly the
same way. The tolerance of the comparisons is `atol=1e-6` and `rtol=0`,
except for the AUC, which mixOmics rounds to four significant digits
(`atol=1e-4`).

| Case | Comparison | Maximum absolute difference | Tolerance |
| --- | --- | --- | --- |
| `linnerud`, `pls`, 2 components, 4 folds, 3 repetitions | `perf()` against `perf_pls` | `4.6e-14` | `1e-6` |
| `linnerud`, `spls`, 2 components, 4 folds, 3 repetitions | `perf()` against `perf_pls` | `1.8e-14` | `1e-6` |
| `liver.toxicity`, `pls`, 2 components, 4 folds, 3 repetitions | `perf()` against `perf_pls` | `3.6e-14` | `1e-6` |
| `liver.toxicity`, `spls`, 2 components, 4 folds, 3 repetitions | `perf()` against `perf_pls` | `2.5e-14` | `1e-6` |
| `nutrimouse`, `plsda`, 2 components, 3 distances, 3 repetitions | `perf()` against `perf_plsda` | `5.6e-17` | `1e-6` |
| `nutrimouse`, `splsda`, 2 components, 3 distances, 3 repetitions | `perf()` against `perf_plsda` | `2.8e-17` | `1e-6` |
| `srbct`, `plsda`, 2 components, 3 distances, 3 repetitions | `perf()` against `perf_plsda` | `2.8e-17` | `1e-6` |
| `nutrimouse`, `plsda` with two missing values | `perf()` against `perf_plsda` | `0.0` | `1e-6` |
| `nutrimouse`, `splsda` with two missing values | `perf()` against `perf_plsda` | `0.0` | `1e-6` |
| `nutrimouse`, `tune.splsda` with two missing values | `tune.splsda()` against `tune_splsda` | `0.033` | `0.05` |
| `nutrimouse`, `tune.splsda`, grid `3, 5, 8, 10` | `tune.splsda()` against `tune_splsda` | `0.0` | `1e-6` |
| `liver.toxicity`, `tune.spls`, grid `10, 20, 30` x `1, 2, 3` | `tune.spls()` against `tune_spls` | `0.0` | `1e-6` |
| `linnerud`, `tune.pls`, 2 components, 4 folds | `tune.pls()` against `tune_pls` | `4.6e-14` | `1e-6` |
| `nutrimouse`, `tune.plsda`, 2 components, 4 folds | `tune.plsda()` against `tune_plsda` | `0.0` | `1e-6` |
| `nutrimouse`, `auroc` of a `plsda` model | `auroc()` against `auroc` | `1e-4` (rounding) | `1e-4` |
| `nutrimouse`, `auroc` with new data | `auroc()` against `auroc` | `1e-4` (rounding) | `1e-4` |

### What is not compared

- The regression models raise the same message as mixOmics when the data
  hold missing values; the discriminant models accept them, as in mixOmics.
  The dense models fitted with missing values agree exactly with mixOmics;
  the sparse ones agree up to the sign of their second latent variable (see
  above).
- The AUC is compared with the rounding of mixOmics (four significant
  digits).
- The `tune.splsda()` function of mixOmics does not select the number of
  components when fewer than three repetitions are used; the Python routine
  returns `None` in the same case.

### Test and artifact evidence

- `tests/comparison/r_reference/generate_perf_tune_fixtures.R` generates the
  fixtures `tests/comparison/r_reference/perf_tune_*.json`, one per dataset.
- `tests/comparison/perf_tune_vs_r_fixture_test.py` compares the Python
  results with the fixtures, without needing R.
- `tests/comparison/perf_tune_vs_r_test.py` compares the Python results with
  a live R session (`pytest -m r_oracle`), recording the folds that mixOmics
  uses.
- `tests/comparison/r_reference/analyse_nan_prediction.R` and
  `tests/comparison/analyse_nan_prediction.py` compare the internals of the
  prediction of the discriminant models with missing values: the variates of
  the training data, the centroids of the classes, the predicted variates,
  the covariance matrix of the Mahalanobis distance and the predicted
  classes.
- `tests/comparison/r_reference/analyse_sparse_selection.R` and
  `tests/comparison/analyse_sparse_selection.py` record the variables that
  the sparse models select in every fold of the tuning and the magnitudes of
  the loadings of the dense model, which is the criterion of the selection.
- `tests/comparison/perf_tune_r_vs_python.py` and its notebook
  `tests/comparison/perf_tune_r_vs_python.ipynb` run both implementations and
  write the comparison tables and the plots to
  `results/perf_tune_r_vs_python/`.
- `tests/cv_test.py`, `tests/perf_test.py` and `tests/tune_pls_test.py` cover
  the helpers, the assessment and the selection.

---

## Limitations and out of scope

- The multilevel decomposition of mixOmics is not supported; the folds are
  always over the samples.
- The `invariant` mode is not supported by the performance assessment, as in
  mixOmics.
- **Known debt:** the error rates of the candidates of `tune_splsda` fitted
  with missing values are compared with a tolerance of `0.05`, and their
  per-class error rates are not compared, because the sign of the second
  latent variable of the sparse models can differ from the one of R. The
  explanation is in
  [Intentional differences](#intentional-differences); it has not changed
  with the new plots.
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
