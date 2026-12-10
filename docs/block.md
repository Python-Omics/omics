# `pythomics.models` native block models

The block models of mixOmics relate several blocks of variables measured on
the same samples. `pythomics` implements them natively, on the block engine
that the MINT models share, so that no R installation is needed:

| R (mixOmics) | Python (`pythomics.models`) |
| --- | --- |
| `block.pls(X, Y, indY, ncomp, design, mode, ...)` | `block_pls(X, Y=..., indY=..., ncomp=..., design=..., mode=..., ...)` |
| `block.spls(X, Y, indY, ncomp, keepX, keepY, ...)` | `block_spls(X, Y=..., indY=..., ncomp=..., keep_x=..., keep_y=..., ...)` |
| `block.plsda(X, Y, indY, ncomp, design, ...)` | `block_plsda(X, Y=..., indY=..., ncomp=..., design=..., ...)` |
| `block.splsda(X, Y, indY, ncomp, keepX, ...)` | `block_splsda(X, Y=..., indY=..., ncomp=..., keep_x=..., ...)` |
| `predict(object, newdata, dist)` | `result.predict(newdata, dist)` |
| `selectVar(object, comp)` | `result.select_var(comp)` / `result.selectVar(comp)` |
| `print(object)` | `print(result)` / `result.print()` |
| `DIABLOWrapper` (rpy2) | `block_splsda` |

The models return a `BlockResult`, whose slots follow the ones of the R
objects.

---

## Contents

- [Installation and import](#installation-and-import)
- [Quick start](#quick-start)
- [API reference](#api-reference)
  - [`block_pls`](#block_pls)
  - [`block_spls`](#block_spls)
  - [`block_plsda`](#block_plsda)
  - [`block_splsda`](#block_splsda)
  - [The result](#the-result)
  - [`predict`](#predict)
  - [`select_var`](#select_var)
- [Algorithm and R compatibility](#algorithm-and-r-compatibility)
  - [The design](#the-design)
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
pip install -e .
```

```python
from pythomics.models import (
    BlockResult,
    block_pls,
    block_plsda,
    block_spls,
    block_splsda,
)
```

The core computation requires only `numpy` and `pandas`; `scipy` is used by
the tests of the models.

---

## Quick start

```python
from pythomics.datasets import load_nutrimouse
from pythomics.models import block_pls, block_plsda

dataset = load_nutrimouse()
blocks = {
    "gene": dataset.gene.iloc[:, :40],
    "lipid": dataset.lipid.iloc[:, :20],
}

# A regression model: the lipid block is the response.
model = block_pls(blocks, Y=dataset.lipid.iloc[:, :3], ncomp=2, design=1)
print(model.variates["gene"].head())
print(model.loadings["gene"].head())
print(model.weights)

# A discriminant model: the diet is the outcome.
da = block_plsda(blocks, Y=dataset.diet, ncomp=2, design=1)
print(da.classes.head())
print(da.prop_expl_var["gene"])

# The prediction of new samples.
prediction = model.predict({name: values.iloc[:5] for name, values in blocks.items()})
print(prediction["AveragedPredict"].shape)
```

The notebook
[`notebooks/diablo_example.ipynb`](../notebooks/diablo_example.ipynb) fits a
DIABLO model on the `breast.TCGA` data, the example of DIABLO of mixOmics, and
shows every plot of the model, the prediction on the test data and, on demand,
the cross-validation and the selection of the number of variables:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/diablo_example.ipynb
```

---

## API reference

### `block_pls`

```python
block_pls(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    design=None,
    mode="regression",
    scale=True,
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    all_outputs=True,
    verbose_call=False,
    initialisation=None,
)
```

Fits a block PLS model, as `mixOmics::block.pls` does.

- `X`: a dictionary of blocks, keyed by their name; every block has the same
  number of samples.
- `Y`: the response block; `indY` gives the index or the name of the block of
  `X` that holds the response.
- `ncomp`: the number of components of every block, or a dictionary with one
  value per block.
- `design`: the design of the model; every block is connected by default.
- `mode`: `"regression"`, `"canonical"`, `"classic"` or `"invariant"`.
- `initialisation`: the loadings that start the iteration, one entry per
  component and per block. It is a Python addition; see
  [Intentional differences](#intentional-differences).

### `block_spls`

```python
block_spls(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    keepX=None,
    keepY=None,
    design=None,
    mode="regression",
    scale=True,
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    all_outputs=True,
    verbose_call=False,
    initialisation=None,
)
```

Fits a block sparse PLS model, as `mixOmics::block.spls` does. `keep_x` is a
dictionary with the number of variables of every block and every component,
and `keep_y` the number of variables of the response block.

### `block_plsda`

```python
block_plsda(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    design=None,
    scale=True,
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    all_outputs=True,
    verbose_call=False,
    initialisation=None,
)
```

Fits a block PLS-DA model, as `mixOmics::block.plsda` does. The outcome is
replaced by its indicator matrix, as in R.

### `block_splsda`

```python
block_splsda(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    keepX=None,
    design=None,
    scale=True,
    tol=1e-6,
    max_iter=100,
    near_zero_var=False,
    all_outputs=True,
    verbose_call=False,
    initialisation=None,
)
```

Fits a block sparse PLS-DA model, as `mixOmics::block.splsda` does.

### The result

`BlockResult` exposes the slots of the R objects:

| Attribute | Description |
| --- | --- |
| `X` | The blocks of the model. |
| `variates` | The variates of every block. |
| `loadings` | The loadings of every block. |
| `loadings_star` | The star loadings, when `all_outputs` is true. |
| `weights` | The correlation of every block with the response. |
| `ave` | The average explained variance of the blocks. |
| `prop_expl_var` | The proportion of variance explained by every component. |
| `ind_y`, `response_name` | The index and the name of the response block. |
| `ncomp` | The number of components of every block. |
| `mode`, `design`, `scheme`, `init`, `tol`, `max_iter` | The arguments of the fit. |
| `iter_` | The number of iterations of every component. |
| `keep_x`, `keep_y` | The number of variables of the sparse models. |
| `classes`, `ind_mat` | The classes and their indicator matrix. |
| `scaled` | The centred and scaled blocks that were used for the fit. |

### `predict`

```python
result.predict(newdata, dist=("all",))
```

Predicts the response of new samples, as `mixOmics::predict` does for the
block models.

- `newdata` is a dictionary of blocks; a block can be missing (it is then
  filled with zeros and a warning is raised) or given in another order.

The result holds the prediction of every block (`predict`), the average of
the blocks (`AveragedPredict`), the weighted vote of the blocks
(`WeightedPredict`), the variates of the new samples (`variates`) and, for
a discriminant model, the class of every sample and every distance
(`class`), the majority vote (`MajorityVote`) and the weighted vote.

A block that is missing is replaced by zeros that are neither centred nor
scaled, as in mixOmics: its prediction is the centre of the response. The
prediction of the blocks that are given is returned, and the classes and the
votes use the blocks that are given, while the averaged and the weighted
predictions use every block.


### `select_var`

```python
result.select_var(comp=1, block=None)
```

Returns the variables of every block whose loading is not zero on the
component, ordered by decreasing absolute value.

### `perf_block`

```python
perf_block(
    result,
    validation="Mfold",
    folds=10,
    nrepeat=1,
    dist=("all",),
    seed=None,
    folds_list=None,
    n_jobs=1,
    initialisations=None,
    signif_threshold=0.01,
)
```

Assesses the cross-validated performance of a block model, as
`mixOmics::perf.diablo` does.

- `validation`: `"Mfold"` or `"loo"`; the leave-one-out scheme is not
  repeated.
- `folds`: the number of folds; the samples are stratified by class.
- `dist`: the distances of the prediction, `"max.dist"`,
  `"centroids.dist"` and `"mahalanobis.dist"`.
- `folds_list`: the explicit folds of every repetition, as a list of index
  arrays with 0-based indices. It makes the comparison against R exact; the
  number of repetitions is the number of partitions that it holds.
- `initialisations`: the initialisation of the loadings of every component,
  repetition and fold, as the ones that mixOmics uses.
- `signif_threshold`: the significance level of the one-sided t-test that
  selects the number of components.

The result is a `BlockPerfResult` with the error rate of every block, the
error rate of every class, the error rate of the averaged and of the weighted
prediction, the error rate of the majority and of the weighted vote, the
weights of every fold, the stability of the variables of every block and the
convergence criterion of every fold.

| Attribute | Description |
| --- | --- |
| `error_rate` | The error rate of every block, one data frame per block with the components as rows and the distances as columns. |
| `error_rate_sd` | The deviation of the error rate of every repetition. |
| `error_rate_per_class` | The error rate of every class, one data frame per block and distance with the classes as rows and the components as columns. |
| `error_rate_per_class_sd` | The deviation of the error rate of every class. |
| `error_rate_all` | The error rate of every repetition, one array per block and distance with the repetitions as rows and the components as columns. |
| `error_rate_class_all` | The error rate of every class of every repetition. |
| `classes` | The predicted class of every sample, one list per block, distance and component, in the order of the folds; the first repetition is reported. |
| `averaged_predict_error_rate` | The error rate of the averaged prediction, with one row per class, the overall error rate and the balanced error rate. |
| `averaged_predict_error_rate_sd` | The deviation of the error rate of the averaged prediction. |
| `weighted_predict_error_rate` | The error rate of the weighted prediction. |
| `weighted_predict_error_rate_sd` | The deviation of the error rate of the weighted prediction. |
| `majority_vote_error_rate` | The error rate of the majority vote, one data frame per distance. |
| `majority_vote_error_rate_sd` | The deviation of the error rate of the majority vote. |
| `weighted_vote_error_rate` | The error rate of the weighted vote, one data frame per distance. |
| `weighted_vote_error_rate_sd` | The deviation of the error rate of the weighted vote. |
| `weights` | The weights of the blocks of every fold, with the name of the block, the fold and the repetition. |
| `features` | The variables that are selected in every fold, one list per block and component. |
| `choice_ncomp` | The number of components that is selected, one data frame per prediction framework; the frames are empty when the cross-validation has less than three repetitions. |
| `crit` | The convergence criterion of every fold. |

The method `result.perf(...)` builds the same assessment with the model.

### `tune_block_plsda` and `tune_block_splsda`

```python
tune_block_plsda(
    X,
    Y=None,
    indY=None,
    ncomp=2,
    test_keepX=None,
    already_tested_X=None,
    design=None,
    scale=True,
    validation="Mfold",
    folds=10,
    nrepeat=1,
    dist=("max.dist",),
    measure="BER",
    weighted=True,
    seed=None,
    folds_list=None,
    n_jobs=1,
    initialisations=None,
    signif_threshold=0.01,
)
```

Selects the number of variables of every block of a block model, as
`mixOmics::tune.block.plsda` and `mixOmics::tune.block.splsda` do.

- `test_keepX`: the candidates of the number of variables of every block; the
  combinations follow the `expand.grid` of R and the candidates of every block
  are sorted, as the internal routine of mixOmics does.
- `already_tested_X`: the number of variables that is already selected in every block.
- `measure`: `"overall"` or `"BER"`.
- `weighted`: whether the weighted vote is used instead of the majority vote.
- `folds_list`: the explicit folds of every component and repetition, as a
  list of index arrays with 0-based indices; the number of repetitions is the
  number of partitions that it holds.
- `initialisations`: the initialisation of the loadings of every component,
  repetition and fold, as the ones that mixOmics uses; the first level is the
  component that is tuned.
- `signif_threshold`: the significance level of the one-sided t-test that
  selects the number of components.

The components are tuned one after the other, and the result is a
`BlockTuneResult` with the error rate of every candidate, the deviation of
the error rate, the error rate of every class of the selected candidate, the
number of variables that is selected in every block and the number of
components that is selected.

| Attribute | Description |
| --- | --- |
| `error_rate` | The mean error rate of every candidate and component, with the candidates as rows. |
| `error_rate_sd` | The deviation of the error rate of every candidate and component. |
| `error_rate_all` | The error rate of every candidate, component and repetition. |
| `error_rate_class` | The error rate of every class of the selected candidate, one data frame per component with the classes as rows and the repetitions as columns. |
| `error_rate_class_mean` | The mean error rate of every class of the selected candidate. |
| `choice_keep_x` | The number of variables that is selected in every block, one value per component. |
| `choice_ncomp` | The number of components that is selected and the error rate of the selected candidate; the number of components needs more than two repetitions. |
| `measure` | The measure of the selection, `"overall"` or `"BER"`. |


---

## Algorithm and R compatibility

- **The engine.** The models are fitted with `internal_mint_block`, the engine
  that the MINT models share: the blocks are centred and scaled per study, the
  components are computed with the SGCCA iteration of mixOmics and they are
  deflated according to the mode of the model.
- **The iteration.** The loadings of every block are the sum of the
  contributions of the design, they are soft thresholded when the model is
  sparse, they are normalised and the variates are recomputed. The iteration
  stops when the loadings change by less than `tol`.
- **The deflations.** The canonical mode deflates every block with its own
  variate; the classic mode deflates the response with the average of the
  variates of the other blocks; the regression mode deflates every block with
  the average of the residuals of the other blocks; the invariant mode does
  not deflate.
- **The outputs.** The average explained variance of the blocks is the mean of
  the squared correlations between the block and its variates, the outer value
  is weighted by the number of variables, and the explained variance of every
  block uses the same formula as the one of `pca()`.

### The design

The design of the model is the matrix that says which blocks are connected.
It is built as in R:

- without a design, every block is connected to every other one;
- a number between zero and one is the value of the off-diagonal entries, and
  the row and the column of the response are set to one;
- `"full"` and `"null"` are the values one and zero of the off-diagonal;
- a matrix is used as it is.

### Equivalence matrix

| Function | Output | R reference | Status | Evidence |
|---|---|---|---|---|
| `block_pls` | `variates`, `loadings` | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_pls` | `loadings.star` | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_pls` | `AVE` | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_pls` | `weights` | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_pls` | `prop_expl_var` | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_spls` | every output | `block.spls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_plsda` | every output | `block.plsda()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_splsda` | every output | `block.splsda()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_pls` | `variates`, `loadings` | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_pls` | `variates`, `loadings` (mode `canonical`) | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_pls` | `variates`, `loadings` (mode `invariant`) | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_pls` | `variates`, `loadings` (mode `classic`) | `block.pls()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_splsda` | every output | `block.splsda()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `block_splsda` (breast.TCGA) | every output | `block.splsda()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `predict` | `predict`, `AveragedPredict`, `WeightedPredict` | `predict()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `predict` | `class`, `MajorityVote`, `WeightedVote` | `predict()` | Exact | Fixture and live R tests |
| `predict` | every output with a block that is missing | `predict()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `predict` | every output with the blocks in another order | `predict()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `weights` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `features` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `error.rate` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `error.rate.per.class` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `MajorityVote.error.rate` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `WeightedVote.error.rate` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `AveragedPredict.error.rate` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `WeightedPredict.error.rate` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `class` | `perf.diablo()` | Exact | Fixture and live R tests |
| `perf_block` | `error.rate.sd`, `error.rate.per.class.sd` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `MajorityVote.error.rate.sd`, `WeightedVote.error.rate.sd` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `AveragedPredict.error.rate.sd`, `WeightedPredict.error.rate.sd` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `perf_block` | `choice.ncomp` | `perf.diablo()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `tune_block_plsda` | `error.rate`, `error.rate.sd` | `tune.block.plsda()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `tune_block_plsda` | `error.rate.all` | `tune.block.plsda()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `tune_block_plsda` | `error.rate.class` | `tune.block.plsda()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `tune_block_plsda` | `choice.keepX` | `tune.block.plsda()` | Exact | Fixture and live R tests |
| `tune_block_plsda` | `choice.ncomp` | `tune.block.plsda()` | Exact at `atol=1e-6` | Fixture and live R tests |
| `tune_block_splsda` | every output | `tune.block.splsda()` | Exact at `atol=1e-6` | Fixture and live R tests |


### Intentional differences

- **The initialisation of the loadings.** mixOmics initialises the loadings of
  every block with `initsvd`, which uses an approximate singular value
  decomposition whose sign is randomised. The iteration is not convex, so the
  sign of the initialisation decides which solution is found: the same model
  fitted twice with mixOmics can return two different solutions. The Python
  implementation uses the exact singular value decomposition, so the
  comparison with R needs the initialisation that R used; the `initialisation`
  argument receives it, and the generator of the fixtures captures it with a
  trace. The script
  [`analyse_block_initialisation.py`](analyse_block_initialisation.py) shows
  the cause: the difference of the variates is `1.7e+01` without the
  initialisation of R and `7.1e-15` with it.
- **The tolerance of the comparison.** The algorithm stops when the loadings
  change by less than `1e-6`, and the arithmetic of the two libraries differs
  in the last bits, so the components can differ in the last digits of the
  convergence; the comparison uses `atol=1e-6` and `rtol=0`, and the measured
  differences are smaller than `1e-14`.
- **The number of iterations.** The number of iterations of every component
  can differ by a few units, for the same reason; the comparison allows a
  difference of five iterations.
- **The names of the arguments.** The arguments of R that contain a dot use an
  underscore in Python: `keepX` is `keep_x` and `keepY` is `keep_y`.
- **The scheme and the initialisation.** The block models of mixOmics always
  use the scheme `"horst"` and the initialisation `"svd.single"`; the Python
  models do the same.
- **The names of the distances.** The internal routine of mixOmics computes the
  distances in the canonical order (`"max.dist"`, `"centroids.dist"`,
  `"mahalanobis.dist"`) and names them with the order of the argument of
  `perf.diablo`. The names of a non canonical order therefore do not match the
  distances they name: with `dist = c("mahalanobis.dist", "max.dist")`, the
  column named `"mahalanobis.dist"` holds the error rate of `"max.dist"`. The
  Python implementation reproduces this behaviour, because the parity with
  mixOmics is the goal of the port.
- **The modes of the algorithm need the response to be a block.** mixOmics does
  not extend the number of components when the response is given apart from the
  blocks, and the modes `"invariant"` and `"classic"` of `block.pls()` fail
  with the message `'names' attribute [3] must be the same length as the
  vector [2]`. The comparison of the modes therefore uses a response that is a
  block of the data, with `indY`; the Python implementation accepts the
  response apart for every mode.

---

## Missing values

The missing values of a block are set to zero for the fit, as the internal
routines of mixOmics do. The reference of the `nutrimouse` fixtures includes a
block with missing values.

---

## Verification

The reference values come from mixOmics 6.39.0 (commit
`b46a71a431d95435da6578ea4652b5e7dec69132`) with R 4.6.1. The tolerance is
`atol=1e-6` and `rtol=0`, as explained above.

```bash
pytest tests/comparison/block_vs_r_fixture_test.py -q
pytest tests/comparison/block_vs_r_test.py -q -m r_oracle
pytest tests/comparison/block_perf_tune_vs_r_fixture_test.py -q
pytest tests/comparison/block_perf_repeat_vs_r_fixture_test.py -q
pytest tests/comparison/block_perf_tune_vs_r_test.py -q -m r_oracle
```

The fixtures are produced by
`tests/comparison/r_reference/generate_block_fixtures.R`, one file per
dataset, and the folds and the initialisation are captured with traces. The
fixtures of the assessment are produced by
`tests/comparison/r_reference/generate_block_perf_tune_fixtures.R`, one file
per dataset for the assessment with explicit folds and one file per dataset
for the repeated assessment.

### Maximum difference per dataset, model and output

The executed notebook
[`block_r_vs_python.ipynb`](../tests/comparison/block_r_vs_python.ipynb)
reports the maximum absolute difference of every dataset, model and output:

| Dataset | Model | Output | Maximum difference |
| --- | --- | --- | --- |
| `nutrimouse` | `block_pls` | `variates_gene` | 7.1e-15 |
| `nutrimouse` | `block_pls` | `loadings_gene` | 1.9e-16 |
| `nutrimouse` | `block_pls` | `weights` | 2.2e-16 |
| `nutrimouse` | `block_pls` | `ave_outer` | 5.6e-17 |
| `nutrimouse` | `block_spls` | `variates_gene` | 2.3e-15 |
| `nutrimouse` | `block_plsda` | `variates_gene` | 6.7e-15 |
| `nutrimouse` | `block_splsda` | `variates_gene` | 7.8e-15 |
| `nutrimouse` | `block_pls` (design `0`) | `variates_gene` | 6.2e-15 |
| `nutrimouse` | `block_pls` (missing values) | `variates_gene` | 8.0e-15 |
| `nutrimouse` | `block_pls` (mode `canonical`) | `variates_gene` | 7.1e-15 |
| `nutrimouse` | `block_pls` (mode `invariant`) | `variates_gene` | 7.1e-15 |
| `nutrimouse` | `block_pls` (mode `classic`) | `variates_gene` | 7.1e-15 |
| `linnerud` | `block_pls` | `variates_exercise` | 1.6e-15 |
| `linnerud` | `block_spls` | `variates_exercise` | 4.4e-16 |
| `breast.TCGA` | `block_splsda` | `variates_mrna` | 1.2e-14 |
| `breast.TCGA` | `block_splsda` | `loadings_mrna` | 4.8e-15 |
| `breast.TCGA` | `block_splsda` | `variates_mirna` | 3.2e-14 |
| `breast.TCGA` | `block_splsda` | `variates_protein` | 4.9e-15 |
| `breast.TCGA` | `block_splsda` | `weights` | 4.4e-16 |

The predictions of the blocks agree up to `3.9e-15`, with every block, with a
block that is missing and with the blocks in another order.

### The performance assessment and the model selection

The Python implementation of `perf.diablo` and of `tune.block.plsda` follows
the structure of R: the folds are stratified by class, every fold fits a block
PLS-DA model on the training rows, and the error rates of the predictions and
of the votes are computed.

The error rates follow the formula of `perf.diablo()`:

- the error rate of a block is the number of misclassified samples divided by
  the number of samples;
- the error rate of a class is the number of misclassified samples of the
  class divided by the number of samples of the class;
- a sample without a consensus of the blocks, and a prediction that is not one
  of the classes of the outcome, count as errors.

### How the folds and the initialisations are captured

mixOmics initialises the loadings of every model with
`initialisation_by_svd`, which uses an approximate singular value
decomposition whose sign is randomised. The reference of the cross-validation
therefore needs the initialisation of every fit.

The generator
`tests/comparison/r_reference/generate_block_perf_tune_fixtures.R` captures
them with a trace of `initialisation_by_svd`:

```r
trace(
  "initialisation_by_svd",
  where = asNamespace("mixOmics"),
  exit = quote({
    capture_env$init[[length(capture_env$init) + 1]] <- lapply(
      loadings.A, function(values) as.numeric(values)
    )
  }),
  print = FALSE
)
```

The folds are given explicitly to `perf.diablo()`, which accepts a list of
folds, and they are stored with 0-based indices, the convention of
`pythomics`. The `initialisation` argument of `perf_block` and of
`tune_block_plsda` receives the captured initialisations: one entry per
component, fold and repetition.

### How the repetitions are captured

`perf.diablo()` draws the folds itself when it receives a number of folds, and
the folds of every repetition are captured with a trace of the internal
routine that stratifies the samples, `stratified.subsampling`:

```r
trace(
  "stratified.subsampling",
  where = NSPACE,
  exit = quote({
    capture_env$folds[[length(capture_env$folds) + 1]] <- lapply(
      returnValue()$SAMPLE,
      function(fold) as.integer(fold) - 1L
    )
  }),
  print = FALSE
)
```

The explicit folds of `pythomics` hold one partition per repetition, so the
repetition of the cross-validation is compared with mixOmics exactly: the
`folds_list` argument receives the folds of every repetition and the number of
repetitions is the number of partitions that it holds. The initialisations are
captured in the order of the fits of mixOmics, that is the repetitions, the
folds of every repetition and the components of every fold.

### How the folds of the selection are captured

`tune.block.plsda()` draws the folds of every repetition again for every
component that it tunes, and it does not accept explicit folds. The folds are
captured with the same trace of `stratified.subsampling`, and the explicit
folds of `pythomics` hold one partition per component and repetition:

```python
tune_block_plsda(
    blocks,
    Y=classes,
    ncomp=2,
    test_keepX={"gene": [5, 10], "lipid": [3, 5]},
    folds_list=[[folds_of_the_first_component], [folds_of_the_second_component]],
    initialisations=initialisations,
)
```

The initialisation of the model of a fold is computed once per component by
mixOmics and shared by every candidate of the component; the captured
initialisations are therefore regrouped by component, repetition and fold.

### The error rates of the assessment

The script `tests/comparison/analyse_block_cv.py` (with its counterpart
`tests/comparison/r_reference/analyse_block_cv.R`) compares one fold of the
cross-validation with mixOmics, step by step:

- the variates, the loadings and the weights of the model of the fold agree
  with mixOmics up to `2.4e-15`;
- the predicted classes of the three distances agree exactly;
- the error rates of the blocks, of the classes, of the votes and of the
  predictions agree exactly.

The error rates of `perf.diablo()` are consistent with the predicted classes
that it returns: the formula

```r
1 - sum(diag(table(factor(z, levels = levels(Y)), Y[unlist(folds)]))) / length(Y)
```

recomputed from `result$class` gives the values of `result$error.rate` and of
`result$error.rate.per.class`. The internal routine of mixOmics regroups the
predicted classes of the folds twice, and both regroupings are correct: the
first one builds the list `[block][fold][distance]` and the second one
transposes the folds and the distances, so the result is
`[block][distance][fold]`. The rows of the merged matrix are the samples in
the order of `unlist(folds)`, which is the order of the truth that the error
rates use.

The differences that the previous version of the port had were therefore in
the Python implementation, and not in mixOmics:

- the error rate of a class divided the number of misclassified samples by
  the average size of the classes instead of the size of the class;
- the votes, the averaged prediction and the weighted prediction were
  compared with the truth of the folds, while mixOmics puts the samples of
  the folds back in their place before it computes the error rates;
- a sample without a consensus of the blocks was not counted as an error;
- the names of the blocks were lost in the weights of the folds, which made
  the comparison of the two datasets of `breast.TCGA` fail.

The unit tests of `tests/block_perf_test.py` and `tests/block_tune_test.py`
check the parts that do not depend on R: the error rate of a prediction, of a
vote and of a class, the number of the variables that are selected, the
reproducibility with a seed and the validation of the arguments.

### Maximum difference of the assessment

The assessment of the blocks of `nutrimouse` and of `breast.TCGA` is compared
with the one of mixOmics, with the same folds and the same initialisations. The
executed notebook
[`block_perf_tune_r_vs_python.ipynb`](../tests/comparison/block_perf_tune_r_vs_python.ipynb)
reports the maximum absolute difference of every dataset and of every output:

| Dataset | Output | Maximum difference |
| --- | --- | --- |
| `nutrimouse` | `weights` of the folds | 4.4e-16 |
| `nutrimouse` | `error.rate` of the blocks | 5.6e-17 |
| `nutrimouse` | `error.rate.per.class` | 0 (exact) |
| `nutrimouse` | `MajorityVote.error.rate` | 0 (exact) |
| `nutrimouse` | `WeightedVote.error.rate` | 0 (exact) |
| `nutrimouse` | `AveragedPredict.error.rate` | 0 (exact) |
| `nutrimouse` | `WeightedPredict.error.rate` | 0 (exact) |
| `nutrimouse` | `class` (the predicted classes) | 0 (exact) |
| `breast.TCGA` | `weights` of the folds | 1.7e-15 |
| `breast.TCGA` | `error.rate` of the blocks | 5.6e-17 |
| `breast.TCGA` | `error.rate.per.class` | 5.6e-17 |
| `breast.TCGA` | `MajorityVote.error.rate` | 2.8e-17 |
| `breast.TCGA` | `WeightedVote.error.rate` | 2.8e-17 |
| `breast.TCGA` | `AveragedPredict.error.rate` | 0 (exact) |
| `breast.TCGA` | `WeightedPredict.error.rate` | 0 (exact) |
| `breast.TCGA` | `class` (the predicted classes) | 0 (exact) |

The stability of the variables of the blocks is exact as well: the same
variables are selected in the same folds.

### Maximum difference of the repeated assessment

The assessment with several repetitions is compared with the one of mixOmics
as well, with the folds that mixOmics draws and with the same initialisations.
The reference uses five folds and three repetitions:

| Dataset | Output | Maximum difference |
| --- | --- | --- |
| `nutrimouse` | `error.rate` of the blocks | 5.6e-17 |
| `nutrimouse` | `error.rate.sd` of the blocks | 3.5e-17 |
| `nutrimouse` | `error.rate.per.class` | 0 (exact) |
| `nutrimouse` | `error.rate.per.class.sd` | 5.6e-17 |
| `nutrimouse` | `MajorityVote.error.rate` | 1.1e-16 |
| `nutrimouse` | `WeightedVote.error.rate` | 5.6e-17 |
| `nutrimouse` | `AveragedPredict.error.rate` | 0 (exact) |
| `nutrimouse` | `WeightedPredict.error.rate` | 5.6e-17 |
| `nutrimouse` | `choice.ncomp` | 0 (exact) |
| `breast.TCGA` | `error.rate` of the blocks | 4.2e-17 |
| `breast.TCGA` | `error.rate.sd` of the blocks | 4.9e-17 |
| `breast.TCGA` | `error.rate.per.class` | 1.1e-16 |
| `breast.TCGA` | `error.rate.per.class.sd` | 5.6e-17 |
| `breast.TCGA` | `MajorityVote.error.rate` | 5.6e-17 |
| `breast.TCGA` | `WeightedVote.error.rate` | 2.8e-17 |
| `breast.TCGA` | `AveragedPredict.error.rate` | 0 (exact) |
| `breast.TCGA` | `WeightedPredict.error.rate` | 5.6e-17 |
| `breast.TCGA` | `choice.ncomp` | 0 (exact) |

The deviation of the error rates of the votes and of the predictions agrees up
to `5.6e-17`.

### Maximum difference of the selection of the number of variables

The selection of the number of variables is compared with the one of
mixOmics as well, with the folds that mixOmics draws and with the same
initialisations. The reference uses five folds, three repetitions and the four
combinations of the measures (`"overall"` and `"BER"`) and of the votes (the
weighted vote and the majority vote):

| Dataset | Output | Maximum difference |
| --- | --- | --- |
| `nutrimouse` | `error.rate` of the candidates | 1.1e-16 |
| `nutrimouse` | `error.rate.sd` of the candidates | 1.4e-17 |
| `nutrimouse` | `error.rate.all` | 0 (exact) |
| `nutrimouse` | `error.rate.class` | 0 (exact) |
| `nutrimouse` | `choice.keepX` | Exact |
| `nutrimouse` | `choice.ncomp` | 0 (exact) |
| `breast.TCGA` | `error.rate` of the candidates | 5.6e-17 |
| `breast.TCGA` | `error.rate.sd` of the candidates | 1.7e-18 |
| `breast.TCGA` | `error.rate.all` | 0 (exact) |
| `breast.TCGA` | `error.rate.class` | 0 (exact) |
| `breast.TCGA` | `choice.keepX` | Exact |
| `breast.TCGA` | `choice.ncomp` | 0 (exact) |

The blocks of `breast.TCGA` are reduced to their first sixty variables and
the number of variables that is tested is scaled accordingly: the models of
the folds of mixOmics are not well conditioned with the number of variables
of the example of DIABLO, and the prediction of the folds fails with a
singular matrix.

### The differences that the previous version of the port had

The error rate of a candidate is computed over all the samples, as
`MCVfold.block.splsda()` does, and not as the mean of the error rates of the
folds; the predictions of the folds are put back in their place before the
error rate is computed.

The candidates of every block are sorted before the grid is built, as the
internal routine of mixOmics does with `lapply(c(test.keepX, Y = test.keepY),
sort)`, and the grid follows the `expand.grid` of R, where the first block
varies the fastest. The candidates of the example of DIABLO are not sorted in
the argument, and the order of the candidates decides which one is selected
when several of them have the same error rate.

The samples without a consensus of the blocks are missing values and not the
string `"None"`: the error rate of every class counts them as errors, as the
table of R does.

The number of components that is selected follows the one-sided t-test of
mixOmics, `t.test.process`, and it needs more than two repetitions and more
than one component; the test is shared with the assessment of the PLS family.

### Sign differences

The sign of the components of the block models is arbitrary: it follows the
sign of the initialisation, which is randomised in mixOmics. The comparison
aligns the sign of every column before it compares the values, and the
aligned values agree up to `1e-14`. The error rates do not depend on the
sign: the comparison of the assessment does not need any alignment.

---

## Limitations and out of scope

The following features of mixOmics are not implemented yet:

- the multi-model exploration of the sparse models, that is, the combinations
  of several values of `keepX` for one block;
- `wrapper.rgcca` and `wrapper.sgcca`, which share the engine of the block
  models but have their own arguments; they are out of scope.

The plots of the block models are implemented and verified against mixOmics;
see [docs/plots.md](plots.md).



---

## Common errors

| Error | Typical cause | Fix |
| --- | --- | --- |
| `Either 'Y' or 'indY' is needed` | The model has no response. | Give `Y` or the index of the response block. |
| `'X' must be a named list of blocks` | The blocks are not a dictionary. | Give a dictionary keyed by the name of every block. |
| `Each block of 'X' must have the same number of rows` | The blocks have a different number of samples. | Use the same samples. |
| `use smaller 'ncomp'` | The number of components is larger than the data. | Reduce `ncomp`. |
| `'design' must be a matrix, or one of c('full', 'null'), or a numeric between 0 and 1.` | The design is not valid. | Use a number between zero and one, a matrix or `"full"`. |
| `'Y' should be a factor with more than one level` | The outcome has a single class. | Use an outcome with more than one class. |
| `'perf_block' requires a discriminant model, as 'perf.diablo' does.` | The model is a regression model. | Use `block_plsda` or `block_splsda`. |

---

## References

1. mixOmics R package: `block.pls()`, `block.spls()`, `block.plsda()`,
   `block.splsda()`, `predict()` for the block models and `print()`.
2. mixOmics source: `R/block.pls.R`, `R/block.spls.R`, `R/block.plsda.R`,
   `R/block.splsda.R`, `R/internal_mint.block.R`,
   `R/internal_mint.block_helpers.R` and `R/sparse.mint.block_iteration.R`.
3. mixOmics source: `R/perf.diablo.R`, `R/internal_predict.DA.R` and
   `R/predict.R` for the assessment and for the prediction of the blocks.
4. The scripts of the comparison: `tests/comparison/analyse_block_cv.py`,
   `tests/comparison/analyse_block_cv.R`,
   `tests/comparison/block_perf_tune_r_vs_python.py` and
   `tests/comparison/block_perf_tune_r_vs_python.ipynb`.
5. A. Singh et al., *DIABLO: an integrative approach for identifying
   key molecular drivers from multi-omics assays*, Bioinformatics (2019).
