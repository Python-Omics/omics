# `pythomics.visualizations` plots

The `pythomics.visualizations` package implements the sample, variable and
loading plots of [mixOmics](https://mixomics.org/) with a single API that
works for every model of the library:

| R (mixOmics) | Python (`pythomics`) |
| --- | --- |
| `plotIndiv(object, ...)` | `plot_indiv(model, ...)` |
| `plotVar(object, ...)` | `plot_var(model, ...)` |
| `plotLoadings(object, ...)` | `plot_loadings(model, ...)` |
| `selectVar(object, comp)` | `model.select_var(comp)` / `model.selectVar(comp)` |
| `color.mixo(n)` | `pythomics.visualizations.mixo_colors(n)` |
| `ellipse::ellipse(...)` | `pythomics.visualizations.ellipse_coordinates(...)` |
| `plotIndiv.rcc`, `plotVar.rcc`, `plotLoadings.rcc` | `RCCResult.plot_indiv()`, `RCCResult.plot_var()`, `RCCResult.plot_loadings()` |
| `plotIndiv.pls`, `plotVar.pls`, `plotLoadings.pls` | `PLSResult.plot_indiv()`, `PLSResult.plot_var()`, `PLSResult.plot_loadings()` |
| `plot(pca_result)` | `PCAResult.plot_indiv()`, `PCAResult.plot_var()`, `PCAResult.plot_loadings()` |

Every function returns a `PlotResult` with the `fig`, the `ax` and the `data`
that were drawn, so the figures can be verified instead of only looked at.

---

## Contents

- [Installation and import](#installation-and-import)
- [Quick start](#quick-start)
- [API reference](#api-reference)
  - [`plot_indiv`](#plot_indiv)
  - [`plot_var`](#plot_var)
  - [`plot_loadings`](#plot_loadings)
  - [`PlotResult`](#plotresult)
  - [`select_var`](#select_var)
- [Model support](#model-support)
- [Algorithm and R compatibility](#algorithm-and-r-compatibility)
- [Equivalence matrix](#equivalence-matrix)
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
from pythomics.visualizations import (
    PlotResult,
    ellipse_coordinates,
    mixo_colors,
    plot_indiv,
    plot_loadings,
    plot_var,
)
```

The plots need `matplotlib`; the `viz` extra installs it together with
`seaborn`.

---

## Quick start

```python
from pythomics.datasets import load_linnerud
from pythomics.models import pls
from pythomics.visualizations import plot_indiv, plot_loadings, plot_var

dataset = load_linnerud()
model = pls(dataset.exercise, dataset.physiological, ncomp=2)

# Samples of the two blocks, with a confidence ellipse per group.
groups = ["athlete" if index % 2 == 0 else "sedentary" for index in range(len(dataset.exercise))]
outcome = plot_indiv(model, group=groups, comp=(1, 2), ellipse=True, centroid=True)
outcome.fig.savefig("indiv.png")

# Correlation circle of the predictors.
circles = plot_var(model, comp=(1, 2))
print(circles.data["correlations"]["X"].round(3))

# Loadings of the predictors.
loadings = plot_loadings(model, comp=(1, 2))
print(loadings.data["loadings"].round(3))

# Variables selected on the first component.
print(model.select_var(comp=1)["X"]["name"])
```

The discriminant models use their classes as the groups of the sample plot:

```python
from pythomics.datasets import load_nutrimouse
from pythomics.models import plsda

diet = load_nutrimouse()
da = plsda(diet.lipid, diet.diet, ncomp=2)

outcome = plot_indiv(da, comp=(1, 2))
print(outcome.data["levels"])          # the classes of the outcome

loadings = plot_loadings(da, comp=(1, 2), contrib="max", method="mean")
print(loadings.data["contributions"].round(3))
```

The datasets of `pythomics.datasets` keep the order of the levels of R:

```python
from pythomics.datasets import load_srbct

print(load_srbct().label.cat.categories)   # ['EWS', 'BL', 'NB', 'RMS']
```

When the outcome is built by hand, pass a `pandas.Categorical` to keep the
order of the levels of the R factor, because mixOmics sorts the classes
alphabetically when the outcome is a plain character vector.

```python
import pandas as pd

labels = pd.Categorical(["RMS", "EWS", "BL"], categories=["EWS", "BL", "RMS"])
da = plsda(diet.lipid, labels, ncomp=2)
```

---

## API reference

### `plot_indiv`

```python
plot_indiv(
    model,
    group=None,
    comp=(1, 2),
    rep_space="multi",
    ind_names=False,
    ellipse=False,
    ellipse_level=0.95,
    star=False,
    centroid=False,
    background_predict=None,
    legend=True,
    title=None,
    x_label=None,
    y_label=None,
    colors=None,
    ax=None,
    figsize=(8.0, 6.0),
    scatter_kws=None,
)
```

Draws the samples of a model, as `mixOmics::plotIndiv` does.

- `group`: the group of every sample. The classes of a discriminant model are
  used when it is not given; a model without classes puts every sample in the
  single `"No group"` level, as mixOmics does.
- `rep_space`: `"multi"` draws one panel per block, `"X-variate"` and
  `"Y-variate"` draw the variates of one block and `"XY-variate"` draws the
  average of the variates of the two blocks on a single panel. The panels are
  named `"X"`, `"Y"` and `"XY-variate"`.
- `ellipse`: draws the confidence ellipse of every group with the formula of
  R `coord.ellipse`. The groups with fewer than two samples are skipped, and a
  degenerate covariance gives the collapsed ellipse of R.
- `ellipse_level`: the confidence level of the ellipses, `0.95` by default.
- `centroid` and `star`: draw the centroid of every group, and join the
  samples to it.
- `background_predict`: the class predicted for every sample, drawn as the
  squares of the background.
- `colors`: the colours of the groups. The palette of mixOmics is used by
  default.

The data of the plot are the keys `"coordinates"` (one data frame per panel
with the columns `x` and `y`), `"group"`, `"levels"`, `"colors"`,
`"ellipse"`, `"centroid"` and `"background"`.

### `plot_var`

```python
plot_var(
    model,
    comp=(1, 2),
    cutoff=0.0,
    rad_in=0.5,
    var_names=True,
    blocks=None,
    colors=None,
    ax=None,
    figsize=(8.0, 6.0),
)
```

Draws the correlation circles of the variables, as `mixOmics::plotVar` does.

- `comp`: the components drawn on the x and the y axis. Only these two
  components are computed and returned.
- `cutoff`: the variables whose correlations are below this value in absolute
  value are not drawn; a variable is kept when **one** of its two correlations
  is above the cutoff, as in R.
- `rad_in`: the radius of the inner circle, `0.5` by default.
- `blocks`: the blocks drawn. Every block of the model is drawn by default,
  except for a discriminant model, whose outcome is a factor: only the `X`
  block is drawn, as in R.
- `colors`: the colours of the blocks.

The data of the plot are the key `"correlations"`, one data frame per block
with the columns `comp{i}` and `comp{j}` of the drawn components, and the key
`"colors"`. The key `"selected"` gives the variables that were drawn.

### `plot_loadings`

```python
plot_loadings(
    model,
    comp=(1, 2),
    ndisplay=None,
    contrib="max",
    method="mean",
    block=None,
    size_name=1.0,
    title=None,
    colors=None,
    ax=None,
    figsize=(8.0, 6.0),
)
```

Draws the loadings of the variables selected on the first drawn component, as
`mixOmics::plotLoadings` does.

- `block`: the block drawn, the `"X"` block by default.
- `ndisplay`: the number of variables drawn.
- `contrib`: `"max"` colours a variable with the class that contributes the
  most to it, `"min"` with the class that contributes the least.
- `method`: `"mean"` or `"median"`, the statistic that summarises the
  loadings of a class.
- `size_name`: the scale of the size of the points.

The data of the plot are the keys `"loadings"` (the loadings of the displayed
variables), `"variables"`, `"contributions"` (one column per class),
`"groups"` (the class of every variable) and `"contribution_colors"`.

### `PlotResult`

```python
@dataclass
class PlotResult:
    fig: object = None
    ax: object = None
    data: dict = field(default_factory=dict)
```

The object can be unpacked as `fig, ax = plot_indiv(model)`, and
`result.coordinates` and `result.contributions` are shortcuts of the data.

### `select_var`

The variable selection of the models follows the shapes of R:

```python
model.select_var(comp=1)      # PLS, sPLS, PLS-DA, sPLS-DA, PCA, RCC
model.selectVar(comp=1)       # the R spelling
```

- A PLS, sPLS, RCC or canonical model returns one entry per block
  (`{"X": {...}, "Y": {...}, "comp": 1}`), each with the keys `"name"` and
  `"value"`.
- A discriminant model and a PCA return a single selection
  (`{"name": [...], "value": ..., "comp": 1}`), because their outcome is a
  factor.

---

## Model support

| Model | `plot_indiv` | `plot_var` | `plot_loadings` | `select_var` |
| --- | --- | --- | --- | --- |
| `pca` | Yes | Yes | Yes | Yes |
| `pls`, `spls` | Yes | Yes | Yes | Yes |
| `plsda`, `splsda` | Yes | Yes (block `X`) | Yes | Yes |
| `rcc` | Yes | Yes | No (`selectVar` is missing in R) | Yes |

---

## Algorithm and R compatibility

- **Sample coordinates.** The panels of the `"multi"` space draw the variates
  of each block; the `"XY-variate"` panel draws `(variates_X +
  variates_Y) / 2`; the `"X-variate"` and `"Y-variate"` panels draw the
  variates of one block. The block labels of R (`"Block: X"`, `"Block: Y"`,
  `"PlotIndiv"`) are kept in the returned data.
- **Groups and colours.** The levels of the group are used in the order they
  appear, and the colours are the palette of mixOmics, `color.mixo(1:10)`:
  `#388ECC`, `#F68B33`, `#C2C2C2`, `#009E73`, `#CC79A7`, `#F0E442`, black,
  `#D55E00`, `#0072B2` and `#999999`.
- **Ellipses.** The ellipse of a group uses the formula of R `coord.ellipse`:
  the covariance of the group is scaled by the quantile of the chi-square
  distribution, and a zero covariance collapses to the centre of the group.
- **Correlation circles.** The variables are correlated with the orthogonalised
  variates, as in R `.cor_orthogonalised`. The RCC correlates both blocks with
  the sum of the variates of the two blocks; the canonical models correlate the
  outcome with its own variates; every other model correlates the blocks with
  the variates of `X`. The sparse models only draw the variables that they
  selected on the drawn components, in the order of the block.
- **Missing values.** The correlations are computed with the pairwise complete
  observations, like `cor(..., use = "pairwise")` in R; a variable with missing
  values only affects its own correlations.
- **Loadings.** The importance of a variable is the loading of the drawn
  component. For a discriminant model the contribution of a variable is the
  mean or the median of the loadings of the class, and the class with the
  largest or the smallest contribution colours the point.
- **Selection.** The variables are selected with the same criterion as R, and
  they are ordered by their loading.

---

## Equivalence matrix

| Feature | R | Python | Status |
| --- | --- | --- | --- |
| Sample coordinates | `plotIndiv` | `plot_indiv` | Exact at `atol=1e-6` |
| Sample groups and colours | `plotIndiv` | `plot_indiv` | Exact |
| Confidence ellipses | `coord.ellipse` | `ellipse_coordinates` | Exact at `atol=1e-6` |
| Centroids | `plotIndiv` | `plot_indiv` | Exact at `atol=1e-6` |
| Variable correlations | `plotVar` | `plot_var` | Exact at `atol=1e-6` |
| Variable selection of the circles | `plotVar` | `plot_var` | Exact |
| Loading importance | `plotLoadings` | `plot_loadings` | Exact at `atol=1e-6` |
| Contribution of a class | `plotLoadings` | `plot_loadings` | Exact at `atol=1e-6` |
| Class of a variable | `plotLoadings` | `plot_loadings` | Exact |
| Selected variables | `selectVar` | `select_var` | Exact |
| Axes, legends and aesthetics | `ggplot2` | `matplotlib` | Different rendering |

---

## Verification

The plots are compared with mixOmics 6.39.0 on five datasets
(`linnerud`, `nutrimouse`, `srbct`, `liver.toxicity` and `multidrug`) and six
models (PCA, PLS, sPLS, PLS-DA, sPLS-DA and RCC).

```bash
pytest tests/comparison/plots_vs_r_fixture_test.py -q
pytest tests/comparison/plots_vs_r_test.py -q -m r_oracle
```

- The fixture test compares the committed R fixtures with the Python plots.
- The oracle test regenerates the fixtures with the installed mixOmics and
  compares them again; it is skipped when R or mixOmics is not available.

The executed notebook
[`plots_r_vs_python.ipynb`](../tests/comparison/plots_r_vs_python.ipynb)
reports the maximum absolute difference of every dataset, model and output:
the largest one is `2.5e-14`, that is, far below the declared tolerance of
`1e-6`.

```bash
python tests/comparison/plots_r_vs_python.py
jupyter nbconvert --to notebook --execute --inplace tests/comparison/plots_r_vs_python.ipynb
```

---

## Limitations and out of scope

- The figures are drawn with `matplotlib`, so the axes, the legends and the
  annotations are not pixel-identical to the `ggplot2` figures of R; the data
  that were drawn are identical.
- `plot_loadings` does not support the canonical models: mixOmics 6.39.0 does
  not register a `selectVar` method for them, and the Python function raises
  the same error. See
  [`upstream_issue_plotLoadings_rcc.md`](upstream_issue_plotLoadings_rcc.md).
- `plot_indiv` does not draw the ellipses of the groups with fewer than two
  samples, and it does not draw the legend of the empty levels.
- The `cim`, `network`, `biplot`, `arrow` and the other mixOmics figures are
  not part of this API.
- `plot_pca` of `pythomics.visualizations.scatter` is a `seaborn` wrapper for
  a quick look at a data frame; it is not the generic sample plot of this
  page.

---

## Common errors

| Error | Typical cause | Fix |
| --- | --- | --- |
| `unknown representation space 'foo'` | `rep_space` is not one of the four spaces. | Use `"multi"`, `"X-variate"`, `"Y-variate"` or `"XY-variate"`. |
| `Cutoff value very high for the components ... No variable was selected.` | Every variable has a correlation below `cutoff`. | Lower the cutoff. |
| `no applicable method for 'selectVar' applied to an object of class "rcc"` | `plot_loadings` was called on a canonical model. | Use `plot_var`, or register `selectVar.rcc` in R. |
| `unknown block: 'Z'` | `block` is not a block of the model. | Use `"X"` or `"Y"`. |
| The legend of a discriminant model is empty | The classes were not kept as a factor. | Pass the outcome as a `pandas.Categorical`. |

---

## References

1. mixOmics R package: `plotIndiv()`, `plotVar()`, `plotLoadings()`,
   `selectVar()` and `color.mixo()`.
2. mixOmics vignettes: *Integrating multiple data sets with the `mixOmics`
   package*.
3. R `ellipse::ellipse.default()`, the formula of the confidence ellipses.
4. mixOmics source: `R/methods_pls.R`, `R/methods_rcc.R` and
   `R/internal.R` (`.cor_orthogonalised`).
