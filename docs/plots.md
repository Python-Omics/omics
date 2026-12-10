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
| `background.predict(object, ...)` | `background_predict(model, ...)` |
| `plot(perf_object, criterion)` | `plot_perf(result, criterion)` / `result.plot()` |
| `plot(tune_object, ...)` | `plot_tune(result, ...)` / `result.plot()` |
| `network(object, ...)` | `network(model, ...)` / `model.network()` |
| `plotArrow(object, ...)` | `plot_arrow(model, ...)` / `model.plot_arrow()` |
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
  - [`background_predict`](#background_predict)
  - [`plot_perf`](#plot_perf)
  - [`plot_tune`](#plot_tune)
  - [`network`](#network)
  - [`plot_arrow`](#plot_arrow)
  - [`plot_circos`](#plot_circos)
  - [`plot_cim`](#plot_cim)
  - [`plot_diablo`](#plot_diablo)
  - [`PlotResult`](#plotresult)
  - [`select_var`](#select_var)
- [Model support](#model-support)
- [Algorithm and R compatibility](#algorithm-and-r-compatibility)
- [Intentional differences](#intentional-differences)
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
    background_predict,
    ellipse_coordinates,
    mixo_colors,
    network,
    plot_arrow,
    plot_indiv,
    plot_loadings,
    plot_perf,
    plot_tune,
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
    rep_space=None,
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
  named `"X"`, `"Y"` and `"XY-variate"`. The default is the one of mixOmics:
  `"X-variate"` for a discriminant model and `"multi"` for the other ones.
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

### `background_predict`

```python
background_predict(
    model,
    comp_predicted=1,
    dist="max.dist",
    xlim=None,
    ylim=None,
    resolution=100,
)
```

Predicts the background of a discriminant model, as
`mixOmics::background.predict` does. A grid is simulated over the space of
the variates of the predictors, and every point of the grid is assigned to a
class, so that the sample plot can show the region that the model predicts for
each class.

- `comp_predicted`: the component whose classes are used to draw the regions.
- `dist`: `"max.dist"` (the class whose prediction is the largest),
  `"centroids.dist"` (the class whose centroid is the closest) or
  `"mahalanobis.dist"` (the class whose centroid is the closest in the
  Mahalanobis metric of the class).
- `xlim` and `ylim`: the limits of the grid; the range of the variates,
  scaled by `1.2`, is used by default.
- `resolution`: the number of points of the grid per dimension.

The result is a `BackgroundPredict` with the keys `"grid"` (the points of the
grid), `"classes"` (the class of every point, one column per component),
`"polygons"` (the boundary of the region of every class), `"increment"`,
`"xlim"`, `"ylim"`, `"dist"` and `"comp_predicted"`.

The background is drawn by `plot_indiv`:

```python
background = background_predict(model, comp_predicted=2, resolution=20)
outcome = plot_indiv(model, background=background)
```

### `plot_perf`

```python
plot_perf(
    result,
    criterion="MSEP",
    measure=("all",),
    dist=("all",),
    overlay="all",
    sd=None,
    colors=None,
    ax=None,
    figsize=(8.0, 6.0),
    title=None,
)
```

Draws the performance of a cross-validation, as the `plot` method of the
`perf` objects of mixOmics does.

- The regression models draw one panel per feature, with the mean of the
  measure on the y axis and the number of components on the x axis. The
  deviation of the repetitions is drawn when the assessment was repeated at
  least three times. The `Q2` criteria draw the limit of `0.0975` of
  mixOmics, and the `cor` criteria limit the y axis to the interval that
  contains zero and one.
- The discriminant models draw the error rate of every measure and every
  distance. `overlay="all"` draws every series on the same panel,
  `overlay="measure"` draws one panel per distance and `overlay="dist"` one
  panel per measure.

The data of the plot are the keys `"measures"` (the plotted values of the
regression models), `"error_rate"`, `"error_rate_sd"`, `"measures"`,
`"dist"` and `"components"` (the discriminant models).

### `plot_tune`

```python
plot_tune(
    result,
    measure=None,
    optimal=True,
    sd=None,
    colors=None,
    ax=None,
    figsize=(8.0, 6.0),
    title=None,
)
```

Draws the result of a tuning, as the `plot` method of the `tune` objects of
mixOmics does.

- The discriminant models draw the error rate of every candidate, with one
  line per component, on a logarithmic x axis. The selected candidate is
  marked, as mixOmics does when the tuning was repeated at least three times.
- The regression models draw the criterion of every candidate: a bubble per
  combination of `keepX` and `keepY` when both vary, and a line per component
  when only one of them varies.

The data of the plot are the keys `"error_rate"`, `"error_rate_sd"`,
`"components"`, `"legend"` and `"optimum"` (the discriminant models), and
`"measure_pred"`, `"layout"`, `"keep"`, `"measure"` and `"optimum"` (the
regression models).

### `network`

```python
network(
    model,
    comp=None,
    cutoff=0.0,
    colors=None,
    node_colors=None,
    seed=42,
    ax=None,
    figsize=(10.0, 10.0),
    title=None,
)
```

Draws the network of the variables of the two blocks of a model, as
`mixOmics::network` does. The similarity matrix is the product of the
correlations of the two blocks with the sum of their variates (the canonical
models) or with the variates of the predictors (the regression models). The
edges whose absolute weight is below `cutoff` are not drawn, and the nodes
without an edge are removed.

The data of the plot are the keys `"M"` (the similarity matrix), `"nodes"`,
`"edges"` (with the weight and the colour of every edge), `"cutoff"` and
`"breaks"`.

The older `plot_network` of the package, which draws a relevance network for
the models with a scikit-learn-like interface, is deprecated: it raises a
`DeprecationWarning` that points to `network`, which reproduces
`mixOmics::network`.

### `plot_arrow`

```python
plot_arrow(
    model,
    comp=(1, 2),
    group=None,
    colors=None,
    ind_names=True,
    ind_names_position="start",
    arrow_offset=0.04,
    point_size=2.0,
    ax=None,
    figsize=(8.0, 6.0),
    title=None,
)
```

Draws the arrows between the two blocks of a model, as
`mixOmics::plotArrow` does. Every sample is drawn twice, once in the space of
the variates of the predictors and once in the space of the variates of the
outcome, and the two points are joined with an arrow. Both spaces are scaled
to the centre of the unit square, as R does.

The data of the plot are the key `"arrows"`, with the coordinates of both
ends of every arrow, the group of every sample and its colour.

### `plot_circos`

```python
plot_circos(
    model,
    cutoff=0.5,
    comp=(1, 2),
    blocks=None,
    color_blocks=None,
    color_y=None,
    color_cor=("#CE671C", "#343434"),
    show_intra_links=False,
    line=False,
    var_names=None,
    legend=True,
    legend_title="Expression",
    ncol_legend=1,
    size_legend=0.8,
    size_variables=0.25,
    size_labels=1.0,
    var_adj=-0.33,
    block_labels_adj=0.0,
    link_width=(1.0, 1.0),
    segment_width=25.0,
    title=None,
    ax=None,
    figsize=(10.0, 10.0),
)
```

Draws the circular plot of the blocks of a model, as
`mixOmics::circosPlot` does. The similarity matrix, the links, the order of
the variables, the expression profiles and the layout of the figure are the
ones of R.

The figure is a square of 800 units, as the one of R: the links end at 260
units from its centre, the ring of the blocks is at 285 units, the track of
the expression is between 328 and 382 units and the names of the blocks are at
400 units. The widths of the bands, which R gives in points, are converted
with the size of the figure.

- `cutoff`: the links whose absolute similarity is below this value are not
  drawn.
- `blocks`: the blocks drawn; every block of the model is drawn by default.
- `color_blocks`: the colours of the blocks; every block needs one colour, as
  the argument `color.blocks` of R.
- `color_y`: the colours of the classes; one colour per class, as the argument
  `color.Y` of R. The default is the palette of mixOmics.
- `show_intra_links`: whether the links between the variables of one block
  are drawn; they are always part of the data.
- `line`: whether the mean expression of the variables is drawn in the track
  that surrounds the ring. **The default is `False`, as in R**; pass
  `line=True` to draw the expression of the classes and their legend.
- `var_names`: the names that are drawn for the variables of every block, as
  the argument `var.names` of R. Every block needs a name for each of its
  variables, and the message of R is raised when it does not.
- `legend_title`, `ncol_legend`, `size_legend`, `size_variables`,
  `size_labels`: the title of the legend of the classes, its number of
  columns and the sizes of the legends and of the labels, as the arguments of
  R.
- `var_adj`, `block_labels_adj`: the radial adjustment of the names of the
  variables, in units of the width of the band of the block, and of the names
  of the blocks.
- `link_width`: the range of the widths of the links, in points, as the
  argument `linkWidth` of R.

The name of a variable is unique in the similarity matrix, because the name of
its block is appended to it, as `circosPlot` does; the text that is drawn is
the name of the variable, without the suffix. The expression that is drawn is
the mean of the scaled data of the model, because the blocks of a fitted model
are scaled, as in R.

The data of the plot are the key `"M"` (the similarity matrix), the key
`"links"` (the links above the cut-off), the key `"profiles"` (the mean and
the deviation of the expression of every variable in every class), the key
`"order"` (the order of the variables of every block), the key
`"band_profiles"` (the expression that is drawn, in the order of the bands),
the key `"layout"` (the angles of the bands) and the key `"polylines"` (the
expression that is drawn, one line per class and per block).

### `plot_cim`

```python
plot_cim(
    model,
    comp=(1, 2),
    trim=True,
    dist_method=("euclidean", "euclidean"),
    clust_method=("complete", "complete"),
    color_blocks=None,
    color_classes=None,
    show_var_names=True,
    show_sample_names=True,
    title=None,
    ax=None,
    figsize=(12.0, 10.0),
    cmap="Spectral_r",
)
```

Draws the clustered image map of the blocks of a model, as
`mixOmics::cimDiablo` does. The matrix of the map and the order of its rows
and of its columns are the ones of R.

- `trim`: the values of the matrix are trimmed to this range; `True` means
  three, as in R.
- `dist_method`: the distances of the rows and of the columns.
- `clust_method`: the agglomeration methods of the rows and of the columns.

The data of the plot are the key `"mat"` (the matrix that is drawn), the keys
`"rowInd"` and `"colInd"` (the orders of the dendrogram) and the key
`"raw"` (the matrix before the clustering).

### `plot_diablo`

```python
plot_diablo(
    model,
    ncomp=1,
    legend=True,
    legend_ncol=None,
    colors=None,
    ax=None,
    figsize=None,
    title=None,
)
```

Draws the matrix of scatterplots of the blocks of a model, as
`mixOmics::plotDiablo` does. The upper triangle holds the scatterplots of the
variates of the pairs of blocks, the lower triangle holds their
correlations and the diagonal holds the names of the blocks.

The data of the plot are the key `"variates"` (the variates of every block),
the key `"correlations"` (the correlation of every pair of blocks) and the key
`"blocks"`.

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

| Model | `plot_indiv` | `plot_var` | `plot_loadings` | `select_var` | `background_predict` |
| --- | --- | --- | --- | --- | --- |
| `pca` | Yes | Yes | Yes | Yes | No |
| `spca` | Yes | Yes | Yes | Yes | No |
| `ipca`, `sipca` | Yes | Yes | Yes | Yes | No |
| `pls`, `spls` | Yes | Yes | Yes | Yes | No |
| `plsda`, `splsda` | Yes | Yes (block `X`) | Yes | Yes | Yes |
| `rcc` | Yes | Yes | No (`selectVar` is missing in R) | Yes | No |
| `block_pls`, `block_spls`, `block_plsda`, `block_splsda` | Yes | Yes | Yes | Yes | Yes |

The `plot_perf` and `plot_tune` functions draw the results of the
cross-validation and of the model selection of the PLS family, and `network`
and `plot_arrow` draw the canonical models. The functions `plot_circos`,
`plot_cim` and `plot_diablo` draw the blocks of a model, and `plot_perf` and
`plot_tune` draw the results of the assessment and of the selection of the
block models.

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
- **Predicted background.** The grid is simulated over the range of the
  variates of the predictors, scaled by `1.2`, with one step per
  `resolution`; the class of every point is the one of the largest
  prediction, of the closest centroid or of the closest centroid in the
  Mahalanobis metric of the class. The region of every class is the boundary
  of the points that the class predicts, with the algorithm of R.
- **Performance and tuning.** The performance plot draws the mean and the
  deviation of every measure of the assessment, and the tuning plot draws the
  error rate of every candidate. The selected candidate of a tuning is only
  marked when the tuning was repeated at least three times, as in R.
- **Network.** The similarity matrix of the canonical models is the product of
  the correlations of the two blocks with the sum of their variates; the edges
  keep the weight of the matrix and the colour of the bin of the weight, with
  the ramp `color.GreenRed(100)` of mixOmics.
- **Arrows.** The variates of every block are scaled to the interval
  `[0, 1]` and moved to the centre of the unit square, and the arrows start
  and end `4%` of their length before the points, as in R.

---

## Intentional differences

- **The sizes of the labels of the circular plot.** mixOmics draws its labels
  with `cex`, a multiplier of the 12 points base font of its 800 pixels wide
  device; the default of `size.variables` (0.25) therefore gives 3 points,
  which is not readable. `plot_circos` keeps the argument and its default and
  converts it to points with the rule `size * 48 * width / 8` for the names of
  the variables, so that their default size is the size of the names of the
  blocks, and with the rule `size * 12 * width / 8` for the names of the
  blocks and for the legends. The names of the variables are reduced
  together when the longest one would reach the track of the expression.
- **The colours of the links of the circular plot.** The default of
  `plot_circos` is the orange and the grey of its own palette; the default of
  mixOmics is the firebrick of the positive correlations and the dodger blue
  of the negative ones. The colours do not change the data that are drawn.
- **The order of the columns of the clustered image map.** The variables that
  have exactly the same values are interchangeable: the clustering of two
  identical variables is a tie, and the two implementations do not break it in
  the same way. The matrix that is drawn is the same.

- **Rendering.** The figures are drawn with `matplotlib`, so the axes, the
  legends, the titles and the annotations are not identical to the `ggplot2`
  figures of R; the data that were drawn are identical.
- **Names of the loadings.** The plain loading plot of mixOmics names the
  variables of the regression models with their position (`"1"`, `"2"`, …);
  `plot_loadings` returns their names, and the values that are drawn are the
  ones of R.
- **Layout of the network.** The layout of the graph is the spring layout of
  `networkx` with a fixed seed; the layout of R is the one of `igraph`. The
  similarity matrix, the list of the edges, their weights and their colours
  are the ones of R.
- **Colours of the network.** The ramp `color.GreenRed(100)` is interpolated
  in the CIELAB space, as in R, but the arithmetic of the two libraries is not
  the same: the channels of a colour can differ by one unit.
- **Marking of the optimum.** The selected candidate of a tuning is marked
  only when the tuning was repeated at least three times, as in R.
- **Legend of the tuning.** The legend of the components of the discriminant
  tuning uses the labels of R (`"1"`, `"1 to 2"`, …).

---

## Equivalence matrix

| Feature | R | Python | Status |
| --- | --- | --- | --- |
| Sample coordinates | `plotIndiv` | `plot_indiv` | Exact at `atol=1e-6` |
| Sample groups and colours | `plotIndiv` | `plot_indiv` | Exact |
| Confidence ellipses | `coord.ellipse` | `ellipse_coordinates` | Exact at `atol=1e-6` |
| Centroids | `plotIndiv` | `plot_indiv` | Exact at `atol=1e-6` |
| Predicted background | `background.predict` | `background_predict` | Exact at `atol=1e-6` |
| Variable correlations | `plotVar` | `plot_var` | Exact at `atol=1e-6` |
| Variable selection of the circles | `plotVar` | `plot_var` | Exact |
| Loading importance | `plotLoadings` | `plot_loadings` | Exact at `atol=1e-6` |
| Contribution of a class | `plotLoadings` | `plot_loadings` | Exact at `atol=1e-6` |
| Class of a variable | `plotLoadings` | `plot_loadings` | Exact |
| Selected variables | `selectVar` | `select_var` | Exact |
| Performance measures | `plot.perf.pls.mthd` | `plot_perf` | Exact at `atol=1e-6` |
| Error rates and their deviation | `plot.perf.plsda.mthd` | `plot_perf` | Exact at `atol=1e-6` |
| Criterion of the candidates | `plot.tune.spls` | `plot_tune` | Exact at `atol=1e-6` |
| Error rate of the candidates | `plot.tune.splsda` | `plot_tune` | Exact at `atol=1e-6` |
| Similarity matrix of the network | `network` | `network` | Exact at `atol=1e-6` |
| Edges of the network | `network` | `network` | Exact |
| Coordinates of the arrows | `plotArrow` | `plot_arrow` | Exact at `atol=1e-6` |
| Similarity matrix of the blocks | `network` | `network` | Exact at `atol=1e-6` |
| Edges of the blocks | `network` | `network` | Exact |
| Similarity matrix of the circular plot | `circosPlot` | `plot_circos` | Exact at `atol=1e-6` |
| Links of the circular plot | `circosPlot` | `plot_circos` | Exact |
| Order of the variables of the circular plot | `circosPlot` | `plot_circos` | Exact |
| Expression that the circular plot draws | `circosPlot` | `plot_circos` | Exact at `atol=1e-6` |
| Angles of the bands of the circular plot | `circosPlot` | `plot_circos` | Exact at `atol=1e-6` |
| Expression profiles of the circular plot | `circosPlot` | `plot_circos` | Exact at `atol=1e-6` |
| Matrix of the clustered image map | `cimDiablo` | `plot_cim` | Exact at `atol=1e-6` |
| Order of the rows and of the columns | `cimDiablo` | `plot_cim` | Exact, up to the variables that have the same values |
| Variates of the blocks | `plotDiablo` | `plot_diablo` | Exact at `atol=1e-6` |
| Correlations of the blocks | `plotDiablo` | `plot_diablo` | Exact at `atol=1e-6` |
| Error rates of the votes of the blocks | `plot.perf.sgccda.mthd` | `plot_perf` | Exact at `atol=1e-6` |
| Error rate of the candidates of the blocks | `plot.tune.block.splsda` | `plot_tune` | Exact at `atol=1e-6` |
| Axes, legends and aesthetics | `ggplot2` and base graphics | `matplotlib` | Different rendering |

---

## Verification

The plots are compared with mixOmics 6.39.0 on five datasets
(`linnerud`, `nutrimouse`, `srbct`, `liver.toxicity` and `multidrug`) and six
models (PCA, PLS, sPLS, PLS-DA, sPLS-DA and RCC).

```bash
pytest tests/comparison/plots_vs_r_fixture_test.py -q
pytest tests/comparison/plots_vs_r_test.py -q -m r_oracle
```

The plots of the block models are compared with mixOmics on the `nutrimouse`
and on the `breast.TCGA` data, with the initialisation of the loadings
captured from R:

```bash
pytest tests/comparison/block_plots_vs_r_fixture_test.py -q
pytest tests/comparison/block_plots_vs_r_test.py -q -m r_oracle
```

- The fixture test compares the committed R fixtures with the Python plots.
- The oracle test regenerates the fixtures with the installed mixOmics and
  compares them again; it is skipped when R or mixOmics is not available.
- The fixtures repeat the pipeline of `circosPlot`: the scaled data of the
  model is gathered, the mean and the deviation of every variable are
  computed in every class, the pairs are sorted by their mean and the bands
  of the blocks are built with `genChr`. The order of the variables, the
  expression that is drawn and the angles of the bands are compared with the
  ones of R.
- The notebook
  [`block_plots_r_vs_python.ipynb`](../tests/comparison/block_plots_r_vs_python.ipynb)
  draws the circular plot of R and the circular plot of Python side by side,
  with the lines of the expression, and reports the numerical checks of every
  output.

```bash
python tests/comparison/block_plots_r_vs_python.py
jupyter nbconvert --to notebook --execute --inplace tests/comparison/block_plots_r_vs_python.ipynb
```

### Maximum difference per dataset, model and output

The table reports the maximum absolute difference between the value of R and
the value of Python of every output, as the executed notebook measures it.
Every value is far below the declared tolerance of `1e-6`.

| Dataset | Model | `indiv` | `indiv_xy` | `var` | `loadings` | `loadings_contrib` | `selectvar` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `linnerud` | `pls` | 2.4e-15 | 2.9e-15 | 3.3e-16 | 5.6e-17 | — | 1.1e-16 |
| `linnerud` | `rcc` | 4.0e-15 | 2.5e-15 | 5.0e-16 | — | — | — |
| `nutrimouse` | `plsda` | 2.3e-15 | 1.8e-15 | 3.3e-16 | 1.4e-16 | 1.1e-15 | 1.4e-16 |
| `nutrimouse` | `splsda` | 5.3e-15 | 2.9e-15 | 3.9e-16 | 7.8e-16 | 7.8e-16 | 7.8e-16 |
| `nutrimouse` | `pca` | 2.5e-14 | 2.5e-14 | 6.7e-16 | 3.3e-16 | — | 3.3e-16 |
| `srbct` | `plsda` | 5.7e-15 | 3.3e-15 | 5.6e-16 | 1.7e-16 | 1.4e-15 | 1.7e-16 |
| `srbct` | `splsda` | 4.7e-15 | 2.7e-15 | 9.4e-16 | 1.2e-15 | 1.2e-15 | 1.2e-15 |
| `liver.toxicity` | `pca` | 1.8e-15 | 1.8e-15 | 5.6e-16 | 3.1e-16 | — | 3.1e-16 |
| `multidrug` | `pca` | 2.7e-15 | 2.7e-15 | 2.2e-16 | 1.1e-16 | — | 1.1e-16 |

### The plots of the block models

The plots of the block models are compared with the data that the functions of
mixOmics compute, with the tolerance of `atol=1e-6`:

| Output | Dataset | Maximum difference |
| --- | --- | --- |
| Variates of every block | `nutrimouse` | 2.7e-15 |
| Average of the variates | `nutrimouse` | 2.7e-15 |
| Correlations of the variables | `nutrimouse` | 9.9e-16 |
| Loadings of the selected variables | `nutrimouse` | 7.2e-16 |
| Contributions of the classes | `nutrimouse` | 1.1e-15 |
| Similarity matrix of the network | `nutrimouse` | 1.2e-15 |
| Similarity matrix of the circular plot | `nutrimouse` | 1.2e-15 |
| Links of the circular plot | `nutrimouse` | 1.2e-15 |
| Expression profiles of the circular plot | `nutrimouse` | 1.1e-15 |
| Order of the variables of the circular plot | `nutrimouse` | 0 (exact) |
| Expression that the circular plot draws | `nutrimouse` | 6.1e-15 |
| Angles of the bands of the circular plot | `nutrimouse` | 0 (exact) |
| Matrix of the clustered image map | `nutrimouse` | 0 (exact) |
| Variates of the blocks | `nutrimouse` | 2.7e-15 |
| Correlations of the blocks | `nutrimouse` | 2.8e-16 |
| Error rates of the votes of the blocks | `nutrimouse` | 0 (exact) |
| Error rate of the candidates of the blocks | `nutrimouse` | 0 (exact) |
| Variates of every block | `breast.TCGA` | 3.3e-14 |
| Correlations of the variables | `breast.TCGA` | 8.7e-16 |
| Similarity matrix of the network | `breast.TCGA` | 2.6e-15 |
| Similarity matrix of the circular plot | `breast.TCGA` | 2.6e-15 |
| Order of the variables of the circular plot | `breast.TCGA` | 0 (exact) |
| Expression that the circular plot draws | `breast.TCGA` | 4.7e-15 |
| Angles of the bands of the circular plot | `breast.TCGA` | 0 (exact) |
| Matrix of the clustered image map | `breast.TCGA` | 0 (exact) |
| Variates of the blocks | `breast.TCGA` | 3.2e-14 |
| Correlations of the blocks | `breast.TCGA` | 4.4e-16 |

The order of the rows and of the columns of the clustered image map agrees
with the one of R, except for the variables that have exactly the same values:
the clustering of two identical variables is a tie, and the two
implementations do not break it in the same way. The matrix that is drawn is
the same.

### Sign differences
value is compared with the value of R as it is. **No sign flip was measured**
on any of the outputs, on any of the five datasets: the largest difference is
`2.5e-14` and it comes from the principal components of the `nutrimouse`
lipids. The variables of the loading plot and the loadings of the `PCA` of
`liver.toxicity` have the same sign as the ones of R.

### The predicted background, the network and the arrows

The predicted background, the similarity matrix of the network, the list of
its edges and the coordinates of the arrows are compared with the fixtures of
the same generator, with the tolerance of `atol=1e-6`:

| Output | Dataset | Maximum difference |
| --- | --- | --- |
| Grid of the background | `nutrimouse` | 2.7e-15 |
| Class of every point of the grid | `nutrimouse` | Exact |
| Region of every class | `nutrimouse` | 2.7e-15 |
| Similarity matrix of the network | `linnerud` | 4.4e-16 |
| Edges of the network | `linnerud` | 4.4e-16 |
| Coordinates of the arrows | `linnerud` | 6.7e-16 |

### The performance and the tuning

The values that the performance and the tuning plots draw are compared with
the summaries that the `perf` and the `tune` objects of R return:

| Output | Dataset | Maximum difference |
| --- | --- | --- |
| Measures of the regression performance | `linnerud` | 1.4e-14 |
| Measures of the regression performance | `liver.toxicity` | 2.2e-14 |
| Error rates of the discriminant performance | `nutrimouse`, `srbct` | 6.8e-17 |
| Criterion of the regression tuning | `liver.toxicity` | 4.2e-16 |
| Error rate of the discriminant tuning | `nutrimouse` | 6.8e-17 |

The executed notebook
[`plots_r_vs_python.ipynb`](../tests/comparison/plots_r_vs_python.ipynb)
reports the maximum absolute difference of every dataset, model and output,
and shows the figures of R next to the figures of Python.

```bash
python tests/comparison/plots_r_vs_python.py
jupyter nbconvert --to notebook --execute --inplace tests/comparison/plots_r_vs_python.ipynb
```

### Examples

The figures below are produced by the commands of this page, with the
`nutrimouse` lipids and a PLS-DA model.

| Sample plot with its confidence ellipses | Sample plot with the predicted background | Correlation circle | Loading plot |
| --- | --- | --- | --- |
| ![Sample plot](images/plot_indiv_da.png) | ![Predicted background](images/plot_indiv_da_background.png) | ![Correlation circle](images/plot_var_da.png) | ![Loading plot](images/plot_loadings_da.png) |

The figures below are the plots of the blocks of the `breast.TCGA` data, the
example of DIABLO of mixOmics.

| Matrix of scatterplots | Circular plot | Clustered image map |
| --- | --- | --- |
| ![Matrix of scatterplots](images/plot_diablo_breastTCGA.png) | ![Circular plot](images/plot_circos_breastTCGA.png) | ![Clustered image map](images/plot_cim_breastTCGA.png) |

---

## Limitations and out of scope

- The figures are drawn with `matplotlib`, so the axes, the legends and the
  annotations are not pixel-identical to the figures of R, which are drawn
  with `ggplot2` or with the base graphics; the data that were drawn are
  identical.
- `plot_loadings` does not support the canonical models: mixOmics 6.39.0 does
  not register a `selectVar` method for them, and the Python function raises
  the same error. See
  [`upstream_issue_plotLoadings_rcc.md`](upstream_issue_plotLoadings_rcc.md).
- `plot_indiv` does not draw the ellipses of the groups with fewer than two
  samples, and it does not draw the legend of the empty levels.
- The `network` function does not support the discriminant models, whose
  outcome is a factor, and the `plot_arrow` function does not support them
  either, as in R.
- The `cim`, `biplot` and the other mixOmics figures are not part of this API,
  except for the clustered image map of the blocks, which is `plot_cim`.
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
| `'background_predict' can only be calculated for 'plsda' and 'splsda' models` | The model is not a discriminant model. | Use `plsda` or `splsda`. |
| `Choose one of the three following distances` | `dist` is not one of the three distances of R. | Use `"max.dist"`, `"centroids.dist"` or `"mahalanobis.dist"`. |
| `You have chosen a high cutoff value of ...` | The cutoff is above the maximum of the similarity matrix. | Lower the cutoff. |
| The legend of a discriminant model is empty | The classes were not kept as a factor. | Pass the outcome as a `pandas.Categorical`. |

---

## References

1. mixOmics R package: `plotIndiv()`, `plotVar()`, `plotLoadings()`,
   `selectVar()`, `background.predict()`, `network()`, `plotArrow()`,
   `color.mixo()` and the `plot` methods of the `perf` and `tune` objects.
2. mixOmics vignettes: *Integrating multiple data sets with the `mixOmics`
   package*.
3. R `ellipse::ellipse.default()`, the formula of the confidence ellipses.
4. mixOmics source: `R/methods_pls.R`, `R/methods_rcc.R`, `R/network.R`,
   `R/plotArrow.R`, `R/background.predict.R` and `R/internal.R`
   (`.cor_orthogonalised`).
