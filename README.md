# Pythomics

Pythomics is a Python port of [mixOmics](https://mixomics.org/) (R/Bioconductor) for multivariate methods in multi-omics integration.

## Status

Work in progress. APIs and numerical parity are being validated against mixOmics.

## Installation

```bash
pip install -e .
pip install -e ".[viz]"  # matplotlib/seaborn plotting
```

RCC parity tests against live mixOmics use the optional `r` extra.

## Quick start: RCC

```python
import numpy as np
from pythomics.models import rcc

rng = np.random.default_rng(0)
latent = rng.normal(size=(20, 2))
X = latent @ rng.normal(size=(2, 4)) + 0.1 * rng.normal(size=(20, 4))
Y = latent @ rng.normal(size=(2, 3)) + 0.1 * rng.normal(size=(20, 3))

result = rcc(X, Y, ncomp=2, lambda1=0.1, lambda2=0.1)
print(result)
print(result.summary())
```

See [docs/rcc.md](docs/rcc.md) for plots, cross-validation, and the full
R-compatibility matrix.

## Quick start: PLS family

```python
from sklearn.datasets import load_linnerud

from pythomics.models import pls, spls

data = load_linnerud()
X = data["data"].astype(float)
Y = data["target"].astype(float)

fit = pls(X, Y, ncomp=2, mode="regression")
sparse = spls(X, Y, ncomp=2, keep_x=[2, 1], keep_y=[3, 2])
print(fit.predict(X[:5])["predict"].shape)
print(sparse.vip())
```

The PLS family includes `pls`, `spls`, `plsda`, and `splsda`, plus prediction,
variable selection, VIP, summaries, CLR, and near-zero variance utilities. See
[docs/pls.md](docs/pls.md) for the API, measured R verification, and limitations.

## Quick start: perf and tune

```python
from pythomics.datasets import load_linnerud
from pythomics.models import pls
from pythomics.tools import perf_pls, tune_spls

dataset = load_linnerud()
model = pls(dataset.exercise, dataset.physiological, ncomp=2)

assessment = perf_pls(model, folds=4, seed=42)
print(assessment.measures.head())

selection = tune_spls(
    dataset.exercise, dataset.physiological, ncomp=2,
    folds_list=[range(0, 5), range(5, 10), range(10, 15), range(15, 20)],
    keep_x_grid=[1, 2, 3], keep_y_grid=[1, 2, 3],
)
print(selection.choice_keep_x, selection.choice_keep_y, selection.choice_ncomp)
```

`perf` and `tune` reproduce the cross-validation of `mixOmics::perf()`,
`tune.pls`, `tune.spls`, `tune.plsda` and `tune.splsda`, with the confusion
matrix, the Balanced Error Rate and the AUC utilities. The folds that
mixOmics uses can be given explicitly with `folds_list`, which makes the
comparison against R exact. See [docs/perf_tune.md](docs/perf_tune.md) for the
API, the equivalence matrix, the intentional differences with R, and the
measured verification.

## Quick start: PCA

```python
from pythomics.datasets import load_linnerud
from pythomics.tools import pca

dataset = load_linnerud()
result = pca(dataset.exercise, ncomp=3)

print(result.sdev)
print(result.prop_expl_var["X"])
```

PCA follows `mixOmics::pca()`: complete data use a singular value
decomposition, missing values use the NIPALS algorithm, and CLR, ILR and
multilevel decompositions are supported. See [docs/pca.md](docs/pca.md) for the
API, the R-equivalence matrix, and the measured verification.

## Quick start: PCA family

```python
from pythomics.datasets import load_liver_toxicity
from pythomics.tools import ipca, spca, sipca, tune_spca

dataset = load_liver_toxicity()
genes = sorted(set(list(range(1, 61)) + list(range(500, 561))))
block = dataset.gene.iloc[:, [gene - 1 for gene in genes]]

sparse = spca(block, ncomp=2, keep_x=[10, 5])
independent = ipca(block, ncomp=2)
sparse_independent = sipca(block, ncomp=2, keep_x=[10, 5])

selection = tune_spca(
    block, ncomp=2, nrepeat=3, folds=4, test_keep_x=[5, 10, 20], seed=42
)
print(selection.choice_keep_x)
```

The sparse, the independent and the sparse independent decompositions, and the
model selection of the PCA, reproduce the ones of mixOmics. See
[docs/pca_family.md](docs/pca_family.md) for the API, the R-equivalence
matrix, the measured verification and the intentional differences.

## Quick start: plots

```python
from pythomics.datasets import load_linnerud
from pythomics.models import pls
from pythomics.visualizations import plot_indiv, plot_loadings, plot_var

dataset = load_linnerud()
model = pls(dataset.exercise, dataset.physiological, ncomp=2)

fig, ax = plot_indiv(model, comp=(1, 2), ellipse=True, centroid=True)
fig, ax = plot_var(model, comp=(1, 2))
fig, ax = plot_loadings(model, comp=(1, 2))
```

The same three functions work for PCA, PLS, sPLS, PLS-DA, sPLS-DA and RCC,
and they return the data that were drawn so the figures can be verified
against mixOmics. The package also draws the predicted background of a
discriminant model (`background_predict`), the performance and the tuning of
the cross-validation (`plot_perf` and `plot_tune`) and the network and the
arrows of the canonical models (`network` and `plot_arrow`). See
[docs/plots.md](docs/plots.md) for the API, the R-equivalence matrix, and the
measured verification.

## Quick start: DIABLO nativo

```python
from pythomics.datasets import load_nutrimouse
from pythomics.models import block_splsda

dataset = load_nutrimouse()
blocks = {
    "gene": dataset.gene.iloc[:, :40],
    "lipid": dataset.lipid.iloc[:, :20],
}

model = block_splsda(
    blocks, Y=dataset.diet, ncomp=2,
    keep_x={"gene": [10, 5], "lipid": [5, 3]}, design=1,
)
print(model.classes.head())
print(model.prop_expl_var["gene"])
```

Los modelos de bloques (`block_pls`, `block_spls`, `block_plsda` y
`block_splsda`) se calculan de forma nativa, sin R: el motor de bloques que
comparten con MINT. El `DIABLOWrapper`, que llamaba a R con `rpy2`, queda
deprecado en favor de `block_splsda`. Ver
[docs/block.md](docs/block.md) para la API, la matriz de equivalencia, la
verificación medida y las diferencias intencionales.

## Quick start: perf y tune de DIABLO

```python
from pythomics.datasets import load_nutrimouse
from pythomics.models import block_plsda, perf_block, tune_block_plsda

dataset = load_nutrimouse()
blocks = {
    "gene": dataset.gene.iloc[:, :40],
    "lipid": dataset.lipid.iloc[:, :20],
}

model = block_plsda(blocks, Y=dataset.diet, ncomp=2, design=1)
assessment = model.perf(folds=4, nrepeat=3, seed=42)
print(assessment.error_rate["gene"])
print(assessment.error_rate_sd["gene"])
print(assessment.choice_ncomp["MajorityVote"])

selection = tune_block_plsda(
    blocks, Y=dataset.diet, ncomp=2,
    test_keepX={"gene": [5, 10], "lipid": [3, 5]},
    design=1, folds=4, nrepeat=3, seed=42,
)
print(selection.choice_keep_x)
print(selection.choice_ncomp)
```

`perf_block` reproduce `mixOmics::perf.diablo` y `tune_block_plsda` y
`tune_block_splsda` reproducen `mixOmics::tune.block.plsda`: las tasas de
error por bloque, por distancia y por regla de voto, la desviaci��n de las
tasas sobre las repeticiones, el nǧmero de componentes ��ptimo y la selecci������n
del nǧmero de variables de cada bloque. Ver
[docs/block.md](docs/block.md).

## Quick start: gr��ficos de DIABLO

```python
from pythomics.datasets import load_breast_tcga
from pythomics.models import block_splsda
from pythomics.visualizations import plot_circos, plot_cim, plot_diablo

dataset = load_breast_tcga()
model = block_splsda(
    dataset.train_blocks, Y=dataset.train_subtype, ncomp=2, design=0.1,
    keep_x={"mrna": [10, 5], "mirna": [5, 3], "protein": [2, 2]},
)

model.plot_indiv()          # un panel por bloque
model.plot_var()            # círculos de correlación
model.plot_loadings()       # un panel por bloque
model.network(cutoff=0.3)   # red de similitud entre bloques
model.plot_circos(cutoff=0.3, line=True)   # diagrama circular
model.plot_cim()            # mapa de imagen agrupado
model.plot_diablo(ncomp=1)  # matriz de dispersi��n entre bloques
```

Los gr��ficos de los bloques reproducen `mixOmics::plotIndiv`,
`plotVar`, `plotLoadings`, `network`, `circosPlot`, `cimDiablo` y
`plotDiablo`; los datos que dibujan coinciden con los de R. Ver
[docs/plots.md](docs/plots.md).



## Example datasets

`pythomics.datasets` packages the example datasets distributed with
[mixOmics](https://github.com/mixOmics-org/mixOmics) (`linnerud`,
`nutrimouse`, `multidrug`, `liver.toxicity`, `diverse.16S` and `srbct`) with
their R row and column names. They are redistributed under the same
AGPL-3.0-only terms; see [NOTICE](NOTICE).

```python
from pythomics.datasets import load_srbct

dataset = load_srbct()
print(dataset.gene.shape)
```

## Tests

```bash
pytest -m "not r_oracle and not timing" -q
pytest -m r_oracle -q  # requires R, rpy2, mixOmics
pytest -m timing -q
```

## License

pythomics is distributed under **AGPL-3.0-only**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

pythomics is a Python translation/derivative work of [mixOmics](https://github.com/mixOmics-org/mixOmics) (AGPL-3.0-only).

AGPL §13 note: if you modify pythomics and offer it to users interacting with it remotely through a computer network, you must offer those users access to the Corresponding Source of your modified version.
