# Pythomics

Pythomics is a Python port of [mixOmics](https://mixomics.org/) (R/Bioconductor) for
multivariate methods in multi-omics integration.

It brings the PLS family, RCC, the PCA family, the block (DIABLO) models, MINT,
the cross-validation utilities (`perf` / `tune`) and the whole plotting suite of
mixOmics to Python, with a scikit-learn-style API and without needing an R
installation for the models.

---

## Installation

### Requirements

- Python **3.13** or newer
- A C toolchain is *not* required: every wheel of the scientific stack used
  (NumPy, SciPy, pandas, scikit-learn) ships prebuilt binaries.

### From the repository

```bash
git clone https://github.com/Python-Omics/omics.git
cd omics
python -m pip install --upgrade pip
python -m pip install -e .
```

### Optional extras

The core install only brings the models. The extras add the plotting suite, the
R interoperability, the LLM/annotation helpers and the MuonData interoperability:

| Extra | Install | What it enables |
| --- | --- | --- |
| Plotting | `pip install -e ".[viz]"` | `matplotlib`, `seaborn`, `pycirclize`, `adjustText`: every `pythomics.visualizations` function |
| R interoperability | `pip install -e ".[r]"` | `rpy2`: the `r_oracle` tests and the `MINTRWrapper` / `DIABLOWrapper` backends (needs R and `mixOmics` installed) |
| LLM and annotation | `pip install -e ".[llm]"` | `openai`, `requests`, `python-dotenv`: `pythomics.ai.BioLLM` |
| Annotation and PDF | `pip install -e ".[annot]"` | `biothings_client`, `fpdf2`: `pythomics.ai.BioAnnotator` and `pythomics.reports.BioReportPDF` |
| MuonData | `pip install -e ".[omics]"` | `muon`, `anndata`, `pydeseq2`: `MINT.from_mudata()` |
| Development | `pip install -e ".[dev]"` | `pytest`: the test suite |
| Everything | `pip install -e ".[all]"` | every extra above |

Combine them freely:

```bash
python -m pip install -e ".[dev,viz]"          # what the CI runs
python -m pip install -e ".[all]"              # everything, including R and LLM
```

### Optional environment variables

The LLM helpers read their key from the environment. Copy `.env.example` to
`.env` and fill it in:

```bash
cp .env.example .env
```

```dotenv
OPENROUTER_API_KEY=sk-or-v1-YOUR_KEY_HERE
```

`OPENAI_API_KEY` and `GROQ_API_KEY` are used when the corresponding provider is
selected. **Never commit the `.env` file**: it is already in `.gitignore`.

---

## Status

Work in progress. The APIs and the numerical parity are being validated against
mixOmics; the equivalence matrices and the measured verifications of every
module live in the `docs/` folder.

---

## Table of contents

- [Installation](#installation)
- [Quick start: RCC](#quick-start-rcc)
- [Quick start: PLS family](#quick-start-pls-family)
- [Quick start: PCA](#quick-start-pca)
- [Quick start: PCA family](#quick-start-pca-family)
- [Quick start: block models (DIABLO)](#quick-start-block-models-diablo)
- [Quick start: perf and tune](#quick-start-perf-and-tune)
- [Quick start: perf and tune of the block models](#quick-start-perf-and-tune-of-the-block-models)
- [Quick start: plots](#quick-start-plots)
- [Quick start: plots of the block models](#quick-start-plots-of-the-block-models)
- [Quick start: MINT](#quick-start-mint)
- [Quick start: annotation, LLM and PDF report](#quick-start-annotation-llm-and-pdf-report)
- [Example datasets](#example-datasets)
- [Documentation](#documentation)
- [Tests](#tests)
- [License](#license)

---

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

RCC regularizes the covariance matrices with a ridge (`method="ridge"`) or a
shrinkage (`method="shrinkage"`) penalty, so it copes with collinear data and
with more variables than samples. See [docs/rcc.md](docs/rcc.md) for the plots,
the cross-validation and the full R-compatibility matrix.

## Quick start: PLS family

```python
from pythomics.datasets import load_linnerud
from pythomics.models import pls, spls

dataset = load_linnerud()
X = dataset.exercise.astype(float)
Y = dataset.physiological.astype(float)

fit = pls(X, Y, ncomp=2, mode="regression")
sparse = spls(X, Y, ncomp=2, keep_x=[2, 1], keep_y=[3, 2])

print(fit.predict(X[:5])["predict"].shape)   # (5, 3, 2)
print(sparse.vip())
```

The PLS family includes `pls`, `spls`, `plsda` and `splsda`, plus prediction,
variable selection, VIP, summaries, CLR and near-zero variance utilities. See
[docs/pls.md](docs/pls.md) for the API, the measured R verification and the
limitations.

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
decomposition, missing values use the NIPALS algorithm, and the CLR, ILR and
multilevel decompositions are supported. See [docs/pca.md](docs/pca.md) for the
API, the R-equivalence matrix and the measured verification.

## Quick start: PCA family

```python
from pythomics.datasets import load_liver_toxicity
from pythomics.tools import ipca, spca, sipca, tune_spca

dataset = load_liver_toxicity()
genes = sorted(set(list(range(1, 61)) + list(range(500, 561))))
block = dataset.gene.iloc[:, [gene - 1 for gene in genes]]

sparse = spca(block, ncomp=2, keepX=[10, 5])
independent = ipca(block, ncomp=2)
sparse_independent = sipca(block, ncomp=2, keepX=[10, 5])

selection = tune_spca(
    block, ncomp=2, nrepeat=3, folds=4, test_keepX=[5, 10, 20], seed=42
)
print(selection.choice_keep_x)
```

The sparse, the independent and the sparse independent decompositions, and the
model selection of the PCA, reproduce the ones of mixOmics. See
[docs/pca_family.md](docs/pca_family.md) for the API, the R-equivalence matrix,
the measured verification and the intentional differences.

## Quick start: block models (DIABLO)

The block models relate several blocks of variables measured on the same
samples. They are computed **natively, without R**, on the block engine that
they share with MINT:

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
    keepX={"gene": [10, 5], "lipid": [5, 3]}, design=1,
)
print(model.classes.head())
print(model.prop_expl_var["gene"])
```

`block_pls`, `block_spls`, `block_plsda` and `block_splsda` are the ports of
`mixOmics::block.pls`, `block.spls`, `block.plsda` and `block.splsda`. The
`DIABLOWrapper`, which called R through `rpy2`, is deprecated in favour of
`block_splsda`. See [docs/block.md](docs/block.md) for the API, the equivalence
matrix, the measured verification and the intentional differences.

## Quick start: perf and tune

```python
import numpy as np

from pythomics.datasets import load_linnerud
from pythomics.models import pls
from pythomics.tools import perf_pls, tune_spls

dataset = load_linnerud()
model = pls(dataset.exercise, dataset.physiological, ncomp=2)

assessment = perf_pls(model, folds=4, seed=42)
print(assessment.measures.head())

# The folds that mixOmics uses can be given explicitly, as 0-based partitions
folds = [np.arange(0, 5), np.arange(5, 10), np.arange(10, 15), np.arange(15, 20)]
selection = tune_spls(
    dataset.exercise, dataset.physiological, ncomp=2,
    folds_list=folds,
    keep_x_grid=[1, 2, 3], keep_y_grid=[1, 2, 3],
)
print(selection.choice_keep_x, selection.choice_keep_y, selection.choice_ncomp)
```

`perf` and `tune` reproduce the cross-validation of `mixOmics::perf()`,
`tune.pls`, `tune.spls`, `tune.plsda` and `tune.splsda`, with the confusion
matrix, the Balanced Error Rate and the AUC utilities. Passing `folds_list`
makes the comparison against R exact. See [docs/perf_tune.md](docs/perf_tune.md)
for the API, the equivalence matrix, the intentional differences with R and the
measured verification.

## Quick start: perf and tune of the block models

```python
from pythomics.datasets import load_nutrimouse
from pythomics.models import block_splsda, perf_block, tune_block_plsda

dataset = load_nutrimouse()
blocks = {
    "gene": dataset.gene.iloc[:, :40],
    "lipid": dataset.lipid.iloc[:, :20],
}

model = block_splsda(blocks, Y=dataset.diet, ncomp=2, design=1)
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

`perf_block` reproduces `mixOmics::perf.diablo`, and `tune_block_plsda` and
`tune_block_splsda` reproduce `mixOmics::tune.block.plsda`: the error rates per
block, per distance and per voting rule, the deviation of the rates over the
repetitions, the optimal number of components and the selection of the number
of variables of every block. See [docs/block.md](docs/block.md).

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

The same three functions work for PCA, PLS, sPLS, PLS-DA, sPLS-DA and RCC, and
they return the data that were drawn, so the figures can be verified against
mixOmics. The package also draws the predicted background of a discriminant
model (`background_predict`), the performance and the tuning of the
cross-validation (`plot_perf` and `plot_tune`) and the network and the arrows of
the canonical models (`network` and `plot_arrow`). See
[docs/plots.md](docs/plots.md) for the API, the R-equivalence matrix and the
measured verification.

## Quick start: plots of the block models

```python
from pythomics.datasets import load_breast_tcga
from pythomics.models import block_splsda

dataset = load_breast_tcga()
model = block_splsda(
    dataset.train_blocks, Y=dataset.train_subtype, ncomp=2, design=0.1,
    keepX={"mrna": [10, 5], "mirna": [5, 3], "protein": [2, 2]},
)

model.plot_indiv()          # one panel per block
model.plot_var()            # correlation circles
model.plot_loadings()       # one panel per block
model.network(cutoff=0.3)   # similarity network between the blocks
model.plot_circos(cutoff=0.3, line=True)   # circular diagram
model.plot_cim()            # clustered image map
model.plot_diablo(ncomp=1)  # scatterplot matrix between the blocks
```

The block plots reproduce `mixOmics::plotIndiv`, `plotVar`, `plotLoadings`,
`network`, `circosPlot`, `cimDiablo` and `plotDiablo`, and the data they draw
match the ones of R. See [docs/plots.md](docs/plots.md).

## Quick start: MINT

MINT (*Multi-group INtegrative Tensor*) integrates several studies, cohorts or
batches, correcting the study/batch effects. It is a pure-Python implementation
of the `mint.block` algorithm with a scikit-learn compatible API:

```python
import numpy as np
import pandas as pd

from pythomics.models import MINT

rng = np.random.default_rng(0)
n_samples = 120

X_dict = {
    "mRNA": pd.DataFrame(rng.normal(size=(n_samples, 500))),
    "Proteins": pd.DataFrame(rng.normal(size=(n_samples, 200))),
}
study = np.array([0] * 60 + [1] * 60)

model = MINT(n_components=2, keepA={"mRNA": [30, 30], "Proteins": [15, 15]})
model.fit(X_dict=X_dict, study=study)

print(model.loadings_["mRNA"].shape)   # (120, 2)
print(model.get_biomarkers("mRNA", comp=1).head())
new_variates = model.transform(X_dict)
```

See [docs/mint.md](docs/mint.md) for the full API, the design/penalty/tau
options, the MuonData integration and the reference to the R implementation.

## Quick start: annotation, LLM and PDF report

`pythomics.ai` annotates the selected biomarkers against public databases
(MyGene, UniProt, PubChem) and `pythomics.reports` renders a PDF report with
the tables, the figures and the narrative of an LLM:

```python
import os

from pythomics.ai import BioAnnotator, BioLLM
from pythomics.reports import BioReportPDF

# A dataframe with the selected biomarkers of every block:
# columns "id", "symbol", "loading" and "description"
biomarkers_dfs = {"mRNA": biomarkers_dataframe}

annotator = BioAnnotator()
llm = BioLLM(api_key=os.getenv("OPENROUTER_API_KEY"), provider="openrouter")

report = BioReportPDF(title="Multi-omic integration report")
report.generate_biomarkers_report(
    output_path="report.pdf",
    biomarkers_dfs=biomarkers_dfs,
    annotator_instance=annotator,
    biomarkers_plot_path=["loadings.png"],
    llm_instance=llm,
)
```

This part needs the `annot` and `llm` extras, and an API key in the
environment.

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

| Loader | Content |
| --- | --- |
| `load_linnerud()` | `exercise` and `physiological` blocks of the Linnerud study |
| `load_nutrimouse()` | `gene`, `lipid`, `diet` and `genotype` of the mouse study |
| `load_multidrug()` | `ABC_trans`, `compound` and `cell_line` of the multi-drug study |
| `load_liver_toxicity()` | `gene`, `clinic` and `treatment` of the liver study |
| `load_diverse_16S()` | `data_TSS`, `data_raw`, `taxonomy` and `indiv` of the 16S study |
| `load_breast_tcga()` | `train_blocks` / `test_blocks` and the subtypes of the breast TCGA study |
| `load_srbct()` | `gene` and `class_` of the small round cell tumour study |

## Documentation

| Document | Content |
| --- | --- |
| [docs/pls.md](docs/pls.md) | PLS, sPLS, PLS-DA, sPLS-DA: API, R verification, limitations |
| [docs/rcc.md](docs/rcc.md) | RCC and `tune_rcc`: API, plots, R-compatibility matrix |
| [docs/pca.md](docs/pca.md) | PCA with SVD/NIPALS, CLR, ILR and multilevel decompositions |
| [docs/pca_family.md](docs/pca_family.md) | sPCA, iPCA, siPCA and `tune_spca` |
| [docs/block.md](docs/block.md) | Native block models (DIABLO), `perf_block` and `tune_block_*` |
| [docs/mint.md](docs/mint.md) | MINT: multi-group integration with a scikit-learn API |
| [docs/perf_tune.md](docs/perf_tune.md) | `perf_*` and `tune_*`: cross-validation and model selection |
| [docs/plots.md](docs/plots.md) | Every `pythomics.visualizations` function and its R equivalence |
| [docs/rcc_verification_report.md](docs/rcc_verification_report.md) | Measured numerical verification of RCC against R/mixOmics |
| [docs/upstream_issue_plotLoadings_rcc.md](docs/upstream_issue_plotLoadings_rcc.md) | Upstream mixOmics issue on `plotLoadings` for `rcc` |

## Tests

The suite lives in `tests/` and is configured in `pytest.ini`. Two markers
control which tests run:

| Marker | Meaning |
| --- | --- |
| `r_oracle` | Compares in live with R/mixOmics through `rpy2` (needs R, `rpy2` and `mixOmics`) |
| `timing` | Benchmarks that are sensitive to the load of the machine |

```bash
# Everything that does not need R - this is what the CI runs
# (919 of the 1117 tests; the 198 others are excluded by their markers)
pytest -m "not r_oracle and not timing" -q

# The tests that compare in live with R/mixOmics
# Requires: R installed, `pip install -e ".[r]"` and the mixOmics package
pytest -m r_oracle -q

# The benchmarks
pytest -m timing -q

# A single module or a single test
pytest tests/pls_test.py -q
pytest tests/pls_test.py::test_specific_name -q

# With the verbose output and the durations of the slowest tests
pytest -m "not r_oracle and not timing" -v --durations=10
```

The same commands on Windows need a non-interactive backend for the plots:

```bash
set MPLBACKEND=Agg
pytest -m "not r_oracle and not timing" -q
```

The continuous integration runs the first command on every push and pull
request; see [`.github/workflows/tests.yml`](.github/workflows/tests.yml).

---

## License

pythomics is distributed under **AGPL-3.0-only**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

pythomics is a Python translation/derivative work of [mixOmics](https://github.com/mixOmics-org/mixOmics) (AGPL-3.0-only).

AGPL §13 note: if you modify pythomics and offer it to users interacting with it remotely through a computer network, you must offer those users access to the Corresponding Source of your modified version.
