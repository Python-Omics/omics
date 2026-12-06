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
