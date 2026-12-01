# Pythomics

Pythomics is a Python port of [mixOmics](https://mixomics.org/) (R/Bioconductor) for multivariate methods in multi-omics integration.

## Status

Work in progress. APIs and numerical parity are being validated against mixOmics.

## RCC example

```python
from sklearn.datasets import load_linnerud
from pythomics.models import rcc
from pythomics.tools import tune_rcc

data = load_linnerud()
X, Y = data["data"].astype(float), data["target"].astype(float)
cv = tune_rcc(X, Y, validation="loo", grid1=[0.001, 0.1, 1], grid2=[0.001, 0.1, 1])
model = rcc(X, Y, ncomp=2, method="ridge", lambda1=cv.opt_lambda1, lambda2=cv.opt_lambda2)
model.print()
```

## Tests

```bash
pytest -m "not r_oracle" -q
pytest -m r_oracle -q  # requires R, rpy2, mixOmics
```

## License

pythomics is distributed under **AGPL-3.0-only**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

pythomics is a Python translation/derivative work of [mixOmics](https://github.com/mixOmics-org/mixOmics) (AGPL-3.0-only).

AGPL §13 note: if you modify pythomics and offer it to users interacting with it remotely through a computer network, you must offer those users access to the Corresponding Source of your modified version.
