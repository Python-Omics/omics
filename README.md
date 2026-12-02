# Pythomics

Pythomics is a Python port of [mixOmics](https://mixomics.org/) (R/Bioconductor) for multivariate methods in multi-omics integration.

## Status

Work in progress. APIs and numerical parity are being validated against mixOmics.

## Tests

```bash
pytest -m "not r_oracle" -q
pytest -m r_oracle -q  # requires R, rpy2, mixOmics
```

## License

pythomics is distributed under **AGPL-3.0-only**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

pythomics is a Python translation/derivative work of [mixOmics](https://github.com/mixOmics-org/mixOmics) (AGPL-3.0-only).

AGPL §13 note: if you modify pythomics and offer it to users interacting with it remotely through a computer network, you must offer those users access to the Corresponding Source of your modified version.
