# Numerical verification of `rcc` / `tune_rcc` against R/mixOmics

Environment: Python 3.14, NumPy 2.5.4, SciPy 1.18.1, rpy2 3.6.9, joblib 1.6.0,
threadpoolctl 3.8.0, matplotlib 3.11.2; R 4.6.1 (ucrt), LAPACK 3.12.1.

R/mixOmics reference: commit `b46a71a431d95435da6578ea4652b5e7dec69132`
(`2026-11-30 13:52:16 +1100`, `Version 6.39.0` in `DESCRIPTION`), installed from
`C:\Users\Mario\Downloads\github\mixOmics` into the R user library and verified
through `rpy2` as `mixOmics 6.39.0`. `R/rcc.R` and `R/tune.rcc.R` are unchanged
in that commit; regenerating the fixtures against 6.36.0 produced a maximum
difference of `0.0` outside `meta`.

| Item | Result | Evidence / decision |
| --- | --- | --- |
| A1 · SVD sign | Explained, not a precision error | In `nutrimouse` loo, only 1/40 folds of cell `(0.001,0.001)` picks the opposite sign; aligned loadings agree to `1.1e-12` and `cond(Cxx)≈1e5`. Forcing R's sign reduces the score difference to `1.2e-12`. Because `Mfold` concatenates scores without centering, the sign can change the score: `normalize_sign=False` is added (off by default). |
| A2 · Mfold split | Fixed | R uses `split(sample(n), rep(1:M, length=n))` → `perm[i::M]` (interleaved), not `np.array_split`. With the same permutation and `folds_list`, Python/R agree to `3.4e-13`. |
| A3 · NaN in blocks | Fixed | R imputes to 0 **inside each fold** and keeps the change for subsequent folds. Before: diff `7.67e-2`; after: exact agreement on the `nan_mfold` toy case. |
| A4 · optimum/NA | Fixed | Ties → first `expand.grid` cell. NaN cells are ignored with `nanargmax`; R propagates NA and degenerates. If all are NaN: explicit `ValueError`. |
| A5 · fixtures | Done | `tests/comparison/r_reference/generate_rcc_fixtures.R` generates `rcc_fixtures.json` with data, `tune_loo`, `tune_loo_normalized`, `rcc` outputs, `explained_variance` and `nan_mfold`. NAs serialized as `null`. `meta` includes `mixomics_commit=b46a71a431d95435da6578ea4652b5e7dec69132`. |
| A6 · `rcc` | Equivalent | 8 cases (linnerud/nutrimouse, ridge/shrinkage): correlations to `~5e-15`, loadings and variates to `~1e-14`, lambdas to `~8e-16`. Ridge `0` on nutrimouse fails Cholesky on both sides. |
| A7 · `explained_variance` | Equivalent | With given variates and injected NaNs: maximum diff `0.000e+00` against `mixOmics:::explained_variance`. |
| C1 · serial vs parallel | Verified | Linnerud loo (25 cells): 0.37 s serial / 3.93 s with 2 workers. Nutrimouse Mfold (100 cells): 2.85 s / 0.79 s, same score `0.722631`. |
| C2 · joblib dependency | Verified | scikit-learn already requires `joblib>=1.4.0`; the explicit declaration adds no real cost. |
| C3 · Windows spawn | No failure observed | `no_guard.py` finished correctly with loky and 2 PIDs; the `if __name__ == "__main__":` recommendation is documented, not a bug. |
| C4 · BLAS threads | No degradation | Main process: OpenBLAS with 8 threads; workers: 4 each with `n_jobs=2`. |

## Applied changes

- `pythomics/tools/tune_rcc.py`: interleaved split, `folds_list` (0-based, with
  priority), R-style local NaN mutation, optional `normalize_sign` and a clear
  error when all scores are NaN. Previous defaults kept intact.
- `tests/comparison/r_reference/generate_rcc_fixtures.R` and `rcc_fixtures.json`:
  fixtures versioned against mixOmics
  `b46a71a431d95435da6578ea4652b5e7dec69132` (6.39.0) on R 4.6.1/LAPACK 3.12.1.
- `tests/comparison/rcc_vs_r_test.py`,
  `tests/comparison/tune_rcc_vs_r_test.py`,
  `tests/comparison/tune_rcc_vs_r_fixture_test.py`: fixture-based tests and live
  tests marked `r_oracle`.
- `pytest.ini`: `r_oracle` marker.
- `docs/rcc.md`: A1-A4 corrections, C1-C4 notes and usage/verification guide.
- `tests/comparison/rcc_r_vs_python.py` and
  `tests/comparison/rcc_r_vs_python.ipynb`: reproducible comparison with CSV
  tables and plots in `results/rcc_r_vs_python/` (they do not replace pytest).

## P1-P7 status (closure)

| Item | Status | Evidence |
| --- | --- | --- |
| P1 | Done | `docs/rcc.md` rewritten with `docs/mint.md`-style sections (installation, quick start, signature, hyperparameters, attributes, methods, algorithm, compatibility, limitations, errors, references); `docs/rcc_verification_report.md` versioned. |
| P2 | Done | mixOmics `b46a71a431d95435da6578ea4652b5e7dec69132` installed and verified by R/rpy2; fixtures regenerated with `mixomics_commit` in `meta`; numerical diff vs 6.36.0 fixtures = `0.0`. |
| P3 | Partial | `mint_r_vs_python_datasets_test.py` calls `pytest.skip` when the dataset is missing; full validation in a temporary clean clone was not run. |
| P4 | Done | Added `tests/tune_rcc_test.py` (default grid, shape, deterministic LOO, serial==parallel with the same seed, invalid folds, `tune(method=...)`, validation prefixes, NaN). |
| P5 | Done | Added `.github/workflows/tests.yml`: Python 3.13, `pip install -e ".[dev,viz]"`, `MPLBACKEND=Agg`, `pytest -m "not r_oracle" -q`. |
| P6 | Done (base) | `RCCResult` includes `call`, `names`, `print()`, `summary()`, `plot()`, `plot_indiv/plotIndiv()`, `plot_var/plotVar/plot_loadings/plotLoadings()`, `cim()`; `TuneRCCResult` includes `print()/summary()`. |
| P7 | Done (base) | RCC plots implemented in `pythomics/models/rcc_methods.py` and exposed by `RCCResult`; existing `plot_cim/plot_biomarkers/plot_pca` are untouched. |

## Verification run

- `pytest tests/comparison/rcc_vs_r_test.py tests/comparison/tune_rcc_vs_r_test.py tests/comparison/tune_rcc_vs_r_fixture_test.py -q`: **70 passed, 2 xfailed**.
- `pytest tests/ -q`: **259 passed, 1 skipped, 2 xfailed** (before P6/P7).
- `pytest -m r_oracle -q`: **8 passed, 1 xfailed, 253 deselected**.
- `pytest tests/rcc_methods_test.py tests/tune_rcc_test.py -q`: **12 passed, 1 warning** (NaN warning in a synthetic case, later filtered).
- `pytest -m "not r_oracle" -q`: **263 passed, 1 skipped, 9 deselected, 1 xfailed**.
- `python -m compileall -q pythomics tests`: OK.
