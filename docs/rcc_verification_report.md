# Numerical verification of `rcc` / `tune_rcc` against R/mixOmics

Environment: Python 3.14, NumPy 2.5.4, SciPy 1.18.1, rpy2 3.6.9, joblib 1.6.0,
threadpoolctl 3.8.0, matplotlib 3.11.2; R 4.6.1 (ucrt), LAPACK 3.12.1. Clean-clone
validation used Python 3.13.7, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and
pytest 9.2.0.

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

## Defectos corregidos en esta iteración (D1-D8)

| ID | Defecto / causa raíz | Medida antes de corregir | Cobertura |
| --- | --- | --- | --- |
| D1 | `_safe_corr` dividía por `n` en vez de usar la normalización de Pearson; con `n=30` devolvía `1/30`. | Matriz 3x2 con `0.03333333` donde R/`np.corrcoef` dan `1.0` (ratio `1/30`). | `test_cor_pairwise_matches_numpy_and_handles_nan`, fixtures `cor_pairwise`. |
| D2 | `summary_rcc` imprimía, no lanzaba el error de cutoff alto, calculaba mal comunalidades/redundancia y devolvía `Rd` como escalar. | `Cm.X own` primera fila `[0.00132292, 0.00146226]` vs R `[0.85646266, 2.26272919]`; `Cm.X opp` `[0.00132292, 0.00146226]` vs R `[0.33563703, 0.33785134]`; `Rd.X own` `0.0010257898` vs R `[0.41031593, 0.41031593]`; cutoff `0.99` no erraba. | Tests de summary fixture/live; error exacto `"Cutoff value very high ..."`. |
| D3 | `cim_rcc` promediaba componentes y no reproducía `cor(X,bisect) @ t(cor(Y,bisect))`; `comp` no aceptaba todas las formas de R. | Primera celda `cim(comp=2)` `-0.0004548182` frente a la referencia R; el promedio cambiaba la escala. | `test_cim_matrix_matches_r`, `test_cim_cutoff_mapping_and_error_match_r`. |
| D4 | `plot_var_rcc` usaba `cor(X, variate_X)` en vez de `cor(X, orthogonalised(variates_X+variates_Y))`; el cutoff usaba `AND` en vez de `OR`. | Primera coordenada X no coincidía; referencia R `(x,y)=(-0.6894882601,-0.1809787049)`. | `test_plot_var_coordinates_match_r`, `test_plot_var_high_cutoff_raises_r_message`. |
| D5 | El variate XY se construía como `(vx[:,0], vy[:,1])` en vez de `(vx+vy)/2`. | `|corr|` con la referencia R `0.865578`; con la fórmula correcta `1.000000`. | `test_plot_indiv_coordinates_match_r` para `"XY-variate"`. |
| D6 | `plot_indiv_rcc` no reproducía el default `"multi"` de R, las etiquetas de bloque ni la semántica de los cuatro `rep_space`. | El panel único/etiquetas no coincidían con `plotIndiv.rcc`; `multi` no era el default. | Fixtures de los cuatro `rep_space`, test de `ax` con `multi`. |
| D7 | `plot_loadings`/`plotLoadings` eran alias de `plot_var`; R no tiene `selectVar.rcc` y su `plotLoadings.rcc` falla en 6.39.0. | `r.plot_loadings` dibujaba variables, no cargas; `plotLoadings(r, comp=1, block="X")` en R emitía `no applicable method for 'selectVar' ... class "rcc"`. | `test_loadings_match_r`, `test_loadings_are_sorted_and_respect_ndisplay`; fixture `notes.plotLoadings_rcc_error`. |
| D8 | `plot_rcc` no usaba el vector completo de correlaciones ni validaba `type`/`scree_type`; faltaban validaciones de `mapping`, `comp` y prefijos únicos. | Tipos inválidos y `scree_type` no erraban; `mapping`/`comp` inválidos no seguían los mensajes de R. | `test_plot_rcc_validates_arguments`, `test_cim_matrix_legacy_comp_and_validation`, `test_summary_accepts_unique_prefix_and_rejects_ambiguous_input`. |

## Applied changes

- `pythomics/models/rcc_utilities.py`: added pairwise-complete
  `cor_pairwise()` (R `cor(..., use="pairwise")`) and kept `_safe_corr` as a
  compatibility alias.
- `pythomics/models/rcc_methods.py`: rewrote summary/cim/plotVar/plotIndiv/
  plot/loadings helpers; removed printing from computations; added pure
  coordinate/matrix helpers and R-style validation/messages.
- `pythomics/models/rcc.py`: `RCCResult` delegates to the corrected helpers,
  adds `__str__`, `loadings_rcc()`, `variable_coordinates()`,
  `individual_coordinates()` and `cim_matrix()`, and no longer aliases
  `plot_loadings` to `plot_var`.
- `tests/comparison/r_reference/generate_rcc_fixtures.R` and
  `rcc_fixtures.json`: added `methods` fixtures (summary, cim, plotVar,
  plotIndiv, loadings, R bug notes) and `cor_pairwise` NaN/zero-variance cases
  without changing previous fields (verified diff `0.0` outside new keys).
- `tests/comparison/rcc_methods_vs_r_fixture_test.py` and
  `tests/comparison/rcc_methods_vs_r_test.py`: new fixture-based (no R) and live
  `r_oracle` tests; `tests/rcc_methods_test.py` extended with pure/error/API
  cases.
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
| P3 | Done | Clean clone at `C:\Users\Mario\AppData\Local\Temp\opencode\omics-clean-rcc-methods`; Python 3.13.7 venv, `pip install -e ".[dev,viz]"`, `pytest -m "not r_oracle" -q` → **285 passed, 5 skipped, 11 deselected, 1 xfailed** (42.55 s). The dataset-dependent `mint_r_vs_python_datasets_test.py` skips as designed. |
| P4 | Done | Added `tests/tune_rcc_test.py` (default grid, shape, deterministic LOO, serial==parallel with the same seed, invalid folds, `tune(method=...)`, validation prefixes, NaN). |
| P5 | Done | Added `.github/workflows/tests.yml`: Python 3.13, `pip install -e ".[dev,viz]"`, `MPLBACKEND=Agg`, `pytest -m "not r_oracle" -q`. |
| P6 | Done | `RCCResult` includes `call`, `names`, `print()`, `str()`, `summary()`, `plot()`, `plot_indiv/plotIndiv()`, `plot_var/plotVar()`, `plot_loadings/plotLoadings()` (ordered bars), `cim()`, plus pure coordinate/matrix helpers; `TuneRCCResult` includes `print()/summary()`. |
| P7 | Done | RCC summary/plotVar/plotIndiv/cim/loadings now match R fixtures to `1e-8` (or live R) and are exposed by `RCCResult`; existing `plot_cim/plot_biomarkers/plot_pca` remain untouched. |

## Part 4 cleanup (behavior-preserving)

- `pythomics/visualizations/scatter.py`: removed unused `from scipy.stats import alpha`.
- `pythomics/__init__.py`: `__version__` now reads installed metadata via
  `importlib.metadata.version("pythomics")`, with `0.1.0a1` fallback outside an
  installation.
- `pythomics/visualizations/_utils.py`: new shared `get_cross_corr()`; removed the
  identical duplicates from `circos.py` and `relevance_network.py` (verified
  output difference `0.0`).
- `pythomics/tools/perf.py`: documented the unused `dist` argument and emit a
  `RuntimeWarning` only when a non-default value is passed; prediction distances
  remain unimplemented.
- Python floor measurement: `vermin 1.9.2 --no-tips -v --versions pythomics`
  reports **minimum 3.8** (driven by `importlib.metadata`), with per-file range
  3.5–3.8. `requires-python = ">=3.13"` and CI are intentionally unchanged:
  Python 3.10/3.11 interpreters are not available locally, and the declared
  dependency floor is higher than the syntax floor.

## Verification run

Baseline before this iteration:

- `pytest tests/ -q`: **271 passed, 1 skipped, 2 xfailed** (151.72 s).
- `pytest -m r_oracle -q`: **8 passed, 265 deselected, 1 xfailed** (82.64 s).

After the RCC methods fix:

- `pytest tests/ -q`: **323 passed, 1 skipped, 2 xfailed** (96.16 s).
- `pytest -m r_oracle -q`: **10 passed, 315 deselected, 1 xfailed** (28.32 s).
- `pytest tests/rcc_methods_test.py tests/comparison/rcc_methods_vs_r_fixture_test.py -q`: **53 passed**.
- `pytest -m r_oracle tests/comparison/rcc_methods_vs_r_test.py -q`: **2 passed**.
- `python -m compileall -q pythomics tests`: OK.
- Fixture regeneration preserved all previous fields exactly (`0.0` difference outside new `methods`/`cor_pairwise` keys).
- Clean clone Python 3.13.7: `pytest -m "not r_oracle" -q` → **285 passed, 5 skipped, 11 deselected, 1 xfailed** (42.55 s).
- After Part 4 cleanup: `pytest tests/perf_test.py -q` → **11 passed**; full local suite →
  **322 passed, 1 failed, 1 skipped, 2 xfailed** (93.90 s). The failure is the
  environment-sensitive timing assertion `time_gram_form > 1.5` in
  `test_linear_algebra_scales_as_p2_vs_p` (observed slopes 1.416 and 1.409 on
  repeat); it is unrelated to the RCC methods or cleanup changes and the
  threshold was not modified.
