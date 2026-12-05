# Repository Upgrade Report: `HIV-ESM2-Research` (`v3.0.0` / EXP-401)

## 1. Branch Protection & Git Safety Summary

- **Original Published `main` Preserved:** `main` remains completely unmodified at `8fc6aa7590093db376406dd82b87d248ab75c7e0`.
- **Development Branch:** All upgrades were authored strictly on an isolated development branch (`upgrade/exp401-publication-ready`) inside a fresh clone of `https://github.com/jyothikacodes/HIV-ESM2-Research.git`.
- **No Remote Mutations:** No pushes, force-pushes, merges into `main`, tag deletions, or tag overwrites were executed. Publishing to GitHub remains gated on explicit maintainer review and approval.
- **Zero Drift Across All Six Protected Workspaces:** Verified automatically via size, nanosecond mtime, file inventory, and Git `HEAD` checks before and after the upgrade:
  1. `HIV-ESM2-Enhanced` (`1,160` files, `HEAD=39e99620230f0a6c0e3b241d0ef5d9712b75a540`): **0 drift**
  2. `HIV-ESM2-EnhancedResearch` (`124` files, `HEAD=761138e5b762e883eccadd51d7670a71f2eacdc1`): **0 drift**
  3. `EXP304_OFFLINE_CLOSEOUT_2026-12-02` (`12` files): **0 drift**
  4. `EXP304_INDEPENDENT_VERIFICATION_2026-12-02` (`9` files): **0 drift**
  5. Primary EXP-401 source & audit workspace (`2,135` files): **0 drift**
  6. Exploratory EXP-402 pilot workspace (`45` files): **0 drift**

---

## 2. Structural & Codebase Reorganization Summary

| Component | Key Files Added / Upgraded | Purpose |
| --- | --- | --- |
| **README & Citation** | [`README.md`](README.md), [`CITATION.cff`](CITATION.cff), [`LICENSE`](LICENSE) | Publication-grade entry point modeled on Hayden Farquhar's clarity while preserving original `MIT` dual attribution and `v3.0.0` citations (no fabricated DOIs or `.zenodo.json`) |
| **Portable Configuration** | [`configs/exp401_config.json`](configs/exp401_config.json), [`configs/exp402_c1_exploratory_config.json`](configs/exp402_c1_exploratory_config.json), [`src/utilities/paths.py`](src/utilities/paths.py) | Repository-relative defaults with environment variable & CLI overrides; zero hardcoded machine paths |
| **Models & Training** | [`src/models/joint_multidrug.py`](src/models/joint_multidrug.py), [`src/models/matched_baselines.py`](src/models/matched_baselines.py), [`src/models/exp402_c1_exploratory.py`](src/models/exp402_c1_exploratory.py), [`src/utilities/trainer_core.py`](src/utilities/trainer_core.py), [`src/data/joint_dataset.py`](src/data/joint_dataset.py) | `JointMultidrugModel` (`1,915,011` params), `JointSharedNoDrugControl` (`1,260,068`), `M01_Matched` (`1,558,788`/drug), `M06Max_Matched`, `M07_Matched`, exploratory `EXP402MHAMeanMax` (`2,112,646`), deterministic `85/15` val splits, SHA-256 provenance sidecars |
| **Evaluation & Interpretability** | [`src/evaluation/cluster_bootstrap.py`](src/evaluation/cluster_bootstrap.py), [`src/interpretability/mechanism_decomposition.py`](src/interpretability/mechanism_decomposition.py) | Aligned OOF validation, OOF Platt recalibration & Youden thresholds, $B=10{,}000$ exact-sequence (`K=4,017`) & isolate (`K=4,373`) cluster bootstrap, Holm-Bonferroni correction, mechanistic causal decomposition |
| **CLI Scripts** | [`scripts/preprocessing/build_splits_and_audit.py`](scripts/preprocessing/build_splits_and_audit.py), [`scripts/training/run_exp401_trainer.py`](scripts/training/run_exp401_trainer.py), [`scripts/training/run_matched_baselines.py`](scripts/training/run_matched_baselines.py), [`scripts/evaluation/evaluate_exp401.py`](scripts/evaluation/evaluate_exp401.py), [`scripts/analysis/generate_publication_figures.py`](scripts/analysis/generate_publication_figures.py) | Reproducible Tier-1 verification (`--verify-only`, `--preflight-check`, `--smoke-test`) and Tier-2 multi-seed training/evaluation workflows; preserved `v2.2.0` scripts relocated cleanly to `scripts/{preprocessing,training}/` |
| **Audited Results** | [`results/summary/`](results/summary/), [`results/per_drug/`](results/per_drug/), [`results/calibration/`](results/calibration/), [`results/statistics/`](results/statistics/), [`results/performance/`](results/performance/), [`results/historical/`](results/historical/), [`results/exploratory_exp402/`](results/exploratory_exp402/), [`data/derived/exp401_split_verification_summary.json`](data/derived/exp401_split_verification_summary.json) | Audited EXP-401 tables cleanly separated from `v2.2.0` historical archives (`historical/`) and incomplete Stage-6 `EXP-402` single-seed pilot (`exploratory_exp402/`); large `.npy`/`.pt`/raw HIVDB files omitted |
| **Publication Figures** | [`figures/`](figures/) (`fig1`–`fig7`, 300 DPI) + [`figures/README.md`](figures/README.md) | Programmatically rendered directly from `results/` & `data/derived/` and visually verified for zero text overlap |
| **Documentation** | [`docs/`](docs/) (`methodology.md`, `experimental_design.md`, `data_dictionary.md`, `evaluation_protocol.md`, `statistical_analysis.md`, `reproducibility.md`, `limitations.md`, `experiment_history.md`, `architecture.md`, `DATA_AVAILABILITY.md`) | Complete technical protocol, Track A vs Track B disclosures, statistical methodology, limitations, and negative/nuanced results |
| **Executed Notebooks** | [`notebooks/`](notebooks/) (`01`–`08`) | All 8 Jupyter notebooks executed end-to-end (`nbconvert --execute`) against verified artifacts & CPU tests |

---

## 3. Verified Scientific Source-of-Truth Highlights

- **Primary Track B (Exact-Sequence-Disjoint, $K=4{,}017$, $0$ seq crossings):**
  - 5-Seed Mean ± SD Macro AUROC: `EXP401_Joint` **`0.95319 ± 0.00245`**, `JointSharedNoDrugControl` `0.94798 ± 0.00371`, `M07_Matched` `0.94679 ± 0.00048`, `M01_Matched` `0.94435 ± 0.00294`, `M06Max_Matched` `0.94134` (Seed 42).
  - 5-Seed Ensemble Macro AUROC: `EXP401_Joint` **`0.96129`**, `JointSharedNoDrugControl` `0.95698`, `M01_Matched` `0.95364`, `M07_Matched` `0.94719`.
  - Sequence-Cluster Bootstrap ($B=10{,}000$, Holm $m=4$): `EXP401_Joint` outperforms all 4 comparators (`p_Holm <= 0.0030`), confirmed under isolate-cluster sensitivity ($K=4{,}373$, all `p_Holm = 0.0008`).
- **Secondary Track A (Isolate-Disjoint Only, $K=4{,}373$, `142` cross-fold sequences):**
  - 5-Seed Mean ± SD: `EXP401_Joint` `0.95748 ± 0.00129`, `Control` `0.95254 ± 0.00264`, `M07` `0.95004 ± 0.00017`, `M01` `0.94692 ± 0.00320`. Track A 5-Seed Ensemble: **`0.96412`**.
- **Explicit Scientific Caveats Documented:** Track A vs Track B distinction, absence of `PtID` patient IDs, `RPV` shared-backbone attribution vs ~`3×` SD reduction (`p_Holm=0.0820` vs `M01_Matched`), non-dominance on `EFV`/`ETR`/`AZT`/`3TC`, calibration tradeoffs (raw vs OOF Platt-recalibrated ECE), non-comparability with Farquhar's `0.968` ROC-AUC, and incomplete single-seed status of `EXP-402` Stage 6 (`0.95860`, blocked before Stage 7 by host NVML outage).

---

## 4. Verification Summary

- `python3 -B -m unittest discover -s tests -p "test_unified_preprocessing.py" -v`: **`14/14` passed**.
- `pytest -v tests/`: **`24/24` passed** (preprocessing, model parameter counts & padding/masking invariants, causal decomposition, cluster bootstrap, README reconciliation, link checking, figure & executed notebook checks, zero hardcoded paths / forbidden raw artifacts).
- All 8 notebooks (`01`–`08`) executed end-to-end (`exit code 0`).
- All 7 figures regenerated programmatically and inspected.
- Notice `src/evaluation/statistical_comparison.py` also received a 1-line typing fix (`from typing import Any`) discovered during evaluation smoke testing.

---

## 5. Recommended Next Steps for Maintainer

1. Review `git status`, `git diff main`, and the rendered artifacts on `upgrade/exp401-publication-ready`.
2. Commit cleanly on `upgrade/exp401-publication-ready` (or merge to `main` via PR only when ready) and push once explicitly approved.
