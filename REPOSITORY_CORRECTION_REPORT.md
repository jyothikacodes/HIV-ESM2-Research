# Repository Correction Report (`upgrade/exp401-publication-ready`)

This report documents the four minor corrections applied on branch `upgrade/exp401-publication-ready` in response to `FINAL_PUBLICATION_READINESS_AUDIT.md`, while preserving `main` (`8fc6aa7590093db376406dd82b87d248ab75c7e0`), all original EXP-401 results/models, historical archives, and all six protected research workspaces without commits or pushes.

---

## 1. Change Inventory, Evidence & Verification

| # | Audit Finding | Files Modified / Added | Evidence & Fix Applied | Verification Outcome |
| --- | --- | --- | --- | --- |
| **1** | **Truncated commit hash typo & upstream module provenance clarity** | [`REPOSITORY_UPGRADE_REPORT.md`](REPOSITORY_UPGRADE_REPORT.md), [`docs/architecture.md`](docs/architecture.md) | Fixed duplicated suffix in `HIV-ESM2-EnhancedResearch` `HEAD` (`761138e5b762e883eccadd51d7670a71f2eacdc1`, verified via `git rev-parse HEAD`) and added a module provenance table in `docs/architecture.md` distinguishing upstream `v1.0.2` helpers from original `EXP-401` and exploratory `EXP-402` modules. | **PASS** (`git rev-parse` verified; `test_all_local_markdown_links_resolve` passed) |
| **2** | **`.gitignore` missing local Tier-2 split and output directories** | [`.gitignore`](.gitignore) | Added `data/splits/` and `outputs/` so local Tier-2 runs matching [`configs/exp401_config.json`](configs/exp401_config.json) defaults cannot leave untracked `master_sample_table.csv` or local OOF CSVs. | **PASS** (Verified via new assertions in [`tests/test_repo_integrity.py`](tests/test_repo_integrity.py)) |
| **3** | **Scientific wording precision on Track A `EFV` and Seed-42 vs Ensemble `RPV` ECE** | [`docs/limitations.md`](docs/limitations.md), [`README.md`](README.md) | Clarified in `docs/limitations.md` that non-significance after `m=18` Holm applies to **Track B** whereas on **Track A** `M01_Matched` beats `EXP401_Joint` on `EFV` (`0.98459` vs `0.97902`, `delta=-0.00557`, `p_holm=0.0036`); tagged `RPV` `ECE=0.12857` in `README.md` as `seed 42` alongside the 5-seed ensemble values (`ECE=0.09321`, recalibrated `0.07306`; `DDI` ensemble `PR-AUC=0.63286`). | **PASS** (Matches `PAIRED_PER_DRUG_COMPARISONS.csv` and `PER_DRUG_METRICS.csv` exactly; README reconciliation check passed) |
| **4a** | **Tier-2 preprocessing-to-panel-`.npy` bridge gap** | [`scripts/preprocessing/prepare_exp401_panels.py`](scripts/preprocessing/prepare_exp401_panels.py), [`scripts/preprocessing/build_splits_and_audit.py`](scripts/preprocessing/build_splits_and_audit.py), [`README.md`](README.md), [`docs/reproducibility.md`](docs/reproducibility.md), [`data/README.md`](data/README.md) | Inspected the original panel extraction and crosswalk implementations (`reconstruct_sequences_from_positions`, `save_fasta`, `valid_mask`, crosswalk accounting, `extract_reference_embeddings`, and `build_splits_and_audit`). Implemented `prepare_exp401_panels.py` (`--prepare-panels`, `--extract-panel-embeddings`, `--preflight-check`) generating `{PI,NRTI,NNRTI}_{sequences.fasta,phenotypes.csv}`, `crosswalk_sample_to_sequence.csv`, and stacked `float32` `(N, 99/240, 1280)` panel + reference tensors; aligned `build_splits_and_audit.py` to exclude 0-label samples, set `protein` (`PI`/`RT`), and match original stratification. Updated Tier-2 docs cleanly without claiming external raw Stanford HIVDB download automation or `fair-esm` pre-installation. | **PASS** (`prepare_exp401_panels.py --preflight-check` passed; end-to-end synthetic raw->panels->crosswalk->Track A/B splits verified in [`tests/test_evaluation_and_results.py`](tests/test_evaluation_and_results.py)) |
| **4b** | **Evaluator CSV output & column-name parity** | [`scripts/evaluation/evaluate_exp401.py`](scripts/evaluation/evaluate_exp401.py), [`tests/test_evaluation_and_results.py`](tests/test_evaluation_and_results.py) | Aligned `evaluate_exp401.py` 1:1 with the audited EXP-401 evaluation outputs (`EVALUATION_SUMMARY.csv`, `CALIBRATION_SUMMARY.csv`, `SEED_LEVEL_METRICS.csv`, `ENSEMBLE_METRICS.csv`, `PER_DRUG_METRICS.csv`, `PER_FOLD_METRICS.csv`, `PAIRED_COMPARISONS.csv` primary+ensemble, `PAIRED_ISOLATE_SENSITIVITY.csv`, `PAIRED_LOW_SAMPLE_COMPARISONS.csv` all comparators, `PAIRED_PER_DRUG_COMPARISONS.csv`, `PAIRED_FAMILY_MANIFEST.csv`, and `reliability_bins_{track}.csv`) using exact matching column names (`macro_roc_auc`, `macro_ece_recalibrated`, etc.) without touching `results/`. | **PASS** (`evaluate_exp401.py --smoke-test` verified exact column header equality across all `11` CSV schemas in a temporary directory) |

---

## 2. Preservation & Integrity Outcomes

- **Original EXP-401 Results Unchanged:** Direct SHA-256 checks across all `10` copied EXP-401 result CSVs and `data/derived/exp401_split_verification_summary.json` confirmed `100%` bit-for-bit identity with the audited EXP-401 workspace. Raw OOF recomputations across all `50` original OOF files (`0.95319 +/- 0.00245` / `0.96129` Track B; `0.95748 +/- 0.00129` / `0.96412` Track A) and model weight-transfer forward/loss diffs (`0.00e+00`) remain exact.
- **Test Suites:**
  - `python3 -B -m unittest discover -s tests -p "test_unified_preprocessing.py" -v`: `14/14` passed.
  - `pytest -v tests/`: `25/25` passed.
- **Branch & Protected Workspaces:**
  - `main` remains unmodified at `8fc6aa7590093db376406dd82b87d248ab75c7e0`; active branch is `upgrade/exp401-publication-ready` with zero commits, merges, or pushes executed.
  - Zero file drift and identical Git `HEAD`s verified across all six protected workspaces (`HIV-ESM2-Enhanced`, `HIV-ESM2-EnhancedResearch`, `EXP304_OFFLINE_CLOSEOUT_2026-12-02`, `EXP304_INDEPENDENT_VERIFICATION_2026-12-02`, primary EXP-401 workspace, and exploratory EXP-402 workspace).

---

## 3. Ready for Maintainer Review

All four audit corrections and verification runs are complete. Awaiting explicit maintainer approval before staging, committing on `upgrade/exp401-publication-ready`, merging, or pushing.
