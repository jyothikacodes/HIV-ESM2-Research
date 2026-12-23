# Reproducibility Guide

## 1. Two Tiers of Reproducibility

| Tier | What Can Be Reproduced Directly From This Checkout | Requirements & Limitations |
| --- | --- | --- |
| **Tier 1: Offline Verification, Aggregate Tables, Figures & Unit Tests** | Reconciling all **EXP-401** (`results/summary/`, `results/statistics/`) and **EXP-402** (`results/exp402/`) CSVs, regenerating all 11 publication figures (`scripts/analysis/generate_publication_figures.py` & `scripts/exp402/generate_exp402_figures_and_validate.py`), parameter/gradient preflight checks, synthetic bootstrap smoke tests (`--smoke-test`), notebooks (`01`–`08`), and automated tests (`pytest -v tests/`). | Only this repository checkout and standard Python environment (`environment.yml`); **no raw HIVDB data, checkpoints, OOFs, or GPU required**. |
| **Tier 2: Full End-to-End Embedding Extraction, 5-Seed Training & Checkpoint Attention Extraction** | Extracting 650M ESM-2 embeddings, building unified Track A/B splits, training `EXP401_Joint` (`40` ckpts), baselines (`M01`, `M07`, `M06Max`), `EXP402_MHA_MeanMax` (`15` Track B ckpts), Stage 7 OOF evaluation, rare-mutation / denominator-sensitivity OOF evaluation (including recreating sample-level `sample_rarity_annotations.csv`), and 30-checkpoint GPU attention extraction. | Requires external Stanford HIVDB raw downloads in `data/raw/`, `fair-esm==2.0.0`, `~16–20 GB` disk for `.npy` tensors, and CUDA GPU (`>= 4–8 GB` VRAM for training; `~8 GB+` VRAM recommended for GPU attention extraction). **Split construction and Stage 7 OOF evaluation passed exact isolated reproduction (`v3.1.0` audit; code and numerical artifacts unchanged in `v3.1.1` and `v3.1.2`); full fresh-clone ESM-2 extraction, retraining, and GPU attention re-runs remain untested due to excluded private artifacts and external GPU memory contention.** |

## 2. Deterministic Controls & Environment Setup

```bash
conda env create -f environment.yml
conda activate hiv-esm2-research
# Optional: required only in Tier 2 to re-extract ESM-2 650M tensors from FASTA:
pip install -r requirements-esm2.txt
```

All stochastic scripts share the fixed five-seed schedule `[42, 123, 456, 789, 101112]` (`configs/exp401_config.json`, `configs/exp402_c1_config.json`), deterministic seeding (`set_deterministic_seed`), and SHA-256 provenance verification.

## 3. Tier 1 Verification Commands (Verified Offline in This Repo)

```bash
# EXP-401 offline verification & figures
python scripts/preprocessing/prepare_exp401_panels.py --preflight-check
python scripts/preprocessing/build_splits_and_audit.py --verify-only
python scripts/training/run_exp401_trainer.py --preflight-check
python scripts/training/run_matched_baselines.py --preflight-check
python scripts/evaluation/evaluate_exp401.py --smoke-test
python scripts/analysis/generate_publication_figures.py

# EXP-402 offline verification & figures
python scripts/exp402/run_exp402_trainer.py --preflight-check
python scripts/exp402/evaluate_exp402_stage7.py --smoke-test
python scripts/exp402/run_exp402_rare_mutation_eval.py --smoke-test
python scripts/exp402/generate_exp402_figures_and_validate.py

# Full repository test suite
pytest -v tests/
```

## 4. Tier 2 Reproduction Commands (Requires External HIVDB Data & GPU)

Every path resolves relative to `REPO_ROOT` or environment overrides (`HIV_RAW_DATA_DIR`, `HIV_ESM2_PROCESSED_DIR`, `HIV_ESM2_EMBEDDINGS_DIR`, `HIV_ESM2_SPLITS_DIR`, `HIV_ESM2_OUTPUT_DIR`):

```bash
# Step 1: Prepare panels, stacked ESM-2 embeddings, & unified Track B/A splits
python scripts/preprocessing/verify_preprocessing_pipeline.py
python scripts/preprocessing/prepare_exp401_panels.py --prepare-panels --extract-panel-embeddings
python scripts/preprocessing/build_splits_and_audit.py

# Step 2: Train EXP-401 comparators & EXP-402 Stage 7 Track B (5 seeds)
python scripts/training/run_exp401_trainer.py --model ALL --track ALL --execute-approved
python scripts/training/run_matched_baselines.py --baseline ALL --track ALL --execute-approved
python scripts/exp402/run_exp402_trainer.py --track track_b --execute-approved

# Step 3: Stage 7 & Rare-Mutation / Denominator-Sensitivity evaluation
python scripts/evaluation/evaluate_exp401.py --eval-out-dir outputs/exp401/results
python scripts/exp402/evaluate_exp402_stage7.py --exp402-oof-dir outputs/exp402/predictions --exp401-oof-dir outputs/exp401/predictions --out-dir outputs/exp402/results
python scripts/exp402/run_exp402_rare_mutation_eval.py --exp401-oof-dir outputs/exp401/predictions --exp402-oof-dir outputs/exp402/predictions --out-dir outputs/exp402/rare_mutation
python scripts/exp402/run_exp402_denominator_sensitivity.py --exp401-oof-dir outputs/exp401/predictions --exp402-oof-dir outputs/exp402/predictions --out-dir outputs/exp402/rare_mutation

# Step 4: Residue-attention extraction & uncertainty intervals (requires CUDA GPU + checkpoints)
python scripts/exp402/run_exp402_residue_interpretation.py
python scripts/exp402/compute_exp402_figure_uncertainty.py
```

## 5. Observed Audited Hardware Telemetry & Clean-Clone Tier-2 Assessment

- **Original Training Hardware:** NVIDIA H100 PCIe MIG `2g.20gb` (`float32`, CUDA `12.1`).
  - **EXP-401 Training:** `EXP401_Joint` peak VRAM `621.91 MiB` (`155.28` min Track B+A); `M01_Matched` `374.35` min (`720` checkpoints).
  - **EXP-402 Stage 7 Track B:** `EXP402_MHA_MeanMax` peak VRAM **`676.12 MiB`**, mean fold duration `119.15 s` (`26.8` min wall time across 15 folds); Stage 7 + uncertainty extraction peak GPU RAM fit within the `20 GB` MIG slice (`~5.3 GiB` host RAM if `cache_in_ram=True`).
- **Scope of the term "audit":** All verification reported here is **self-conducted** by the authors (internal reconciliation, split-invariant tests, and clean-directory re-execution of frozen-input stages). No third party has independently reproduced these results.
- **Released config vs. recorded `config_sha256` (known provenance gap):** [`results/exp402/stage7/stage7_run_summary.json`](../results/exp402/stage7/stage7_run_summary.json) records `config_sha256 = 3fded3c675d5057c...`, computed over the raw config bytes read at training time. The released [`configs/exp402_c1_config.json`](../configs/exp402_c1_config.json) hashes to `81d96244db840412...`, so **the recorded hash cannot be re-verified against the released config file**. The released file carries a post-run status annotation (`"stage": "STAGE7_FIVE_SEED_TRACK_B_COMPLETED"`), indicating it was edited after the campaign completed, but **substituting plausible pre-completion `stage` values does not reproduce the recorded hash**, so the exact byte-level difference is **not established**. Readers should treat `config_sha256` as a non-verifiable field. Substantive reproducibility does not depend on it: the split-level provenance (`split_sha256`, `master_sample_table_sha256`, `track_a/b_unified_folds` SHA-256) *is* independently re-verifiable and was confirmed bit-for-bit in the clean-directory assessment above.
- **Isolated Clean-Directory Assessment (`v3.1.0` Audit; Code & Results Unchanged in `v3.1.1` and `v3.1.2`):**
  - **Passed in Isolated Directory (CPU / Frozen Inputs):** Full Tier-1 suite (`30` pytest cases), raw HIVDB TSV-to-split generation (`prepare_exp401_panels.py --prepare-panels` + `build_splits_and_audit.py` producing bit-for-bit identical `track_a_unified_folds.csv` SHA-256 `f5a095ad...` and `track_b_unified_folds.csv` SHA-256 `392437ac...`), and full Stage 7 `B=10,000` bootstrap evaluation (`evaluate_exp402_stage7.py` reproducing all `7` Stage 7 tables under `results/exp402/stage7/` with `exact_equal=True`).
  - **Not Executed / Blocked:** End-to-end fresh-clone ESM-2 embedding extraction (`--extract-panel-embeddings`), multi-seed model retraining, rare-mutation OOF re-evaluation, and 30-checkpoint GPU attention extraction remain unexecuted in a fresh clone because (i) public checkouts exclude raw HIVDB TSVs, `.npy` embeddings, `.pt` checkpoints, and OOF CSVs, (ii) the Stage 7 benchmark campaign is frozen against retraining, and (iii) shared host MIG GPU occupancy left `1.42 GiB / 21.07 GiB` free VRAM at audit time.
