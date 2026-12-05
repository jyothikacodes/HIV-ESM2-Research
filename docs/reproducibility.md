# Reproducibility Guide

## 1. Two Tiers of Reproducibility

| Tier | What Can Be Reproduced Directly From This Repository | Requirements |
| --- | --- | --- |
| **Tier 1: Offline Verification, Analysis, Figures, & Notebooks** | All summary/statistical CSVs (`results/`), figure regeneration (`scripts/analysis/generate_publication_figures.py`), notebooks (`notebooks/01`–`08`), parameter/forward preflight checks, synthetic evaluator smoke tests, and unit tests (`tests/`). | Only repository checkout + Python packages (no raw HIVDB files or GPU required). |
| **Tier 2: Full End-to-End Embedding Extraction & 5-Seed Multi-Track Training** | Extracting 650M ESM-2 embeddings, building Track A/B unified splits, training `EXP401_Joint` (`40` checkpoints), `JointSharedNoDrugControl` (`40` checkpoints), `M01_Matched` (`720` checkpoints), `M07_Matched`, `M06Max_Matched`, and running `evaluate_exp401.py`. | Stanford HIVDB genotype-phenotype CSVs (external download), ~`16–20 GB` disk for `.npy` embeddings, GPU recommended (`>= 4 GB` VRAM sufficient for `EXP401_Joint` at batch size `64`). |

## 2. Deterministic Controls & Seeds

All stochastic runs use the fixed 5-seed schedule in [`configs/exp401_config.json`](../configs/exp401_config.json):
```json
"seeds": [42, 123, 456, 789, 101112]
```
Every neural fold seeds Python `random`, NumPy, and PyTorch CPU/CUDA RNGs via `set_deterministic_seed(seed)` in [`src/utilities/trainer_core.py`](../src/utilities/trainer_core.py), computes a SHA-256 `split_sha256` binding the exact outer fold assignments and `config_sha256` binding hyperparameters, and validates `.meta.json` sidecars before resuming.

## 3. Environment Setup

```bash
conda env create -f environment.yml
conda activate hiv-esm2-research
# Optional: only required if extracting raw ESM-2 embeddings from FASTA sequences
pip install -r requirements-esm2.txt
```

## 4. Tier 1 Verification Commands (Runs Without GPU or External Downloads)

```bash
# 1. Verify published Track A & Track B split integrity summary & panel bridge
python scripts/preprocessing/prepare_exp401_panels.py --preflight-check
python scripts/preprocessing/build_splits_and_audit.py --verify-only

# 2. Verify neural parameter counts (1,915,011 / 1,260,068 / 1,558,788) & gradients on CPU
python scripts/training/run_exp401_trainer.py --preflight-check
python scripts/training/run_matched_baselines.py --preflight-check

# 3. Verify aligned OOF validator, OOF calibration, and sequence-cluster bootstrap
python scripts/evaluation/evaluate_exp401.py --smoke-test

# 4. Regenerate all 7 publication figures in figures/
python scripts/analysis/generate_publication_figures.py

# 5. Execute all automated tests
pytest -v tests/
```

## 5. Tier 2 Full Training Commands (Once Raw HIVDB & Extracted Embeddings Are Placed in `data/`)

All directories resolve cleanly relative to repository root (or override via `HIV_RAW_DATA_DIR`, `HIV_ESM2_PROCESSED_DIR`, `HIV_ESM2_EMBEDDINGS_DIR`, `HIV_ESM2_SPLITS_DIR`, `HIV_ESM2_OUTPUT_DIR`):

```bash
# Step 1: Verify raw HIVDB sequence-mapping invariants (optional diagnostic)
python scripts/preprocessing/verify_preprocessing_pipeline.py

# Step 2: Prepare panel CSV/FASTA + crosswalk & extract stacked float32 ESM-2 tensors (requires fair-esm==2.0.0)
python scripts/preprocessing/prepare_exp401_panels.py --prepare-panels --extract-panel-embeddings

# Step 3: Build Track B (sequence-disjoint) and Track A (isolate-disjoint) unified folds
python scripts/preprocessing/build_splits_and_audit.py

# Step 4: Train primary EXP401_Joint and JointSharedNoDrugControl (Track B & Track A, 5 seeds)
python scripts/training/run_exp401_trainer.py --model ALL --track ALL --execute-approved

# Step 5: Train matched baselines (M01_Matched, M06Max_Matched, M07_Matched)
python scripts/training/run_matched_baselines.py --baseline ALL --track ALL --execute-approved

# Step 6: Compute aligned metrics and B=10,000 exact-sequence-cluster bootstrap tables (writes to outputs/exp401/results by default)
python scripts/evaluation/evaluate_exp401.py --eval-out-dir outputs/exp401/results
```

## 6. Hardware Used for Audited EXP-401 Runs

- **GPU:** NVIDIA H100 PCIe MIG `2g.20gb` (`float32` precision, peak VRAM **`621.91 MiB`** for `EXP401_Joint`, **`580.42 MiB`** for `JointSharedNoDrugControl`).
- **Observed Wall Time:** `155.28` min total for `EXP401_Joint` (`52.39` min Track B + `102.89` min Track A across 5 seeds), `143.87` min for `JointSharedNoDrugControl`, and `374.35` min for `M01_Matched` (`720` checkpoints).
- Because peak training VRAM is well under `1 GB`, any modern CUDA GPU (`>= 4–8 GB` VRAM) can reproduce training comfortably.
