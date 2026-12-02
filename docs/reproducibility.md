# Reproducibility Guide

This guide distinguishes what is verified in the current working tree from workflows that require external Stanford HIVDB raw data, untested third-party ML installations, or remain non-reproducible from the curated repository alone.

## 1. Standard-Library Synthetic Unit Tests (No Raw Data or ML Stack Required)

The unified preprocessing module ([src/preprocessing/unified_preprocessing.py](../src/preprocessing/unified_preprocessing.py)) uses only the Python standard library.

All 14 preprocessing unit tests pass in the current working tree using only the Python standard library. Verification from a fresh Git clone has not yet been performed.

```bash
python3 -B -m unittest discover -s tests -p "test_unified_preprocessing.py" -v
```

These tests use inline synthetic isolate records and do **not** test raw-to-derived reconstruction on Stanford HIVDB flat files.

## 2. Three-Tier Dependency Structure & Compatibility Status

Dependencies are separated into three tiers so lightweight users do not install plotting, XGBoost, or GPU/ESM-2 packages unnecessarily:

1. **Tier 1 — Standard-library preprocessing & tests:** Python 3 stdlib only (`unified_preprocessing.py`, `verify_preprocessing_pipeline.py`, `test_unified_preprocessing.py`). Verified in the current working tree (`14/14` passing).
2. **Tier 2a — Mandatory CPU biological baseline (`scripts/run_biological_baselines.py`):** Listed in [requirements.txt](../requirements.txt) and [environment.yml](../environment.yml) (`numpy>=1.26,<3.0`, `pandas>=2.0,<3.0`, `scikit-learn>=1.4.0,<2.0`, `scipy>=1.11,<2.0`, `tqdm>=4.65,<5.0`).
   - *Why these bounds:* `scikit-learn>=1.4.0` is required by `root_mean_squared_error` in `run_biological_baselines.py`; `pandas<3.0` avoids untested `pandas 3.0` Copy-on-Write / string-dtype breaking changes in legacy data-processing code; `tqdm` is imported at top level by `src/feature_engineering.py` (via `src/data_processing.py`).
3. **Tier 2b — Optional CPU plotting, FASTA, and XGBoost extras:** Commented in [requirements.txt](../requirements.txt) and [environment.yml](../environment.yml) (`matplotlib>=3.6.0,<4.0` for `'seaborn-v0_8-whitegrid'`, `seaborn>=0.12,<1.0`, `xgboost>=2.0,<4.0`, `biopython>=1.81,<2.0` for `load_fasta`).
4. **Tier 3 — Optional ESM-2 embedding / PyTorch GPU workflow:** Separated into [requirements-esm2.txt](../requirements-esm2.txt) (`fair-esm==2.0.0`), with hardware-specific PyTorch installation kept separate from CPU requirements:
   ```bash
   # CPU-only PyTorch (install before requirements-esm2.txt):
   pip install "torch>=2.0,<3.0" --index-url https://download.pytorch.org/whl/cpu

   # CUDA-enabled PyTorch (match index to your local driver;
   # do NOT configure CUDA 11.8 with PyTorch >=2.5 / 2.12.0):
   pip install "torch>=2.0,<3.0" --index-url https://download.pytorch.org/whl/cu126
   # Or on CUDA 11.8 systems, use PyTorch <=2.4.x:
   # pip install "torch>=2.0,<2.5" --index-url https://download.pytorch.org/whl/cu118

   pip install -r requirements-esm2.txt
   ```

> [!WARNING]
> **Untested Installation & Compatibility Risks:**
> - Neither [environment.yml](../environment.yml), [requirements.txt](../requirements.txt), nor [requirements-esm2.txt](../requirements-esm2.txt) has been tested via a clean-environment installation (`torch`, `esm`, `sklearn`, `xgboost`, `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `Bio`, `tqdm` are not installed in the verification environment).
> - **Legacy `fair-esm==2.0.0` note:** `fair-esm==2.0.0` is an archived 2022 release; runtime compatibility with NumPy `2.x` or newer PyTorch `2.x` releases has not been verified here (pin `numpy>=1.26,<2.0` if NumPy 2.x issues occur).
> - **Legacy notebook spec:** Legacy Colab notebook specs are excluded from the focused public release and are likewise untested.

## 3. Raw Data & Historical Benchmark Reproduction Boundaries

Raw Stanford HIVDB flat files are not distributed in this repository (see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)).

1. **Raw-to-derived preprocessing (`PI_DataSet.txt`, `NRTI_DataSet.txt`, `NNRTI_DataSet.txt` required):**
   Place raw files in `data/raw/` or point `HIV_RAW_DATA_DIR` to them, then run:
   ```bash
   python3 -B scripts/verify_preprocessing_pipeline.py
   ```
   *(Pure Python stdlib; not executed in this repository without external raw HIVDB files.)*
2. **Historical ungrouped biological baselines (ATV, TDF, EFV; `data/raw/` required):**
   ```bash
   python3 -B scripts/run_biological_baselines.py
   ```
   *(Requires Tier 2 CPU packages and raw HIVDB files in `data/raw/`. Note: `run_biological_baselines.py` has no `--help` CLI flag and hardcodes `data/raw/`. Reproduces historical ungrouped 5-fold `StratifiedKFold` runs, not Track B cluster-disjoint CV.)*
3. **Historical 18-drug benchmark (`baseline_results.csv`, `esm2_vs_baseline.csv`):**
   **Not currently reproducible** end-to-end from the curated repository: raw HIVDB files are external, paired fold-level OOF arrays are not present in the repository, and original table generation occurred interactively in legacy notebooks rather than a standalone CLI script.
4. **Random seeds:** Core scripts use global seed `42`. GPU CUDA kernels in PyTorch/XGBoost may still exhibit minor hardware nondeterminism.

## 4. Artifact Directory Map

- **Historical Category A Benchmarks:**
  - [results/baseline_results.csv](../results/baseline_results.csv)
  - [results/esm2_vs_baseline.csv](../results/esm2_vs_baseline.csv)
  - [results/biological_baseline/biological_baseline_summary.csv](../results/biological_baseline/biological_baseline_summary.csv) *(per-isolate `{atv,tdf,efv}_oof_predictions.csv` are generated locally by `scripts/run_biological_baselines.py` from downloaded HIVDB files and are omitted from public redistribution pending source data review)*
- **Unified Preprocessing Manifest (Public) & Local Outputs:**
  - [preprocessing_manifest.json](../data/derived/preprocessing_manifest.json) *(public aggregate SHA-256 checksums and dataset counts)*
  - `data/derived/cv_clusters_{pr,nrti,nnrti}.csv` and `data/derived/tdf_deduplicated.csv` *(generated locally by `scripts/verify_preprocessing_pipeline.py` from downloaded Stanford HIVDB files; omitted from the public release pending redistribution permission)*
- **Excluded Development Artifacts:**
  - Exploratory outputs, downsampled smoke-test fixtures, and legacy notebooks are excluded from the focused public release.
