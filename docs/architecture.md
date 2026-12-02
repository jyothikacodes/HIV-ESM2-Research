# System Architecture

This document summarizes the modular layout of **HIV-ESM2-EnhancedResearch**.

## 1. Directory Structure Overview

```text
├── README.md                      # Study overview & verified benchmark registry
├── LICENSE                        # MIT License
├── CITATION.cff                   # Software citation metadata
├── environment.yml                # Conda CPU environment specification (untested)
├── requirements.txt               # Pip CPU requirements (untested)
├── requirements-esm2.txt          # Optional ESM-2 / GPU workflow requirements (untested)
│
├── data/
│   ├── README.md                  # Stanford HIVDB acquisition guide
│   └── derived/                   # Integrity manifest (preprocessing_manifest.json); cluster & TDF CSVs generated locally
├── docs/                          # Methodology, architecture, reproducibility, limitations, data availability
├── src/                           # Core library modules & preprocessing package
├── scripts/                       # Preprocessing verification, biological baseline runner, ESM-2 extraction
├── tests/                         # Unit tests (test_unified_preprocessing.py)
└── results/                       # Historical benchmark summary tables & provenance registry
```

## 2. Core Modules inside `src/`

- **Preprocessing ([src/preprocessing/](../src/preprocessing/)):**
  - [unified_preprocessing.py](../src/preprocessing/unified_preprocessing.py): Leakage-safe natural fragment reconstruction, coordinate mapping, T69 insertion parsing, dual hashing, TDF `SeqID` deduplication, and connected-component CV clustering (pure Python stdlib).
  - [sequence_preprocessing.py](../src/preprocessing/sequence_preprocessing.py): Legacy benchmark/enhanced fixed-length sequence preprocessors used by `scripts/extract_esm2_embeddings.py`.
- **Data, Features, & Visualization:**
  - [src/data_processing.py](../src/data_processing.py), [src/feature_engineering.py](../src/feature_engineering.py), [src/visualization.py](../src/visualization.py).
- **Models & Evaluation:**
  - [src/models/](../src/models/): [legacy_models.py](../src/models/legacy_models.py) (historical logistic regression, XGBoost, SVM, random forest, and attention classifiers).
  - [src/evaluation/](../src/evaluation/): [grouped_validation.py](../src/evaluation/grouped_validation.py), [statistical_comparison.py](../src/evaluation/statistical_comparison.py), and [legacy_evaluation.py](../src/evaluation/legacy_evaluation.py).

## 3. Execution Scripts (`scripts/`)

- [scripts/verify_preprocessing_pipeline.py](../scripts/verify_preprocessing_pipeline.py): Generates `data/derived/` cluster CSVs (`cv_clusters_{pr,nrti,nnrti}.csv`), `tdf_deduplicated.csv`, and `preprocessing_manifest.json` locally from downloaded raw HIVDB files (derived CSVs are excluded from the public release pending redistribution permission).
- [scripts/run_biological_baselines.py](../scripts/run_biological_baselines.py): Historical ungrouped 5-fold CV biological baselines (ATV, TDF, EFV) generating summary metrics and local OOF CSVs from downloaded raw HIVDB files.
- [scripts/extract_esm2_embeddings.py](../scripts/extract_esm2_embeddings.py): Optional ESM-2 per-residue embedding extraction script for downloaded raw HIVDB files.

## 4. Software Provenance & MIT Attribution

All modules under [src/preprocessing/](../src/preprocessing/), [scripts/](../scripts/), [tests/](../tests/), [src/evaluation/grouped_validation.py](../src/evaluation/grouped_validation.py), and [src/evaluation/statistical_comparison.py](../src/evaluation/statistical_comparison.py) are original implementations authored by **Jyothika A P** and **Divya Srija**.

For backward compatibility and baseline reproduction, the repository also retains five legacy utility modules copied or adapted from [hayden-farquhar/HIV-ESM-2](https://github.com/hayden-farquhar/HIV-ESM-2) (`v1.0.2`, MIT License, `Copyright (c) 2026 Hayden Farquhar`):
- [src/feature_engineering.py](../src/feature_engineering.py): Copied from upstream `v1.0.2` with a defensive optional `torch` import guard.
- [src/data_processing.py](../src/data_processing.py): Adapted from upstream `v1.0.2` with lazy `Bio.SeqIO` importing and `reconstruct_sequences_from_positions`.
- [src/visualization.py](../src/visualization.py): Adapted from upstream `v1.0.2` with missing-prediction guards in `plot_roc_curves`.
- [src/models/legacy_models.py](../src/models/legacy_models.py): Adapted and extended from upstream `v1.0.2` `src/models.py` (retaining `train_logistic_regression`, `train_xgboost`, `train_random_forest`, `train_svm`, `compare_models`; extending attention/training helpers and adding `MultiHeadAttentionPoolingClassifier`).
- [src/evaluation/legacy_evaluation.py](../src/evaluation/legacy_evaluation.py): Adapted and extended from upstream `v1.0.2` `src/evaluation.py` (retaining standard metrics, `delong_test`, calibration helpers, and `compare_esm2_vs_baseline`; adding `temperature_scaling` and `cluster_similarity_cv`).

Both copyright notices (`Copyright (c) 2026 Hayden Farquhar` and `Copyright (c) 2026 Jyothika A P, Divya Srija`) are preserved in [LICENSE](../LICENSE).
