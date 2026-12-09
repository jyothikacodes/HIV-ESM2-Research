# Software Architecture & Module Map

## 1. Repository Layout

```text
HIV-ESM2-Research/
├── README.md                              # Primary entry point & summary of verified findings
├── LICENSE                                # MIT License (Hayden Farquhar & Jyothika A P, Divya Srija)
├── CITATION.cff                           # Machine-readable software & research metadata (v3.1.0)
├── requirements.txt                       # Core evaluation & modeling stack (v3.1.0)
├── configs/
│   ├── exp401_config.json                 # Canonical EXP-401 hyperparameters & split definitions
│   ├── exp402_c1_config.json              # Canonical EXP-402 Stage 7 C1 configuration
│   └── exp402_c1_exploratory_config.json  # Archived Stage 6 C1 pilot config
├── data/
│   ├── README.md                          # Stanford HIVDB preparation & local layout guide
│   └── derived/
│       └── exp401_split_verification_summary.json
├── src/
│   ├── __init__.py                        # Package metadata (v3.1.0)
│   ├── preprocessing/                     # Cleaned reference HIVDB alignment & panel preprocessing
│   ├── data/
│   │   └── joint_dataset.py               # JointMultidrugDataset, train-only mutation freq & rarity weights
│   ├── models/
│   │   ├── joint_multidrug.py             # JointMultidrugModel (1.915M) & JointSharedNoDrugControl (1.260M)
│   │   ├── matched_baselines.py           # AdaptiveFusionESM2Matched (M01), M06Max (LogReg), M07 (XGBoost)
│   │   ├── exp402_c1_exploratory.py       # EXP402MHAMeanMax (2.113M, Stage 7 C1 Track B)
│   │   └── *.py                           # Preserved v2.2.0 baseline wrappers
│   ├── evaluation/
│   │   ├── cluster_bootstrap.py           # Exact-sequence & isolate cluster bootstrap + OOF calibration
│   │   ├── grouped_validation.py          # Sequence clustering helpers
│   │   ├── statistical_comparison.py      # DeLong / Wilcoxon / BH utilities
│   │   └── legacy_evaluation.py           # v2.2.0 compatibility helpers
│   ├── interpretability/
│   │   ├── drm_annotations.py             # IAS-USA 2022 DRM coordinates & HXB2 anchor checks
│   │   └── mechanism_decomposition.py     # Verified shared-backbone vs drug-conditioning decomposition
│   └── utilities/
│       ├── paths.py                       # Portable env-var & CLI path resolution (zero machine paths)
│       └── trainer_core.py                # Deterministic 85/15 split, OOF SHA-256 sidecars, outer CV loop
├── scripts/
│   ├── preprocessing/
│   │   ├── prepare_exp401_panels.py       # Raw HIVDB -> panel CSV/FASTA, crosswalk, & panel ESM-2 tensors
│   │   ├── verify_preprocessing_pipeline.py
│   │   ├── extract_esm2_embeddings.py     # Legacy v2.2.0 per-sequence ESM-2 extractor
│   │   └── build_splits_and_audit.py      # Builds Track B (seq-disjoint) & Track A (iso-disjoint) splits
│   ├── training/
│   │   ├── run_exp401_trainer.py          # Trains EXP401_Joint & JointSharedNoDrugControl
│   │   ├── run_matched_baselines.py       # Trains M01_Matched, M06Max_Matched, M07_Matched
│   │   └── run_biological_baselines.py    # Historical v2.2.0 logistic baseline script
│   ├── evaluation/
│   │   └── evaluate_exp401.py             # Runs OOF validation & sequence-cluster bootstrap
│   ├── exp402/                            # Portable EXP-402 Stage 7, rare-mut & attention CLIs
│   └── analysis/
│       └── generate_publication_figures.py
├── notebooks/                             # 8 executable notebooks (01_data_overview -> 08_publication_figures)
├── results/                               # Verified summary, per-drug, calibration, stats, telemetry, & archives
├── figures/                               # High-DPI publication plots generated from results/
├── docs/                                  # Methodology, cohort reconciliation, references, metadata checklist, & limitations
└── tests/                                 # Unit, forward/grad, split-integrity, & repo-hygiene test suites
```

## 2. Design Rationale

- **Lazy top-level model exports (`src/models/__init__.py`):** Heavy deep-learning models load cleanly when imported while preserving all legacy `src.models` imports (`BaselineXGBoost`, `ResistanceCNN`, etc.) so `v2.2.0` scripts and tests remain intact.
- **Portable path injection (`src/utilities/paths.py`):** Zero machine-specific paths exist anywhere in code or configs. All IO resolves relative to `REPO_ROOT` by default and accepts environment variable or CLI flag overrides.
- **Clean separation of EXP-401, EXP-402 Stage 7, and Historical Archives:** Results, configs, and scripts isolate historical `v2.2.0` baselines (`results/historical/`) and the initial `EXP-402` single-seed Stage 6 pilot (`results/exploratory_exp402/`) from the completed `EXP-401` benchmark (`results/summary/`, `results/per_drug/`, `results/calibration/`, `results/statistics/`) and completed 5-seed Track B `EXP-402` Stage 7 + follow-up outputs (`results/exp402/`).

## 3. Module Provenance & Upstream Attribution

| Module / Directory | Provenance | Primary Scope |
| --- | --- | --- |
| `src/data_processing.py`, `src/visualization.py`, `src/models/legacy_models.py`, `src/evaluation/legacy_evaluation.py` | Adapted from upstream `hayden-farquhar/HIV-ESM-2` (`v1.0.2`, MIT License) with local defensive guards (`2026 Jyothika A P, Divya Srija`) | Legacy `v2.2.0` compatibility & plotting helpers |
| `src/preprocessing/unified_preprocessing.py`, `src/preprocessing/sequence_preprocessing.py`, `src/evaluation/{grouped_validation,statistical_comparison}.py` | Original project work (`Jyothika A P, Divya Srija`) | Sequence reconstruction, quasispecies/deletion/insertion mapping, connected components |
| `src/data/joint_dataset.py`, `src/models/{joint_multidrug,matched_baselines}.py`, `src/evaluation/cluster_bootstrap.py`, `src/interpretability/mechanism_decomposition.py`, `src/utilities/{paths,trainer_core}.py` | Original EXP-401 implementation (`Jyothika A P, Divya Srija`) | Joint multi-drug training, matched baselines, sequence-cluster bootstrap, calibration, ablation |
| `src/models/exp402_c1_exploratory.py` | Original EXP-402 work (`Jyothika A P, Divya Srija`) | Completed 5-seed Track B Stage 7 `C1` architecture (`EXP402MHAMeanMax`, `2.113M` params) and archived Stage 6 pilot |
