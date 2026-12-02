# HIV-ESM2-EnhancedResearch: Benchmarking ESM-2 and Mutation Representations for HIV-1 Drug Resistance Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Preprocessing Tests](https://img.shields.io/badge/Preprocessing%20Unit%20Tests-14%2F14%20Stdlib-brightgreen.svg)](tests/test_unified_preprocessing.py)

- **Authors:** Jyothika A P, Divya Srija
- **Repository:** https://github.com/jyothikacodes/HIV-ESM2-Research
- **License:** MIT License — see [LICENSE](LICENSE) for details.

---

## 1. Research Overview & Motivation

Predicting HIV-1 phenotypic drug susceptibility directly from viral Protease (PR) and Reverse Transcriptase (RT) genotypes is central to computational resistance surveillance and assay interpretation. Protein language models (PLMs) such as **ESM-2** (`esm2_t33_650M_UR50D`) learn structural and evolutionary constraints directly from amino acid sequences, offering an alignment-free complement to classical mutation-indicator encodings.

Real-world clinical HIV-1 sequencing data from the **Stanford HIV Drug Resistance Database (HIVDB)** present two practical challenges for fair model evaluation:
1. **Strong Explicit Mutation Baselines:** When high-quality HXB2-aligned codon calls are available, sparse mutation-indicator classifiers already achieve strong discrimination and must be benchmarked consistently.
2. **Sequence-Level Clinical Artifacts & Data Leakage:** Unsequenced terminal primer regions, biological deletions (`~`), codon-69 insertions, quasispecies mixtures, and duplicate `SeqID` or identical-sequence isolates can cause silent coordinate drift or optimistic cross-fold overlap under ungrouped cross-validation.

**HIV-ESM2-EnhancedResearch** addresses both pillars by pairing an audited 18-drug historical comparison and a 3-drug biological baseline evaluation with a deterministic, pure-standard-library preprocessing, hashing, deduplication, and sequence-cluster grouping framework.

---

## 2. Research Objectives & Key Contributions

1. **18-Drug Historical Comparative Benchmarking:**
   - Evaluated explicit binary mutation **XGBoost** against global mean-pooled **ESM-2 Logistic Regression** across 18 antiretrovirals (8 PIs, 6 NRTIs, 4 NNRTIs) under historical 5-fold stratified CV.
   - Mutation-based XGBoost achieved a historical mean ROC-AUC of **0.9466** (`0.946556`) and mean-pooled ESM-2 Logistic Regression achieved **0.9411** (`0.941056`)—a descriptive absolute difference of `0.0055`.
2. **Unified, Leakage-Safe Sequence Preprocessing ([unified_preprocessing.py](src/preprocessing/unified_preprocessing.py)):**
   - Reconstructs natural isolate fragments without synthetic wildtype imputation and enforces exact 0-based sequence (`seq_idx`) and 1-based ESM-2 tensor (`token_idx`) coordinates accounting for BOS/EOS tokens, deletions (`~`), internal unsequenced gaps (`.`), and codon-69 insertions.
   - Canonicalizes quasispecies mixtures to `'X'` in ESM-2 inputs while preserving sorted allele sets and separating lossless `biological_profile_hash` from lossy `esm2_input_seq_hash`.
   - Deduplicates Tenofovir (`TDF`) `SeqID` records (`1,548` $\rightarrow$ `1,525` unique `SeqID`s) with conflict verification, and performs label-free Disjoint-Set Union (DSU) clustering over biological and ESM-2 hashes.
3. **Sequence-Aware Evaluation Design (Track B) & Ungrouped Overlap Audit:**
   - Implements `GroupedValidationSplitter` in [src/evaluation/grouped_validation.py](src/evaluation/grouped_validation.py) for sequence-cluster-disjoint cross-validation (`Track B`).
   - Quantified cross-fold overlap in saved historical ungrouped 5-fold biological baselines (`ATV`: `15` split PR clusters / `36` OOF records; `TDF`: `28` split NRTI clusters / `61` OOF records, including `19` of `23` duplicate `SeqID`s; `EFV`: `41` split NNRTI clusters / `116` OOF records).

---

## 3. Methodology & Workflow

```mermaid
flowchart LR
    A["Stanford HIVDB Raw Files<br/>(PI, NRTI, NNRTI)"] --> B["Natural Fragment Reconstruction<br/>(Trim terminal '.', parse T69 indels)"]
    B --> C["Exact Coordinate Mapping<br/>(seq_idx & BOS/EOS token_idx)"]
    C --> D["Dual SHA-256 Hashing<br/>(biological_profile_hash & esm2_input_seq_hash)"]
    D --> E["Label-Free DSU Clustering<br/>(cv_clusters_*.csv, generated locally)"]
    D --> F["TDF SeqID Deduplication<br/>(tdf_deduplicated.csv, generated locally)"]
    E --> G["Track B: Sequence-Cluster-Disjoint CV<br/>(GroupedValidationSplitter)"]
```

- **Explicit Mutation Encoding:** Differential position columns `P1..Pn` relative to HXB2 consensus (excluding wildtype `-`, `.`, `~`, `#`) feed binary mutation classifiers (`XGBoost`, `LogisticRegression`, `GradientBoostingClassifier`).
- **ESM-2 Representations:** Reconstructed amino acid sequences are embedded using `esm2_t33_650M_UR50D` (Layer 33, 1,280-D) and mean-pooled for linear classification.
- **Evaluation Tracks:**
  - **Track A (Historical Ungrouped Stratified CV):** Retrospective 5-fold `StratifiedKFold` without sequence clustering (protocol of preserved historical CSVs in `results/`).
  - **Track B (Sequence-Cluster-Disjoint CV):** `StratifiedGroupKFold` over `cv_cluster_id` components so identical biological profiles and ESM-2 sequences stay within a single fold.

Detailed mathematical invariants and modeling descriptions are documented in [docs/methodology.md](docs/methodology.md).

---

## 4. Historical Quantitative Findings & Preprocessing Summary

> [!NOTE]
> **Historical Provenance:** The benchmark tables below preserve historical retrospective Track A evaluations generated **prior** to [unified_preprocessing.py](src/preprocessing/unified_preprocessing.py), not newly rerun clean-clone benchmarks. No claim of statistical superiority, clinical validation, state-of-the-art performance, or superiority over Farquhar (2026) is made.

### 4.1 18-Drug Historical Descriptive Comparison (Stratified 5-Fold CV)

| Approach | Scope | 18-Drug Mean ROC-AUC | Source Artifact |
|:---|:---|---:|:---|
| **Mutation-based XGBoost** | 18 drugs ($N = 302$–$2,050$) | **0.9466** (`0.946556`) | [results/baseline_results.csv](results/baseline_results.csv) |
| **Global mean-pooled ESM-2 Logistic Regression** | 18 drugs (paired panel) | **0.9411** (`0.941056`) | [results/esm2_vs_baseline.csv](results/esm2_vs_baseline.csv) |

Both approaches achieve high discriminative accuracy across PI, NRTI, and NNRTI classes, with mutation-based XGBoost attaining the higher descriptive mean (`+0.0055`). Unverified historical `MEAN`-row summary figures (`0.9430`, DeLong `z = -0.601, p = 0.461`) lack paired OOF arrays and are excluded per [results/README.md](results/README.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

### 4.2 Historical Ungrouped 5-Fold Biological Baselines (`ATV`, `TDF`, `EFV`)

Generated by [scripts/run_biological_baselines.py](scripts/run_biological_baselines.py) using ungrouped 5-fold `StratifiedKFold` directly on raw non-missing phenotype records (predating deduplication and clustering; must not be interpreted as patient-independent or cluster-independent validation):

| Drug (Class) | Cutoff | Samples ($N$) | Logistic Regression ROC-AUC [95% CI] | Gradient Boosting ROC-AUC | Source Summary |
|:---|:---:|:---:|:---:|:---:|:---|
| **ATV** (PI) | 3.0x | 1,505 | **0.9851** [0.9802, 0.9891] | 0.9826 | [biological_baseline_summary.csv](results/biological_baseline/biological_baseline_summary.csv) |
| **TDF** (NRTI) | 1.5x | 1,548 | **0.9200** [0.9059, 0.9334] | 0.9159 | [biological_baseline_summary.csv](results/biological_baseline/biological_baseline_summary.csv) |
| **EFV** (NNRTI) | 3.0x | 2,168 | **0.9837** [0.9788, 0.9882] | 0.9794 | [biological_baseline_summary.csv](results/biological_baseline/biological_baseline_summary.csv) |

See [results/biological_baseline/README.md](results/biological_baseline/README.md) for PR-AUC, Brier, ECE, continuous regression metrics, and local OOF regeneration notes.

### 4.3 Unified Preprocessing Outputs & Synthetic Verification

When run against externally downloaded Stanford HIVDB files, [scripts/verify_preprocessing_pipeline.py](scripts/verify_preprocessing_pipeline.py) generates the following verified outputs locally in `data/derived/` (isolate-level CSVs are omitted from the public release pending source redistribution permission; only [data/derived/preprocessing_manifest.json](data/derived/preprocessing_manifest.json) is distributed):

| Artifact / Suite | Scope | Verified Summary |
|:---|:---|:---|
| `data/derived/tdf_deduplicated.csv` *(generated locally)* | TDF (NRTI) | **1,525** unique `SeqID`s (`489` resistant $\ge 1.5\times$, `1,036` susceptible); `0` mismatches vs. `cv_clusters_nrti.csv`. |
| `data/derived/cv_clusters_pr.csv` *(generated locally)* | Protease (`PR`) | **2,121** clusters / **2,171** records (`2,122` bio profiles; `2,121` ESM-2 sequences; max size 4). |
| `data/derived/cv_clusters_nrti.csv` *(generated locally)* | RT (`NRTI`) | **1,827** clusters / **1,867** records (`1,844` unique `SeqID`s; max size 3). |
| `data/derived/cv_clusters_nnrti.csv` *(generated locally)* | RT (`NNRTI`) | **2,132** clusters / **2,272** records (`2,135` bio profiles; `2,132` ESM-2 sequences; max size 14). |
| [data/derived/preprocessing_manifest.json](data/derived/preprocessing_manifest.json) | Integrity manifest | Raw SHA-256 checksums and aggregate statistics (publicly distributed). |
| [tests/test_unified_preprocessing.py](tests/test_unified_preprocessing.py) | Unit test suite | **14/14** synthetic unit tests passing in current working tree (pure Python stdlib). |

---

## 5. Repository Structure

```text
HIV-ESM2-EnhancedResearch/
├── .gitignore
├── CITATION.cff                         # Citation metadata (Jyothika A P, Divya Srija)
├── LICENSE                              # MIT License
├── README.md                            # Project overview, findings, and usage guide
├── environment.yml                      # Conda Tier 2 CPU environment (untested)
├── requirements.txt                     # Pip Tier 2 CPU dependencies (untested)
├── requirements-esm2.txt                # Optional Tier 3 ESM-2/GPU dependencies (untested)
├── data/
│   ├── README.md                        # Stanford HIVDB acquisition & local generation guide
│   └── derived/
│       └── preprocessing_manifest.json  # Public aggregate manifest (CSVs generated locally)
├── docs/
│   ├── DATA_AVAILABILITY.md             # Public data policy & source access
│   ├── LIMITATIONS.md                   # Detailed scientific & technical caveats
│   ├── architecture.md                  # Module & script architecture
│   ├── methodology.md                   # Modeling, Track A/B, and preprocessing math
│   └── reproducibility.md               # Three-tier dependency & reproduction boundaries
├── results/
│   ├── README.md                        # Categorized result registry
│   ├── baseline_results.csv             # Historical 18-drug XGBoost baseline
│   ├── esm2_vs_baseline.csv             # Historical 18-drug ESM-2 vs. XGBoost table
│   └── biological_baseline/
│       ├── README.md                    # Biological baseline documentation
│       └── biological_baseline_summary.csv
├── scripts/
│   ├── extract_esm2_embeddings.py       # Optional ESM-2 embedding extractor
│   ├── run_biological_baselines.py      # Biological baseline script (requires data/raw/)
│   └── verify_preprocessing_pipeline.py # Pure-stdlib raw-to-derived pipeline runner
├── src/
│   ├── __init__.py                      # Lazy public submodule loader
│   ├── data_processing.py               # HIVDB parsing & label helpers
│   ├── feature_engineering.py           # ESM-2 extraction & pooling utilities
│   ├── visualization.py                 # Diagnostic plotting helpers
│   ├── preprocessing/                   # unified_preprocessing.py & sequence_preprocessing.py
│   ├── models/                          # legacy_models.py
│   └── evaluation/                      # grouped_validation.py, statistical_comparison.py, legacy_evaluation.py
└── tests/
    ├── __init__.py
    └── test_unified_preprocessing.py    # 14 synthetic preprocessing invariant tests
```

---

## 6. Installation, Reproducibility & Data Availability

### Tier 1: Standard-Library Preprocessing Unit Tests (No Raw Data or ML Stack)
All 14 preprocessing unit tests pass in the current working tree using only the Python standard library. Verification from a fresh Git clone has not yet been performed.

```bash
python3 -B -m unittest discover -s tests -p "test_unified_preprocessing.py" -v
```

### Tier 2 & Tier 3: CPU Baselines, Raw Preprocessing & Optional ESM-2 Workflow
- **Data availability:** Raw Stanford HIVDB flat files (`PI_DataSet.txt`, `NRTI_DataSet.txt`, `NNRTI_DataSet.txt`), isolate-level derived CSVs (`tdf_deduplicated.csv`, `cv_clusters_*.csv`), and per-isolate OOF files (`*_oof_predictions.csv`) are **not** distributed in the public release pending source redistribution permission. Download raw HIVDB files from https://hivdb.stanford.edu/pages/genopheno.dataset.html into `data/raw/` (see [data/README.md](data/README.md) and [docs/DATA_AVAILABILITY.md](docs/DATA_AVAILABILITY.md)), then generate local outputs:
  ```bash
  python3 -B scripts/verify_preprocessing_pipeline.py   # Pure Python stdlib (supports HIV_RAW_DATA_DIR)
  python3 -B scripts/run_biological_baselines.py       # Requires CPU deps in requirements.txt & data/raw/
  ```
- **Environment status & optional GPU workflow:** CPU dependencies ([requirements.txt](requirements.txt), [environment.yml](environment.yml)) and optional ESM-2/PyTorch dependencies ([requirements-esm2.txt](requirements-esm2.txt)) are separated so CPU users do not install PyTorch unnecessarily. Clean-clone installation and GPU extraction remain **untested** here, and the historical 18-drug benchmark tables cannot be fully regenerated from the public repository alone (missing external raw data, intermediate embeddings, and paired OOF arrays). See [docs/reproducibility.md](docs/reproducibility.md) for hardware-specific PyTorch/CUDA instructions.

---

## 7. Limitations & Scope

Key study boundaries include: (1) historical benchmarks reflect retrospective Track A ungrouped partitions rather than Track B cluster-disjoint or prospective clinical validation; (2) public Stanford HIVDB flat files omit patient identifiers (`PtID`), so sequence clustering cannot establish within-host longitudinal independence; (3) over 85% of evaluated isolates are HIV-1 Subtype B; and (4) full-stack ML/GPU installations and clean-clone execution remain unverified. Full technical details—including non-alphabetic token handling and TDF-only deduplication scope—are documented in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

---

## 8. Citation, References & Authors

### Citing This Project
```bibtex
@software{hiv_esm2_enhanced_research,
  title = {Benchmarking ESM-2 Protein Language Model Representations for HIV-1 Drug Resistance Prediction: A Comparative Study of Mutation-Based and Protein Language Model Approaches},
  author = {Jyothika A P and Divya Srija},
  year = {2026},
  url = {https://github.com/jyothikacodes/HIV-ESM2-Research}
}
```
See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.

### Academic & Resource References
- **Comparator Study:** Farquhar, H. (2026). Protein language model embeddings improve HIV drug resistance prediction: a comprehensive benchmark with attention-based interpretability. *Bioinformatics*, 42(5), btag260. https://doi.org/10.1093/bioinformatics/btag260
- **ESM-2 / `fair-esm`:** Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., Smetanin, N., Verkuil, R., Kabeli, O., Shmueli, Y., dos Santos Costa, A., Fazel-Zarandi, M., Sercu, T., Candido, S., & Rives, A. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130. https://doi.org/10.1126/science.ade2574 (Code: https://github.com/facebookresearch/esm)
- **Stanford HIVDB:** Rhee, S.-Y., Gonzales, M. J., Kantor, R., Betts, B. J., Ravela, J., & Shafer, R. W. (2003). Human immunodeficiency virus reverse transcriptase and protease sequence database. *Nucleic Acids Research*, 31(1), 298–303. https://doi.org/10.1093/nar/gkg100 (Datasets: https://hivdb.stanford.edu/pages/genopheno.dataset.html)
- **HIV-1 HXB2 Reference & Coordinate System:** Ratner, L., Haseltine, W., Patarca, R., Livak, K. J., Starcich, B., Josephs, S. F., Doran, E. R., Rafalski, J. A., Whitehorn, E. A., Baumeister, K., Ivanoff, L., Petteway, S. R., Jr., Pearson, M. L., Lautenberger, J. A., Papas, T. S., Ghrayeb, J., Chang, N. T., Gallo, R. C., & Wong-Staal, F. (1985). Complete nucleotide sequence of the AIDS virus, HTLV-III. *Nature*, 313(6000), 277–284. https://doi.org/10.1038/313277a0; and Korber, B. T., Foley, B. T., Kuiken, C., Pillai, S. K., & Sodroski, J. G. (1998). Numbering Positions in HIV Relative to HXB2CG. In *Human Retroviruses and AIDS: A Compilation and Analysis*, Los Alamos National Laboratory (GenBank Accession `K03455`).

### Software Provenance & Licensing
This research project is authored by **Jyothika A P** and **Divya Srija**. Its original contributions include [unified_preprocessing.py](src/preprocessing/unified_preprocessing.py), [grouped_validation.py](src/evaluation/grouped_validation.py), [statistical_comparison.py](src/evaluation/statistical_comparison.py), [scripts/](scripts/), [tests/](tests/), and the audited benchmark study. For baseline compatibility, five legacy utility modules ([data_processing.py](src/data_processing.py), [feature_engineering.py](src/feature_engineering.py), [visualization.py](src/visualization.py), [legacy_models.py](src/models/legacy_models.py), and [legacy_evaluation.py](src/evaluation/legacy_evaluation.py)) incorporate or adapt MIT-licensed code from [hayden-farquhar/HIV-ESM-2](https://github.com/hayden-farquhar/HIV-ESM-2) (`v1.0.2`, `Copyright (c) 2026 Hayden Farquhar`). Both copyright notices are preserved in [LICENSE](LICENSE), and module-level provenance details are summarized in [docs/architecture.md](docs/architecture.md#4-software-provenance--mit-attribution).

### Authors & Acknowledgements
Developed by **Jyothika A P** and **Divya Srija** under the [MIT License](LICENSE). We gratefully acknowledge the Stanford University HIV Drug Resistance Database for public genotype-phenotype data access and Meta FAIR for open-source ESM-2 weights and tooling.
