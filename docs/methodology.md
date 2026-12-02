# Scientific Methodology

This document describes the comparative modeling approaches, evaluation track definitions, and unified sequence preprocessing architecture in **HIV-ESM2-EnhancedResearch**.

---

## 1. Problem Formulation & Datasets

The task is predicting HIV-1 phenotypic drug susceptibility (fold-change $\text{IC}_{50,\text{mutant}} / \text{IC}_{50,\text{wt}}$) from Protease (PR, codons 1–99) and Reverse Transcriptase (RT, codons 1–240) genotypes across 18 antiretrovirals (8 PIs, 6 NRTIs, 4 NNRTIs) from the Stanford HIV Drug Resistance Database (HIVDB). Phenotypic resistance labels discretize continuous fold-change values using drug susceptibility cutoffs (historically 3.0x/2.5x across the 18-drug panel, and clinical breakpoints such as 1.5x for Tenofovir [TDF] in biological baseline scripts).

---

## 2. Comparative Modeling Methodologies (Historical Benchmarks)

### 2.1 Sparse Binary Mutation Baseline (XGBoost / Linear Models)
- Each position column `P1..Pn` is encoded into binary mutation indicators relative to the HXB2 consensus reference (excluding wildtype `-`, `.`, `~`, `#`).
- In the 18-drug historical comparison ([results/baseline_results.csv](../results/baseline_results.csv)), XGBoost on explicit mutation indicators achieved a descriptive mean ROC-AUC of **0.9466** ($N=302$ to $2,050$).
- In [scripts/run_biological_baselines.py](../scripts/run_biological_baselines.py), fold-specific mutation vocabularies are built inside each training split (`LogisticRegression`, `GradientBoostingClassifier`, `Ridge`, `GradientBoostingRegressor`) for ATV, TDF, and EFV.

### 2.2 ESM-2 Mean-Pooled Representations
- Reconstructed protein sequences are passed through Meta AI's `esm2_t33_650M_UR50D` (Layer 33, 1,280-dimensional residue embeddings) and mean-pooled across sequence length into fixed 1,280-D representations.
- In [results/esm2_vs_baseline.csv](../results/esm2_vs_baseline.csv), ESM-2 mean-pooled probes achieved a descriptive unweighted 18-drug mean ROC-AUC of **0.9411**.

### 2.3 Evaluation Track Definitions (Track A vs. Track B)
- **Track A (Standard Stratified CV):** Retrospective 5-fold `StratifiedKFold` over isolate rows without sequence clustering. All saved historical Category A benchmarks (`baseline_results.csv`, `esm2_vs_baseline.csv`, `biological_baseline/`) fall under Track A ungrouped splits.
- **Track B (Sequence-Cluster-Disjoint CV):** Grouped cross-validation assigning entire `cv_cluster_id` components from locally generated `data/derived/cv_clusters_*.csv` (via `StratifiedGroupKFold` or `GroupedValidationSplitter` in [src/evaluation/grouped_validation.py](../src/evaluation/grouped_validation.py)) to single folds so identical biological profiles and ESM-2 input sequences never cross train/test boundaries.

---

## 3. Unified Preprocessing & Sequence-Clustering Architecture

Implemented in [src/preprocessing/unified_preprocessing.py](../src/preprocessing/unified_preprocessing.py), writing local derived CSV outputs and [preprocessing_manifest.json](../data/derived/preprocessing_manifest.json) to `data/derived/` (isolate-level CSVs are generated locally and excluded from the public release pending redistribution permission):

### 3.1 Natural Fragment Reconstruction & Coordinate Mapping
1. **Terminal Trimming:** Leading and trailing `.` (unsequenced primer regions) define `[start_pos, end_pos]` within canonical lengths (`PR=99`, `RT=240`) without synthetic wildtype imputation.
2. **Deletions (`~`) & Internal Unsequenced (`.`):** Both are excluded from `esm2_sequence` (`seq_idx=None, token_idx=None`). Cumulative omitted positions `omitted_P` before reference position `P` shift downstream indices.
3. **Codon-69 Insertions:** `parse_t69_insertion` cross-validates `P69` (`#` marker) against `CompMutList` (`T69<Sub>_<Ins>`), inserting peptide residues immediately after codon 69 and shifting downstream `i_P`.
4. **Mixtures:** Multi-letter alphabetic mixtures (`len > 1` and `isalpha()`) map to `'X'` (1 token) in `esm2_sequence`, while alphabetically sorted unique alleles are preserved in `mixture_alleles`. (Known backward-compatible behavior on non-alphabetic tokens such as `Q*` is documented in [LIMITATIONS.md](LIMITATIONS.md).)
5. **Exact Tensor Mapping:** For every observed codon `P`, `seq_idx = (P - start_pos) - omitted_P + i_P` and `token_idx = seq_idx + 1` (accounting for ESM-2 BOS at token 0 and EOS at token $L+1$), verified by four mapping invariants in `validate_isolate_mapping`.

### 3.2 Dual Hashing, TDF Deduplication, and Label-Free Clustering
- **Dual Hashing:** `biological_profile_hash` hashes `(gene, start_pos, end_pos, canonical_calls, insertion)` without collapsing mixtures to `'X'`; `esm2_input_seq_hash` hashes `esm2_sequence`.
- **TDF Deduplication (`deduplicate_tdf_records`):** Retains finite numeric `TDF` rows, groups by `SeqID`, verifies 100% identical `TDF` fold-change and binary label (`>= 1.5`), raises `ValueError` on conflict, and collapses duplicate rows (`1,548` $\rightarrow$ `1,525` unique `SeqID`s when generating `data/derived/tdf_deduplicated.csv` locally from `NRTI_DataSet.txt`; `tdf_deduplicated.csv` is omitted from public redistribution pending source data review).
- **Transitive Connected-Component Clustering (`compute_connected_components`):** Uses Disjoint-Set Union over `(biological_profile_hash, esm2_input_seq_hash)` nodes—strictly **label-free**—to generate `cv_cluster_id` assignments locally (`data/derived/cv_clusters_{pr,nrti,nnrti}.csv`, omitted from the public release pending redistribution permission).

---

## 4. Excluded Exploratory Subsystems

Exploratory post-hoc diagnostics (attention pooling, dual SHAP, integrated gradients, counterfactual perturbation, calibration, ternary classification, and pseudo-temporal `SeqID` ordering) are excluded from the focused public release and are not part of the validated benchmark claims.
