# Results Classification and Provenance Registry

This registry organizes preserved empirical outputs by evaluation protocol and provenance status. Metrics from distinct evaluation protocols are kept strictly separated.

---

## 1. Historical Benchmark Results (Category A)

These files preserve retrospective evaluations on Stanford HIVDB phenotypic data generated **prior** to `src/preprocessing/unified_preprocessing.py` (using ungrouped stratified CV rather than locally generated `data/derived/tdf_deduplicated.csv` or `data/derived/cv_clusters_*.csv`, which are omitted from the public release pending redistribution permission).

### 1.1 18-Drug Comparative Benchmarks
- [baseline_results.csv](baseline_results.csv): Historical 18-drug binary mutation XGBoost baseline ($N=302$ to $2,050$ per drug, 5-fold stratified CV; unweighted 18-drug mean ROC-AUC = **0.9466** [`0.946556`]).
- [esm2_vs_baseline.csv](esm2_vs_baseline.csv): Historical 18-drug paired comparison table of ESM-2 mean-pooled representations vs. mutation baseline:
  - **Descriptive ESM-2 18-drug mean ROC-AUC:** **0.9411** (`0.941056`, unweighted arithmetic mean across the 18 per-drug `esm2_auc` rows).
  - **Audit note on the historical `MEAN` row:** Summary figures in the preserved `MEAN` row (`0.9430`, `z = -0.601, p = 0.461`) and per-drug `p_value` column lack auditable paired OOF arrays and exhibit mathematical inconsistency ($2\Phi(-0.601) \approx 0.548 \neq 0.461$); they are preserved untouched in the CSV as historical records and excluded from verified claims (see [LIMITATIONS.md](../docs/LIMITATIONS.md)).

### 1.2 Historical Ungrouped 5-Fold Biological Baselines (`biological_baseline/`)
- [biological_baseline/biological_baseline_summary.csv](biological_baseline/biological_baseline_summary.csv) (per-isolate OOF files `atv_oof_predictions.csv`, `tdf_oof_predictions.csv`, and `efv_oof_predictions.csv` can be regenerated locally from downloaded HIVDB files via [run_biological_baselines.py](../scripts/run_biological_baselines.py) and are excluded from public redistribution pending source data review):
  - **ATV** ($N=1,505$, cutoff 3.0x): LR OOF ROC-AUC = **0.9851**, GB = 0.9826.
  - **TDF** ($N=1,548$, cutoff 1.5x): LR OOF ROC-AUC = **0.9200**, GB = 0.9159.
  - **EFV** ($N=2,168$, cutoff 3.0x): LR OOF ROC-AUC = **0.9837**, GB = 0.9794.
  - **Evaluation Qualification:** Generated with ungrouped `StratifiedKFold` ([run_biological_baselines.py](../scripts/run_biological_baselines.py)). Auditing the locally generated OOF files against locally generated `data/derived/cv_clusters_*.csv` (both omitted from the public release pending source data permission) identified cross-fold overlap across `15` PR `cv_cluster_id` components (`36` OOF records) in ATV, `28` NRTI `cv_cluster_id` components (`61` OOF records) in TDF, and `41` NNRTI `cv_cluster_id` components (`116` OOF records) in EFV. In TDF (`23` duplicate `SeqID` rows overall), `19` duplicate `SeqID`s cross folds and correspond to `19` distinct split clusters, while the remaining `9` split clusters involve distinct `SeqID`s sharing identical sequences; they are therefore reported strictly as ungrouped historical baselines.

---

## 2. Excluded Exploratory & Diagnostic Artifacts

Post-hoc exploratory outputs (`results/exploratory/`), downsampled software smoke-test fixtures ($N=50$, $N=100$, $N=250$), and large raw channel/token blobs (`results/explainability_combined_scores.csv`, `results/topk_residues_per_sequence.csv`, `results.zip`) are excluded from the focused public release.

Exploratory/unverified metrics documented as excluded in [LIMITATIONS.md](../docs/LIMITATIONS.md) are omitted from headline benchmark claims.
