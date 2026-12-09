# Verified Results Directory

All CSV/JSON files in this directory are verified copies or deterministic aggregations of independently audited benchmarks.

## Directory Contents

| Directory | Contents | Scope |
| --- | --- | --- |
| [`summary/`](summary/) | [`EVALUATION_SUMMARY.csv`](summary/EVALUATION_SUMMARY.csv), [`ENSEMBLE_METRICS.csv`](summary/ENSEMBLE_METRICS.csv), [`SEED_LEVEL_METRICS.csv`](summary/SEED_LEVEL_METRICS.csv) | **EXP-401 Primary (Unchanged):** Track B & Track A 5-seed means/SDs and ensembles across all 18 drugs & comparators |
| [`per_drug/`](per_drug/) | [`PER_DRUG_METRICS.csv`](per_drug/PER_DRUG_METRICS.csv) (`900` metric rows) | **EXP-401 Primary (Unchanged):** Per-drug discrimination, PR-AUC, calibration, and $\log_{10}(\text{FC})$ metrics |
| [`calibration/`](calibration/) | [`CALIBRATION_SUMMARY.csv`](calibration/CALIBRATION_SUMMARY.csv), [`reliability_bins_track_b.csv`](calibration/reliability_bins_track_b.csv), [`reliability_bins_track_a.csv`](calibration/reliability_bins_track_a.csv) | **EXP-401 Primary (Unchanged):** Brier scores, raw/recalibrated ECE, reliability bins |
| [`statistics/`](statistics/) | [`PAIRED_COMPARISONS.csv`](statistics/PAIRED_COMPARISONS.csv), [`PAIRED_ISOLATE_SENSITIVITY.csv`](statistics/PAIRED_ISOLATE_SENSITIVITY.csv), [`PAIRED_LOW_SAMPLE_COMPARISONS.csv`](statistics/PAIRED_LOW_SAMPLE_COMPARISONS.csv), [`PAIRED_PER_DRUG_COMPARISONS.csv`](statistics/PAIRED_PER_DRUG_COMPARISONS.csv), [`PAIRED_FAMILY_MANIFEST.csv`](statistics/PAIRED_FAMILY_MANIFEST.csv) | **EXP-401 Primary (Unchanged):** $B=10{,}000$ cluster-bootstrap Holm-corrected contrasts |
| [`performance/`](performance/) | [`PER_FOLD_METRICS.csv`](performance/PER_FOLD_METRICS.csv), [`training_telemetry_summary.csv`](performance/training_telemetry_summary.csv) | **EXP-401 Primary (Unchanged):** Per-fold metrics and GPU telemetry |
| [`exp402/`](exp402/validation_checks_summary.json) | `stage7/`, `rare_mutation/`, `residue_interpretability/`, `validation_checks_summary.json` | **EXP-402 Completed Track B Release:** 5-seed Stage 7 evaluation (`EXP402_MHA_MeanMax` vs `EXP401_Joint` & comparators), outer-train rare-mutation evaluation & 3-denominator sensitivity, and 30-checkpoint residue-attention summaries (aggregate tables only; sample-level annotations excluded) |
| [`exploratory_exp402/`](exploratory_exp402/) | [`stage6_pilot_summary.json`](exploratory_exp402/stage6_pilot_summary.json), `*.csv` | **Archived `v3.0.0` Pilot (Unchanged):** Initial single-seed (`seed=42`) Stage 6 Track B pilot preserved for provenance |
| [`historical/`](historical/) | [`baseline_results.csv`](historical/baseline_results.csv), [`esm2_vs_baseline.csv`](historical/esm2_vs_baseline.csv), `biological_baseline/` | **Archived `v2.2.0` (Not EXP-401):** Historical single-seed baseline provenance |
