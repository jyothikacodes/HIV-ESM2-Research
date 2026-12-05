# Publication Figures

All publication figures are generated programmatically from audited CSV/JSON outputs in `results/` and `data/derived/` by running:

```bash
python scripts/analysis/generate_publication_figures.py
```

## Figure Inventory

| Figure | File | Source Artifacts | Description |
| --- | --- | --- | --- |
| **Figure 1** | [`methodology/fig1_methodology_workflow.png`](methodology/fig1_methodology_workflow.png) | [`exp401_split_verification_summary.json`](../data/derived/exp401_split_verification_summary.json) | EXP-401 end-to-end architecture (`1,915,011` params), Track A vs Track B anti-leakage split protocol, and matched comparators |
| **Figure 2** | [`performance/fig2_track_b_overall_comparison.png`](performance/fig2_track_b_overall_comparison.png) | [`EVALUATION_SUMMARY.csv`](../results/summary/EVALUATION_SUMMARY.csv), [`PAIRED_COMPARISONS.csv`](../results/statistics/PAIRED_COMPARISONS.csv) | Track B (sequence-disjoint) 5-Seed Mean ± SD vs 5-Seed Ensemble AUROC and exact-sequence-cluster ($K=4{,}017$) paired bootstrap 95% CIs |
| **Figure 3** | [`performance/fig3_track_a_vs_b_and_seed_variability.png`](performance/fig3_track_a_vs_b_and_seed_variability.png) | [`EVALUATION_SUMMARY.csv`](../results/summary/EVALUATION_SUMMARY.csv) | Track B vs Track A subset consistency (`PI`, `NRTI`, `NNRTI`, `Difficult-5`, `Low-Sample-4`) and Track B 5-seed variability |
| **Figure 4** | [`per_drug/fig4_per_drug_auroc_comparison.png`](per_drug/fig4_per_drug_auroc_comparison.png) | [`PER_DRUG_METRICS.csv`](../results/per_drug/PER_DRUG_METRICS.csv) | Per-drug Track B 5-Seed Mean AUROC across all 18 antiretrovirals |
| **Figure 5** | [`per_drug/fig5_low_sample_difficult_drugs.png`](per_drug/fig5_low_sample_difficult_drugs.png) | [`PER_DRUG_METRICS.csv`](../results/per_drug/PER_DRUG_METRICS.csv) | Focused comparison on the difficult / low-sample subset (`DDI`, `TDF`, `ETR`, `D4T`, `RPV`) across both 5-Seed Mean ± SD and 5-Seed Ensemble |
| **Figure 6** | [`interpretability/fig6_mechanism_ablation_decomposition.png`](interpretability/fig6_mechanism_ablation_decomposition.png) | [`PER_DRUG_METRICS.csv`](../results/per_drug/PER_DRUG_METRICS.csv) | Mechanistic ablation decomposition separating Shared-Backbone gain (`JointSharedNoDrugControl - M01_Matched`) from Drug-Conditioning gain (`EXP401_Joint - JointSharedNoDrugControl`) |
| **Figure 7** | [`performance/fig7_calibration_and_brier.png`](performance/fig7_calibration_and_brier.png) | [`CALIBRATION_SUMMARY.csv`](../results/calibration/CALIBRATION_SUMMARY.csv), [`reliability_bins_track_b.csv`](../results/calibration/reliability_bins_track_b.csv) | Track B 10-bin reliability diagram (5-Seed Ensemble) and Macro Brier Score / Raw ECE / OOF Recalibrated ECE |
