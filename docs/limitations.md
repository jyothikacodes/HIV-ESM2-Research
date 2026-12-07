# Scientific Scope & Limitations

Clear methodological transparency requires stating explicitly what **EXP-401** establishes and what it does **not** establish.

## 1. Cohort & Identity Limitations

- **No patient-level independence (`PtID` unavailable):** Public Stanford HIVDB genotype-phenotype CSV files do not provide longitudinal patient identifiers (`PtID`s). Even **Track B** (which enforces `0` shared amino-acid sequences and `0` shared canonical isolate IDs across folds) cannot exclude the possibility that distinct viral variants sampled over time from the same individual appear in different folds.
- **Laboratory fold-change ($\text{FC} \ge 3.0$) vs clinical virologic failure:** All targets represent standardized PhenoSense *in vitro* $\text{IC}_{50}$ fold-change cutoffs ($\text{FC} \ge 3.0$), which is an established laboratory surrogate rather than direct clinical treatment outcome.
- **Subtype & protease length scope:** Stanford HIVDB panels reflect predominantly HIV-1 group M (largely subtype B-enriched cohorts) spanning `99` aa Protease and `240` aa N-terminal Reverse Transcriptase.

## 2. Drug-Level & Calibration Nuances

- **Not every drug improves uniformly:** Under Track B 5-Seed Mean AUROC (`m=18` Holm-Bonferroni), `EXP401_Joint` yields statistically significant improvements over `M01_Matched` on `DRV` (`+0.01190`), `LPV` (`+0.00309`), `TPV` (`+0.01906`), `DDI` (`+0.03673`), and `TDF` (`+0.02561`), and outperforms `JointSharedNoDrugControl` on `AZT` (`+0.00718`) and `DDI` (`+0.04304`). Conversely, on `EFV` (`0.98103` vs `0.98350`), `ETR` (`0.90495` vs `0.90762`), `AZT` (`0.96639` vs `0.96801`), `NVP` (`0.97293` vs `0.97477`), and `3TC` (`0.98223` vs `0.98624` vs XGBoost), `EXP401_Joint` is tied or nominally slightly behind a specialist comparator (none significant after `m=18` Holm adjustment on Track B; however on Track A `M01_Matched` beats `EXP401_Joint` on `EFV` at `0.98459` vs `0.97902`, `delta=-0.00557`, `p_holm=0.0036`).
- **RPV mechanism attribution & statistical power:** While `EXP401_Joint` improves `RPV` 5-Seed Mean AUROC from `0.80384` (`M01_Matched`) to `0.84166` (`+0.03782`), ablation against `JointSharedNoDrugControl` (`0.84296`) demonstrates that the gain arises from the **shared multi-drug backbone**, not drug-query conditioning (`-0.00130`), and with only $n=302$ (`116` resistant) isolates, the contrast against `M01_Matched` does not survive Holm correction ($p_{\text{Holm}}=0.0820$). `RPV` also shows high raw calibration error (`ECE = 0.12857` seed 42, improving only partially after OOF recalibration) and lower `DDI` PR-AUC (`0.586–0.65`) due to `8.8%` positive prevalence.
- **Raw probability calibration vs discrimination:** Across all 18 drugs on Track B 5-Seed Ensemble, `EXP401_Joint` achieves the lowest Brier score (`0.05809`), while `JointSharedNoDrugControl` achieves lower uncalibrated 10-bin ECE (`0.02125` vs `0.02383`). Out-of-fold Platt recalibration reduces `EXP401_Joint` ECE to `0.01884` (`0.01979` mean seed), so probability-threshold clinical tools should include post-hoc OOF calibration.

## 3. Interpretability Scope

EXP-401 establishes mechanistic separation strictly through **controlled architectural ablation** (`M01_Matched` -> `JointSharedNoDrugControl` -> `EXP401_Joint`). Residue-level attention weight extraction or Integrated Gradients attribution maps across all 80 saved neural checkpoints were not generated or audited; therefore [`src/interpretability/mechanism_decomposition.py`](../src/interpretability/mechanism_decomposition.py) provides verified causal performance decompositions without claiming unverified residue-attribution validation.

## 4. Non-Comparability With External Benchmarks

- **Hayden Farquhar (2025) [`HIV-ESM-2`](https://github.com/hayden-farquhar/HIV-ESM-2):** Farquhar reports `0.968` ROC-AUC on a different HIVDB preparation, missingness pattern, and fold protocol. Because datasets, splits, and preprocessing differ, **no direct numerical superiority or equivalence claim** can be made against `0.968`.
- **Contaminated Phase 5.1 / 5.3 runs & pre-EXP-401 `v2.2.0` baselines:** Earlier exploratory Phase 5.1/5.3 artifacts (`9` drugs only / random per-drug sample splits) contained cross-isolate/sequence leakage and are excluded entirely. Historical `v2.2.0` single-seed baselines (`0.9466` unweighted 18-drug mutation baseline vs. `0.9411` unweighted 18-drug arithmetic mean of per-drug `esm2_auc` rows `2–19` in [`esm2_vs_baseline.csv`](../results/historical/esm2_vs_baseline.csv), whereas preserved summary row `20` `MEAN` records `0.9430` without paired OOF arrays) remain isolated in [`results/historical/`](../results/historical/) strictly for archival reference and are **not** EXP-401 results.

## 5. Exploratory EXP-402 Status

EXP-402 (`EXP402MHAMeanMax`, `2,112,646` params) completed only a single-seed (`seed=42`) Track B pilot (`0.95860` vs `0.95521`). Planned Stage 7 5-seed confirmation was blocked by a host GPU NVML/cgroup outage prior to execution. EXP-402 must therefore be treated solely as a preliminary single-seed signal requiring independent multi-seed confirmation before drawing confirmatory conclusions.
