# Scientific Scope & Limitations

Clear methodological transparency requires stating explicitly what **EXP-401** and **EXP-402** establish and what they do **not** establish.

## 1. Cohort & Identity Limitations

- **No patient-level independence (`PtID` unavailable):** Public Stanford HIVDB genotype-phenotype CSV files omit longitudinal patient identifiers (`PtID`s). Even **Track B** (`0` sequence crossings, `0` isolate crossings) cannot exclude distinct viral variants sampled over time from the same person appearing across folds.
- **Laboratory fold-change ($\text{FC} \ge 3.0$) vs. clinical outcome:** Targets measure PhenoSense *in vitro* $\text{IC}_{50}$ fold-change cutoffs ($\text{FC} \ge 3.0$), not direct virologic treatment failure.
- **Subtype & region scope:** Panels reflect predominantly HIV-1 group M (largely subtype B-enriched cohorts) covering `99` aa Protease and `240` aa N-terminal Reverse Transcriptase, without external cohort or non-B subtype validation.

## 2. EXP-401 Drug-Level & Calibration Nuances

- **No universal per-drug dominance:** Under Track B 5-Seed Mean AUROC (`m=18` Holm-Bonferroni), `EXP401_Joint` beats `M01_Matched` significantly on `DRV`, `LPV`, `TPV`, `DDI`, and `TDF`, and beats `JointSharedNoDrugControl` on `AZT` and `DDI`, while tying or trailing specialist comparators slightly on `EFV`, `ETR`, `AZT`, `NVP`, and `3TC`.
- **RPV attribution & calibration:** `EXP401_Joint`'s `RPV` gain (`+0.03782`) stems from the shared multi-drug backbone (`JointSharedNoDrugControl = 0.84296`), not drug conditioning (`-0.00130`), and is non-significant after Holm correction ($p_{\text{Holm}}=0.0820$, $n=302$). Raw `RPV` calibration error is elevated before OOF Platt recalibration.

## 3. EXP-402 Stage 7 & Rare-Mutation Limitations

- **5-Seed Ensemble vs. EXP-401 Is Not Significant:** While `EXP402_MHA_MeanMax` shows a significant Track B **5-seed mean** macro AUROC difference over `EXP401_Joint` (`+0.00147`, `p_Holm=0.008999`), the **5-seed ensemble** AUROC delta (`+0.00095`, `95% CI [-0.00049, +0.00249]`, `p_Holm=0.2102`) is **not statistically significant**, and `0/18` per-drug or low-sample-4 contrasts reach Holm significance against `EXP401_Joint`.
- **5-Seed Ensemble Rare-Mutation AUROC Is Not Significant:** On `<1%`, `<5%`, and `DRM <5%` strata, 5-seed ensemble AUROC deltas (`+0.00122` to `+0.00230`) fail Holm correction ($p_{\text{Holm}}=0.098\text{–}0.534$), although ensemble AUPRC remains Holm-significant on `<5%` (`+0.00614`, $p_{\text{Holm}}=0.0464$) and `DRM <5%` (`+0.00666`, $p_{\text{Holm}}=0.0144$).
- **M184V / K103N Dependence & Unseen (`0%`) Power Limit:** Excluding `M184V` or `K103N` carriers from `DRM <5%` drops the 5-seed mean AUROC delta from `+0.00242` to `+0.00109` ($p_{\text{boot}}=0.418$). Unseen (`0%`) mutations (`326` clusters, `2,237` obs) remain statistically inconclusive (`p_boot=0.630` mean / `0.187` ensemble).
- **Confounding Between Rare Mutations and Resistance Prevalence:** Rare-mutation isolates in HIVDB have **higher** resistance prevalence (`49.3%` in `<1%`, `62.7%` in `DRM <1%`) than common/WT strata (`21.0%`), distinct from `low_sample4_drugs` rare resistance phenotypes (`15.9%` resistant, `p_boot=0.130`). `wt_at_drms` contains only `26` resistant observations across `8/18` drugs, yielding a degenerate macro AUROC (`0.403`).
- **Scope Excluded from Stage 7:** Track A evaluation for `EXP402_MHA_MeanMax`, alternative candidates (`C2`/`C3`), and fresh-clone Tier-2 end-to-end execution were not performed.

## 4. Residue-Attention & Biological Interpretation Caveats

- **Associative localization, not causal mechanism:** Extracted cross-attention precedes `gate_net` fusion with `[h_mean, h_max]` (`~36–47%` weight). Attention weights do not prove a substitution causes clinical resistance; perturbation or gradient attributions across all checkpoints were not computed.
- **Architectural rarity prior induction:** `Head 3` ($\gamma = 1.006 \pm 0.002$) receives explicit $\gamma_h \log(w_{\text{rare}})$ logit bias, so higher attention on rare variants is partly induced by architecture rather than independent biological discovery.
- **Uniform-position permutation null limitation:** DRM permutation tests assume all positions `1..L` are exchangeable under the null, ignoring residue-specific mutation rate heterogeneity and the explicit rarity prior. Controlling WT attention via `res_minus_sus_diff` reduces Holm-significant drugs from `18/18` (`resistant_mean`) to `15/18` (`3TC`, `ABC`, `TDF` non-significant).
- **Carrier-vs-WT confounding & residual `K103N` weight:** Unpaired `M184V` and `K103N` carrier groups carry ~2× more companion DRMs (`5.6–5.9` vs `2.8–3.8`) and higher resistance than WT; only paired identical-carrier contrasts control genetic background. On 2nd-gen NNRTIs `ETR` and `RPV`, `EXP402` retains `0.0995`–`0.1364` attention at RT `103` (vs `0.0030`–`0.0052` in `EXP401`).

## 5. Non-Comparability With External Benchmarks

- **Hayden Farquhar (2025) [`HIV-ESM-2`](https://github.com/hayden-farquhar/HIV-ESM-2):** Differences in dataset curation, split construction, and missing-label structure preclude direct numerical comparisons with `0.968` ROC-AUC. Historical `v2.2.0` baselines remain isolated in [`results/historical/`](../results/historical/).
