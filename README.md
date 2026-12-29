# HIV-ESM2-Research: Joint Multi-Drug Protein Language Modeling for HIV-1 Drug Resistance

**Authors:** **Jyothika A P**<sup>1</sup>, **Divya Srija**<sup>2</sup> and **Chandra Mohan Dasari**<sup>3,\*</sup>

- <sup>1</sup> Department of Computer Science and Engineering, Indian Institute of Information Technology Kottayam (IIIT Kottayam), Kottayam, Kerala, India — [`jyothikapratheep@gmail.com`](mailto:jyothikapratheep@gmail.com)
- <sup>2</sup> Department of Bioinformatics, Amity University, Noida, Uttar Pradesh, India — [`divyasrija160105@gmail.com`](mailto:divyasrija160105@gmail.com)
- <sup>3</sup> Department of Computer Science, Indian Institute of Information Technology, Design and Manufacturing (IIITDM) Kurnool, Kurnool, Andhra Pradesh, India
- <sup>\*</sup> Corresponding author (contact details supplied at manuscript submission).
- **Contributions:** Jyothika A P completed the major part of the implementation; Divya Srija completed the major part of the manuscript preparation; Chandra Mohan Dasari provided supervision, methodological guidance, and critical revision of the manuscript.

A reproducible, internally validated deep-learning benchmark and codebase (**EXP-401** and **EXP-402**) for predicting HIV-1 phenotypic drug resistance across **18 antiretrovirals** (`8` Protease Inhibitors, `6` NRTIs, `4` NNRTIs) using frozen per-residue **ESM-2 (650M)** representations, a shared Protease/Reverse-Transcriptase encoder, hierarchical drug-class conditioning, rarity-modulated cross-attention, and strict sequence-disjoint cross-validation with cluster-bootstrap inference.

---

## 1. Research Overview & Contributions

Standard Stanford HIV Drug Resistance Database (HIVDB) assay panels are sparse under two distinct denominators: across the full theoretical $5{,}846 \times 18 = 105{,}228$ cross-panel matrix, `28,164` entries (`26.76%`) have measured fold-change ($\text{FC} \ge 3.0$) labels (reflecting that each isolate is assayed only against its own `PI`, `NRTI`, or `NNRTI` panel); within the `35,156` panel-eligible sequence-drug slots (`16,688` PI + `10,284` NRTI + `8,184` NNRTI), coverage is `80.1%` (`79.9%` PI, `95.2%` NRTI, `61.4%` NNRTI). Training `18` isolated per-drug neural models (`M01_Matched`, `28.06M` parameters across `720` checkpoints) starves low-sample drugs such as **RPV** ($n=302$), **ETR** ($n=914$), **TDF** ($n=1{,}416$), and **DDI** ($n=1{,}696$).

This repository presents two multi-drug configurations evaluated on the exact same unified splits and matched baselines:

1. **`EXP401_Joint` (`EXP-401`, `1,915,011` params, `40` checkpoints across Track B + Track A):** Replaces 18 isolated models with a joint `SharedSequenceEncoder`, hierarchical class/drug query embeddings, training-only inverse-frequency rarity cross-attention ($\gamma$), adaptive context gate, and masked multi-task BCE + $\log_{10}(\text{FC})$ heads.
2. **`EXP402_MHA_MeanMax` (`EXP-402` Stage 7, `2,112,646` params, `15` Track B checkpoints):** Extends `EXP401_Joint` on Track B (`5` seeds × `3` folds) with **4-head rarity-modulated drug cross-attention** ($\gamma_{\text{init}} = (0.0, 0.25, 0.5, 1.0)$) and **masked hybrid Mean+Max global pooling**, evaluated alongside post-hoc training-only **rare-mutation stratification** and **residue-level cross-attention analysis**.

> [!NOTE]
> Earlier historical `v2.2.0` single-seed results (`results/historical/`) and contaminated Phase 5.1/5.3 prototypes are archived or excluded. Do **not** compare numerics directly to Hayden Farquhar's reported `0.968` ROC-AUC ([Farquhar, 2026](docs/REFERENCES.md); [`HIV-ESM-2`](https://github.com/hayden-farquhar/HIV-ESM-2)): datasets, splits, and preprocessing protocols differ.

---

## 2. Primary Evaluation Framework: Track B vs. Track A

- **Track B (Primary Benchmark):** 3-fold stratified group split on `sequence_hash_md5` with **`0` sequence crossings** and **`0` canonical isolate crossings** ($K=4{,}017$ unique sequences, $N=28{,}164$ labels). Measures **out-of-sequence generalization**.
- **Track A (Secondary EXP-401 Benchmark):** 5-fold group split on `canonical_isolate_id` ($K=4{,}373$ isolates), where **`142` identical amino-acid sequences span outer folds** (isolate-disjoint only, **not** sequence-disjoint). Stage 7 EXP-402 was conducted on Track B only.
- **No Patient IDs:** Raw HIVDB files omit longitudinal `PtID` identifiers, so strict patient-level independence cannot be claimed for either track.

---

## 3. Main Results: EXP-401 & EXP-402 (Track B, Sequence-Disjoint)

Individual-run expectation (**5-Seed Mean ± SD**) and probability-averaged models (**5-Seed Ensemble**) are always reported separately. All EXP-401 results (`results/summary/`, `v3.0.0`) are preserved unchanged alongside EXP-402 Stage 7 (`results/exp402/stage7/`).

### Table 1: Track B Benchmark Across All 18 Drugs ($K=4{,}017$ Sequence Clusters, $N=28{,}164$)

| Model | Regime | Macro AUROC (18) | PI (8) | NRTI (6) | NNRTI (4) | Difficult-5 | Low-Sample-4 | PR-AUC (Trapz) | Brier Score | Raw ECE | Recal. ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`EXP402_MHA_MeanMax`** | **5-Seed Mean ± SD** | **`0.95466 ± 0.00252`** | **`0.97453`** | **`0.94652`** | **`0.92713`** | **`0.90409`** | **`0.89544`** | **`0.89717`** | **`0.06565`** | `0.03909` | `0.02062` |
| **`EXP401_Joint`** | **5-Seed Mean ± SD** | `0.95319 ± 0.00245` | `0.97415` | `0.94394` | `0.92514` | `0.90052` | `0.89216` | `0.89195` | `0.06566` | `0.03561` | **`0.01979`** |
| `JointSharedNoDrugControl` | 5-Seed Mean ± SD | `0.94798 ± 0.00371` | `0.97242` | `0.93397` | `0.92014` | `0.88704` | `0.87667` | `0.87995` | `0.06626` | **`0.02398`** | `0.02002` |
| `M07_Matched` (XGBoost) | 5-Seed Mean ± SD | `0.94679 ± 0.00048` | `0.97169` | `0.93354` | `0.91686` | `0.88258` | `0.86899` | `0.88176` | `0.06973` | `0.03620` | `0.02020` |
| `M01_Matched` (Per-Drug) | 5-Seed Mean ± SD | `0.94435 ± 0.00294` | `0.96774` | `0.93110` | `0.91743` | `0.87933` | `0.86779` | `0.88079` | `0.07043` | `0.04165` | `0.02576` |
| `M06Max_Matched` (LogReg) | Seed 42 Only | `0.94134` | `0.96801` | `0.92647` | `0.91033` | `0.86863` | `0.85604` | `0.88716` | `0.08051` | `0.06997` | `0.01893` |
| **`EXP402_MHA_MeanMax`** | **5-Seed Ensemble** | `0.96224` *(n.s. vs 401)* | `0.97882` | `0.95523` | `0.93957` | `0.92030` | `0.91336` | `0.91405` | `0.05816` | `0.02586` | `0.01675` |
| **`EXP401_Joint`** | **5-Seed Ensemble** | `0.96129` | `0.97865` | `0.95428` | `0.93708` | `0.91731` | `0.91058` | `0.90833` | **`0.05809`** | `0.02383` | `0.01884` |
| `JointSharedNoDrugControl` | 5-Seed Ensemble | `0.95698` | `0.97701` | `0.94484` | `0.93515` | `0.90640` | `0.89743` | `0.90293` | `0.05947` | **`0.02125`** | **`0.01652`** |
| `M01_Matched` (Per-Drug) | 5-Seed Ensemble | `0.95364` | `0.97386` | `0.94576` | `0.92503` | `0.89881` | `0.88992` | `0.89731` | `0.06267` | `0.02653` | `0.02388` |
| `M07_Matched` (XGBoost) | 5-Seed Ensemble | `0.94719` | `0.97194` | `0.93434` | `0.91696` | `0.88343` | `0.86989` | `0.88245` | `0.06932` | `0.03519` | `0.01944` |

*(Secondary EXP-401 Track A [$K=4{,}373$]: `EXP401_Joint` achieves `0.95748 ± 0.00129` 5-seed mean and `0.96412` 5-seed ensemble AUROC; see [`results/summary/`](results/summary/).)*

### Statistical Significance Summary ($B=10{,}000$ Paired Sequence-Cluster Bootstrap, Holm–Bonferroni)

- **EXP-401 vs. Baselines:** `EXP401_Joint` outperforms all 4 matched comparators (`M01_Matched`, `JointSharedNoDrugControl`, `M07_Matched`, `M06Max_Matched`) on both 5-seed mean and ensemble ($p_{\text{Holm}} \le 0.0034$), with `RPV` gain (`+0.03782`) driven by the shared backbone and `DDI` (`+0.04304`) / `AZT` (`+0.00718`) driven by drug conditioning.
- **EXP-402 vs. EXP-401 (5-Seed Mean):** `EXP402_MHA_MeanMax` achieves a statistically significant macro AUROC difference of **`+0.00147`** (`95% CI [0.00036, 0.00258]`, $p_{\text{Holm}} = 0.008999$; isolate sensitivity $p_{\text{Holm}} = 0.0034$), and significantly outperforms `JointSharedNoDrugControl` (`+0.00668`), `M01_Matched` (`+0.01031`), `M07_Matched` (`+0.00787`), and `M06Max_Matched` (`+0.01331`) ($p_{\text{Holm}} \le 0.0016$).
- **EXP-402 vs. EXP-401 (5-Seed Ensemble — Non-Significant):** On the 5-seed ensemble, `EXP402_MHA_MeanMax` (`0.96224`) vs `EXP401_Joint` (`0.96129`) yields $\Delta = +0.00095$ (`95% CI [-0.00049, 0.00249]`, $p_{\text{Holm}} = 0.2102$; isolate sensitivity $p_{\text{Holm}} = 0.1686$) — **not statistically significant**. No single-drug delta out of 18 (`PAIRED_PER_DRUG_COMPARISONS.csv`) or 4 low-sample drugs (`PAIRED_LOW_SAMPLE_COMPARISONS.csv`) survives Holm correction against `EXP401_Joint`.

---

## 4. EXP-402 Post-Hoc Analyses & Mandatory Caveats

### 4.1 Rare-Mutation Stratification & Denominator Sensitivity ([`docs/rare_mutation_methodology.md`](docs/rare_mutation_methodology.md))
Using outer-fold training-only amino-acid frequencies (`5,000`-draw paired sequence-cluster bootstrap, [`results/exp402/rare_mutation/`](results/exp402/rare_mutation/)):
- **5-Seed Mean AUROC/AUPRC gains concentrate in rare-mutation strata:** `any mutation <1%` (`n=13,744`: $\Delta\text{AUROC}=+0.00226$, $p_{\text{Holm}}=0.0224$; $\Delta\text{AUPRC}=+0.00631$, $p_{\text{Holm}}=0.0080$), `<5%` (`+0.00177`, $p_{\text{Holm}}=0.0224$), `(0%, 1%)` (`+0.00258`, $p_{\text{Holm}}=0.0168$), and `DRM <5%` (`+0.00242`, $p_{\text{Holm}}=0.0320$), while common/WT strata (`>=1%`, `>=5%`) show no significant change ($p_{\text{Holm}} \ge 0.8366$).
- **Non-Significant Ensemble AUROC vs. Significant Ensemble AUPRC:** In the **5-seed ensemble**, rare-mutation **AUROC** gains are **not** Holm-significant (`<1%`: $+0.00122$, $p_{\text{Holm}}=0.5339$; `<5%`: $+0.00154$, $p_{\text{Holm}}=0.2384$; `DRM <5%`: $+0.00230$, $p_{\text{Holm}}=0.0976$), whereas **ensemble AUPRC** remains Holm-significant for `<5%` (`+0.00614`, $p_{\text{Holm}}=0.0464$) and `DRM <5%` (`+0.00666`, $p_{\text{Holm}}=0.0144$).
- **M184V/K103N Dependence & Exploratory Strata:** Excluding `M184V`/`K103N` from `DRM <5%` attenuates the 5-seed mean AUROC delta from `+0.00242` to **`+0.00109`** ($p_{\text{boot}}=0.4179$, n.s.). Unseen (`0%`, $n=2{,}237$) mutations and `Low-Sample-4` rare-phenotype drugs (`15.94%` resistant) remain exploratory/non-significant.
- **Denominator Sensitivity:** Comparing panel-row frequencies against `unique_seq` and `unique_isolate` outer-train denominators yields **`97.1%–100.0%`** observation-level agreement and unchanged statistical conclusions.

![Rare-Mutation Comparison](figures/exp402/fig1_rare_mutation_comparison.png)

### 4.2 Residue-Level Attention Localization ([`docs/residue_attention_analysis.md`](docs/residue_attention_analysis.md))
Extracting eval-mode held-out cross-attention across all 15 checkpoints per model (`max |Δlogit| = 8.88e-16`):
- **Prior-Guided Head Specialization (`Head 0..3`):** Rare `<1%` per-residue attention rises monotonically from `Head 0` ($\gamma = 0.010 \pm 0.004$, `0.0357 ± 0.0023`) to `Head 3` ($\gamma = 1.006 \pm 0.002$, `0.1197 ± 0.0071`). This separation is **partly induced architecturally** by the explicit $\gamma_h \log(w_{\text{rare}})$ logit prior, and `gate_net` retains `~36–47%` weight on `[h_mean, h_max]`.
- **IAS-USA 2022 DRM Enrichment (`PI L=99 max 4.95×` vs `RT L=240 max 12.0×`):** Top-20 enrichment is Holm-significant on **`18/18` drugs** under resistant-only profiles, vs **`15/18` drugs** under resistant-minus-susceptible differential profiles (`3TC`, `ABC`, `TDF` non-significant). Permutation tests assume uniform site exchangeability (`1..L`), which does not strictly hold under heterogeneous HIVDB mutation rates and rarity priors.
- **`M184V` & `K103N` Specificity:** Unpaired carrier-vs-WT contrasts are **confounded** by ~2× higher companion DRMs and resistance prevalence; **paired identical-carrier cross-drug contrasts** control genetic background (`M184V`: `3TC − AZT` $\Delta=+0.8133$; `K103N`: `EFV − ETR` $\Delta=+0.5917$, $p_{\text{Holm}}<10^{-8}$) without establishing mutation causality.

![Head Specialization](figures/exp402/fig2_head_gamma_specialization.png)
![M184V and K103N Specificity](figures/exp402/fig3_m184v_k103n_hotspot_specificity.png)
![DRM Enrichment](figures/exp402/fig4_drm_enrichment_18drugs.png)

---

## 5. Repository Structure & Links

| Directory | Contents |
| --- | --- |
| [`configs/`](configs/) | Portable configs: [`exp401_config.json`](configs/exp401_config.json), [`exp402_c1_config.json`](configs/exp402_c1_config.json), and [`exp402_c1_exploratory_config.json`](configs/exp402_c1_exploratory_config.json) |
| [`src/`](src/) | `SharedSequenceEncoder`, `JointMultidrugModel`, `EXP402MHAMeanMax`, `JointMultidrugDataset`, cluster bootstrap, DRM anchors, and portable path utilities |
| [`scripts/`](scripts/) | Preprocessing, EXP-401 training/evaluation (`evaluation/`, `training/`), and EXP-402 Stage 7 & follow-up CLIs ([`scripts/exp402/`](scripts/exp402/)) |
| [`results/`](results/) | Aggregate EXP-401 CSVs (`summary/`, `per_drug/`, `calibration/`, `statistics/`) and EXP-402 Stage 7 / follow-up CSVs ([`results/exp402/`](results/exp402/)) |
| [`figures/`](figures/) | Audited EXP-401 plots (`fig1`–`fig7`) and EXP-402 plots ([`figures/exp402/`](figures/exp402/)) — see [`figures/README.md`](figures/README.md) |
| [`docs/`](docs/) | Architecture, EXP-402 protocol, reconciled data dictionary, verified [`REFERENCES.md`](docs/REFERENCES.md), [`MANUSCRIPT_METADATA_CHECKLIST.md`](docs/MANUSCRIPT_METADATA_CHECKLIST.md), rare-mutation & attention docs, reproducibility, & limitations |
| [`tests/`](tests/) | Unit, gradient, split-invariant, schema-parity, EXP-402 release reconciliation, and privacy/hygiene tests |

---

## 6. Reproducibility, Data Access & Validation (`Tier 1` vs. `Tier 2`)

- **Tier 1 (Out-of-the-Box Offline Verification):** Runs directly from this checkout without downloads or GPUs — verifies EXP-401 + EXP-402 aggregate CSVs, regenerates all 11 figures (`7` EXP-401 + `4` EXP-402), and executes all unit/preflight/smoke tests:
  ```bash
  conda env create -f environment.yml && conda activate hiv-esm2-research
  python scripts/exp402/run_exp402_trainer.py --preflight-check
  python scripts/exp402/evaluate_exp402_stage7.py --smoke-test
  python scripts/exp402/run_exp402_rare_mutation_eval.py --smoke-test
  python scripts/exp402/generate_exp402_figures_and_validate.py
  python scripts/analysis/generate_publication_figures.py
  pytest -v tests/
  ```
- **Tier 1.5 (Verification from Archived Predictions — no GPU):** The per-isolate out-of-fold predictions and the `820` trained checkpoints behind every published number are archived as a Zenodo deposit (see [`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md)). With the predictions placed under `outputs/oof_predictions/`, one command re-derives the headline results from the raw per-isolate probabilities rather than trusting the aggregate CSVs:
  ```bash
  python scripts/verification/verify_from_oof.py
  ```
  It checks SHA-256 integrity against the sidecars written at training time, re-derives each track's split digest from the fold manifests committed under [`data/provenance/splits/`](data/provenance/splits/), recomputes all `62` published macro AUROC values (largest observed deviation `5e-6`), and recomputes the two Spearman correlations of Section 6.4. It exits non-zero on any failure.
- **Tier 2 (Full Retraining / Checkpoint Attention Extraction):** Raw Stanford HIVDB files, derived isolate-level metadata (`sample_rarity_annotations.csv`) and the `~16–20 GB` of stacked ESM-2 `.npy` tensors are **excluded** per data-restriction and Git size policies ([`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md)); the embeddings and model-input arrays were not retained and are regenerable only by re-running preprocessing. Full fresh-clone Tier-2 reproduction requires GPU training (`>= 4 GB` VRAM; H100 MIG peak `676.12 MiB` for EXP-402); fresh-clone Tier-2 end-to-end execution has **not** been independently run in a separate clean checkout ([`docs/reproducibility.md`](docs/reproducibility.md)).
- **Stanford HIVDB Data Access:** Researchers must download the required `PI`, `NRTI`, and `NNRTI` genotype-phenotype datasets separately from the official Stanford HIVDB dataset page (<https://hivdb.stanford.edu/pages/genopheno.dataset.html>); see [`data/README.md`](data/README.md) for download and placement instructions.

---

## 7. Citation, License & Limitations

- See [`docs/limitations.md`](docs/limitations.md) for full cohort, ensemble significance, attention-causality, and subtype scope caveats.
- Cite via [`CITATION.cff`](CITATION.cff) and [`docs/REFERENCES.md`](docs/REFERENCES.md) (`Jyothika A P, Divya Srija and Chandra Mohan Dasari`, MIT License; current release `v3.1.2`, preserving upstream attribution to [Hayden Farquhar (2026)](https://doi.org/10.1093/bioinformatics/btag260), ESM-2 [Lin et al., 2023], Stanford HIVDB [Rhee et al., 2003; Shafer, 2006], and IAS–USA 2022 [Wensing et al., 2022]). Manuscript declarations and journal-submission checklist items are tracked in [`docs/MANUSCRIPT_METADATA_CHECKLIST.md`](docs/MANUSCRIPT_METADATA_CHECKLIST.md).
