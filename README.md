# HIV-ESM2-Research: Joint Multi-Drug Protein Language Modeling for HIV-1 Drug Resistance

**Authors:** Jyothika A P and Divya Srija

A reproducible, independently audited deep-learning benchmark and codebase (**EXP-401**, release `v3.0.0`) for predicting HIV-1 phenotypic drug resistance across **18 antiretrovirals** (`8` Protease Inhibitors, `6` NRTIs, `4` NNRTIs) using frozen per-residue **ESM-2 (650M)** representations, a shared Protease/Reverse-Transcriptase encoder, hierarchical drug-class conditioning, rarity-modulated cross-attention, and strict sequence-disjoint cross-validation with cluster-bootstrap inference.

---

## 1. Research Motivation & Problem Statement

Standard Stanford HIV Drug Resistance Database (HIVDB) assay panels are sparse: across `5,846` evaluated genotype-phenotype panels (`4,373` canonical isolates, `4,017` unique sequences), only `28,164` of `105,228` possible sequence-drug entries (`26.77%`) have measured fold-change ($\text{FC}$) labels. Earlier per-drug deep architectures (`M01_Matched`) train 18 isolated models (`28.06M` combined parameters across `720` checkpoints), starving low-sample drugs such as **RPV** ($n=302$), **ETR** ($n=914$), **TDF** ($n=1{,}416$), and **DDI** ($n=1{,}696$).

**EXP-401** replaces 18 separate neural predictors with one genuinely joint multi-drug network (**`EXP401_Joint`**, `1,915,011` parameters, `40` total checkpoints) trained across all `18` drugs simultaneously and audited against matched baselines under exact-sequence-disjoint (**Track B**) and isolate-disjoint (**Track A**) splits.

---

## 2. Key Scientific Contributions

1. **Joint Shared PR/RT Encoder Across Viral Proteins:** A single `SharedSequenceEncoder` processes both Protease (`99` aa) and Reverse Transcriptase (`240` aa) isolates jointly using masked per-residue $\mathbf{E}_{\text{pat}}$, mutation-difference embeddings $\Delta\mathbf{E} = \mathbf{E}_{\text{pat}} - \mathbf{E}_{\text{ref}}$, binary mutation indicators, and explicit key-padding masks.
2. **Train-Only Rare-Mutation-Aware Cross-Attention:** Inverse mutation frequency weights computed strictly on inner training partitions modulate drug-conditioned cross-attention logits via a learnable prior scale $\gamma$.
3. **Hierarchical Class & Drug Conditioning:** Additive pharmacological class (`PI`, `NRTI`, `NNRTI`) and drug identity query tokens extract drug-specific resistance cues fused through a learned sigmoid context gate.
4. **Controlled Mechanistic Ablation:** Comparing `M01_Matched` (per-drug), `JointSharedNoDrugControl` (`1,260,068` params, shared backbone without drug tokens), and `EXP401_Joint` isolates the distinct causal effects of shared representation learning vs. drug conditioning.
5. **Rigorous Sequence-Disjoint Evaluation & Cluster Bootstrap:** Separates primary exact-sequence-disjoint **Track B** (`0` shared sequences across folds) from isolate-disjoint **Track A** (`142` cross-fold shared sequences) and evaluates significance via $B=10{,}000$ cluster-bootstrap resampling over $K=4{,}017$ exact sequence clusters with Holm–Bonferroni correction.
6. **Probability Calibration & Continuous Readout:** Reports Brier score, raw 10-bin ECE, leak-free OOF Platt recalibration, OOF Youden thresholds, and $\log_{10}(\text{FC})$ regression accuracy.

> [!NOTE]
> Earlier historical `v2.2.0` single-seed results (`0.9466` mutation baseline vs. `0.9411` unweighted 18-drug arithmetic mean pooled ESM-2 across rows `2–19`, with `0.9430` preserved in the historical summary `MEAN` row of `esm2_vs_baseline.csv` without paired OOF arrays) are archived in [`results/historical/`](results/historical/) for provenance only and are **not** EXP-401 results; deprecated exploratory Phase 5.1/5.3 runs are excluded. Do not compare EXP-401 numerics directly to Hayden Farquhar's reported `0.968` ROC-AUC ([`HIV-ESM-2`](https://github.com/hayden-farquhar/HIV-ESM-2)): datasets, splits, and preprocessing protocols differ.

---

## 3. Method Overview

```mermaid
flowchart LR
    A["Stanford HIVDB Panels\n5,846 samples | 18 drugs\n28,164 FC labels"] --> B["ESM-2 (650M, d=1280)\nPer-residue E & ΔE + Train-Only\nMutation Rarity Weights"]
    B --> C["Leak-Free Split Control\nTrack B: 3-fold Seq-Disjoint (K=4,017)\nTrack A: 5-fold Iso-Disjoint (K=4,373)"]
    C --> D["SharedSequenceEncoder\nPR (99) & RT (240) Masked Self-Attn"]
    D --> E["Hierarchical Class + Drug Queries\n+ Rarity Cross-Attn & Context Gate"]
    E --> F["Masked Multitask Loss\nBCE + 0.5 SmoothL1(log10 FC)"]
    F --> G["5-Seed Mean & Ensemble\nSequence-Cluster Bootstrap + OOF Cal."]
```

![EXP-401 Architecture & Experimental Design](figures/methodology/fig1_methodology_workflow.png)

For full mathematical equations and tensor dimensions, see [`docs/methodology.md`](docs/methodology.md).

---

## 4. EXP-401 Primary Results (`results/summary/`)

**Track B (3-Fold Exact-Sequence-Disjoint & Isolate-Disjoint, $K=4{,}017$ sequence clusters)** is the **primary sequence-generalization benchmark**. Individual-run expectation (**5-Seed Mean ± SD**) and variance-reduced model averaging (**5-Seed Ensemble**) are always reported separately.

### Table 1: Primary Track B Benchmark (Sequence-Disjoint, 18 Drugs, $N=28{,}164$ Predictions)

| Model | Regime | Macro AUROC (18) | PI (8) | NRTI (6) | NNRTI (4) | Difficult-5 | Low-Sample-4 | PR-AUC (Trapz) | Brier Score | Raw ECE | Recal. ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`EXP401_Joint`** | **5-Seed Mean ± SD** | **`0.95319 ± 0.00245`** | **`0.97415`** | **`0.94394`** | **`0.92514`** | **`0.90052`** | **`0.89216`** | **`0.89195`** | **`0.06566`** | `0.03561` | **`0.01979`** |
| `JointSharedNoDrugControl` | 5-Seed Mean ± SD | `0.94798 ± 0.00371` | `0.97242` | `0.93397` | `0.92014` | `0.88704` | `0.87667` | `0.87995` | `0.06626` | **`0.02398`** | `0.02002` |
| `M07_Matched` (XGBoost) | 5-Seed Mean ± SD | `0.94679 ± 0.00048` | `0.97169` | `0.93354` | `0.91686` | `0.88258` | `0.86899` | `0.88176` | `0.06973` | `0.03620` | `0.02020` |
| `M01_Matched` (Per-Drug) | 5-Seed Mean ± SD | `0.94435 ± 0.00294` | `0.96774` | `0.93110` | `0.91743` | `0.87933` | `0.86779` | `0.88079` | `0.07043` | `0.04165` | `0.02576` |
| `M06Max_Matched` (LogReg) | Seed 42 Only | `0.94134` | `0.96801` | `0.92647` | `0.91033` | `0.86863` | `0.85604` | `0.88716` | `0.08051` | `0.06997` | `0.01893` |
| **`EXP401_Joint`** | **5-Seed Ensemble** | **`0.96129`** | **`0.97865`** | **`0.95428`** | **`0.93708`** | **`0.91731`** | **`0.91058`** | **`0.90833`** | **`0.05809`** | `0.02383` | `0.01884` |
| `JointSharedNoDrugControl` | 5-Seed Ensemble | `0.95698` | `0.97701` | `0.94484` | `0.93515` | `0.90640` | `0.89743` | `0.90293` | `0.05947` | **`0.02125`** | **`0.01652`** |
| `M01_Matched` (Per-Drug) | 5-Seed Ensemble | `0.95364` | `0.97386` | `0.94576` | `0.92503` | `0.89881` | `0.88992` | `0.89731` | `0.06267` | `0.02653` | `0.02388` |
| `M07_Matched` (XGBoost) | 5-Seed Ensemble | `0.94719` | `0.97194` | `0.93434` | `0.91696` | `0.88343` | `0.86989` | `0.88245` | `0.06932` | `0.03519` | `0.01944` |

### Table 2: Secondary Track A Benchmark (Isolate-Disjoint Only, $K=4{,}373$ Isolates)

| Model | 5-Seed Mean ± SD Macro AUROC | 5-Seed Ensemble Macro AUROC |
| --- | --- | --- |
| **`EXP401_Joint`** | **`0.95748 ± 0.00129`** | **`0.96412`** |
| `JointSharedNoDrugControl` | `0.95254 ± 0.00264` | `0.96027` |
| `M07_Matched` (XGBoost) | `0.95004 ± 0.00017` | `0.95057` |
| `M01_Matched` (Per-Drug) | `0.94692 ± 0.00320` | `0.95764` |
| `M06Max_Matched` (Seed 42) | `0.94407` | — |

![Track B Overall Discrimination & Sequence-Cluster Bootstrap](figures/performance/fig2_track_b_overall_comparison.png)

---

## 5. Track A vs. Track B Leakage Control (`docs/evaluation_protocol.md`)

- **Track B (Primary):** 3-fold stratified group split on `sequence_hash_md5` with **`0` sequence crossings** and **`0` canonical isolate crossings** (`4,017` unique sequences). Measures genuine **out-of-sequence generalization**.
- **Track A (Secondary):** 5-fold stratified group split on `canonical_isolate_id` (`0` isolate crossings), in which **`142` identical amino-acid sequences span outer folds**. Track A **must not** be cited as sequence-disjoint.
- **No Patient IDs:** Stanford HIVDB genotype-phenotype CSVs omit longitudinal `PtID` identifiers, so strict patient-level independence cannot be claimed for either track.

![Track A vs Track B & Seed Variability](figures/performance/fig3_track_a_vs_b_and_seed_variability.png)

---

## 6. Per-Drug Findings, Mechanistic Ablation & Nuanced / Negative Results

- **Primary paired macro gains (Track B 5-Seed Mean, $K=4{,}017$ seq clusters, $m=4$ Holm-Bonferroni):**
  `EXP401_Joint` outperforms all 4 matched comparators with Holm-adjusted significance:
  `+0.00885` vs `M01_Matched` (`[+0.00581, +0.01184]`, $p_{\text{Holm}}=0.0008$), `+0.00521` vs `JointSharedNoDrugControl` (`[+0.00311, +0.00745]`, $p_{\text{Holm}}=0.0008$), `+0.00640` vs `M07_Matched` (`[+0.00228, +0.01054]`, $p_{\text{Holm}}=0.0030$), and `+0.01185` vs `M06Max_Matched` (`[+0.00729, +0.01658]`, $p_{\text{Holm}}=0.0008$). Under isolate-cluster sensitivity ($K=4{,}373$), all 16 contrasts remain significant at $p_{\text{Holm}}=0.0008$.
- **Significant drug-level gains (`m=18` Holm vs `M01_Matched`):** **`DDI`** (`0.90106` vs `0.86434`, $+0.03673$, $p_{\text{Holm}}=0.0036$), **`TDF`** (`0.92097` vs `0.89536`, $+0.02561$, $p_{\text{Holm}}=0.0308$), **`TPV`** (`0.92614` vs `0.90708`, $+0.01906$, $p_{\text{Holm}}=0.0210$), **`DRV`** (`0.97791` vs `0.96601`, $+0.01190$, $p_{\text{Holm}}=0.0036$), and **`LPV`** (`0.98829` vs `0.98521`, $+0.00309$, $p_{\text{Holm}}=0.0160$).
- **Important Negative & Nuanced Findings (Transparency):**
  1. **RPV gain stems from shared backbone, not drug conditioning:** `EXP401_Joint` improves `RPV` from `0.80384` (`M01_Matched`) to `0.84166` (`+0.03782`), yet matches `JointSharedNoDrugControl` (`0.84296`, $\Delta=-0.00130$). Moreover, because `RPV` only has $n=302$ (`116` resistant), the `M01_Matched` contrast ($p_{\text{raw}}=0.0410$) does **not** pass Holm multiplicity ($p_{\text{Holm}}=0.0820$). `EXP401_Joint` does cut `RPV` seed SD by **~3×** (`0.00679` vs `0.02134`).
  2. **Shared backbone vs. drug conditioning split (`Figure 6`):** Drug conditioning adds significant signal for **`DDI`** (`+0.04304` vs `Control`, $p_{\text{Holm}}=0.0036$) and **`AZT`** (`+0.00718`, $p_{\text{Holm}}=0.0036$).
  3. **No universal per-drug dominance:** `EXP401_Joint` is tied or nominally below specialist comparators on **`EFV`** (`0.98103` vs `M01_Matched` `0.98350`), **`ETR`** (`0.90495` vs `M01_Matched` `0.90762`), **`AZT`** (`0.96639` vs `M01_Matched` `0.96801`), and **`3TC`** (`0.98223` vs XGBoost `0.98624`).

![Per-Drug Sequence-Disjoint Discrimination](figures/per_drug/fig4_per_drug_auroc_comparison.png)
![Mechanistic Ablation Decomposition](figures/interpretability/fig6_mechanism_ablation_decomposition.png)

---

## 7. Calibration & Threshold Summary (`results/calibration/`)

- On Track B **5-Seed Ensemble**, `EXP401_Joint` achieves the lowest Macro Brier score (`0.05809`) and competitive $\log_{10}(\text{FC})$ accuracy (`RMSE=0.29725`, `Pearson r=0.87978`).
- However, `JointSharedNoDrugControl` has better uncalibrated 10-bin ECE (`0.02125` ensemble / `0.02398` mean vs `0.02383` / `0.03561`). Applying leak-free OOF Platt recalibration reduces `EXP401_Joint` ECE to **`0.01884` (ensemble)** and **`0.01979` (mean)**. High-skew / low-$n$ drugs such as `RPV` (`ECE=0.12857` seed 42; `0.09321` 5-seed ensemble, `0.07306` recalibrated) and `DDI` (`PR-AUC=0.586` seed 42; `0.63286` 5-seed ensemble) require careful post-hoc probability calibration before thresholded deployment.

![Calibration Reliability & Brier Summary](figures/performance/fig7_calibration_and_brier.png)

---

## 8. Exploratory Work (Separate From Primary EXP-401 Claims)

**EXP-402** (`EXP402MHAMeanMax`, `2,112,646` params in [`src/models/exp402_c1_exploratory.py`](src/models/exp402_c1_exploratory.py)) explored multi-head cross-attention + max/mean pooling + skip readout:
- **Stage 6 Track B Pilot (`seed=42` ONLY):** Achieved `0.95860` macro AUROC vs `EXP401_Joint [Seed 42]` `0.95521` ($\Delta = +0.00339$, 95% sequence-cluster CI $[+0.00095, +0.00581]$, $p=0.006799$).
- **Stage 7 Confirmation Blocked:** Multi-seed confirmation across seeds and Track A could not run due to a host GPU driver/NVML outage before training began.
- Consequently, EXP-402 is strictly segregated in [`results/exploratory_exp402/`](results/exploratory_exp402/) and excluded from headline EXP-401 claims.

---

## 9. Repository Structure

| Path | Role |
| --- | --- |
| [`configs/`](configs/) | Portable JSON configs for EXP-401 (`exp401_config.json`) & exploratory EXP-402 (`exp402_c1_exploratory_config.json`) |
| [`src/`](src/) | Modular Python package (`data/`, `models/`, `evaluation/`, `interpretability/`, `utilities/`, `preprocessing/`) |
| [`scripts/`](scripts/) | End-to-end CLIs for preprocessing, split auditing, training, matched baselines, evaluation, and plotting |
| [`notebooks/`](notebooks/) | `01`–`08` fully executed Jupyter notebooks reproducing audit checks, figures, and ablation/bootstrap analyses |
| [`results/`](results/) | Audited EXP-401 CSVs, telemetry, archived `v2.2.0` baselines (`historical/`), and exploratory `EXP-402` pilot (`exploratory_exp402/`) |
| [`figures/`](figures/) | 300-DPI publication figures generated via `scripts/analysis/generate_publication_figures.py` |
| [`docs/`](docs/) | Detailed methodology, design, data dictionary, protocol, statistics, history, reproducibility, & limitations |
| [`tests/`](tests/) | Unit, architecture/gradient, split-invariant, evaluator, and repository integrity checks |

---

## 10. Installation

```bash
git clone https://github.com/jyothikacodes/HIV-ESM2-Research.git
cd HIV-ESM2-Research
conda env create -f environment.yml
conda activate hiv-esm2-research
# Optional, only required to re-extract ESM-2 650M tensors from FASTA files:
pip install -r requirements-esm2.txt
```

---

## 11. Data Access & Preparation

Large external binary embeddings (`~16–20 GB`) and raw third-party HIVDB downloads are excluded from Git tracking (see [`data/README.md`](data/README.md) and [`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md)):

- **Out-of-the-box offline analysis (`Tier 1`):** Everything needed to verify split statistics ([`data/derived/exp401_split_verification_summary.json`](data/derived/exp401_split_verification_summary.json)), execute notebooks `01`–`08`, regenerate `figures/`, inspect `results/`, and run all tests is already included.
- **Full retraining (`Tier 2`):** Download `PI`, `NRTI`, and `NNRTI` genotype-phenotype tables from <https://hivdb.stanford.edu/pages/genopheno.dataset.html> into `data/raw/`, then extract embeddings and construct unified splits via `scripts/preprocessing/`.

---

## 12. Reproduction Workflow

```bash
# 1. Offline architecture, panel-bridge, & statistical pipeline checks (CPU-safe, no downloads required)
python scripts/preprocessing/prepare_exp401_panels.py --preflight-check
python scripts/preprocessing/build_splits_and_audit.py --verify-only
python scripts/training/run_exp401_trainer.py --preflight-check
python scripts/training/run_matched_baselines.py --preflight-check
python scripts/evaluation/evaluate_exp401.py --smoke-test
python scripts/analysis/generate_publication_figures.py

# 2. Full Tier-2 end-to-end training (requires external Stanford HIVDB raw files in data/raw/ + fair-esm==2.0.0)
python scripts/preprocessing/verify_preprocessing_pipeline.py
python scripts/preprocessing/prepare_exp401_panels.py --prepare-panels --extract-panel-embeddings
python scripts/preprocessing/build_splits_and_audit.py
python scripts/training/run_exp401_trainer.py --model ALL --track ALL --execute-approved
python scripts/training/run_matched_baselines.py --baseline ALL --track ALL --execute-approved
python scripts/evaluation/evaluate_exp401.py --eval-out-dir outputs/exp401/results
```

---

## 13. Hardware Requirements

- **Tier 1 (Evaluation, Figures, Notebooks, Preflight Tests):** CPU-only (`~1–2 GB` RAM), executes cleanly in seconds.
- **Tier 2 (EXP-401 Full Training):** Audited runs executed in `float32` on an NVIDIA H100 PCIe MIG `2g.20gb` (`EXP401_Joint` peak VRAM **`621.91 MiB`**, total 5-seed Track B + Track A runtime **`155.28 min`** vs **`374.35 min`** for per-drug `M01_Matched`). Any CUDA GPU with `>= 4 GB` VRAM is sufficient for neural training; `>= 20 GB` disk is recommended for cached embeddings.

---

## 14. Running Tests

```bash
pytest -v tests/
```

---

## 15. Citation

If you use this codebase or the EXP-401 benchmarks, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{jyothika_divya_2026_hiv_esm2_exp401,
  author       = {Jyothika A P and Divya Srija},
  title        = {HIV-ESM2-Research: Joint Multi-Drug Protein Language Modeling for HIV-1 Drug Resistance (EXP-401)},
  version      = {3.0.0},
  year         = {2026},
  url          = {https://github.com/jyothikacodes/HIV-ESM2-Research}
}
```

---

## 16. License, Attribution & Limitations

- Released under the [MIT License](LICENSE), preserving original upstream copyright ([Hayden Farquhar, 2025](https://github.com/hayden-farquhar/HIV-ESM-2)) alongside extensions and EXP-401 research by **Jyothika A P** and **Divya Srija**.
- Detailed caveats—including absence of patient IDs, *in vitro* fold-change surrogacy, calibration behavior on rare-mutation NNRTIs (`RPV`), and non-comparability with external benchmarks—are documented in [`docs/limitations.md`](docs/limitations.md).
