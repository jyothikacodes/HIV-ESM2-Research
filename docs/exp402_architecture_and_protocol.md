# EXP-402 Architecture & Stage 7 Track B Protocol

## 1. Architectural Evolution (`EXP402MHAMeanMax`)

**EXP-402 Candidate C1** ([`src/models/exp402_c1_exploratory.py`](../src/models/exp402_c1_exploratory.py), `2,112,646` trainable parameters; `+197,635` parameters over `EXP401_Joint`'s `1,915,011`) retains the exact shared PR/RT `SharedSequenceEncoder` and masked multi-task loss from EXP-401 while introducing two structural changes configured in [`configs/exp402_c1_config.json`](../configs/exp402_c1_config.json):

1. **4-Head Rarity-Modulated Drug Cross-Attention (`n_cross_heads = 4`, `d_head = 64`):** Replaces EXP-401's single scalar $\gamma$ (`gamma_init = 0.5`) with a learned 4-element vector $\boldsymbol{\gamma} \in \mathbb{R}^4$ initialized to `(0.0, 0.25, 0.5, 1.0)`. Head $h \in \{0, 1, 2, 3\}$ receives additive logit bias $\gamma_h \log(\text{clamp}(r_p, 1.0, 50.0)) \cdot m_p$, allowing heads with near-zero $\gamma$ to focus on common motifs while high-$\gamma$ heads prioritize low-frequency variants.
2. **Masked Hybrid Mean + Max Global Pooling (`_masked_mean_max`):** Computes padding-safe global mean $\mathbf{h}_{\text{mean}}$ and `-inf`-masked global max $\mathbf{h}_{\text{max}}$ over valid residues ($L=99$ for PI, $L=240$ for RT), projected via `mean_max_proj` (`512 -> 256`) prior to the adaptive `gate_net`.

---

## 2. Stage 7 Five-Seed Track B Protocol & Provenance

EXP-402 Stage 7 evaluated `EXP402_MHA_MeanMax` strictly on **Track B** (3 outer exact-sequence-disjoint & isolate-disjoint folds, $K = 4{,}017$ unique sequences, $N = 28{,}164$ isolate-drug labels) across all five seeds (`42, 123, 456, 789, 101112`; `15` checkpoints total) using `float32` precision on an NVIDIA H100 PCIe MIG `2g.20gb` slice (peak VRAM `676.12 MiB`, mean fold duration `119.15 s`; [`results/exp402/stage7/stage7_run_summary.json`](../results/exp402/stage7/stage7_run_summary.json)). Track A was not run in Stage 7.

Seed `42` verified Stage 6 pilot artifacts matched the exact Stage 7 configuration (`config_sha256`), unified Track B fold manifests (`split_sha256`), dataset preprocessing, and internal 85/15 split hashes before evaluation alongside freshly trained seeds `123, 456, 789, 101112`.

---

## 3. Track B Benchmark Results (`results/exp402/stage7/`)

### 3.1 Five-Seed Mean ± SD vs. Five-Seed Ensemble

| Model | Regime | Macro AUROC (18) | PI (8) | NRTI (6) | NNRTI (4) | Difficult-5 | Low-Sample-4 | PR-AUC (Trapz) | Brier | Raw ECE | Recal. ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`EXP402_MHA_MeanMax`** | **5-Seed Mean ± SD** | **`0.95466 ± 0.00252`** | **`0.97453`** | **`0.94652`** | **`0.92713`** | **`0.90409`** | **`0.89544`** | **`0.89717`** | **`0.06565`** | `0.03909` | `0.02062` |
| `EXP401_Joint` | 5-Seed Mean ± SD | `0.95319 ± 0.00245` | `0.97415` | `0.94394` | `0.92514` | `0.90052` | `0.89216` | `0.89195` | `0.06566` | `0.03561` | **`0.01979`** |
| `JointSharedNoDrugControl` | 5-Seed Mean ± SD | `0.94798 ± 0.00371` | `0.97242` | `0.93397` | `0.92014` | `0.88704` | `0.87667` | `0.87995` | `0.06626` | **`0.02398`** | `0.02002` |
| `M07_Matched` (XGBoost) | 5-Seed Mean ± SD | `0.94679 ± 0.00048` | `0.97169` | `0.93354` | `0.91686` | `0.88258` | `0.86899` | `0.88176` | `0.06973` | `0.03620` | `0.02020` |
| `M01_Matched` (Per-Drug) | 5-Seed Mean ± SD | `0.94435 ± 0.00294` | `0.96774` | `0.93110` | `0.91743` | `0.87933` | `0.86779` | `0.88079` | `0.07043` | `0.04165` | `0.02576` |
| **`EXP402_MHA_MeanMax`** | **5-Seed Ensemble** | **`0.96224`** | **`0.97882`** | **`0.95523`** | **`0.93957`** | **`0.92030`** | **`0.91336`** | **`0.91405`** | `0.05816` | `0.02586` | `0.01675` |
| `EXP401_Joint` | 5-Seed Ensemble | `0.96129` | `0.97865` | `0.95428` | `0.93708` | `0.91731` | `0.91058` | `0.90833` | **`0.05809`** | `0.02383` | `0.01884` |
| `JointSharedNoDrugControl` | 5-Seed Ensemble | `0.95698` | `0.97701` | `0.94484` | `0.93515` | `0.90640` | `0.89743` | `0.90293` | `0.05947` | **`0.02125`** | **`0.01652`** |
| `M01_Matched` (Per-Drug) | 5-Seed Ensemble | `0.95364` | `0.97386` | `0.94576` | `0.92503` | `0.89881` | `0.88992` | `0.89731` | `0.06267` | `0.02653` | `0.02388` |
| `M07_Matched` (XGBoost) | 5-Seed Ensemble | `0.94719` | `0.97194` | `0.93434` | `0.91696` | `0.88343` | `0.86989` | `0.88245` | `0.06932` | `0.03519` | `0.01944` |

### 3.2 Paired Sequence-Cluster ($K=4{,}017$) & Isolate-Cluster ($K=4{,}373$) Comparisons ($B = 10{,}000$)

| Family / Regime | Comparator | Δ Macro AUROC | 95% Seq-Cluster CI | $p_{\text{boot}+1}$ | $p_{\text{Holm}}$ | Significant? |
| --- | --- | --- | --- | --- | --- | --- |
| **5-Seed Mean (Primary, $m=5$)** | `EXP401_Joint [5-Seed Mean]` | `+0.00147` | `[+0.00036, +0.00258]` | `0.008999` | **`0.008999`** | **Yes** |
| 5-Seed Mean | `JointSharedNoDrugControl [5-Seed Mean]` | `+0.00668` | `[+0.00439, +0.00908]` | `0.000200` | `0.001000` | Yes |
| 5-Seed Mean | `M01_Matched [5-Seed Mean]` | `+0.01031` | `[+0.00722, +0.01335]` | `0.000200` | `0.001000` | Yes |
| 5-Seed Mean | `M07_Matched [5-Seed Mean]` | `+0.00787` | `[+0.00368, +0.01202]` | `0.000800` | `0.001600` | Yes |
| 5-Seed Mean | `M06Max_Matched [Seed 42]` | `+0.01331` | `[+0.00862, +0.01820]` | `0.000200` | `0.001000` | Yes |
| **5-Seed Ensemble ($m=5$)** | **`EXP401_Joint [5-Seed Ensemble]`** | **`+0.00095`** | **`[-0.00049, +0.00249]`** | `0.210179` | **`0.210179`** | **No (n.s.)** |
| 5-Seed Ensemble | `JointSharedNoDrugControl [Ensemble]` | `+0.00525` | `[+0.00266, +0.00787]` | `0.000800` | `0.001600` | Yes |
| 5-Seed Ensemble | `M01_Matched [Ensemble]` | `+0.00859` | `[+0.00549, +0.01165]` | `0.000200` | `0.001000` | Yes |
| 5-Seed Ensemble | `M07_Matched [Ensemble]` | `+0.01505` | `[+0.01102, +0.01913]` | `0.000200` | `0.001000` | Yes |
| 5-Seed Ensemble | `M06Max_Matched [Seed 42]` | `+0.02089` | `[+0.01613, +0.02583]` | `0.000200` | `0.001000` | Yes |

Under **isolate-cluster sensitivity** ($K = 4{,}373$, [`PAIRED_ISOLATE_SENSITIVITY.csv`](../results/exp402/stage7/PAIRED_ISOLATE_SENSITIVITY.csv)), the 5-seed mean delta vs `EXP401_Joint` has CI `[+0.00043, +0.00250]` ($p_{\text{Holm}} = 0.0034$), while the **5-seed ensemble** delta remains **non-significant** (`[-0.00038, +0.00233]`, $p_{\text{Holm}} = 0.1686$). Across individual drugs ([`PAIRED_PER_DRUG_COMPARISONS.csv`](../results/exp402/stage7/PAIRED_PER_DRUG_COMPARISONS.csv)), **zero of 18** per-drug differences between `EXP402_MHA_MeanMax` and `EXP401_Joint` survive $m=18$ Holm adjustment (nominal uncorrected `p < 0.05` appears on `ATV`, `AZT`, `D4T` in 5-seed mean and `NFV` in 5-seed ensemble). On `Low-Sample-4` (`RPV, ETR, TDF, DDI`, [`PAIRED_LOW_SAMPLE_COMPARISONS.csv`](../results/exp402/stage7/PAIRED_LOW_SAMPLE_COMPARISONS.csv)), none of the 4 drugs reach Holm significance against `EXP401_Joint`.
