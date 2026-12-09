# Experimental Design: EXP-401 (Primary) & EXP-402 (Exploratory)

## 1. Unified Experimental Controls

Every model evaluated in **EXP-401** (`EXP401_Joint`, `JointSharedNoDrugControl`, `M01_Matched`, `M07_Matched`, `M06Max_Matched`) runs against:

1. **Identical sample universe:** $5{,}846$ evaluated assay rows across $28{,}164$ finite drug-phenotype measurements ($4{,}373$ canonical isolates, $4{,}017$ unique MD5 sequences).
2. **Identical outer fold assignments:** `track_b_unified_folds.csv` (3-fold sequence-disjoint) and `track_a_unified_folds.csv` (5-fold isolate-disjoint).
3. **Identical 5 random seeds:** `42, 123, 456, 789, 101112` for stochastic trainers (`M06Max_Matched` is deterministic L-BFGS logistic regression, seed `42`).
4. **Identical leak-free internal validation:** 85% / 15% sequence-disjoint split inside each outer training fold (`split_internal_train_val`) for early stopping and LR scheduling.
5. **Identical train-only mutation frequencies:** Rarity weights recomputed exclusively from the inner training partition of each fold.

## 2. Hyperparameters (`configs/exp401_config.json`)

| Parameter | Value | Applies To |
| --- | --- | --- |
| Optimizer | `AdamW` ($\text{lr}=3\times 10^{-4}$, $\text{weight\_decay}=10^{-4}$) | `EXP401_Joint`, `Control`, `M01_Matched` |
| Scheduler | `ReduceLROnPlateau(mode='max', factor=0.5, patience=3, min_lr=1e-5)` | `EXP401_Joint`, `Control`, `M01_Matched` |
| Batch size | `64` (`max_epochs=30`, `early_stopping_patience=8`, `grad_clip=1.0`) | All neural trainers |
| Precision | `float32` | All neural trainers |
| Hidden width / heads | `d_in=1280`, `d_model=256`, `n_heads=4`, `d_ff=512`, `dropout=0.15` | `EXP401_Joint`, `Control` |
| Rarity prior | `gamma_init=0.5`, $\log(\text{clip}(r, 1, 50))$ | `EXP401_Joint`, `M01_Matched` |
| Regression loss weight | `0.5 × SmoothL1Loss(beta=0.5)` on $\log_{10}(\max(\text{FC}, 0.01))$ | `EXP401_Joint`, `Control`, `M01_Matched` |
| XGBoost baseline (`M07_Matched`) | `n_estimators=300`, `max_depth=6`, `lr=0.05`, `subsample=0.8`, `colsample_bytree=0.8` | 18 per-drug XGB classifiers |
| Logistic baseline (`M06Max_Matched`) | `StandardScaler` + `LogisticRegression(C=1.0, class_weight="balanced")` on `pooled_max.npy` | 18 per-drug linear classifiers |

## 3. Computational Telemetry (`results/performance/training_telemetry_summary.csv`)

Training executed on an NVIDIA H100 PCIe MIG `2g.20gb` slice with pure `float32` precision:

| Model | Params / Model | Total Checkpoints (B + A) | Track B Time (min) | Track A Time (min) | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- |
| `EXP401_Joint` | `1,915,011` | `15 + 25 = 40` | `52.39` | `102.89` | `621.91` |
| `JointSharedNoDrugControl` | `1,260,068` | `15 + 25 = 40` | `46.68` | `97.19` | `580.42` |
| `M01_Matched` | `1,558,788` (×18) | `270 + 450 = 720` | `125.61` | `248.75` | — |

Switching from 18 separate per-drug neural models to one joint multi-drug model reduced neural checkpoints from **720 to 40** (`18×` fewer artifacts) and reduced total neural wall time by **2.41×** (`155.28 min` vs `374.35 min`).

## 4. EXP-402 Stage 7 Track B Confirmation (`configs/exp402_c1_config.json`)

**EXP-402** (`EXP402MHAMeanMax`, `2,112,646` params in [`src/models/exp402_c1_exploratory.py`](../src/models/exp402_c1_exploratory.py)) extends `EXP401_Joint` with 4-head rarity-conditioned cross-attention ($\gamma_{\text{init}} = [0.0, 0.25, 0.5, 1.0]$) and masked hybrid `[h_mean, h_max]` pooling.

- **Stage 6 Single-Seed Pilot (Archived in `results/exploratory_exp402/`):** Track B `seed=42` pilot (`464.49 s`, `676.12 MiB` VRAM, `0.95860` macro AUROC).
- **Stage 7 Five-Seed Track B Completion (`results/exp402/stage7/`):** Completed across all 5 seeds (`42, 123, 456, 789, 101112`; `15` checkpoints, peak VRAM `676.12 MiB`), yielding `0.95466 ± 0.00252` 5-seed mean AUROC ($+0.00147$ vs `EXP401_Joint`, $p_{\text{Holm}}=0.008999$) and `0.96224` 5-seed ensemble AUROC ($+0.00095$, $p_{\text{Holm}}=0.2102$, non-significant). Track A was not run in Stage 7.
- Detailed architecture, statistical comparisons, and follow-up analyses are documented in [`docs/exp402_architecture_and_protocol.md`](exp402_architecture_and_protocol.md), [`docs/rare_mutation_methodology.md`](rare_mutation_methodology.md), and [`docs/residue_attention_analysis.md`](residue_attention_analysis.md).
