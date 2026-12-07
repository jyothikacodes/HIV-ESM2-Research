# Evaluation Protocol: Track A vs Track B & Leakage Guards

## 1. Two-Track Evaluation Structure

Stanford HIVDB genotype-phenotype assays exhibit two structural clustering modes: (a) the same canonical viral isolate tested on both NRTI and NNRTI drug panels, and (b) distinct isolate records carrying identical amino-acid sequences.

| Benchmark Property | **Track B (Primary Benchmark)** | **Track A (Secondary Benchmark)** |
| --- | --- | --- |
| Fold count | **3 outer folds** (stratified so scarce **RPV** has $\ge 31$ positives/fold) | **5 outer folds** |
| Grouping key | `sequence_hash_md5` | `canonical_isolate_id` |
| Cross-fold `canonical_isolate_id` leakage | **`0` crossings** | **`0` crossings** |
| Cross-fold `sequence_hash_md5` leakage | **`0` crossings** (exact-sequence-disjoint) | **`142` unique sequences** cross outer folds |
| Scientific Claim Permitted | Exact-sequence-disjoint & isolate-disjoint sequence generalization | Isolate-disjoint (NOT sequence-disjoint) |
| Track B RPV Fold Pos / Neg | Fold 1: `31 / 67`, Fold 2: `45 / 70`, Fold 3: `40 / 49` | — |

> [!IMPORTANT]
> Track A must **never** be described as sequence-disjoint because `142` identical amino-acid sequences appear across different isolate folds (`sequence_hashes_crossing_folds = 142`). Track B (`0` sequence crossings, `0` isolate crossings) is the primary benchmark for sequence generalization. Additionally, patient-level independence cannot be claimed for either track because Stanford HIVDB records do not include longitudinal patient identifiers (`PtID`s).

## 2. Internal Validation & Anti-Leakage Rules

Inside every outer fold (`k` held out as test):
1. **Sequence-disjoint internal validation (`split_internal_train_val`):** The outer training set is partitioned **~85% train / ~15% validation** grouped by `sequence_hash_md5` so zero test sequences and zero validation sequences leak into gradient updates.
2. **Train-only mutation frequencies:** Empirical position-specific amino-acid frequencies (`compute_fold_mutation_frequencies`) are computed strictly on the inner ~85% training split per fold.
3. **Resumable provenance verification:** Saved checkpoints and OOF prediction files record `config_sha256`, `split_sha256`, and `oof_sha256` sidecars validated before resuming.

## 3. Mean-Seed vs Five-Seed Ensemble Distinction

To preserve full experimental transparency across random initializations:
- **5-Seed Mean ± SD:** Computes each model's metric independently on each seed (`42, 123, 456, 789, 101112`), then reports mean $\pm$ sample SD ($\text{ddof}=1$). This represents expected single-run generalization and run-to-run variance.
- **5-Seed Ensemble:** Averages out-of-fold predicted probabilities (and logits via mean OOF) across all 5 seeds prior to metric computation. Ensembling boosts `EXP401_Joint` Track B macro AUROC from `0.95319` to `0.96129` (`+0.00810`) and reduces raw ECE from `0.03561` to `0.02383`.

These two regimes are **always tabulated separately** and never blended.

## 4. Calibration & Continuous Readout Protocol

- **Raw 10-bin ECE (`compute_ece`):** Computed directly on raw model OOF probabilities across `28,164` predictions without post-hoc modification.
- **Leak-free OOF Platt Recalibration (`compute_oof_recalibrated_probs`):** For each drug and outer fold $f$, univariate logistic regression is fit strictly on logits from `fold != f` and applied to `fold == f`. This tests post-hoc probability calibratability without any test-fold leakage.
- **Leak-free OOF Youden Thresholding (`compute_oof_youden_predictions`):** Optimal ROC Youden-$J$ cutoffs (`argmax(TPR - FPR)`) are selected strictly on `fold != f` and evaluated on `fold == f`.
