# Rare-Mutation Evaluation Methodology & Denominator Sensitivity

## 1. Leak-Free Training-Only Frequency Definition

All mutation frequencies used to stratify held-out Track B predictions in [`scripts/exp402/run_exp402_rare_mutation_eval.py`](../scripts/exp402/run_exp402_rare_mutation_eval.py) are computed **exclusively from each outer fold's training partition** (`fold != fold_id`, strictly verifying zero `uid` or `sequence_hash_md5` overlap with the held-out test fold):

- **Mutation definition:** Any non-reference amino-acid identity `(position, aa)` where `aa != ref_aa` against 1-indexed HXB2 consensus `HIV_PROTEASE_REFERENCE` (`99` aa) or `HIV_RT_REFERENCE` (`240` aa). All sequences contain only standard amino acids (`non_std_chars = set()`).
- **Primary denominator (`panel_row`):** Empirical assay-panel row count in `fold != fold_id`, pooling NRTI + NNRTI rows for RT to match `src/data/joint_dataset.py` training exposure:
  - Fold 1: `PI = 1,402` (`1,291` unique seqs), `RT = 2,524` (`1,387` unique seqs: `1,145` NRTI + `1,379` NNRTI)
  - Fold 2: `PI = 1,364` (`1,283` unique seqs), `RT = 2,517` (`1,396` unique seqs: `1,151` NRTI + `1,366` NNRTI)
  - Fold 3: `PI = 1,406` (`1,300` unique seqs), `RT = 2,479` (`1,377` unique seqs: `1,132` NRTI + `1,347` NNRTI)
- **Unseen (`0%`) mutations:** Mutations with count `0` in `fold != fold_id` (`485` samples / `2,237` obs / `326` sequence clusters). During model inference, `compute_rare_weights_for_sequences` assigns `1 / (0 + 1e-6)`, clamped to `50.0`.
- **Internal validation vs. outer-train note:** Rarity strata in Phase 2 use outer-train partitions (`fold != f`), whereas checkpoint `rare_weights` during training/attention extraction use each `(seed, fold)`'s internal ~85% `df_tr`; both strictly exclude held-out outer-test sequences.

---

## 2. Matched Subset Results (`results/exp402/rare_mutation/rare_mutation_paired_bootstrap.csv`)

Comparisons run on **exact matched sample masks** (`28,164` OOF rows across `5,846` samples and `4,017` sequence clusters) via `5,000`-draw `sequence_hash_md5`-cluster paired bootstrap (`0` degenerate draws) with Holm–Bonferroni correction per `(family, regime)`:

| Stratum (Matched Subsets) | `n_obs` (`K` seq) | % Res | Regime | `EXP402` AUROC | `EXP401` AUROC | $\Delta$ AUROC (`95% CI`) | $p_{\text{Holm}}$ (AUROC) | $\Delta$ AUPRC ($p_{\text{Holm}}$) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | --- |
| **Any Mut `< 1%`** | `13,744` (`1,980`) | `49.27%` | 5-Seed Mean | `0.95095` | `0.94869` | **`+0.00226`** `[+0.00076, +0.00377]` | **`0.0224`** | **`+0.00631`** (`0.0080`) |
| **Common `>= 1%` / WT** | `14,420` (`2,037`) | `34.11%` | 5-Seed Mean | `0.95518` | `0.95464` | `+0.00054` `[-0.00144, +0.00251]` | `0.8366` | `+0.00106` (`0.7714`) |
| **Any Mut `< 5%`** | `23,308` (`3,424`) | `45.78%` | 5-Seed Mean | `0.95278` | `0.95101` | **`+0.00177`** `[+0.00056, +0.00299]` | **`0.0224`** | **`+0.00534`** (`0.0108`) |
| **Common `>= 5%` / WT** | `4,856` (`593`) | `20.98%` | 5-Seed Mean | `0.92611` | `0.92995` | `-0.00384` `[-0.01652, +0.00439]` | `0.8366` | `-0.00754` (`0.7159`) |
| **Rare `(0%, 1%)` Band** | `11,507` (`1,654`) | `49.24%` | 5-Seed Mean | `0.95023` | `0.94765` | **`+0.00258`** `[+0.00089, +0.00427]` | **`0.0168`** | **`+0.00786`** (`0.0028`) |
| **Unseen (`0%`) Band** | `2,237` (`326`) | `49.40%` | 5-Seed Mean | `0.95580` | `0.95475` | `+0.00105` `[-0.00298, +0.00513]` | `1.0000` | `-0.00085` (`1.0000`) |
| **Unseen (`0%`) Band** | `2,237` (`326`) | `49.40%` | 5-Seed Ens | `0.96856` | `0.96542` | `+0.00314` `[-0.00132, +0.00845]` | `1.0000` | `+0.00178` (`1.0000`) |
| **DRM `< 1%`** | `5,850` (`840`) | `62.67%` | 5-Seed Mean | `0.92992` | `0.92624` | `+0.00368` `[+0.00067, +0.00678]` | `0.0516` | `+0.00616` (`0.0552`) |
| **DRM `< 5%`** | `15,455` (`2,255`) | `58.56%` | 5-Seed Mean | `0.93463` | `0.93221` | **`+0.00242`** `[+0.00064, +0.00418]` | **`0.0320`** | **`+0.00564`** (`0.0160`) |
| **DRM `<5%` no M184V/K103N** | `10,385` (`1,558`) | `60.82%` | 5-Seed Mean | `0.93410` | `0.93302` | `+0.00109` `[-0.00163, +0.00371]` | `1.0000` | `+0.00317` (`1.0000`) |
| **Any Mut `< 1%`** | `13,744` (`1,980`) | `49.27%` | 5-Seed Ens | `0.96052` | `0.95931` | `+0.00122` `[-0.00046, +0.00310]` | `0.5339` | `+0.00493` (`0.0804`) |
| **Any Mut `< 5%`** | `23,308` (`3,424`) | `45.78%` | 5-Seed Ens | `0.96170` | `0.96016` | `+0.00154` `[-0.00005, +0.00318]` | `0.2384` | **`+0.00614`** (`0.0464`) |
| **DRM `< 5%`** | `15,455` (`2,255`) | `58.56%` | 5-Seed Ens | `0.94686` | `0.94457` | `+0.00230` `[+0.00029, +0.00444]` | `0.0976` | **`+0.00666`** (`0.0144`) |
| **Low-Sample-4 Drugs** | `4,328` (`1,831`) | `15.94%` | 5-Seed Mean | `0.89543` | `0.89216` | `+0.00327` `[-0.00094, +0.00743]` | `0.6519` | `+0.01262` (`0.2540`) |

### Key Analytical Distinctions

1. **5-Seed Mean vs. 5-Seed Ensemble:** Statistically significant AUROC gains concentrate in the **5-seed mean** regime on `<1%`, `<5%`, `(0%, 1%)`, and `DRM <5%`. Once ensembled (`5-Seed Ensemble`), **none** of the rare-mutation **AUROC** deltas remain Holm-significant ($p_{\text{Holm}} = 0.0976\text{–}0.5339$), whereas **ensemble AUPRC** remains Holm-significant on `all_mut_lt_5pct` (`+0.00614`, $p_{\text{Holm}}=0.0464$) and `drm_mut_lt_5pct` (`+0.00666`, $p_{\text{Holm}}=0.0144$).
2. **M184V / K103N Attenuation Disclosure:** When isolates carrying canonical `M184V` or `K103N` are excluded from `drm_mut_lt_5pct` (`drm_lt_5pct_no_m184v_k103n`), the 5-seed mean AUROC delta attenuates from `+0.00242` to **`+0.00109`** ($p_{\text{boot}} = 0.4179$, non-significant). EXP-402 must **not** be claimed to provide broad rare-DRM improvement independent of co-occurring canonical substitutions.
3. **Rare Mutations vs. Rare Resistance Phenotypes:** In HIVDB, rare-mutation isolates are heavily MDR-enriched (`49.27%` resistant in `<1%`, `62.67%` in `DRM <1%` vs `20.98%` in `>=5%` and `0.80%` in `wt_at_drms`), whereas `low_sample4_drugs` (`RPV, ETR, TDF, DDI`) represent **rare resistance phenotypes** (`15.94%` resistant, $p_{\text{Holm}}=0.6519$). Note also that `wt_at_drms` has only `26` positives across `8/18` drugs (`0.403` macro AUROC), making its AUROC degenerate.

---

## 3. Denominator Sensitivity Analysis (`rare_mutation_denominator_sensitivity.csv`)

Because `panel_row` counts dual-panel RT sequences twice across NRTI and NNRTI rows, [`scripts/exp402/run_exp402_denominator_sensitivity.py`](../scripts/exp402/run_exp402_denominator_sensitivity.py) recomputes outer-train frequencies deduplicating by **`unique_seq`** (`sequence_hash_md5`) and **`unique_isolate`** (`canonical_isolate_id`):
- **Agreement (`rare_mutation_denominator_overlap.csv`):** **`97.1%–100.0%`** observation-level agreement (`97.4%–100.0%` sample-level; `100.0%` on `unseen_0pct`).
- **5-Seed Mean Consistency (`panel_row` / `unique_seq` / `unique_isolate`):**
  - `all_mut_lt_1pct`: `+0.00226 (p_Holm=0.0224)` / `+0.00223 (0.0264)` / `+0.00224 (0.0160)`
  - `all_mut_lt_5pct`: `+0.00177 (0.0224)` / `+0.00181 (0.0192)` / `+0.00175 (0.0160)`
  - `drm_mut_lt_5pct`: `+0.00242 (0.0320)` / `+0.00238 (0.0352)` / `+0.00242 (0.0288)`
- **5-Seed Ensemble Consistency:** Across all three denominators, ensemble AUROC deltas remain non-significant ($p_{\text{Holm}} \ge 0.0976$), while ensemble AUPRC remains Holm-significant on `<5%` (`0.0288–0.0464`) and `DRM <5%` (`0.0144–0.0192`). `panel_row` remains primary because it matches Stage 7 training-time row exposure.
