# Statistical Analysis & Cluster-Bootstrap Verification

## 1. Why Sequence-Cluster Resampling Is Required

Simple sample-level DeLong tests or row-level bootstraps treat the `28,164` drug-phenotype rows as independent observations. In reality, an RT sequence tested against both `3TC` and `EFV` induces strong within-sequence correlation across drugs and replicate panels (`5,846` panels share only `4,017` unique sequences). Ignoring clustering artificially narrows confidence intervals.

EXP-401 evaluates significance using a **paired non-parametric sequence-cluster bootstrap** (`SequenceClusterBootstrapEngine` in [`src/evaluation/cluster_bootstrap.py`](../src/evaluation/cluster_bootstrap.py)):
- **Primary resampling unit:** Exact amino-acid sequence (`sequence_hash_md5`, **$K = 4{,}017$ clusters**). Resampling whole sequence clusters simultaneously preserves all cross-drug and replicate-panel correlations.
- **Replicates:** $B = 10{,}000$ valid bootstrap draws (`attempts = 10,000`, `degenerate_draws = 0` — zero class-collapsed replicates).
- **Sensitivity unit:** Canonical viral isolate (`canonical_isolate_id`, **$K = 4{,}373$ clusters**), verifying conclusions do not depend on cluster definition.
- **Hypothesis-test p-value:** Paired two-sided Davison–Hinkley $+1$ bootstrap p-value:

$$p_{+1} = \min\!\left(1.0,\; 2 \cdot \frac{\min(\#\{\Delta^* \le 0\}, \#\{\Delta^* \ge 0\}) + 1}{B + 1}\right)$$

Minimum observable two-sided p-value with $B=10{,}000$ is `2 / 10,001 = 0.00019998`.

- **Multiplicity Control:** Within every pre-specified comparison family (`PAIRED_FAMILY_MANIFEST.csv`), raw $p_{+1}$ values are adjusted with **Holm–Bonferroni step-down** ($\alpha = 0.05$).

## 2. Primary Paired Comparisons on Track B (`PAIRED_COMPARISONS.csv`)

### Family 1: Track B 5-Seed Mean Macro AUROC ($K = 4{,}017$ Sequence Clusters, $m = 4$)

| Candidate vs Comparator | Candidate AUROC | Comparator AUROC | $\Delta\text{AUROC}$ | 95% Sequence-Cluster CI | $p_{\text{boot}+1}$ | $p_{\text{Holm}}$ | Significant? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vs `M01_Matched` [5-Seed Mean] | `0.95319` | `0.94435` | **`+0.00885`** | `[+0.00581, +0.01184]` | `0.0002` | **`0.0008`** | **Yes** |
| vs `JointSharedNoDrugControl` [5-Seed Mean] | `0.95319` | `0.94798` | **`+0.00521`** | `[+0.00311, +0.00745]` | `0.0002` | **`0.0008`** | **Yes** |
| vs `M07_Matched` [5-Seed Mean] | `0.95319` | `0.94679` | **`+0.00640`** | `[+0.00228, +0.01054]` | `0.0030` | **`0.0030`** | **Yes** |
| vs `M06Max_Matched` [Seed 42] | `0.95319` | `0.94134` | **`+0.01185`** | `[+0.00729, +0.01658]` | `0.0002` | **`0.0008`** | **Yes** |

### Family 2: Track B 5-Seed Ensemble Macro AUROC ($K = 4{,}017$, $m = 4$)

| Candidate vs Comparator | Candidate AUROC | Comparator AUROC | $\Delta\text{AUROC}$ | 95% Sequence-Cluster CI | $p_{\text{boot}+1}$ | $p_{\text{Holm}}$ |
| --- | --- | --- | --- | --- | --- | --- |
| vs `M01_Matched` [Ensemble] | `0.96129` | `0.95364` | `+0.00765` | `[+0.00436, +0.01084]` | `0.0002` | **`0.0008`** |
| vs `JointSharedNoDrugControl` [Ensemble] | `0.96129` | `0.95698` | `+0.00431` | `[+0.00157, +0.00701]` | `0.0034` | **`0.0034`** |
| vs `M07_Matched` [Ensemble] | `0.96129` | `0.94719` | `+0.01410` | `[+0.00980, +0.01844]` | `0.0002` | **`0.0008`** |
| vs `M06Max_Matched` [Seed 42] | `0.96129` | `0.94134` | `+0.01995` | `[+0.01504, +0.02487]` | `0.0002` | **`0.0008`** |

### Isolate-Cluster Sensitivity (`PAIRED_ISOLATE_SENSITIVITY.csv`, $K = 4{,}373$)

Under isolate-cluster resampling across both 5-Seed Mean and 5-Seed Ensemble on Track B and Track A, **all 16 contrasts** remain Holm-significant at $p_{\text{Holm}} = 0.0008$.

## 3. Low-Sample & Per-Drug Holm-Adjusted Contrasts (`PAIRED_LOW_SAMPLE_COMPARISONS.csv`, `PAIRED_PER_DRUG_COMPARISONS.csv`)

On Track B 5-Seed Mean within the pre-specified Low-Sample-4 family ($m=4$) and full 18-drug family ($m=18$):
- **`EXP401_Joint` vs `M01_Matched` ($m=18$ Holm-significant):** `DRV` (`+0.01190`, $p_{\text{Holm}}=0.0036$), `LPV` (`+0.00309`, $p_{\text{Holm}}=0.0160$), `TPV` (`+0.01906`, $p_{\text{Holm}}=0.0210$), `DDI` (`+0.03673`, $p_{\text{Holm}}=0.0036$), `TDF` (`+0.02561`, $p_{\text{Holm}}=0.0308$).
- **`EXP401_Joint` vs `JointSharedNoDrugControl` ($m=18$ Holm-significant):** `AZT` (`+0.00718`, $p_{\text{Holm}}=0.0036$) and `DDI` (`+0.04304`, $p_{\text{Holm}}=0.0036$).
- **Low-Sample-4 family ($m=4$ vs `M01_Matched`):** `DDI` ($p_{\text{Holm}}=0.0008$) and `TDF` ($p_{\text{Holm}}=0.0066$) pass Holm $0.05$; **RPV** shows a large point gain (`0.84166` vs `0.80384`, $+0.03782$, nominal CI $[+0.00214, +0.07305]$, raw $p=0.0410$) that does **not** survive Holm correction ($p_{\text{Holm}}=0.0820$) due to small sample size ($n=302$, $116$ resistant), while **ETR** is slightly lower than `M01_Matched` (`0.90495` vs `0.90762`, $\Delta=-0.00267$, $p_{\text{Holm}}=1.0$).
- **Nuanced Non-Dominance (`EXP401_Joint` vs `M07_Matched`):** Under Track B 5-Seed Mean ($m=18$), XGBoost (`M07_Matched`) retains modest nominal/statistically non-inferior edges on high-sample linear-mutation drugs such as `3TC` (`0.98624` vs `0.98223`, $\Delta=-0.00401$) and `ATV` (`0.98375` vs `0.98128`, $\Delta=-0.00248$).
