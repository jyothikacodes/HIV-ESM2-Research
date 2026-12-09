# Residue-Level Cross-Attention & Biological Association Analysis

> [!IMPORTANT]
> **Mandatory Epistemic Guardrail:** Cross-attention weights are **associative model internals**, not causal biological proof. Attention extraction reflects weights prior to `gate_net` fusion with global `[h_mean, h_max]` pooling (`~36–47%` global weight), `Head 3`'s rare-variant specialization is partly induced by an explicit $\gamma_h \log(w_{\text{rare}})$ architectural prior, and carrier-vs-WT contrasts in HIVDB are strongly confounded by co-mutation burden.

---

## 1. Held-Out OOF Attention Extraction Provenance

[`scripts/exp402/run_exp402_residue_interpretation.py`](../scripts/exp402/run_exp402_residue_interpretation.py) extracts eval-mode cross-attention maps (`return_attention=True`) and `gate_net` activations exclusively from held-out outer folds across all `15` Track B checkpoints per model (`EXP402_MHA_MeanMax` shape `(B, 4, 18, 240)` and `EXP401_Joint` shape `(B, 18, 240)`). Across all five seeds, forward-pass logits match the saved OOF CSVs to machine epsilon (`max |Δlogit| = 8.88e-16`), and [`verify_hxb2_drm_anchors`](../src/interpretability/drm_annotations.py) confirms 1-indexed HXB2 coordinates against IAS-USA 2022 (`PI = 99 aa`, `RT = 240 aa`, `RT 103 = K`, `RT 184 = M`).

---

## 2. Prior-Guided Multi-Head Specialization & Context Gate (`head_specialization_seed_uncertainty.csv`)

Across the 5 training seeds (5-seed Mean ± SD):

| Head | Learned $\gamma$ (5-Seed Mean ± SD) | Rare Mut (`<1%`) | Low-Freq (`1–5%`) | Common Mut (`>=5%`) | Wild-Type | Drug-DRM Fold Enrichment |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Head 0` | `0.010 ± 0.004` | `0.0357 ± 0.0023` | `0.0485 ± 0.0089` | **`0.0621 ± 0.0072`** | `0.0035 ± 0.0004` | `13.05×` |
| `Head 1` | `0.265 ± 0.003` | `0.0468 ± 0.0030` | `0.0650 ± 0.0072` | `0.0523 ± 0.0038` | `0.0039 ± 0.0002` | `13.41×` |
| `Head 2` | `0.517 ± 0.004` | `0.0765 ± 0.0110` | `0.0899 ± 0.0140` | `0.0539 ± 0.0028` | `0.0035 ± 0.0003` | `13.69×` |
| `Head 3` | **`1.006 ± 0.002`** | **`0.1197 ± 0.0071`** | **`0.1243 ± 0.0096`** | `0.0435 ± 0.0029` | `0.0034 ± 0.0002` | `10.70×` |

**Caveats:**
1. Because `EXP402MHAMeanMax` directly adds $\gamma_h \log(\text{clamp}(w_{\text{rare}}, 1, 50))$ to cross-attention logits, `Head 3`'s elevated attention on `<1%` residues (`3.36×` Head 0) is **partly architecturally induced**, not an independent biological discovery.
2. Context gate activations ([`context_gate_seed_uncertainty.csv`](../results/exp402/residue_interpretability/context_gate_seed_uncertainty.csv)) show mean $\sigma(\cdot)$ on cross-attention ranging from `0.529 ± 0.015` (`IDV`) to `0.635 ± 0.010` (`EFV`), meaning masked `[h_mean, h_max]` pooling contributes `~36–47%` of fused representation weight.

---

## 3. IAS-USA 2022 DRM Enrichment: Resistant-Only vs. Differential (`drm_enrichment_by_drug.csv`)

- **Different Sequence-Length Ceilings:** Top-20 fold enrichment (`hits20 / (20 * n_drm / L)`) has theoretical maxima of **`4.95×`** for PI (`L = 99 aa`) vs. **`12.00×`** for NRTI/NNRTI (`L = 240 aa`). Figure 4 separates PI and RT panels explicitly.
- **Resistant-Only Profile (`18/18` EXP-402 Holm-significant):** `EXP402_Head_Mean` reaches `4.24×–4.95×` across all `8` PIs (`7/8` at exact `4.95×` ceiling) and `9.00×–12.00×` across all `10` RTIs (`8/10` at `12.00×` ceiling; $p_{\text{Holm}} \le 0.0186$).
- **Resistant − Susceptible Differential Profile (`15/18` EXP-402 Holm-significant; `15/18` EXP-401):** Subtracting sequence-deduplicated susceptible baseline attention leaves `15/18` drugs Holm-significant for `EXP402_Head_Mean`, with **`3TC`**, **`ABC`**, and **`TDF`** non-significant ($p_{\text{Holm}} = 0.107\text{–}0.319$) because those drugs have only `2–4` drug-specific DRMs and WT isolates already allocate baseline weight to canonical codons (`184, 65, 215`). For `EXP401_SingleHead`, `15/18` drugs are likewise Holm-significant (`DRV`, `3TC`, and `ABC` non-significant; `TDF` $p_{\text{Holm}} = 0.0426$).
- **Permutation Null Limitation:** The `10,000`-draw test shuffles DRM labels uniformly over `1..L`, assuming position exchangeability. Because HIVDB mutation rates and `rare_weights` vary strongly by codon, these results show associative localization above uniform chance—not unqualified biological validation.

---

## 4. `M184V` & `K103N` Specificity: Confounded Unpaired vs. Paired Identical-Carrier Analysis

1. **Unpaired Carrier-vs-WT Comparisons Are Confounded ([`hotspot_unpaired_ci.csv`](../results/exp402/residue_interpretability/hotspot_unpaired_ci.csv)):** On `3TC`, `M184V` carriers (`n=759`) exhibit `99.5%` resistance and `5.87` mean DRMs (`11.84` total muts) vs `30.4%` and `3.00` DRMs in WT (`n=836`). On `EFV`, `K103N` carriers (`n=451`) exhibit `98.4%` resistance and `5.58` DRMs vs `26.0%` and `3.76` DRMs in WT (`n=1,336`). Unpaired ratios (`11.30×` on `3TC`, `19.58×` on `EFV`) cannot decouple single-site substitution from background DRM burden and phenotype.
2. **Paired Identical-Carrier Cross-Drug Contrasts ([`hotspot_paired_specificity_ci.csv`](../results/exp402/residue_interpretability/hotspot_paired_specificity_ci.csv)):** Comparing the **same carrier `sequence_hash_md5` clusters** across drugs controls genetic background completely (`2,000`-draw bootstrap 95% CIs, Wilcoxon $p_{\text{Holm}} < 10^{-8}$):
   - **`M184V` (`RT 184M->V`):** `3TC − AZT` ($n=758$ identical carrier clusters, `56.9%` AZT resistant): $\Delta = \mathbf{+0.8133}$ `[0.8081, 0.8185]`; `3TC − TDF` ($n=598$): `+0.7996` `[0.7937, 0.8056]`; `ABC − AZT` ($n=729$): `+0.6542` `[0.6506, 0.6581]`.
   - **`K103N` (`RT 103K->N`):** `EFV − ETR` ($n=210$): $\Delta = \mathbf{+0.5917}$ `[0.5732, 0.6101]`; `EFV − RPV` ($n=49$): `+0.5199` `[0.4745, 0.5654]`; `NVP − ETR` ($n=197$): `+0.5636` `[0.5408, 0.5869]`.
   - Note that `EXP402_Head_Mean` retains `0.0995` `[0.0911, 0.1077]` residual attention at RT `103` on `ETR` and `0.1364` `[0.1100, 0.1654]` on `RPV` (vs `0.0030` / `0.0052` in `EXP401_SingleHead`). Furthermore, because target and off-target drugs still differ in resistance label prevalence, paired contrasts reflect **drug-conditioned localization**, not causal proof that a residue causes clinical resistance.
