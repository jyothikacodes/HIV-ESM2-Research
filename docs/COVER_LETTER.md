# Cover letter — draft

Draft for submission to *BMC Bioinformatics*. Replace the bracketed fields, and read
it against the journal's current author instructions before sending; it is written to
be adapted, not pasted.

A note on what this letter does **not** do. It does not call the result large, novel in
architecture, or clinically useful, because the manuscript does not. Editors at this
level read a lot of cover letters that oversell a small effect, and the honest framing
here is the paper's strongest card: the central claim is auditable from a bare clone in
a few minutes without a GPU, which is unusual in this literature.

---

2 January 2027

The Editors
*BMC Bioinformatics*

Dear Editors,

We submit for your consideration **"Gains from Joint Modelling of HIV-1 Drug Resistance
Concentrate Where Resistant Examples Are Scarce: A Sequence-Disjoint Benchmark of
Shared-Encoder Models Built on Frozen ESM-2 Embeddings"** as an original Research
Article.

Joint multi-drug modelling of HIV-1 resistance is established, and we say so in the
manuscript. Our question is narrower: **where** does the benefit of sharing come from?
Because each Stanford HIVDB panel is assayed only against the drugs of its own class,
per-drug training sets are small for several clinically important antiretrovirals, and
smallest in the number of *resistant* examples — which is what limits discrimination.
We test whether the benefit tracks the scarcity of resistant labels specifically rather
than of labels in general.

It does, with an important qualification we report ourselves rather than leave to a
referee. Across 18 drugs, the gain over matched per-drug networks correlates with
resistant-label count (Spearman ρ = −0.55, p = 0.018) but not with total label count
(ρ = −0.33, p = 0.19). The three drugs with fewer than 200 resistant labels gained
0.026–0.038 AUROC; all eleven with more than 700 fell within ±0.007 of the per-drug
baseline. But a sensitivity analysis we ran specifically to attack our own result shows
that removing those three drugs leaves ρ = −0.22, p = 0.42 on the remaining fifteen.
The relationship is therefore a **threshold**, not a continuous gradient, and the
manuscript now says so in Section 6.4 and in limitation (9). Leave-one-out keeps the
correlation negative in 18 of 18 recomputations and nominally significant in 15,
against 1 of 18 for total label count, so no single drug drives it.

Two features may interest your reviewers:

1. **The evaluation protocol.** Every comparison runs on identical folds, labels, seeds
   and resampling units. The primary benchmark is grouped by exact amino-acid sequence
   with zero sequence and zero isolate crossings, significance comes from a paired
   sequence-cluster bootstrap (B = 10,000, K = 4,017) under Holm correction, and the
   leakage control is verifiable offline from the committed split manifests.

2. **The evidence is deposited, not described.** Out-of-fold predictions for all 59
   model–track–seed runs, the split manifests, run configurations and trained
   checkpoints are archived at [Zenodo DOI]. A script in the repository recomputes every
   published macro AUROC from the raw per-isolate probabilities (largest deviation
   5 × 10⁻⁶) and re-derives the headline correlation, on CPU, in minutes.

We also state plainly what the work does not show. The aggregate effect is modest
(0.9532 vs 0.9443 macro AUROC) because the macro average is dominated by drugs our own
hypothesis predicts should not gain. The rarity-conditioned reading was formed after
inspecting per-drug results, is labelled exploratory throughout, and rests on 18 points.
Drug-specific attention for HIV-1 resistance has been published before (Mily et al.,
ICIMCIS 2025, for the eight protease inhibitors); our contribution rests on the
rarity-conditioned readout over a frozen protein language model and on the
leakage-controlled evaluation protocol, not on joint modelling or on attention per se.
This is a retrospective analysis of public fold-change data and does not establish
clinical utility.

The manuscript is original, is not under consideration elsewhere, and all authors have
approved the submission. We declare no competing interests. [Add or amend funding and
competing-interest statements to match the declarations in the manuscript.]

We would be glad to suggest reviewers with expertise in HIV genotypic resistance
interpretation and in protein language models if that would help.

Yours sincerely,

Dr. Chandra Mohan Dasari
Assistant Professor (Grade-I), Department of Computer Science
Indian Institute of Information Technology, Design and Manufacturing (IIITDM) Kurnool
on behalf of all authors
