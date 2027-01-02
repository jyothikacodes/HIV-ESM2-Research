# Revision note — HIV-ESM2-Manuscript-v6.docx

Companion to the revised manuscript. Two parts: a redesign brief for Figure 1, and a
list of everything you should check before submitting.

---

## Part A — Figure 1 redesign brief

**Problem.** Figure 1 is currently a four-box summary slide. It restates the abstract in
boxes rather than showing how data moves through the model, so a reader cannot use it to
understand the architecture, and a reviewer cannot use it to check the parameter count.
The caption already promises tensor shapes ("Tensor shapes are shown for a
reverse-transcriptase sequence") that the figure does not deliver.

**What it should be.** A single-column dataflow schematic, top to bottom, with every
tensor annotated. Target 1.5 column widths, vector (SVG/PDF), 8 pt sans labels, legible
at 100% in a PDF.

### Blocks, in order

| # | Block | Output shape | Notes to show on the figure |
|---|---|---|---|
| 1 | Input sequence | `L = 240` | Protease padded 99 → 240; boolean residue mask alongside |
| 2 | Frozen ESM-2 `esm2_t33_650M_UR50D`, last layer | `E: 240 × 1280` | Mark **frozen** (snowflake or dashed border); computed once per sequence |
| 3 | Subtype B consensus, same encoder | `E_ref: 240 × 1280` | Also frozen; show as a side branch feeding the subtraction |
| 4 | Difference | `ΔE = E − E_ref: 240 × 1280` | |
| 5 | Mutation indicator | `m: 240 × 1` | |
| 6 | Three linear projections + gene embedding + sinusoidal PE, summed | `h⁽⁰⁾: 240 × 256` | Render as `W_pat E + W_diff ΔE + W_mut m + e_gene + PE`; three arrows converging on one ⊕ |
| 7 | 1 × transformer block: 4-head masked self-attention → GELU FFN | `h_p: 240 × 256` | FFN width 512, dropout 0.15, post-LN |
| 8 | Masked mean over residues | `h_global: 256` | Arrow label "mask excludes padding" |
| 9 | Drug queries `q_d = e_drug(d) + e_class(c(d))` | `Q: 18 × 256` | Show the hierarchy: 3 class embeddings → 18 drug queries |
| 10 | Rarity-biased cross-attention | `a: 18 × 240` | **This is the panel that matters** — see below |
| 11 | Attended context | `z_d: 18 × 256` | |
| 12 | Gate `g_d = σ(MLP([z_d, h_global, q_d]))` | `g_d: 18 × 256` | MLP input is 768-d; show the three concatenated sources |
| 13 | Fusion `u_d = g_d ⊙ z_d + (1 − g_d) ⊙ h_global` | `u_d: 18 × 256` | Label "falls back on whole-sequence summary" |
| 14 | Shared trunk on `[u_d, q_d]` | `18 × 256` | Input 512-d |
| 15 | Two heads | `18` logits, `18` log₁₀FC | |
| 16 | Masked multi-task loss | scalar | Show the 18-wide observed/unobserved mask explicitly — a row of filled/empty cells is the clearest way |

### The cross-attention inset (block 10)

Give this its own callout, because it is the paper's claimed contribution and the one
thing a four-box slide cannot convey. Write the logit equation in full:

```
a(d,p) = softmax_p [ q_d · k_p / √256  +  γ · log(clip(r_p, 1, 50)) · m_p  +  mask_p ]
```

Annotate each of the three additive terms with a short gloss: *content*, *rarity prior*,
*padding mask*. Show `γ` as a single learned scalar initialised at 0.5. Add a small
inline plot of `log(clip(1/(f+1e-6), 1, 50))` against training frequency `f`, with the
saturation ceiling at `f ≤ 0.02` marked — this is the saturation that Section 6.8 and
Supplementary S3 say limits the interpretation of head separation, and showing it in
Figure 1 pre-empts the obvious reviewer question.

### Showing the comparators

Use a dashed overlay or a small second panel rather than separate figures:

- **M01 per-drug** — the same stack × 18, no cross-attention, no queries (28.06M params)
- **Shared no-drug control** — blocks 1–8 then 18 plain linear heads (1,260,068 params)
- **EXP-402** — now supplementary; if you keep it in Figure 1 at all, mark it as a
  supplementary variant: 4 heads of width 64, `γ` becomes a vector initialised
  `(0.0, 0.25, 0.5, 1.0)`, and `h_global` becomes `[mean ‖ max]: 512 → 256`

Put the parameter counts (1,915,011 / 1,260,068 / 1,558,788 each / 2,112,646) on the
figure. They are the cheapest way to make the 15× claim visible.

### What to drop

Everything currently in the four boxes that is prose. Cohort accounting belongs in
Table 2, the split protocol in Table 3, and results in Table 4. The caption already
points there.

---

## Part B — things to double-check

### 1. The ABC correction: I did not make it, on purpose

You asked me to fix a claim that "all eleven drugs with >700 resistant labels fall within
±0.006" because ABC is +0.0061. **That claim is not in this draft, and the number you
derived is a rounding artifact.**

- Both the Abstract and Section 6.4 of v5 already said **±0.007**, not ±0.006.
- Section 6.4 already said "(the largest, ABC, is +0.0060)".
- Your +0.0061 comes from subtracting the rounded Table 6 entries (0.9591 − 0.9530).
- `results/statistics/PAIRED_PER_DRUG_COMPARISONS.csv` gives the unrounded values:
  EXP-401 `0.95906`, M01 `0.95305`, **delta `0.00602`**.

So +0.0060 is correct as printed, ±0.007 covers it, and the paragraph already carries the
sentence explaining that differences are computed from unrounded values and may differ by
0.0001 from the table. **I changed nothing here.** If you still want an edit, the only
defensible one is making the ±0.007 bound explicit in the Abstract too, which it already
is. Tell me if you were looking at a different file than the one in the repo.

### 2. Your brief was written against an earlier draft

A large part of what you asked for was already in `HIV-ESM2-Manuscript-v5.docx`. I did not
redo it. Already present before I touched anything:

- Title already ended "...Where Resistant Examples Are Scarce"
- Abstract already led its Results with both Spearman coefficients
- Section 1.4(b) already stated the rarity finding and labelled it exploratory
- Section 1.4(a) already said "Joint modelling of HIV drugs is itself established [12,13,16,17]"
- Section 2.2 already existed, with Heider, Riemenschneider, Yilmaz and Arslan
- Table 1 already had a "Prior multi-drug HIV models" column
- Section 4.7 (renumbered 4.6 in v11) already had the paragraph reconciling `EXP401_Joint` / `M01_Matched` with
  the prose names — so the figure/prose naming mismatch was already fixed
- Section 6.4 already had the LPV-vs-RPV optics sentence you asked me to add
- Limitation (9) already flagged the analysis as exploratory

Worth confirming you exported the file you meant to.

### 3. Citations — one correction to your list, one caution

All 30 references verified against Crossref or DataCite. Three things to know:

**MD-ANN is not an independent predecessor.** "Multi-Drug Artificial Neural Network
Models for Predicting HIV-1 RTI Resistance" (bioRxiv 2024.05.03.592325) is by **Yilmaz,
Tunç, Sarı and Durdağı** — the same authors, same DIF framework, and the direct preprint
ancestor of the ChemMedChem paper you already cite as [16]. Citing both as separate
multi-drug predecessors would double-count one line of work. I cited it as **[20]**,
explicitly as the preprint that [16] grew out of, and said so in the text. Consider
dropping [20] if a reviewer objects to citing preprints.

**"geno2pheno multi-task work on HIV antibody resistance" is two different things.** There
is no geno2pheno multi-task antibody paper matching that description. What exists:
- **Igiraneza et al. 2024**, PLoS Comput Biol 20(11):e1012618 — genuinely multi-task across
  bNAbs, peer-reviewed, from Oxford, *not* geno2pheno. Cited as **[21]**.
- **geno2pheno[bNAbs]** (Pirkl, Schommers, Böhm, Büch, Kaiser, Lengauer), bioRxiv
  2025.09.11.675561 — is the Lengauer group, does use a multi-task loss, but is a
  **preprint, not peer-reviewed**. Cited as **[22]**, flagged as a preprint.

Check you are happy citing two preprints ([20], [22]). Both are flagged as such in the
reference list.

**Mily et al. [19] is a real paper but needs your attention for two reasons.** It is
`10.1109/ICIMCIS68501.2025.11327078`, ICIMCIS 2025, pp. 1026–1030. Note:
- ResearchGate attributes it to **Moussad, Roche and Bhattacharya, which is wrong** — that
  is a different group entirely. The correct authors, from Crossref, are **Farzana Akter
  Mily, Widya Cholil, Md Shamsul Arefin**. Do not copy the ResearchGate metadata.
- More importantly: this paper is *architecturally very close to yours* — a transformer
  with eight learnable drug-specific attention components and per-drug heads over the eight
  PIs. It is a minor conference paper and I could not read its full text (IEEE Xplore and
  ResearchGate both refused automated access), so **please read it yourself before
  submitting.** I have written Sections 2.2 and 7 to concede drug-specific attention to it
  explicitly and rest your novelty on the frozen PLM plus the rarity prior plus the
  evaluation protocol. If it turns out to also use a rarity prior or a pre-trained
  encoder, contribution (a) needs narrowing again.

**Minor:** [17] Arslan — Crossref dates it 2024-12-26 online; you cite 2025;5(1):vbaf099,
which is the correct final citation. [29] Holm 1979 and [30] Platt have no DOI; I checked
them by hand. I dated Platt **2000** (the MIT Press *Advances in Large Margin Classifiers*
volume); it is often cited as 1999. Use whichever your target journal's style prefers.

### 4. Structural changes you should eyeball

- **Table 1 was reoriented.** You asked for rows for the multi-drug predecessors, but v5's
  Table 1 had approaches as *columns*, so rows could not be added to it as-is. I rebuilt it
  as **one row per study** (11 rows × 6 columns), with the six multi-drug predecessors as
  rows 6–11. This is a bigger change than you asked for; revert if you dislike it. The
  table style may need reapplying in Word — check borders and header shading.
- **Renumbering.** Old Figure 7 → **Figure 5**. Old Figures 5, 6 → **Supplementary Figures
  S1, S2**. Old Tables 7, 8 → **Supplementary Tables S1, S2**. I updated every
  cross-reference I could find, including the two in Sections 4.3 and 5.2 that pointed at
  "Tables 7 and 8". Worth a final search for stale numbers.
- **Section 4.5 is gone from the main text** and is now Supplementary S1. Sections 6.1–6.6
  keep their numbers; 6.7 is now a single paragraph; 6.8 was retitled "Attention and Known
  Resistance Positions" and keeps the IAS-USA enrichment and the carrier analysis, since
  you only asked to move Figures 5–6.
- **Supplementary material is in the same .docx**, after the References. Both target
  journals want it as a separate file — split it at submission.
- **EXP-402 rows remain in Tables 4, 5 and 6.** You asked to move Sections 4.5/6.7/6.8 and
  Tables 7–8, not to strip EXP-402 from the main results tables. Say the word if you want
  those columns pulled too.

### 5. Text I compressed, and what went where

Section 6.6 went from ~300 words to five sentences. Nothing was deleted: the per-model RPV
calibration numbers (0.1336 / 0.1387 / 0.1046 / 0.0976 / 0.0780 and their recalibrated
counterparts) are now **Supplementary Section S4**, verbatim.

### 6. New claims I wrote that you should sign off on

I introduced no new numbers, but I did write two new passages of reasoning:

- **Section 1.3, new second paragraph.** Argues that total labels and resistant labels are
  different kinds of scarcity, using DDI (8.8%), TDF (11.2%) and 3TC (62.9%) from Table 6
  and the ~150 positives figure already stated in Section 6.4. Check the arithmetic reads
  the way you want.
- **Discussion, new opening.** Argues the macro average is "the diluted summary of a
  strongly non-uniform effect" because eleven of eighteen drugs are predicted not to gain.
  This is a stronger rhetorical claim than v5 made. It is the natural consequence of the
  reframe you asked for, but it is the sentence a reviewer is most likely to push on, so
  read it with that in mind.

### 7. The reviewer risk I would plan for

ρ = −0.56 on k = 18 with p = 0.017 is now carrying the paper. A reviewer will ask: is it
driven by RPV, DDI and TDF alone? Those are the three smallest-positive drugs *and* the
three largest gains, so dropping them would likely collapse the correlation. The draft
says the analysis is exploratory in six places, which is honest, but it does not report a
sensitivity check. **Consider adding one** — the correlation recomputed with those three
drugs removed, or a leave-one-drug-out range for ρ. You have the per-drug deltas in
`results/statistics/PAIRED_PER_DRUG_COMPARISONS.csv`, so this is a short analysis, and it
would pre-empt the single most likely objection to the new framing. I did not run it,
because you asked me not to produce new numerical results.
