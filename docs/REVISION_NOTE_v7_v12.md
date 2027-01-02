# Revision note — v7 to v10 (artifact recovery, verification, corrections, sensitivity)

Companion to [`REVISION_NOTE_v6.md`](REVISION_NOTE_v6.md). v6 changed the framing.
**v7** corrected the manuscript's claims about what evidence exists. **v8** applied the
rounding corrections below. **v9** records the sensitivity analysis of the headline
correlation and is the submission candidate.

## 1. What happened

Manuscript v6, Section 7.1 item (7), stated that "exact historical model-input arrays,
frozen ESM-2 embeddings, out-of-fold prediction files and checkpoints are **unavailable
for independent inspection**." Two of those four were wrong. The predictions and
checkpoints were on the workstation the whole time, in two directories whose names do
not contain "hiv":

| Source workspace | Contents |
|---|---|
| EXP-401 joint multi-drug run | 52 OOF CSVs + sidecars, 802 checkpoints, split manifests, run config |
| EXP-402 four-head run | 7 OOF CSVs + sidecars, 18 checkpoints, run config |

(Exact local paths are recorded outside the repository; `tests/test_repo_integrity.py`
forbids workspace-specific directory names in committed text.)

The embeddings and model-input arrays genuinely were not retained — that half of the
limitation stands and is preserved in v7.

## 2. What was verified

Run `python scripts/verification/verify_from_oof.py`. Current result: **PASS**, exit 0.

1. **Integrity** — 57 of 59 OOF files match the SHA-256 digest written into their
   `.meta.json` sidecar at training time. 0 mismatches. The two without a digest are the
   stage-1 pilots (9,319 rows = fold 1 only), which predate the sidecar convention.
2. **Split digest chain** — every sidecar's `split_sha256` recomputes exactly from the
   fold manifests now committed under `data/provenance/splits/`, using the training
   code's own formula `SHA256(track ‖ sha256(master_sample_table) ‖ sha256(track_folds))`.
   All 25 Track A files share one digest; all 32 Track B files share the other. No model
   was trained against a different split from its comparators.
3. **Table 4** — all **62** published macro AUROC values recompute from the raw
   per-isolate probabilities. Largest absolute deviation **5 × 10⁻⁶**, across every seed,
   five-seed mean, five-seed ensemble, both tracks, all six models, EXP-402 included.
4. **Fold disjointness** — `tests/test_split_provenance.py` confirms offline, from the
   committed manifests, that Track B has **zero** sequence-hash crossings and **zero**
   isolate crossings, over 5,846 panels / 4,017 sequences / 4,373 isolates.

The EXP-401 `config_sha256` recorded in the archived run summaries also matches the
deposit's `experiment_config.json` byte-for-byte. This is specific to EXP-401 and does
not bear on the separate EXP-402 `config_sha256` gap documented in
`docs/reproducibility.md`, which concerns `configs/exp402_c1_config.json` and remains
unresolved.

## 3. Three rounding corrections — applied in v8

Flagged against v7, then corrected in v8 on explicit instruction. These are rounding
fixes, not changes of result: each printed figure now matches what the stored predictions
actually give.

| Location | v7 printed | Recomputed | v8 printed |
|---|---|---|---|
| Table 4, Table 6, Abstract, §6.3, §6.5 — M01 five-seed mean | `0.9444` | `0.944346` | **`0.9443`** |
| Abstract, §1.4(b), §6.4, §7, §8 — ρ vs resistant count | `−0.56, p = 0.017` | `−0.5514, p = 0.0177` | **`−0.55, p = 0.018`** |
| Abstract, §1.4(b), §6.4, §7, §8 — ρ vs total count | `−0.32, p = 0.20` | `−0.3271, p = 0.1851` | **`−0.33, p = 0.19`** |

Five occurrences of each, replaced under exact-count assertions: the edit script aborts
without saving if any pattern matches a different number of times than expected. A
number-frequency diff of v7 against v8 confirms the only changes are
`0.9444→0.9443`, `0.56→0.55`, `0.017→0.018`, `0.32→0.33`, `0.20→0.19`, five each.

**On the M01 figure.** It was a double-rounding artifact. `EVALUATION_SUMMARY.csv` stores
`0.94435` at 5 dp, and `0.9444` came from rounding that already-rounded value again. The
five seed values are 0.94496, 0.94887, 0.94441, 0.94147, 0.94202 → mean `0.944346`, which
rounds to `0.9443`. Note that the stored statistics files (`PAIRED_COMPARISONS.csv`,
`PAIRED_ISOLATE_SENSITIVITY.csv`) carry `comparator_macro_auc = 0.94435`; that value is
correct at 5 dp, and only the 4 dp rendering in the manuscript needed fixing.

**Derived values re-checked and left alone.** §6.5's "+0.0036" for the shared no-drug
control step is computed from unrounded values (0.94798 − 0.944346 = 0.003634) and remains
correct. The 3 dp headline "0.944 to 0.953" is unaffected.

`scripts/verification/verify_from_oof.py` now holds the corrected printed values and
**fails** if a recomputed correlation stops rounding to them, so this class of drift
cannot recur silently.

Confirmed unchanged by the same recomputation: the three drugs under 200 resistant labels
are exactly DDI (150), RPV (116), TDF (159) with gains 0.0367 / 0.0378 / 0.0256; exactly
11 drugs exceed 700 resistant labels and their largest deviation is ABC at **+0.0060**,
independently confirming both the ±0.007 bound and the ABC value queried in the v6 brief.

## 4. Manuscript changes (five paragraphs, v6 → v7)

No table value, figure, or statistical claim was altered. A number-frequency diff of the
extracted text confirms nothing present in v6 is absent from v7; the only new numbers are
those introduced below. 7 images, 7 embedded fonts and 8 tables preserved.

1. **Front matter** — availability line now names the deposit alongside the repository.
2. **§5.6 Computation and Reproducibility** — added the provenance-sidecar scheme and the
   four verification results. Every pre-existing sentence retained verbatim.
3. **§7.1 item (7)** — retitled "Preprocessing provenance uncertainty". The false clause
   about predictions and checkpoints being unavailable is gone; the embeddings/input-array
   gap, the 58 stop-symbol panels, the HXB2 residue handling and the absent fresh-clone
   retraining all stand unchanged. Added: the checkpoints are deposited as written and
   were not re-executed, so they are archived rather than verified.
4. **Data availability** — rewritten around the deposit.
5. **Code availability** — notes the archived code version.

## 5. Sensitivity of the headline correlation — the important finding

Run `python scripts/analysis/rarity_correlation_sensitivity.py`. Results are written to
`results/statistics/RARITY_CORRELATION_SENSITIVITY.csv`.

**What holds up.** The baseline correlation is confirmed by two independent routes:
Kendall's τ = −0.43 (p = 0.012) and a 20,000-shuffle permutation test (p = 0.018, against
the parametric 0.0177). Leave-one-out is reassuring: dropping any single drug leaves ρ
negative in **18 of 18** recomputations, ranging −0.47 to −0.72, nominally significant in
**15 of 18**. The contrast against total label count is sharper than the headline numbers
suggest — that correlation is nominally significant in only **1 of 18** leave-one-out
folds. No single drug drives the result.

**What does not hold up.** Removing RPV, DDI and TDF *together* leaves **ρ = −0.22,
p = 0.42** across the remaining 15 drugs. The correlation does not survive deletion of the
scarce tail.

**What this means.** It is not a continuous rarity gradient. Among the 15 drugs with more
than ~200 resistant labels there is no detectable relationship between resistant-label
count and gain. The effect is a **threshold**, concentrated below roughly 200 resistant
labels — which is exactly what the paper's own descriptive statement already said (three
drugs under 200 gain 0.026–0.038; eleven over 700 lie within ±0.007). The rank correlation
across all 18 was the weaker way of expressing it, and it implied a gradualness the data do
not support.

**Handled in v9, not hidden.** §6.4 now states the leave-one-out range, the drop-three
result, τ and the permutation p, and says plainly that the pattern is better read as a
threshold than a gradient. Limitation (9) carries the same caveat and adds that these data
do not identify where the threshold sits. The Abstract needed no change: it already leads
with the threshold description rather than the correlation.

This is the single most likely reviewer objection to the reframing, and it is now answered
in the paper by the authors rather than discovered by a referee. **If you disagree with
this framing, §6.4 and limitation (9) are the only two paragraphs to revert** — v8 is the
version without them.

## 6. Things to double-check

1. **`10.5281/zenodo.XXXXXXX` appears four times and is a placeholder.** This is the
   one blocking item before submission. Replace it after publishing the deposit — front
   matter, Data availability, Code availability (and §7.1(7) refers to it indirectly).
   Also in `docs/DATA_AVAILABILITY.md` and `README.md`.
2. **The deposit republishes HIVDB fold-change values.** `master_sample_table.csv` and
   every OOF file carry `fc_true` / `label`. HIVDB data is public, but confirm the
   redistribution terms before publishing. This is why `master_sample_table.csv` is in
   the deposit rather than committed to git — though note the OOF files carry the same
   values, so excluding the master table alone does not avoid the question.
3. **`experiment_config.json` and `exp402_c1_config.json` contain absolute home-directory
   paths** (`/home/<user>/...`), which reveal the account name. They are in the deposit,
   not the repo. Scrubbing them would break the EXP-401 `config_sha256` match, so either
   publish as-is or publish a scrubbed copy *alongside* the original and say which is
   which.
4. **`tests/test_repo_integrity.py` was scoped, not weakened.** It previously scanned the
   whole filesystem for `oof_*_seed*.csv`, which fails the moment anyone follows
   `DATA_AVAILABILITY.md` and unpacks the deposit into `outputs/`. It now skips the five
   gitignored roots. The guarantee is unchanged: the test still separately asserts those
   roots are in `.gitignore`, so nothing there can be committed.
5. **Checkpoints are archived, not verified.** 820 `.pt` files are deposited, but none
   were loaded and re-run to confirm they reproduce the deposited predictions. The
   manuscript says exactly this. Re-running inference from the checkpoints would close the
   last gap; it needs a GPU and was not done.
6. **Two 12 GB predecessor workspaces were deliberately excluded.** They hold the
   `exp302`/`exp304` single-seed predecessor campaign that §5.5 excludes, and the two are
   near-duplicates differing only in `.git` internals. Nothing from them is deposited.
7. **The v6 note's open item is now closed** — the leave-one-out and drop-three checks
   were run, and Section 5 above reports what they found. This is the one place where the
   new evidence qualifies rather than strengthens the paper's claim; read that section
   before submitting.


---

# 7. v10 — Figure 1 rebuilt, and a title-page defect fixed

## 7.1 Figure 1 is now a real architecture schematic

The previous Figure 1 was four stacked text panels (A–D). It carried the equations but
showed no dataflow, and it omitted the one thing Sections 4.3 and 6.8 lean on hardest:
the saturation of the rarity prior. The replacement is a drawn schematic,
`figures/methodology/fig1_architecture_schematic.pdf`, generated by
`scripts/analysis/generate_figure1_architecture.py`. The old PNG stays in `figures/` for
provenance and is marked superseded in `figures/README.md`.

What it adds over the old panel:

- a top-to-bottom dataflow with an annotated tensor shape on **every** block, from
  `240` through `E: 240 × 1280` to the two 18-wide heads;
- the `h_global` bypass into the gate and the `q_d` lane into both the cross-attention
  and the readout trunk, drawn as paths rather than implied by prose;
- the rarity-biased attention logit written out, with each of its three additive terms
  glossed separately (content / rarity prior / padding mask);
- **an inset plotting `log clip(r, 1, 50)` against training frequency**, with the
  `f ≤ 2%` region shaded and the `log 50 = 3.91` ceiling marked — this is the saturation
  that limits the head-separation interpretation, and showing it pre-empts the obvious
  reviewer question;
- the observed/unobserved mask strip, with the cell accounting the old figure carried
  (`105,228 = 5,846 × 18`; `28,164` observed; `77,064` zero-gradient);
- all four parameter counts on the figure, so the 15× claim is visible rather than
  asserted.

The caption gained one sentence naming the inset. Nothing else in the caption changed.

**Sizing.** The canvas is laid out at the final print size, 6.30 × 8.28 in, and the
embedded extent is set to exactly that. Every point size in the script is therefore the
point size on the page; the smallest annotation is 5.2 pt (inset tick labels) and body
text is 6.2 pt. It is close to a full page on US Letter with 1 in margins (9 in usable),
which leaves room for the caption but not much else — if the journal's template has
tighter margins, regenerate with a smaller `UNIT_IN` rather than scaling the image in
Word, or the text will drop below 6 pt.

A vector PDF is written alongside the PNG. **Submit the PDF**, not the raster.

## 7.2 A title-page defect I introduced in v6, now fixed

v5's title page was: an empty spacer paragraph, then the bold 12 pt centred title, then
the italic 12 pt centred subtitle. When the title was shortened in v6, the new title was
written into the *spacer* and the bold title paragraph was overwritten with a second
copy of the subtitle. From v6 to v9 the title page therefore read:

```
Gains from Joint Modelling ... Where Resistant Examples Are Scarce   (body text, left)
A Sequence-Disjoint Benchmark of Shared-Encoder Models on Frozen ESM-2 Embeddings   (bold)
A Sequence-Disjoint Benchmark of Shared-Encoder Models Built on Frozen ESM-2 Embeddings   (italic)
```

— the subtitle twice, and the actual title in unformatted body text. v10 restores v5's
structure: spacer, bold centred title, italic centred subtitle. **Open the first page and
confirm it looks right**, since this is the only change in v10 that touches running text.

## 7.3 Verification for v10

- Number-frequency diff v9 → v10: nothing lost but the duplicated subtitle's `ESM-2`;
  nothing gained but the `2%` in the new caption sentence. No table value, statistic or
  result differs from v9.
- 7 images, 7 embedded fonts, 8 tables preserved.
- `scripts/analysis/generate_figure1_architecture.py` reads no data and fits nothing. It
  is a drawing, and is deterministic: the shapes, equations, counts and parameter totals
  on it are transcribed from Sections 4.2–4.6 and 5.1 and from
  `src/models/joint_multidrug.py`. If you change the model, the figure will not notice —
  check it by hand.

## 7.4 Still outstanding

- **The Zenodo DOI** (Section 6, item 1) is unchanged and is still the one blocking item.
- `docs/COVER_LETTER.md` is a draft for *BMC Bioinformatics* with bracketed fields to
  replace. It states the drop-three result rather than hiding it; that is deliberate.
- The pull request on `feat/prediction-deposit-and-verification` still has to be opened
  by hand (no `gh` CLI and no API token in this environment).

## 8. v11 — one numbering defect closed

Found by a cross-reference audit of v10, not by a reader.

**Section 4 skipped 4.5.** When EXP-402's architecture section moved from main-text
§4.5 to Supplementary S1 in v6, the following headings kept their original numbers, so
v6 through v10 ran 4.1, 4.2, 4.3, 4.4, **4.6**, 4.7 with a visible gap. v11 renumbers
`4.6 Training Objective` → `4.5` and `4.7 Matched Comparators` → `4.6`, and follows the
two in-text cross-references (`(Section 4.6)` in the masked-loss discussion of §2.2 and
`Section 4.7.` in the common-pipeline paragraph of §4.1).

Four run-level replacements, each under an exact-count assertion that aborts without
saving. A number-frequency diff of v10 against v11 shows exactly the intended change —
`4.7` twice out, `4.5` twice in, `4.6` unchanged because two of each moved. 7 images,
7 embedded fonts, 8 tables and 202 paragraphs preserved; the file is byte-identical in
size. No table value, statistic or result differs.

A full audit of v11 now reports: **no numbering gaps in any section**, Figures 1–5 and
Tables 1–6 referenced with no dangling Table 7/8 or Figure 6/7, Supplementary S1–S4
present and referenced, all 30 references cited at least once with none cited above 30,
and no leftover TODO/TBD text. The only placeholder left anywhere is the Zenodo DOI.

**v11 is the submission candidate.** v10 joins v5–v9 as an untracked local draft.

## 9. v12 — the deposit rebuilt without HIVDB values, and two declarations

### 9.1 Withheld-column deposit

The Stanford HIVDB pages state no terms for redistributing the genotype-phenotype
datasets and carry an all-rights-reserved notice, so the deposit was rebuilt without the
fold-change values taken from them: `fc_true` in all 59 prediction files, and the
eighteen `fc_*` columns of `master_sample_table.csv`. 127 files, 4.9 GB, checkpoints
hardlinked rather than copied. The original deposit is kept on disk unchanged, so the
values can be restored in minutes if HIVDB grants permission.

**It costs nothing.** The verifier was run against the rebuilt deposit end to end:
57 of 57 integrity checks pass against the deposited digest, both split digest chains
close, every published macro AUROC recomputes with a largest deviation of 5 x 10^-6, and
both Spearman correlations match. Neither verification script ever read `fc_true`.

Each sidecar keeps its training-time `oof_sha256` and gains `oof_sha256_deposited` plus
`deposited_columns_removed`. `data/provenance/oof_manifest.tsv` gains a
`sha256_deposited` column carrying the same digests, so the chain from training run to
deposited file is auditable in both directions.
`scripts/verification/verify_from_oof.py` now accepts either digest and reports which it
matched. `docs/DATA_AVAILABILITY.md` states the policy.

One incidental finding while keying the manifest: `oof_EXP402_MHA_MeanMax_track_b_seed42.csv`
appears in both `exp402_stage6_pilot` and `exp402_stage7_full` and the two copies are
**byte-identical**. Stage 7 reused the Stage 6 pilot's seed-42 Track B run rather than
retraining it. That is consistent with what Section 6.7 already says - the five-seed run
tests a hypothesis chosen from that pilot and is not a confirmatory replication of it -
but it is worth knowing that the seed-42 contribution to the five-seed mean *is* the
selection run.

### 9.2 Two declaration edits in the manuscript

**Data availability** now states that the HIVDB fold-change values are withheld, how to
restore them, and that no published result depends on them.

**Acknowledgements** now carries an AI-assistance disclosure. Springer Nature editorial
policy requires that use of a large language model in preparing a submission be
documented; BMC Bioinformatics follows that policy, and a large language model was used
here for manuscript revision, code review, the verification scripts and Figure 1. The
sentence names the tool, scopes what it was used for, and states that the authors
reviewed everything and take responsibility - which is the form the policy asks for.

**Read this sentence and confirm it describes what you are willing to declare.** It is
the one edit in v12 that is a statement about the authors rather than about the work, and
it is yours to own or amend. Removing it is a single deletion in the Declarations.

Neither edit changes a number: a number-frequency diff of v11 against v12 shows nothing
lost and nothing gained. 7 images, 7 fonts, 8 tables, 202 paragraphs preserved.

**v12 is the submission candidate.** v11 joins v5-v10 as an untracked local draft.

