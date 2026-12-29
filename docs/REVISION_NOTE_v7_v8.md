# Revision note — v7/v8 (artifact recovery, verification, rounding corrections)

Companion to [`REVISION_NOTE_v6.md`](REVISION_NOTE_v6.md). v6 changed the framing.
**v7** corrected the manuscript's claims about what evidence exists. **v8** applied the
three rounding corrections below, on explicit instruction, and is the submission
candidate.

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

`config_sha256` also matches `experiment_config.json` byte-for-byte.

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

## 5. Things to double-check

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
   not the repo. Scrubbing them would break the `config_sha256` match, so either publish
   as-is or publish a scrubbed copy *alongside* the original and say which is which.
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
7. **Still unaddressed from the v6 note:** ρ = −0.5514 rests on k = 18, and RPV/DDI/TDF are
   simultaneously the three scarcest drugs and the three largest gains. A leave-one-out or
   drop-three sensitivity check on ρ remains the cheapest way to pre-empt the most likely
   objection to the new framing. Not run here, since that would generate a new numerical
   result.
