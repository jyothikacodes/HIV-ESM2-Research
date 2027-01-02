# Data Availability & Access Policy

## 1. Public Research Data (Included in Repository)

This repository publishes **derived aggregate scientific outputs and split verification manifests** directly under `results/` and `data/derived/`:

- [`data/derived/exp401_split_verification_summary.json`](../data/derived/exp401_split_verification_summary.json): Verified cohort counts (`5,846` evaluated panels, `28,164` finite drug-phenotype labels, `4,373` canonical isolates, `4,017` unique sequence MD5 hashes), cross-fold crossing audits (`0` for Track B), and per-drug / per-fold class balance.
- [`results/summary/`](../results/summary/), [`results/per_drug/`](../results/per_drug/), [`results/calibration/`](../results/calibration/), [`results/statistics/`](../results/statistics/), [`results/performance/`](../results/performance/), [`results/exp402/`](../results/exp402/validation_checks_summary.json): Complete audited **aggregate** tables across EXP-401 and EXP-402 Stage 7, 10-bin reliability diagrams, cluster-bootstrap hypothesis tests ($B=10{,}000$), outer-train rare-mutation & denominator-sensitivity tables ($B=5{,}000$), and residue-attention aggregate summaries. *(Sample-level isolate annotations such as `sample_rarity_annotations.csv` are excluded under data-restriction policies and reproducible locally under Tier 2.)*

## 2. Archived Prediction and Checkpoint Deposit (Tier 2 verification)

The per-isolate out-of-fold (OOF) predictions and the trained checkpoints behind every
published number are archived as a Zenodo deposit: **DOI `10.5281/zenodo.XXXXXXX`**
(*replace with the real DOI once the deposit is published*).

| Component | Contents | Compressed |
|---|---|---|
| `oof_predictions/` | 59 OOF CSVs (gzipped) with `.meta.json` provenance sidecars — all 6 models x 5 seeds x 2 tracks, plus 5-seed ensembles and the stage-1/stage-6 pilots. Each full file holds all 28,164 labelled panel-drug pairs. | ~98 MB |
| `splits/` | `master_sample_table.csv` (without the eighteen `fc_*` columns, see below), `track_a_unified_folds.csv`, `track_b_unified_folds.csv`, `excluded_samples.csv`, `split_verification_summary.json`, `experiment_config.json`, `exp402_c1_config.json` | ~1.4 MB |
| `checkpoints/` | 820 trained checkpoints as two tar archives (802 for EXP-401 and the matched comparators, 18 for EXP-402) | ~4.9 GB |

The fold manifests and run configurations are **also committed** to this repository under
[`data/provenance/splits/`](../data/provenance/splits/), so the split digest can be
re-derived without downloading the deposit. `master_sample_table.csv` is not committed;
it ships with the deposit instead.

### Withheld: Stanford HIVDB fold-change values

The Stanford HIV Drug Resistance Database states no terms for redistributing its
genotype-phenotype datasets, and its pages carry an all-rights-reserved notice, so the
deposit **withholds the fold-change values taken from them**: the `fc_true` column of
every prediction file, and the eighteen `fc_*` columns of `master_sample_table.csv`.
Everything else is deposited as produced.

Nothing in the published analysis depends on those values. Neither
[`scripts/verification/verify_from_oof.py`](../scripts/verification/verify_from_oof.py)
nor [`scripts/analysis/rarity_correlation_sensitivity.py`](../scripts/analysis/rarity_correlation_sensitivity.py)
reads `fc_true` or any `fc_*` column; both work from the binary resistance `label`
(fold change >= 3.0, applied at preprocessing) and the model's predicted probability.
Every published macro AUROC, both Spearman correlations and the whole split digest chain
reproduce from the withheld-column deposit exactly as they do from the unstripped files —
confirmed by running the verifier against it.

To restore the values, download the PI/NRTI/NNRTI datasets from the HIVDB portal (Section
3 below) and join on `seq_id`, which is HIVDB's own identifier and is retained throughout.

[`data/provenance/oof_manifest.tsv`](../data/provenance/oof_manifest.tsv) carries both
digests per file — `sha256` as written by training, `sha256_deposited` as published — so
the chain from training run to deposited file is auditable in either direction.

### Verifying the deposit

Place the uncompressed OOF files under `outputs/oof_predictions/` and run:

```bash
python scripts/verification/verify_from_oof.py
```

This performs four checks and exits non-zero if any fails:

1. **Integrity** — every OOF CSV matches a SHA-256 digest recorded in its sidecar (57 of
   59 files carry one; the two stage-1 pilots predate the convention). Sidecars record
   `oof_sha256`, the digest of the file as written by training, and — for the deposited
   copies — `oof_sha256_deposited`, the digest after the withheld HIVDB column is
   removed. Either form verifies, and the script reports which it matched.
2. **Split chain** — the `split_sha256` in every sidecar is recomputed from the committed
   fold manifests as `SHA256(track || sha256(master_sample_table) || sha256(track_folds))`,
   and all models within a track are confirmed to share one digest.
3. **Table 4** — all 62 published macro AUROC values (per seed, five-seed mean, five-seed
   ensemble; both tracks; all six models) are recomputed from the raw predictions and
   compared against `results/summary/EVALUATION_SUMMARY.csv` and
   `results/exp402/stage7/{SEED_LEVEL,ENSEMBLE}_METRICS.csv`.
4. **Rarity** — the two Spearman correlations of Section 6.4 are recomputed from per-drug
   deltas and resistant-label counts.

As of code version `v3.1.2` all four checks pass, with a largest absolute macro AUROC
deviation of `5e-6`. Checks 3 and 4 print recomputed values alongside the published ones,
so any disagreement is visible rather than merely reported.

**Not included.** The frozen ESM-2 embeddings (~16-20 GB) and the exact historical
model-input arrays were not retained. They can be regenerated from the HIVDB files with
the preprocessing scripts below, subject to the provenance caveat recorded in Section 7.1,
item (7) of the manuscript.

## 3. External Data Required for Full Reproduction (Tier 2)

Due to third-party redistribution terms and artifact size (~`16–20 GB` uncompressed float32 embeddings), the following files are **excluded from Git**:

1. **Stanford HIV Drug Resistance Database (HIVDB) Genotype-Phenotype Datasets (`PI`, `NRTI`, `NNRTI`):**
   - Official portal: <https://hivdb.stanford.edu/pages/genopheno.dataset.html>
   - Expected local files under `data/raw/`: `PI_DataSet.txt`, `NRTI_DataSet.txt`, `NNRTI_DataSet.txt`.
2. **Pretrained ESM-2 Weights (`esm2_t33_650M_UR50D`):**
   - Loaded on demand via `fair-esm==2.0.0` (`torch.hub` / `esm.pretrained.esm2_t33_650M_UR50D()`).
3. **Extracted Per-Residue Embeddings (`data/embeddings/`):**
   - Generated deterministically by running `scripts/preprocessing/prepare_exp401_panels.py --prepare-panels --extract-panel-embeddings`, `scripts/preprocessing/build_splits_and_audit.py`, and `scripts/training/run_exp401_trainer.py --execute-approved` (`scripts/preprocessing/extract_esm2_embeddings.py` is preserved separately for legacy `v2.2.0` per-sequence caching).

See [`data/README.md`](../data/README.md) and [`docs/reproducibility.md`](reproducibility.md) for step-by-step preparation commands.
