# Data Directory & Preparation Instructions

This directory holds published dataset verification manifests ([`derived/exp401_split_verification_summary.json`](derived/exp401_split_verification_summary.json)) and acts as the default local workspace when reproducing full training from Stanford HIVDB raw files.

> [!NOTE]
> Large binary tensors (`.npy` ESM-2 embeddings), raw third-party HIVDB downloads, and per-isolate prediction tables are excluded from Git tracking via `.gitignore`. All downstream evaluation tables and figures in `results/` and `figures/` execute out of the box without needing external downloads.

## Local Folder Layout

```text
data/
├── README.md
├── derived/
│   ├── exp401_split_verification_summary.json   # Published cohort & split leakage audit
│   └── crosswalk_sample_to_sequence.csv         # (Optional local generation for Tier 2 splits)
├── raw/                                         # Place downloaded Stanford HIVDB *.txt files here
├── processed/                                   # {PI,NRTI,NNRTI}_phenotypes.csv & _sequences.fasta
├── embeddings/                                  # {PI,NRTI,NNRTI}_per_residue.npy & reference/
└── splits/                                      # Unified track_a & track_b fold manifests
```

## Cohort Facts (`derived/exp401_split_verification_summary.json`)

- **Source panels:** Raw HIVDB TSVs contain `6,310` records (`PI`: `2,171`, `NRTI`: `1,867`, `NNRTI`: `2,272`). Filtering out sequences with unknown (`X`) or stop (`*`) characters across PR `1..99` / RT `1..240` leaves `5,866` processed/embedded rows (`PI`: `2,086`, `NRTI`: `1,714`, `NNRTI`: `2,066`; see [`docs/data_dictionary.md`](../docs/data_dictionary.md)).
- **Unified evaluated cohort:** `5,846` sample panels (`2,086` PI + `1,714` NRTI + `2,046` NNRTI = `3,760` RT panels), after excluding `20` `NNRTI` rows (`NaN` across all `18` panel drugs, tested only on non-panel drugs such as `DOR`), with `28,164` observed finite drug-FC pairs across `18` antiretroviral drugs (`FC >= 3.0` resistant threshold; `0` panel labels dropped).
- **Clusters:** `4,373` canonical isolates (`0` canonical isolates with multiple sequence hashes) and `4,017` unique MD5 sequences (`142` unique sequences shared across isolate clusters).
- **Outer splits:**
  - **Track B (Primary):** 3-fold stratified group split on `sequence_hash_md5` (`0` sequence crossings, `0` isolate crossings).
  - **Track A (Secondary):** 5-fold stratified group split on `canonical_isolate_id` (`0` isolate crossings, `142` sequence crossings — isolate-disjoint only).

## Preparing Raw Data for Full Reproduction (Tier 2)

1. Download the `PI`, `NRTI`, and `NNRTI` genotype-phenotype datasets from the Stanford HIV Drug Resistance Database (<https://hivdb.stanford.edu/pages/genopheno.dataset.html>) into `data/raw/`.
2. Run raw mapping invariants and build panel CSV/FASTA + crosswalk + stacked ESM-2 embeddings (`fair-esm==2.0.0` required for extraction):
   ```bash
   python scripts/preprocessing/verify_preprocessing_pipeline.py
   python scripts/preprocessing/prepare_exp401_panels.py --prepare-panels --extract-panel-embeddings
   ```
   *(Note: `scripts/preprocessing/extract_esm2_embeddings.py` is preserved for legacy `v2.2.0` per-sequence `.npy` caching, whereas EXP-401 uses `prepare_exp401_panels.py` for stacked `{PI,NRTI,NNRTI}_per_residue.npy`, `_pooled_max.npy`, and `reference/{PI,RT}_ref_per_residue.npy`.)*
3. Build unified Track A and Track B splits:
   ```bash
   python scripts/preprocessing/build_splits_and_audit.py
   ```
4. Verify split leakage invariants and panel-bridge preflight checks offline at any time:
   ```bash
   python scripts/preprocessing/prepare_exp401_panels.py --preflight-check
   python scripts/preprocessing/build_splits_and_audit.py --verify-only
   ```
