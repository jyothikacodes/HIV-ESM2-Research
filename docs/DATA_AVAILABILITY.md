# Data Availability & Access Policy

## 1. Public Research Data (Included in Repository)

This repository publishes **derived aggregate scientific outputs and split verification manifests** directly under `results/` and `data/derived/`:

- [`data/derived/exp401_split_verification_summary.json`](../data/derived/exp401_split_verification_summary.json): Verified cohort counts (`5,846` evaluated panels, `28,164` finite drug-phenotype labels, `4,373` canonical isolates, `4,017` unique sequence MD5 hashes), cross-fold crossing audits (`0` for Track B), and per-drug / per-fold class balance.
- [`results/summary/`](../results/summary/), [`results/per_drug/`](../results/per_drug/), [`results/calibration/`](../results/calibration/), [`results/statistics/`](../results/statistics/), [`results/performance/`](../results/performance/): Complete audited metrics across all models, seeds, 5-seed ensembles, 18 drugs, 10-bin reliability diagrams, and cluster-bootstrap hypothesis tests ($B=10{,}000$).

## 2. External Data Required for Full Reproduction (Tier 2)

Due to third-party redistribution terms and artifact size (~`16–20 GB` uncompressed float32 embeddings plus `800+` neural checkpoints), the following files are **excluded from Git**:

1. **Stanford HIV Drug Resistance Database (HIVDB) Genotype-Phenotype Datasets (`PI`, `NRTI`, `NNRTI`):**
   - Official portal: <https://hivdb.stanford.edu/pages/genopheno.dataset.html>
   - Expected local files under `data/raw/`: `PI_DataSet.txt`, `NRTI_DataSet.txt`, `NNRTI_DataSet.txt`.
2. **Pretrained ESM-2 Weights (`esm2_t33_650M_UR50D`):**
   - Loaded on demand via `fair-esm==2.0.0` (`torch.hub` / `esm.pretrained.esm2_t33_650M_UR50D()`).
3. **Extracted Per-Residue Embeddings (`data/embeddings/`) and Neural Checkpoints (`outputs/`):**
   - Generated deterministically by running `scripts/preprocessing/prepare_exp401_panels.py --prepare-panels --extract-panel-embeddings`, `scripts/preprocessing/build_splits_and_audit.py`, and `scripts/training/run_exp401_trainer.py --execute-approved` (`scripts/preprocessing/extract_esm2_embeddings.py` is preserved separately for legacy `v2.2.0` per-sequence caching).

See [`data/README.md`](../data/README.md) and [`docs/reproducibility.md`](reproducibility.md) for step-by-step preparation commands.
