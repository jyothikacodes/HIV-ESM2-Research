# Data Availability Statement

## Public Repository Policy
To respect Stanford HIVDB data provenance and repository scope guidelines, this repository does **not** distribute raw Stanford HIVDB flat files (`data/raw/`), precomputed ESM-2 embedding tensors (`data/embeddings/`), isolate-level derived tables (`data/derived/tdf_deduplicated.csv`, `data/derived/cv_clusters_{pr,nrti,nnrti}.csv`), or per-isolate OOF label files (`results/biological_baseline/*_oof_predictions.csv`). Derived isolate-level cluster and deduplication CSVs are omitted from the public release pending Stanford HIVDB redistribution permission. The repository distributes preprocessing and baseline code, the aggregate preprocessing manifest (`data/derived/preprocessing_manifest.json`), dependency specifications, and preserved aggregate result tables (`results/`).

## Source Data Access
The genotype-phenotype datasets evaluated in this study are publicly accessible from the **Stanford University HIV Drug Resistance Database (HIVDB)**:
- **URL:** https://hivdb.stanford.edu/pages/genopheno.dataset.html
- **Target Files:**
  - `PI_DataSet.txt` (Protease, canonical codons 1–99; 2,171 raw records)
  - `NRTI_DataSet.txt` (Reverse Transcriptase, canonical codons 1–240; 1,867 raw records)
  - `NNRTI_DataSet.txt` (Reverse Transcriptase, canonical codons 1–240; 2,272 raw records)

## Local Generation & Reproduction Workflow
1. Place the downloaded raw flat files in `data/raw/` (or set `HIV_RAW_DATA_DIR` for `verify_preprocessing_pipeline.py`).
2. Generate `tdf_deduplicated.csv` and `cv_clusters_{pr,nrti,nnrti}.csv` locally and verify cluster/hash integrity:
   ```bash
   python3 -B scripts/verify_preprocessing_pipeline.py
   ```
3. Optionally regenerate biological baseline OOF CSVs (`python3 -B scripts/run_biological_baselines.py`) or extract ESM-2 embeddings (`python3 -B scripts/extract_esm2_embeddings.py`).
