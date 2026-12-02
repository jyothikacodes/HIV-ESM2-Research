# Data Acquisition and Licensing Information

This repository distributes only source code, dependency specifications, an aggregate preprocessing integrity manifest (`data/derived/preprocessing_manifest.json`), and verified aggregated result tables. It does **not** distribute raw viral sequence isolates, per-isolate genotype/phenotype tables (`tdf_deduplicated.csv`), isolate-level cluster CSVs (`cv_clusters_*.csv`), or proprietary susceptibility determinations; these derived CSVs are excluded from the public release pending redistribution permission and must be generated locally from externally downloaded Stanford HIVDB files using `scripts/verify_preprocessing_pipeline.py`.

## 1. Stanford HIVDB Genotype-Phenotype Datasets
The datasets utilized in this research originate from the **Stanford University HIV Drug Resistance Database (HIVDB)** genotype-phenotype repository:
- `PI_DataSet.txt` (Protease Inhibitor dataset; 2,171 raw isolate records)
- `NRTI_DataSet.txt` (Nucleoside Reverse Transcriptase Inhibitor dataset; 1,867 raw isolate records)
- `NNRTI_DataSet.txt` (Non-Nucleoside Reverse Transcriptase Inhibitor dataset; 2,272 raw isolate records)

### Acquisition Instructions:
1. Download the public genotype-phenotype flat files directly from the Stanford HIVDB website (https://hivdb.stanford.edu/pages/genopheno.dataset.html).
2. Place the downloaded files into `data/raw/` inside your local clone.
3. Verify file integrity using standard SHA256 checksums before initiating preprocessing.

## 2. Dataset Licensing and Usage Terms
- **Software License vs. Dataset Terms**: Software code in this repository is licensed under the permissive MIT License (see `LICENSE`). Stanford HIVDB datasets are governed independently by Stanford University's terms of use. Users must comply with Stanford HIVDB attribution and usage policies.
- **Privacy and Ethics**: The retrospective data analyzed in this study derive from publicly available de-identified sequence databases. Public flat files contain no direct patient identifiers (`PtID`).
