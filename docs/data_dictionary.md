# Data Dictionary & Cohort Specification

## 1. Cohort Composition (`data/derived/exp401_split_verification_summary.json`)

The EXP-401 cohort derives from Stanford HIV Drug Resistance Database (HIVDB) genotype-phenotype assay panels across three historical drug-class panels:

| Source Panel | Protein | Reference Length | Raw Embedded Rows | Evaluated Rows | Crosswalk Exclusions | Drugs Evaluated |
| --- | --- | --- | --- | --- | --- | --- |
| `PI` | Protease (`PR`) | `99` aa | `2,086` | ~`2,078`–`2,086` | `PI` subset of `20` total excluded rows | `ATV, DRV, FPV, IDV, LPV, NFV, SQV, TPV` |
| `NRTI` | Reverse Transcriptase (`RT`) | `240` aa | `1,714` | — | Replicate RT isolates handled via `canonical_isolate_id` | `3TC, ABC, AZT, D4T, DDI, TDF` |
| `NNRTI` | Reverse Transcriptase (`RT`) | `240` aa | `2,066` | — | Shared RT sequence hashes tracked jointly with `NRTI` | `EFV, ETR, NVP, RPV` |
| **Combined Master Table** | `PR` + `RT` | max `240` aa | `5,866` raw | **`5,846`** | **`20` excluded** | **18 drugs (`28,164` finite FC labels)** |

- **Unique canonical isolates:** `4,373` (`canonical_isolate_id_with_multiple_hashes = 0`)
- **Unique amino-acid sequences:** `4,017` (`sequence_hash_md5`)
- **Clinical resistance threshold:** Resistant if fold-change $\text{FC} \ge 3.0$ (`label = 1`), Susceptible if $\text{FC} < 3.0$ (`label = 0`).

## 2. Per-Drug Sample & Resistance Prevalence (Track B OOF Totals)

| Drug | Class | Gene | Total ($n$) | Resistant ($\text{FC} \ge 3$) | Susceptible | Resistance Rate | Subset Tag |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ATV` | PI | PR | `1,442` | `767` | `675` | `53.2%` | — |
| `DRV` | PI | PR | `948` | `290` | `658` | `30.6%` | — |
| `FPV` | PI | PR | `1,971` | `859` | `1,112` | `43.6%` | — |
| `IDV` | PI | PR | `2,017` | `1,014` | `1,003` | `50.3%` | — |
| `LPV` | PI | PR | `1,739` | `909` | `830` | `52.3%` | — |
| `NFV` | PI | PR | `2,050` | `1,178` | `872` | `57.5%` | — |
| `SQV` | PI | PR | `2,002` | `869` | `1,133` | `43.4%` | — |
| `TPV` | PI | PR | `1,172` | `290` | `882` | `24.7%` | — |
| `3TC` | NRTI | RT | `1,689` | `1,063` | `626` | `62.9%` | — |
| `ABC` | NRTI | RT | `1,601` | `855` | `746` | `53.4%` | — |
| `AZT` | NRTI | RT | `1,700` | `761` | `939` | `44.8%` | — |
| `D4T` | NRTI | RT | `1,693` | `300` | `1,393` | `17.7%` | `Difficult-5` |
| `DDI` | NRTI | RT | `1,696` | `150` | `1,546` | `8.8%` | `Difficult-5`, `Low-Sample-4` |
| `TDF` | NRTI | RT | `1,416` | `159` | `1,257` | `11.2%` | `Difficult-5`, `Low-Sample-4` |
| `EFV` | NNRTI | RT | `1,963` | `901` | `1,062` | `45.9%` | — |
| `ETR` | NNRTI | RT | `914` | `265` | `649` | `29.0%` | `Difficult-5`, `Low-Sample-4` |
| `NVP` | NNRTI | RT | `1,849` | `943` | `906` | `51.0%` | — |
| `RPV` | NNRTI | RT | `302` | `116` | `186` | `38.4%` | `Difficult-5`, `Low-Sample-4` |
| **Total** | **18 Drugs** | **PR+RT** | **`28,164`** | **`11,689`** | **`16,475`** | **`41.5%`** | — |

## 3. Master Table & OOF Prediction Schema

### Master Table Columns (`master_sample_table.csv` built locally by `build_splits_and_audit.py`)
- `uid`: Unique sample key (`{gene_class}_{sample_idx}`)
- `gene_class`: Source Stanford HIVDB panel (`PI`, `NRTI`, `NNRTI`)
- `protein`: Target HIV protein (`PR` or `RT`)
- `sample_idx`: Row index inside `{panel}_per_residue.npy`
- `canonical_isolate_id`: Canonical isolate identifier shared across NRTI and NNRTI assays of the same viral isolate
- `sequence_hash_md5`: Lowercase MD5 hash of uppercased stripped amino-acid sequence
- `sequence`, `seq_len`, `resistant_drug_count`, `fc_ATV` ... `fc_RPV`

### Aligned OOF Schema (`OOF_COLUMNS` in `src/utilities/trainer_core.py`)
All evaluated model OOF CSVs enforce identical 17-column alignment (`28,164` rows per `(track, model, seed)`):
`uid, gene_class, protein, drug, sample_idx, seq_id, canonical_isolate_id, sequence_hash_md5, fold, label, fc_true, logit, prob, pred_log10_fc, model, track, seed`.
