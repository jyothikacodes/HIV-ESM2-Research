# Data Dictionary & Cohort Specification

## 1. Reconciled Cohort Accounting (`data/derived/exp401_split_verification_summary.json` & Source Crosswalk)

The **EXP-401** and **EXP-402** cohort derives from three Stanford HIV Drug Resistance Database (HIVDB) genotype-phenotype assay tables (`PI_DataSet.txt`, `NRTI_DataSet.txt`, `NNRTI_DataSet.txt`), reconciled sequentially across four well-defined units:

1. **Raw HIVDB TSV Records (`6,310`):** Tab-delimited rows downloaded from Stanford HIVDB (`PI`: `2,171` unique `SeqID`s; `NRTI`: `1,867` rows across `1,844` unique `SeqID`s, including `23` replicate ID pairs = `46` assay rows, of which `1,548` raw rows / `1,525` unique `SeqID`s contain finite `TDF` fold-change values; `NNRTI`: `2,272` unique `SeqID`s with raw position columns `P1..P318`, truncated to canonical RT core `P1..P240`, plus non-panel drug `DOR`).
2. **Sequence-Filtered Processed / Embedded Rows (`5,866`):** Applying `reconstruct_sequences` (`PR` `1..99` aa, `RT` `1..240` aa) and dropping sequences containing unknown residues (`'X'`) or premature stop codons (`'*'`) removes `444` raw rows (`PI`: `-85` [`4` `*`, `81` `X`] $\to$ `2,086`; `NRTI`: `-153` [`9` `*`, `144` `X`] $\to$ `1,714` [`1,416` finite `TDF` labels]; `NNRTI`: `-206` [`15` `*`, `191` `X` within `1..240`] $\to$ `2,066`), leaving `5,866` aligned FASTA/phenotype/embedding rows (`3` panel `.npy` stores).
3. **Crosswalk-Excluded Zero-Label Rows (`20`, All `NNRTI`):** During unified master-table assembly (`scripts/preprocessing/build_splits_and_audit.py`), all **`20`** excluded records belong strictly to **`NNRTI`** (`2,066 -> 2,046`), with **`0`** exclusions from **`PI`** (`2,086 -> 2,086`) and **`0`** from **`NRTI`** (`1,714 -> 1,714`). Each of those `20` `NNRTI` records has `NaN` across all `18` evaluated panel drugs (tested solely on non-panel drugs such as `DOR`), so **`0` evaluated panel drug labels are dropped**.
4. **Evaluated Panels (`5,846`) & Unique Clusters (`4,373` Isolates / `4,017` Sequences):** Merging `NRTI` and `NNRTI` yields `3,760` evaluated RT panels (`2,287` unique `canonical_isolate_id`s, `2,080` unique `sequence_hash_md5`s; `1,450` isolates and `1,443` sequences overlap between `NRTI` and `NNRTI`, and `0` overlap between `PI` and `RT`). All `23` `NRTI` replicate isolate pairs (`46` rows) are retained as independent assay rows and locked together in the same CV fold via both `canonical_isolate_id` and `sequence_hash_md5`.

| Source Panel | Protein & Evaluated Span | Raw TSV Rows | Sequence-Filtered Rows (`Processed / Embedded`) | Crosswalk Excluded (`0` Panel Labels) | Evaluated Panels | Unique `canonical_isolate_id` (Eval) | Unique `sequence_hash_md5` (Eval) | Finite FC Labels | Drugs Evaluated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `PI` | Protease (`PR`, `99` aa) | `2,171` | `2,086` (`-85`) | `0` | **`2,086`** | `2,086` | `1,937` | `13,341` | `ATV, DRV, FPV, IDV, LPV, NFV, SQV, TPV` |
| `NRTI` | Reverse Transcriptase (`RT`, `240` aa) | `1,867` | `1,714` (`-153`) | `0` | **`1,714`** | `1,691` *(23 dup ID pairs = 46 rows)* | `1,644` | `9,795` | `3TC, ABC, AZT, D4T, DDI, TDF` |
| `NNRTI` | Reverse Transcriptase (`RT`, `240` aa) | `2,272` | `2,066` (`-206`) | **`20`** *(non-panel `DOR` only)* | **`2,046`** | `2,046` | `1,879` | `5,028` | `EFV, ETR, NVP, RPV` |
| `RT` Subtotal (`NRTI + NNRTI`) | Reverse Transcriptase (`RT`, `240` aa) | `4,139` | `3,780` (`-359`) | **`20`** | **`3,760`** | `2,287` *(`1,450` overlap)* | `2,080` *(`1,443` overlap)* | `14,823` | `10` RT drugs |
| **Combined Master Table** | `PR` + `RT` (max `240` aa) | **`6,310`** | **`5,866`** (`-444`) | **`20`** | **`5,846`** | **`4,373`** | **`4,017`** | **`28,164`** | **18 drugs** |

- **Unique canonical isolates (evaluated):** `4,373` (`canonical_isolate_id_with_multiple_hashes = 0`; `0` overlap between `PR` and `RT`).
- **Unique amino-acid sequences (evaluated):** `4,017` (`sequence_hash_md5`; `142` unique sequences span multiple isolate IDs).
- **Raw mapping audit vs. multi-drug training:** `scripts/preprocessing/verify_preprocessing_pipeline.py` additionally checks raw residue mapping invariants across all `6,310` records (`data/derived/preprocessing_manifest.json`) and documents raw `TDF` `SeqID` deduplication (`1,548` rows $\to$ `1,525` unique `SeqID`s, yielding `1,416` finite `TDF` rows after quality filtering), while joint multi-drug CV (`build_splits_and_audit.py`) retains all `46` `NRTI` replicate rows grouped strictly together per fold.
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
