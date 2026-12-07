#!/usr/bin/env python3
"""
Portable Tier-2 Bridge: Raw Stanford HIVDB TSVs -> Processed Panel CSV/FASTA,
Sample-to-Sequence Crosswalk, and Stacked Per-Residue / Reference ESM-2 Tensors.

Reproduces the exact panel preparation and tensor layout consumed by
`scripts/preprocessing/build_splits_and_audit.py` and `src/data/joint_dataset.py`,
derived directly from the original HIV-ESM2 preprocessing and reference-extraction
implementations.

Usage examples:
  python scripts/preprocessing/prepare_exp401_panels.py --preflight-check
  python scripts/preprocessing/prepare_exp401_panels.py --prepare-panels
  python scripts/preprocessing/prepare_exp401_panels.py --prepare-panels --extract-panel-embeddings
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from Bio import SeqIO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.joint_dataset import (
    DRUG_CLASSES,
    HIV_PROTEASE_REFERENCE,
    HIV_RT_REFERENCE,
    md5_sequence,
)
from src.data_processing import (
    get_drug_list,
    reconstruct_sequences_from_positions,
    save_fasta,
)
from src.utilities.paths import (
    get_crosswalk_path,
    get_embeddings_dir,
    get_processed_dir,
    get_raw_data_dir,
    get_ref_embeddings_dir,
)
from src.utilities.trainer_core import atomic_write_csv, atomic_write_json

PANEL_SPECS = {
    "PI": ("PI_DataSet.txt", HIV_PROTEASE_REFERENCE, 99),
    "NRTI": ("NRTI_DataSet.txt", HIV_RT_REFERENCE, 240),
    "NNRTI": ("NNRTI_DataSet.txt", HIV_RT_REFERENCE, 240),
}


def _extract_panel_from_df(df: pd.DataFrame, drug_class: str, reference: str, target_len: int) -> Tuple[List[str], List[str], pd.DataFrame]:
    """Reconstruct sequences and filter to standard valid sequences matching panel conventions."""
    aa_col = None
    for col in df.columns:
        up = col.upper()
        if "AA" in up and "SEQ" in up:
            aa_col = col
            break
        if "SEQUENCE" in up:
            aa_col = col

    if aa_col is not None:
        raw_seqs = [str(s).strip().upper()[:target_len] for s in df[aa_col].tolist()]
    else:
        pos_cols = [c for c in df.columns if c.startswith("P") and c[1:].isdigit()]
        if not pos_cols:
            raise ValueError(f"{drug_class}: missing sequence column and P* position columns")
        raw_seqs = [s[:target_len] for s in reconstruct_sequences_from_positions(df, reference[:target_len])]

    drugs = get_drug_list(drug_class)
    pheno_cols = [d for d in drugs if d in df.columns]
    for suffix in ("_FC", "_class3", "_class2"):
        for d in drugs:
            col = f"{d}{suffix}"
            if col in df.columns:
                pheno_cols.append(col)

    seq_ids = [str(x) for x in df["SeqID"].tolist()] if "SeqID" in df.columns else [f"seq_{i}" for i in range(len(df))]
    phenos = df[pheno_cols].copy() if pheno_cols else pd.DataFrame(index=df.index)
    phenos["seq_id"] = seq_ids

    valid_mask = [all(c.isalpha() and c != "X" for c in seq.replace("-", "")) and len(seq) == target_len for seq in raw_seqs]
    valid_seqs = [s for s, ok in zip(raw_seqs, valid_mask) if ok]
    valid_ids = [sid for sid, ok in zip(seq_ids, valid_mask) if ok]
    valid_phenos = phenos.loc[valid_mask].reset_index(drop=True)
    return valid_seqs, valid_ids, valid_phenos


def prepare_panels_and_crosswalk(
    raw_dir: Path,
    processed_dir: Path,
    crosswalk_csv: Path,
) -> dict:
    """Build `{PI,NRTI,NNRTI}_{sequences.fasta,phenotypes.csv}`, `metadata.json`, and crosswalk."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    crosswalk_csv.parent.mkdir(parents=True, exist_ok=True)

    counts = {}
    crosswalk_rows = []
    for panel, (raw_fname, reference, target_len) in PANEL_SPECS.items():
        raw_path = raw_dir / raw_fname
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Missing raw Stanford HIVDB file: {raw_path}. See data/README.md for download steps."
            )
        df_raw = pd.read_csv(raw_path, sep="\t", low_memory=False)
        seqs, seq_ids, pheno_df = _extract_panel_from_df(df_raw, panel, reference, target_len)

        save_fasta(seqs, seq_ids, processed_dir / f"{panel}_sequences.fasta")
        atomic_write_csv(pheno_df, processed_dir / f"{panel}_phenotypes.csv")
        counts[panel] = len(seqs)

        panel_drugs = DRUG_CLASSES[panel]
        for s_idx, (seq_str, sid) in enumerate(zip(seqs, seq_ids)):
            p_row = pheno_df.iloc[s_idx]
            active = [d for d in panel_drugs if d in p_row and pd.notna(pd.to_numeric(p_row[d], errors="coerce"))]
            included = len(active) > 0
            crosswalk_rows.append({
                "gene_class": panel,
                "sample_idx": int(s_idx),
                "seq_id": str(sid),
                "canonical_isolate_id": str(sid),
                "sequence_hash_md5": md5_sequence(seq_str),
                "sequence_length": int(len(seq_str)),
                "evaluated_drug_count": int(len(active)),
                "associated_drugs": ";".join(active),
                "evaluation_status": "INCLUDED_EVALUATED" if included else "EXCLUDED_NO_PANEL_DRUG_PHENOTYPE",
                "exclusion_reason": "NONE" if included else "No finite panel drug fold-change label",
                "source_raw_file": raw_fname,
                "source_fasta_file": f"{panel}_sequences.fasta",
            })

    metadata = {
        "drug_classes": list(PANEL_SPECS.keys()),
        "counts": counts,
        "total_sequences": int(sum(counts.values())),
        "evaluated_sequences": int(sum(1 for r in crosswalk_rows if r["evaluation_status"] == "INCLUDED_EVALUATED")),
        "excluded_sequences": int(sum(1 for r in crosswalk_rows if r["evaluation_status"] != "INCLUDED_EVALUATED")),
    }
    atomic_write_json(metadata, processed_dir / "metadata.json")
    atomic_write_csv(pd.DataFrame(crosswalk_rows), crosswalk_csv)
    return metadata


def extract_panel_embeddings(
    processed_dir: Path,
    embeddings_dir: Path,
    ref_embeddings_dir: Path,
    model_name: str = "esm2_t33_650M_UR50D",
    batch_size: int = 8,
    device_str: str = "auto",
) -> dict:
    """Extract stacked float32 `(N, L, 1280)` panel, `_pooled_max.npy`, and reference ESM-2 tensors."""
    try:
        import esm
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Optional package `fair-esm` (`esm`) is required for embedding extraction. "
            "Install via `pip install -r requirements-esm2.txt`."
        ) from exc

    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model = model.to(dev)
    model.eval()
    batch_converter = alphabet.get_batch_converter()

    ref_embeddings_dir.mkdir(parents=True, exist_ok=True)
    for r_fname, r_seq in [("PI_ref_per_residue.npy", HIV_PROTEASE_REFERENCE), ("RT_ref_per_residue.npy", HIV_RT_REFERENCE)]:
        r_path = ref_embeddings_dir / r_fname
        if not r_path.exists():
            _, _, tokens = batch_converter([(r_fname, r_seq)])
            with torch.no_grad():
                out = model(tokens.to(dev), repr_layers=[33], return_contacts=False)
            emb_r = out["representations"][33][0, 1 : 1 + len(r_seq)].cpu().numpy().astype(np.float32)
            np.save(r_path, emb_r)

    embeddings_dir.mkdir(parents=True, exist_ok=True)
    shapes = {}
    for panel, (_, _, target_len) in PANEL_SPECS.items():
        seqs = [str(r.seq).strip().upper() for r in SeqIO.parse(processed_dir / f"{panel}_sequences.fasta", "fasta")]
        out_pr = np.zeros((len(seqs), target_len, 1280), dtype=np.float32)
        for i in range(0, len(seqs), batch_size):
            batch_items = [(f"{panel}_{i+j}", s) for j, s in enumerate(seqs[i : i + batch_size])]
            _, _, tokens = batch_converter(batch_items)
            with torch.no_grad():
                res = model(tokens.to(dev), repr_layers=[33], return_contacts=False)["representations"][33]
            for j, s in enumerate(seqs[i : i + batch_size]):
                out_pr[i + j, : len(s)] = res[j, 1 : 1 + len(s)].cpu().numpy().astype(np.float32)
        np.save(embeddings_dir / f"{panel}_per_residue.npy", out_pr)
        np.save(embeddings_dir / f"{panel}_pooled_max.npy", np.max(out_pr, axis=1).astype(np.float32))
        shapes[panel] = list(out_pr.shape)
    return {"device": str(dev), "panel_shapes": shapes}


def run_preflight_check() -> dict:
    """Verify synthetic TSV -> panel CSV/FASTA + crosswalk -> split ingestion without raw data."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        raw_d, proc_d = tmp_p / "raw", tmp_p / "processed"
        cw_p = tmp_p / "derived" / "crosswalk_sample_to_sequence.csv"
        raw_d.mkdir(parents=True, exist_ok=True)

        pd.DataFrame([
            {"SeqID": "1001", "AASequence": HIV_PROTEASE_REFERENCE, "ATV": 5.2, "DRV": 1.1},
            {"SeqID": "1002", "AASequence": HIV_PROTEASE_REFERENCE, "ATV": np.nan, "DRV": np.nan},
        ]).to_csv(raw_d / "PI_DataSet.txt", sep="\t", index=False)
        pd.DataFrame([
            {"SeqID": "2001", "AASequence": HIV_RT_REFERENCE, "3TC": 10.0, "TDF": 1.2},
            {"SeqID": "2002", "AASequence": HIV_RT_REFERENCE, "3TC": 0.9, "TDF": 4.5},
        ]).to_csv(raw_d / "NRTI_DataSet.txt", sep="\t", index=False)
        pd.DataFrame([
            {"SeqID": "2001", "AASequence": HIV_RT_REFERENCE, "EFV": 12.0, "RPV": 1.5},
            {"SeqID": "2003", "AASequence": HIV_RT_REFERENCE, "EFV": 1.0, "RPV": 4.0},
        ]).to_csv(raw_d / "NNRTI_DataSet.txt", sep="\t", index=False)

        meta = prepare_panels_and_crosswalk(raw_d, proc_d, cw_p)
        assert meta["total_sequences"] == 6
        assert meta["evaluated_sequences"] == 5 and meta["excluded_sequences"] == 1
        assert (proc_d / "PI_phenotypes.csv").exists() and (proc_d / "PI_sequences.fasta").exists()
        assert cw_p.exists()
    return {"preflight_status": "PASS", **meta}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare EXP-401 panel CSV/FASTA, crosswalk, and stacked ESM-2 embeddings.")
    p.add_argument("--raw-dir", type=Path, default=None, help="Raw HIVDB *_DataSet.txt directory")
    p.add_argument("--processed-dir", type=Path, default=None, help="Output {PI,NRTI,NNRTI} processed panel directory")
    p.add_argument("--crosswalk-csv", type=Path, default=None, help="Output sample-to-sequence crosswalk CSV path")
    p.add_argument("--embeddings-dir", type=Path, default=None, help="Output stacked *_per_residue.npy directory")
    p.add_argument("--ref-embeddings-dir", type=Path, default=None, help="Output reference *_ref_per_residue.npy directory")
    p.add_argument("--prepare-panels", action="store_true", help="Build processed CSV/FASTA and crosswalk from raw HIVDB TSVs")
    p.add_argument("--extract-panel-embeddings", action="store_true", help="Extract stacked float32 ESM-2 panel & reference tensors (requires fair-esm)")
    p.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--preflight-check", action="store_true", help="Run synthetic offline panel+crosswalk check")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.preflight_check:
        print(json.dumps(run_preflight_check(), indent=2))
        return 0
    if not args.prepare_panels and not args.extract_panel_embeddings:
        print("Pass --preflight-check for offline verification, or --prepare-panels / --extract-panel-embeddings for Tier-2 preparation.")
        return 0

    raw_d = get_raw_data_dir(args.raw_dir)
    proc_d = get_processed_dir(args.processed_dir)
    cw_p = get_crosswalk_path(args.crosswalk_csv)

    summary = {}
    if args.prepare_panels:
        summary["panels"] = prepare_panels_and_crosswalk(raw_d, proc_d, cw_p)
    if args.extract_panel_embeddings:
        summary["embeddings"] = extract_panel_embeddings(
            proc_d,
            get_embeddings_dir(args.embeddings_dir),
            get_ref_embeddings_dir(args.ref_embeddings_dir),
            model_name=args.model,
            batch_size=args.batch_size,
            device_str=args.device,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
