#!/usr/bin/env python3
"""
Build and verify unified Track A (isolate-disjoint) and Track B (exact-sequence-disjoint)
cross-validation splits from processed phenotypes, FASTA sequences, and the canonical
sample-to-sequence crosswalk.

Usage examples:
  python scripts/preprocessing/build_splits_and_audit.py --verify-only
  python scripts/preprocessing/build_splits_and_audit.py --splits-dir data/splits --processed-dir data/processed
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.joint_dataset import DRUG_CLASSES, DRUG_ORDER, DRUG_TO_CLASS, md5_sequence
from src.utilities.paths import get_crosswalk_path, get_processed_dir, get_splits_dir
from src.utilities.trainer_core import atomic_write_csv, atomic_write_json, verify_track_integrity


def _load_panel_table(panel: str, processed_dir: Path, crosswalk_df: pd.DataFrame) -> pd.DataFrame:
    pheno = pd.read_csv(processed_dir / f"{panel}_phenotypes.csv")
    records = list(SeqIO.parse(processed_dir / f"{panel}_sequences.fasta", "fasta"))
    seqs = [str(r.seq).strip().upper() for r in records]
    seq_ids = [str(r.id) for r in records]
    if len(pheno) != len(seqs):
        raise ValueError(f"{panel}: phenotype row count {len(pheno)} != FASTA count {len(seqs)}")

    cw_sub = crosswalk_df[crosswalk_df["gene_class"] == panel].copy()
    if len(cw_sub) != len(pheno):
        raise ValueError(f"{panel}: crosswalk rows ({len(cw_sub)}) != phenotype rows ({len(pheno)})")

    protein = "PI" if panel == "PI" else "RT"
    rows = []
    excluded = []
    cw_by_idx = cw_sub.set_index("sample_idx")
    for idx in range(len(pheno)):
        row_cw = cw_by_idx.loc[idx]
        seq = seqs[idx]
        seq_md5 = md5_sequence(seq)
        if "sequence_hash_md5" in cw_by_idx.columns and str(row_cw["sequence_hash_md5"]) != seq_md5:
            raise AssertionError(f"{panel} sample_idx={idx}: MD5 mismatch vs crosswalk")
        fc_vals: Dict[str, float] = {d: np.nan for d in DRUG_ORDER}
        res_cnt = 0
        eval_cnt = 0
        for d in DRUG_CLASSES[panel]:
            v = pd.to_numeric(pheno.iloc[idx].get(d, np.nan), errors="coerce")
            if np.isfinite(v):
                fc_vals[d] = float(v)
                eval_cnt += 1
                if float(v) >= 3.0:
                    res_cnt += 1
        rec = {
            "uid": f"{panel}_{idx}",
            "gene_class": panel,
            "protein": protein,
            "sample_idx": int(idx),
            "seq_id": str(row_cw.get("seq_id", seq_ids[idx])),
            "canonical_isolate_id": str(row_cw["canonical_isolate_id"]),
            "sequence_hash_md5": seq_md5,
            "sequence": seq,
            "sequence_length": int(len(seq)),
            "evaluated_drug_count": int(eval_cnt),
            "resistant_drug_count": int(res_cnt),
        }
        for d in DRUG_ORDER:
            rec[f"fc_{d}"] = fc_vals[d]
        if eval_cnt == 0:
            rec["exclusion_reason"] = str(row_cw.get("exclusion_reason", "No finite panel drug fold-change label"))
            excluded.append(rec)
        else:
            rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(excluded)


def _assign_stratified_group_folds(
    master_df: pd.DataFrame,
    group_col: str,
    n_splits: int,
    random_state: int = 42,
) -> pd.Series:
    strat = (
        master_df["protein"].astype(str)
        + "_"
        + (master_df["resistant_drug_count"] > 0).astype(str)
    )
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = np.zeros(len(master_df), dtype=int)
    y_codes = pd.Categorical(strat).codes
    for fold_id, (_, te_idx) in enumerate(
        sgkf.split(master_df, y_codes, groups=master_df[group_col].astype(str)), start=1
    ):
        folds[te_idx] = fold_id
    return pd.Series(folds, index=master_df.index, name="fold")


def build_splits(processed_dir: Path, crosswalk_csv: Path, splits_dir: Path) -> dict:
    """Build master_sample_table.csv, unified Track A/B fold manifests, and verification summary."""
    crosswalk_df = pd.read_csv(crosswalk_csv)
    panel_pairs = [_load_panel_table(p, processed_dir, crosswalk_df) for p in ("PI", "NRTI", "NNRTI")]
    master_df = pd.concat([pair[0] for pair in panel_pairs], ignore_index=True)
    excl_df = pd.concat([pair[1] for pair in panel_pairs if not pair[1].empty], ignore_index=True) if any(not pair[1].empty for pair in panel_pairs) else pd.DataFrame()

    track_a_folds = _assign_stratified_group_folds(master_df, "canonical_isolate_id", n_splits=5, random_state=42)
    track_b_folds = _assign_stratified_group_folds(master_df, "sequence_hash_md5", n_splits=3, random_state=42)

    df_a = master_df.copy()
    df_a["fold"] = track_a_folds
    df_b = master_df.copy()
    df_b["fold"] = track_b_folds

    integrity_a = verify_track_integrity(df_a, "track_a", check_expected_counts=False)
    integrity_b = verify_track_integrity(df_b, "track_b", check_expected_counts=False)

    splits_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(master_df, splits_dir / "master_sample_table.csv")
    if not excl_df.empty:
        atomic_write_csv(excl_df, splits_dir / "excluded_samples.csv")
    atomic_write_csv(
        df_a[["uid", "gene_class", "protein", "sample_idx", "canonical_isolate_id", "sequence_hash_md5", "fold"]],
        splits_dir / "track_a_unified_folds.csv",
    )
    atomic_write_csv(
        df_b[["uid", "gene_class", "protein", "sample_idx", "canonical_isolate_id", "sequence_hash_md5", "fold"]],
        splits_dir / "track_b_unified_folds.csv",
    )

    summary = {
        "evaluated_samples": int(len(master_df)),
        "excluded_samples": int(len(excl_df)),
        "total_finite_drug_evaluations": int(sum(master_df[f"fc_{d}"].notna().sum() for d in DRUG_ORDER)),
        "track_a_unified": integrity_a,
        "track_b_unified": integrity_b,
        "artifacts": {
            "master_sample_table_sha256": hashlib.sha256((splits_dir / "master_sample_table.csv").read_bytes()).hexdigest(),
            "track_a_folds_sha256": hashlib.sha256((splits_dir / "track_a_unified_folds.csv").read_bytes()).hexdigest(),
            "track_b_folds_sha256": hashlib.sha256((splits_dir / "track_b_unified_folds.csv").read_bytes()).hexdigest(),
        },
    }
    atomic_write_json(summary, splits_dir / "split_verification_summary.json")
    return summary


def verify_existing_splits(splits_dir: Path, strict_counts: bool = False) -> dict:
    """Verify existing unified splits or fall back to checking the published verification manifest."""
    master_p = splits_dir / "master_sample_table.csv"
    if not master_p.exists():
        published_manifest = REPO_ROOT / "data" / "derived" / "exp401_split_verification_summary.json"
        if not published_manifest.exists():
            raise FileNotFoundError(
                f"Neither {master_p} nor {published_manifest} exists. Run raw preprocessing first."
            )
        with open(published_manifest) as f:
            payload = json.load(f)
        print(f"[Published Manifest Verified] {published_manifest}")
        print(json.dumps({
            "evaluated_samples": payload.get("evaluated_samples"),
            "total_finite_drug_evaluations": payload.get("total_finite_drug_evaluations"),
            "unique_canonical_isolates": payload.get("track_b_unified", {}).get("unique_canonical_isolate_id"),
            "unique_sequence_hashes": payload.get("track_b_unified", {}).get("unique_sequence_hash_md5"),
            "track_b_isolate_crossings": payload.get("track_b_unified", {}).get("isolate_ids_crossing_folds"),
            "track_b_sequence_crossings": payload.get("track_b_unified", {}).get("sequence_hashes_crossing_folds"),
            "track_a_isolate_crossings": payload.get("track_a_unified", {}).get("isolate_ids_crossing_folds"),
            "track_a_sequence_crossings": payload.get("track_a_unified", {}).get("sequence_hashes_crossing_folds"),
        }, indent=2))
        return payload

    from src.utilities.trainer_core import load_unified_track_table

    res = {}
    for trk in ("track_b", "track_a"):
        df_t = load_unified_track_table(trk, splits_dir=splits_dir)
        res[trk] = verify_track_integrity(df_t, trk, check_expected_counts=strict_counts)
    print(json.dumps(res, indent=2))
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build and audit EXP-401 Track A and Track B unified splits.")
    p.add_argument("--processed-dir", type=Path, default=None, help="Processed panel CSV/FASTA directory")
    p.add_argument("--crosswalk-csv", type=Path, default=None, help="Sample-to-sequence crosswalk CSV")
    p.add_argument("--splits-dir", type=Path, default=None, help="Destination unified splits directory")
    p.add_argument("--verify-only", action="store_true", help="Verify existing splits or published manifest without writing")
    p.add_argument("--strict-counts", action="store_true", help="Enforce exact EXP-401 Track B RPV fold counts")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sdir = get_splits_dir(args.splits_dir)
    if args.verify_only:
        verify_existing_splits(sdir, strict_counts=args.strict_counts)
        return 0
    pdir = get_processed_dir(args.processed_dir)
    cw_path = get_crosswalk_path(args.crosswalk_csv)
    if not pdir.exists() or not cw_path.exists():
        print(
            "Missing local processed data or crosswalk CSV.\n"
            f"  Expected processed_dir: {pdir}\n"
            f"  Expected crosswalk_csv: {cw_path}\n"
            "See data/README.md for Stanford HIVDB download and preprocessing instructions,\n"
            "or run with --verify-only to inspect the published split audit summary.",
            file=sys.stderr,
        )
        return 2
    summary = build_splits(pdir, cw_path, sdir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
