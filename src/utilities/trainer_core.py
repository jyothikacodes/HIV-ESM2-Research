"""
Core reproducible outer-CV training engine, anti-leakage guards, checkpoint/resume
utilities, and unified OOF prediction builder for EXP401_Joint and
JointSharedNoDrugControl.
"""

import csv
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.joint_dataset import (
    DRUG_ORDER,
    DRUG_TO_CLASS,
    JointMultidrugDataset,
    compute_fold_mutation_frequencies,
    load_source_panels,
)
from src.models.joint_multidrug import (
    JointMultidrugModel,
    JointSharedNoDrugControl,
    masked_multitask_loss,
)
from src.utilities.paths import get_output_dir, get_splits_dir

OOF_COLUMNS: List[str] = [
    "uid",
    "gene_class",
    "protein",
    "drug",
    "sample_idx",
    "seq_id",
    "canonical_isolate_id",
    "sequence_hash_md5",
    "fold",
    "label",
    "fc_true",
    "logit",
    "prob",
    "pred_log10_fc",
    "model",
    "track",
    "seed",
]

EXPECTED_TRACK_B_RPV_COUNTS = {
    1: (31, 67),
    2: (45, 70),
    3: (40, 49),
}


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def set_deterministic_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch RNG seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    """Atomically write DataFrame to CSV via sibling temporary file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)


def atomic_save_checkpoint(payload: dict, target_path: Path) -> str:
    """Atomically save a PyTorch checkpoint and return its SHA-256 digest."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)
    return sha256_file(target_path)


def atomic_write_json(payload: dict, target_path: Path) -> None:
    """Atomically write JSON metadata via sibling temporary file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    tmp_path.replace(target_path)


def compute_track_provenance_hash(
    track: str,
    splits_dir: Optional[Path] = None,
    df_track: Optional[pd.DataFrame] = None,
) -> str:
    """Compute SHA-256 digest binding unified split manifest and master sample table."""
    sdir = get_splits_dir(splits_dir)
    master_p = sdir / "master_sample_table.csv"
    fold_p = sdir / ("track_a_unified_folds.csv" if track == "track_a" else "track_b_unified_folds.csv")
    h = hashlib.sha256()
    h.update(track.encode("utf-8"))
    if master_p.exists() and fold_p.exists():
        h.update(sha256_file(master_p).encode("utf-8"))
        h.update(sha256_file(fold_p).encode("utf-8"))
    elif df_track is not None:
        key_bytes = pd.util.hash_pandas_object(
            df_track[["uid", "fold", "sequence_hash_md5"]].sort_values("uid"), index=False
        ).to_numpy().tobytes()
        h.update(key_bytes)
    else:
        raise FileNotFoundError(f"Missing split manifests in {sdir} for track={track}")
    return h.hexdigest()


def write_oof_with_metadata(df_oof: pd.DataFrame, target_path: Path, meta: dict) -> Path:
    """Atomically write OOF CSV along with provenance sidecar `.meta.json`."""
    atomic_write_csv(df_oof, target_path)
    sidecar = target_path.with_suffix(target_path.suffix + ".meta.json")
    full_meta = {**meta, "n_rows": int(len(df_oof)), "oof_sha256": sha256_file(target_path)}
    atomic_write_json(full_meta, sidecar)
    return sidecar


def validate_resumable_oof(
    csv_path: Path,
    expected_meta: dict,
    expected_rows: int,
    expected_keys: Optional[pd.DataFrame] = None,
    resume: bool = True,
    force: bool = False,
) -> Optional[pd.DataFrame]:
    """Validate existing OOF CSV + sidecar metadata before safe resume."""
    sidecar = csv_path.with_suffix(csv_path.suffix + ".meta.json")
    exists_any = csv_path.exists() or sidecar.exists()
    if not exists_any or force:
        return None
    if not resume:
        raise FileExistsError(
            f"Completed artifact exists at {csv_path}; refusing silent overwrite under --no-resume without --force."
        )
    if not csv_path.exists() or not sidecar.exists():
        raise RuntimeError(f"Incomplete resume artifact at {csv_path}; pass --force to overwrite.")
    with open(sidecar) as f:
        meta = json.load(f)
    for key, exp_val in expected_meta.items():
        if meta.get(key) != exp_val:
            raise RuntimeError(
                f"Incompatible resume artifact at {csv_path}: {key}={meta.get(key)!r} != {exp_val!r}"
            )
    if meta.get("oof_sha256") != sha256_file(csv_path):
        raise RuntimeError(f"OOF SHA-256 mismatch at {csv_path}")
    df = pd.read_csv(csv_path)
    if list(df.columns) != OOF_COLUMNS or len(df) != expected_rows:
        raise RuntimeError(f"Schema or row count mismatch at {csv_path}")
    for col in ("fold", "label", "fc_true", "logit", "prob"):
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy()
        if not np.isfinite(vals).all():
            raise RuntimeError(f"Non-finite values in '{col}' at {csv_path}")
    if expected_keys is not None:
        key_cols = ["uid", "drug", "sample_idx"]
        cur_k = df[key_cols].sort_values(["drug", "sample_idx"]).reset_index(drop=True)
        exp_k = expected_keys[key_cols].sort_values(["drug", "sample_idx"]).reset_index(drop=True)
        if not cur_k.equals(exp_k):
            raise RuntimeError(f"Identifier mismatch in {csv_path}")
    return df


def append_history_record(history_csv: Path, record: dict) -> None:
    """Append a structured metadata row to a CSV history file."""
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not history_csv.exists()
    with open(history_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(record)


def load_unified_track_table(
    track: str,
    splits_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Load unified sample table merged with Track A or Track B outer fold IDs."""
    sdir = get_splits_dir(splits_dir)
    master_df = pd.read_csv(sdir / "master_sample_table.csv")
    fold_file = "track_a_unified_folds.csv" if track == "track_a" else "track_b_unified_folds.csv"
    folds_df = pd.read_csv(sdir / fold_file)
    merged = master_df.merge(
        folds_df[["uid", "fold"]],
        on="uid",
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == len(master_df), f"Fold merge count mismatch for {track}"
    return merged


def verify_track_integrity(
    df_track: pd.DataFrame,
    track: str,
    check_expected_counts: bool = True,
) -> dict:
    """Enforce Track A (isolate-disjoint) and Track B (sequence-disjoint) invariants."""
    iso_crossings = int((df_track.groupby("canonical_isolate_id")["fold"].nunique() > 1).sum())
    seq_crossings = int((df_track.groupby("sequence_hash_md5")["fold"].nunique() > 1).sum())

    if iso_crossings != 0:
        raise AssertionError(f"{track}: {iso_crossings} canonical_isolate_id cross outer folds!")

    nrti_sub = df_track[df_track["gene_class"] == "NRTI"]
    rep_crossings = int((nrti_sub.groupby("canonical_isolate_id")["fold"].nunique() > 1).sum())
    if rep_crossings != 0:
        raise AssertionError(f"{track}: replicate NRTI group split across folds!")

    rpv_sub = df_track[df_track["fc_RPV"].notna()]
    rpv_counts = {
        int(fv): (int((grp["fc_RPV"] >= 3.0).sum()), int((grp["fc_RPV"] < 3.0).sum()))
        for fv, grp in rpv_sub.groupby("fold")
    }

    if track == "track_b":
        if seq_crossings != 0:
            raise AssertionError(f"track_b: {seq_crossings} sequence_hash_md5 cross outer folds!")
        if check_expected_counts and rpv_counts != EXPECTED_TRACK_B_RPV_COUNTS:
            raise AssertionError(f"track_b RPV fold counts {rpv_counts} != expected {EXPECTED_TRACK_B_RPV_COUNTS}")

    total_labels = int(sum(df_track[f"fc_{d}"].notna().sum() for d in DRUG_ORDER))
    return {
        "track": track,
        "n_samples": int(len(df_track)),
        "total_labels": total_labels,
        "isolate_crossings": iso_crossings,
        "sequence_crossings": seq_crossings,
        "replicate_group_crossings": rep_crossings,
        "rpv_fold_counts": rpv_counts,
    }


def split_internal_train_val(
    df_train_val: pd.DataFrame,
    seed: int,
    fold_id: int,
    val_fraction: float = 0.15,
    group_col: str = "sequence_hash_md5",
    drug: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically partition outer train_val into ~85/15 sequence-disjoint train/val."""
    if group_col not in df_train_val.columns:
        raise ValueError(f"Missing required group column '{group_col}' in df_train_val")
    if not (0.0 < float(val_fraction) < 1.0):
        raise ValueError(f"Invalid val_fraction={val_fraction}")

    work = df_train_val.reset_index(drop=True)
    groups_series = work[group_col].astype(str)
    if groups_series.nunique() < 2:
        raise ValueError(f"Need >= 2 unique '{group_col}' groups (seed={seed}, fold={fold_id}, drug={drug})")

    if drug is not None:
        fc_col = f"fc_{drug}"
        if fc_col not in work.columns:
            raise ValueError(f"Missing column '{fc_col}' for single-drug internal split")
        strat_series = (work[fc_col].to_numpy(dtype=np.float64) >= 3.0).astype(int).astype(str)
    else:
        strat_series = (
            work["protein"].astype(str)
            + "_"
            + (work["resistant_drug_count"].to_numpy(dtype=int) > 0).astype(int).astype(str)
        )

    group_rows: Dict[str, List[int]] = {}
    group_strat: Dict[str, List[str]] = {}
    for row_i, (g, s) in enumerate(zip(groups_series.tolist(), strat_series.tolist())):
        group_rows.setdefault(g, []).append(row_i)
        group_strat.setdefault(g, []).append(s)

    by_stratum: Dict[str, List[str]] = {}
    for g in sorted(group_rows.keys()):
        vals, counts = np.unique(group_strat[g], return_counts=True)
        best_idx = int(np.lexsort((vals, -counts))[0])
        by_stratum.setdefault(str(vals[best_idx]), []).append(g)

    check_drugs = [drug] if drug is not None else list(DRUG_ORDER)
    min_grp_req: Dict[str, Tuple[int, int]] = {}
    for d in check_drugs:
        fc = pd.to_numeric(work[f"fc_{d}"], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(fc)
        if not fin.any():
            continue
        y = (fc[fin] >= 3.0).astype(int)
        g_fin = groups_series.to_numpy()[fin]
        min_grp_req[d] = (len(set(g_fin[y == 1])), len(set(g_fin[y == 0])))

    strata_keys = sorted(by_stratum.keys())
    for attempt in range(100):
        val_groups = set()
        for s_idx, skey in enumerate(strata_keys):
            s_groups = list(by_stratum[skey])
            rng = np.random.default_rng(int(seed) * 1009 + int(fold_id) * 97 + attempt * 31 + s_idx)
            shuffled = [s_groups[i] for i in rng.permutation(len(s_groups))]
            total_s_rows = sum(len(group_rows[g]) for g in shuffled)
            target_s_val = int(round(float(val_fraction) * total_s_rows))
            if len(shuffled) < 2 or target_s_val == 0:
                continue
            cur_rows = 0
            taken = 0
            max_take = len(shuffled) - 1
            for g in shuffled:
                if taken >= max_take:
                    break
                g_sz = len(group_rows[g])
                if taken == 0 or abs((cur_rows + g_sz) - target_s_val) <= abs(cur_rows - target_s_val):
                    val_groups.add(g)
                    cur_rows += g_sz
                    taken += 1
                    if cur_rows >= target_s_val:
                        break
        if not val_groups:
            continue
        val_mask = groups_series.isin(val_groups).to_numpy()
        tr_mask = ~val_mask
        if not tr_mask.any() or not val_mask.any():
            continue
        df_tr = work.iloc[tr_mask].reset_index(drop=True)
        df_va = work.iloc[val_mask].reset_index(drop=True)
        ok = True
        for d, (pg, ng) in min_grp_req.items():
            fc_tr = pd.to_numeric(df_tr[f"fc_{d}"], errors="coerce").to_numpy(dtype=np.float64)
            fc_va = pd.to_numeric(df_va[f"fc_{d}"], errors="coerce").to_numpy(dtype=np.float64)
            tr_fin = fc_tr[np.isfinite(fc_tr)]
            va_fin = fc_va[np.isfinite(fc_va)]
            if pg >= 2 and ng >= 2:
                if (
                    len(tr_fin) == 0
                    or len(np.unique((tr_fin >= 3.0).astype(int))) < 2
                    or len(va_fin) == 0
                    or len(np.unique((va_fin >= 3.0).astype(int))) < 2
                ):
                    ok = False
                    break
        if ok:
            assert set(df_tr["uid"]).isdisjoint(set(df_va["uid"]))
            assert set(df_tr[group_col]).isdisjoint(set(df_va[group_col]))
            return df_tr, df_va

    raise RuntimeError(f"Failed to build internal split (seed={seed}, fold={fold_id}, drug={drug})")


def summarize_internal_split(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    drugs: Sequence[str] = DRUG_ORDER,
) -> dict:
    """Summarize actual train/val counts, fraction, and overlap checks."""
    n_tr = int(len(df_train))
    n_va = int(len(df_val))
    total = max(n_tr + n_va, 1)
    seq_ov = len(set(df_train["sequence_hash_md5"].astype(str)) & set(df_val["sequence_hash_md5"].astype(str)))
    iso_ov = len(set(df_train["canonical_isolate_id"].astype(str)) & set(df_val["canonical_isolate_id"].astype(str)))
    per_drug = {}
    for d in drugs:
        fc_tr = pd.to_numeric(df_train[f"fc_{d}"], errors="coerce").to_numpy(dtype=np.float64)
        fc_va = pd.to_numeric(df_val[f"fc_{d}"], errors="coerce").to_numpy(dtype=np.float64)
        tr_fin = fc_tr[np.isfinite(fc_tr)]
        va_fin = fc_va[np.isfinite(fc_va)]
        if len(tr_fin) == 0 and len(va_fin) == 0:
            continue
        per_drug[d] = {
            "train_pos": int((tr_fin >= 3.0).sum()),
            "train_neg": int((tr_fin < 3.0).sum()),
            "val_pos": int((va_fin >= 3.0).sum()),
            "val_neg": int((va_fin < 3.0).sum()),
        }
    return {
        "n_train": n_tr,
        "n_val": n_va,
        "actual_val_fraction": round(float(n_va) / float(total), 6),
        "internal_sequence_overlap": int(seq_ov),
        "internal_isolate_overlap": int(iso_ov),
        "per_drug_counts": per_drug,
    }


def compute_gene_train_frequencies(
    df_train: pd.DataFrame,
    panels: Dict[str, dict],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute PI and RT rare-mutation frequencies strictly from internal training rows."""
    pi_seqs = [
        panels["PI"]["sequences"][int(r["sample_idx"])]
        for _, r in df_train[df_train["gene_class"] == "PI"].iterrows()
    ]
    rt_seqs = [
        panels[str(r["gene_class"])]["sequences"][int(r["sample_idx"])]
        for _, r in df_train[df_train["gene_class"].isin(["NRTI", "NNRTI"])].iterrows()
    ]
    pi_freqs = compute_fold_mutation_frequencies(pi_seqs, panels["PI"]["ref_sequence"])
    rt_freqs = compute_fold_mutation_frequencies(rt_seqs, panels["NRTI"]["ref_sequence"])
    return pi_freqs, rt_freqs


def compute_macro_auc_from_arrays(
    y_bin: np.ndarray,
    probs: np.ndarray,
    label_mask: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    """Compute unweighted macro ROC-AUC across active drugs."""
    per_drug = {}
    for d_idx, drug in enumerate(DRUG_ORDER):
        m = label_mask[:, d_idx] > 0.5
        if m.sum() > 0 and len(np.unique(y_bin[m, d_idx])) > 1:
            per_drug[drug] = float(roc_auc_score(y_bin[m, d_idx], probs[m, d_idx]))
    macro = float(np.mean(list(per_drug.values()))) if per_drug else 0.5
    return macro, per_drug


def predictions_matrix_to_oof_rows(
    df_sub: pd.DataFrame,
    logits: np.ndarray,
    probs: np.ndarray,
    reg_preds: Optional[np.ndarray],
    model_name: str,
    track: str,
    seed: int,
) -> pd.DataFrame:
    """Convert `(N, 18)` joint predictions into canonical 17-column OOF rows."""
    if not np.isfinite(logits).all() or not np.isfinite(probs).all():
        raise ValueError(f"Non-finite prediction in {model_name} {track} seed={seed}")
    rows = []
    for i, r in enumerate(df_sub.itertuples(index=False)):
        for d_idx, drug in enumerate(DRUG_ORDER):
            fc_val = getattr(r, f"fc_{drug}")
            if not np.isfinite(fc_val):
                continue
            rows.append({
                "uid": r.uid,
                "gene_class": r.gene_class,
                "protein": r.protein,
                "drug": drug,
                "sample_idx": int(r.sample_idx),
                "seq_id": str(r.seq_id),
                "canonical_isolate_id": str(r.canonical_isolate_id),
                "sequence_hash_md5": str(r.sequence_hash_md5),
                "fold": int(r.fold),
                "label": int(fc_val >= 3.0),
                "fc_true": float(fc_val),
                "logit": float(logits[i, d_idx]),
                "prob": float(probs[i, d_idx]),
                "pred_log10_fc": float(reg_preds[i, d_idx]) if reg_preds is not None else np.nan,
                "model": model_name,
                "track": track,
                "seed": int(seed),
            })
    return pd.DataFrame(rows, columns=OOF_COLUMNS)


def assemble_seed_ensemble(
    per_seed_dfs: List[pd.DataFrame],
    model_name: str,
    track: str,
) -> pd.DataFrame:
    """Average per-seed logits, probabilities, and continuous predictions across aligned OOFs."""
    sorted_dfs = [d.sort_values(["drug", "sample_idx"]).reset_index(drop=True) for d in per_seed_dfs]
    ref = sorted_dfs[0]
    key_cols = ["uid", "drug", "sample_idx", "fold", "label"]
    for d in sorted_dfs[1:]:
        if not d[key_cols].equals(ref[key_cols]):
            raise AssertionError(f"Seed alignment mismatch for {model_name} {track}")
    ens = ref.copy()
    ens["logit"] = np.mean([d["logit"].to_numpy(dtype=np.float64) for d in sorted_dfs], axis=0)
    ens["prob"] = np.mean([d["prob"].to_numpy(dtype=np.float64) for d in sorted_dfs], axis=0)
    if ref["pred_log10_fc"].notna().all():
        ens["pred_log10_fc"] = np.mean(
            [d["pred_log10_fc"].to_numpy(dtype=np.float64) for d in sorted_dfs], axis=0
        )
    ens["model"] = f"{model_name} [5-Seed Ensemble]"
    ens["seed"] = -1
    return ens[OOF_COLUMNS]


def instantiate_joint_model(model_key: str, model_cfg: dict) -> torch.nn.Module:
    if model_key == "EXP401_Joint":
        return JointMultidrugModel(
            d_in=model_cfg["d_in"],
            d_model=model_cfg["d_model"],
            n_heads=model_cfg["n_heads"],
            d_ff=model_cfg["d_ff"],
            max_len=model_cfg["max_seq_len"],
            num_drugs=model_cfg["num_drugs"],
            num_classes=model_cfg["num_classes"],
            num_genes=model_cfg["num_genes"],
            dropout=model_cfg["dropout"],
            gamma_init=model_cfg["gamma_init"],
        )
    if model_key == "JointSharedNoDrugControl":
        return JointSharedNoDrugControl(
            d_in=model_cfg["d_in"],
            d_model=model_cfg["d_model"],
            n_heads=model_cfg["n_heads"],
            d_ff=model_cfg["d_ff"],
            max_len=model_cfg["max_seq_len"],
            num_drugs=model_cfg["num_drugs"],
            num_genes=model_cfg["num_genes"],
            dropout=model_cfg["dropout"],
        )
    from src.models.exp402_c1_exploratory import EXP402MHAMeanMax

    if model_key == "EXP402_MHA_MeanMax":
        return EXP402MHAMeanMax(
            d_in=model_cfg["d_in"],
            d_model=model_cfg["d_model"],
            n_heads=model_cfg["n_heads"],
            n_cross_heads=model_cfg["n_cross_heads"],
            d_ff=model_cfg["d_ff"],
            max_len=model_cfg["max_seq_len"],
            num_drugs=model_cfg["num_drugs"],
            num_classes=model_cfg["num_classes"],
            num_genes=model_cfg["num_genes"],
            dropout=model_cfg["dropout"],
            gamma_init=model_cfg["gamma_init"],
        )
    raise ValueError(f"Unsupported joint model_key: {model_key}")


def _forward_joint(
    model: torch.nn.Module,
    batch: dict,
    device: torch.device,
    ref_pad_device: Optional[torch.Tensor] = None,
):
    gene_ids = batch["gene_id"].to(device)
    if "e_ref" in batch:
        e_ref = batch["e_ref"].to(device)
    elif ref_pad_device is not None:
        e_ref = ref_pad_device[gene_ids]
    else:
        raise KeyError("Batch missing 'e_ref' and no ref_pad_device provided")
    return model(
        e_pat=batch["e_pat"].to(device),
        e_ref=e_ref,
        mut_mask=batch["mut_mask"].to(device),
        gene_ids=gene_ids,
        residue_mask=batch["residue_mask"].to(device),
        rare_weights=batch["rare_weights"].to(device),
    )


@torch.no_grad()
def predict_joint_loader(
    model: torch.nn.Module,
    loader: Union[DataLoader, JointMultidrugDataset],
    device: torch.device,
    batch_size: int = 64,
    ref_pad_device: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run eval-mode inference returning `(logits, probs, reg_preds)` of shape `(N, 18)`."""
    model.eval()
    all_logits, all_probs, all_regs = [], [], []
    if isinstance(loader, JointMultidrugDataset):
        if ref_pad_device is None:
            ref_pad_device = loader.ref_pad.to(device)
        batch_iter = loader.iter_batches(
            batch_size=batch_size, shuffle=False, include_e_ref=False, reuse_buffer=False
        )
    else:
        batch_iter = loader

    for batch in batch_iter:
        logits, regs = _forward_joint(model, batch, device, ref_pad_device=ref_pad_device)
        probs = torch.sigmoid(logits)
        all_logits.append(logits.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_regs.append(regs.cpu().numpy())
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_regs, axis=0),
    )


def train_joint_single_fold(
    model_key: str,
    cfg: dict,
    config_sha256: str,
    panels: Dict[str, dict],
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    track: str,
    seed: int,
    fold_id: int,
    device: torch.device,
    checkpoint_path: Optional[Path] = None,
    max_epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    split_sha256: str = "",
    epoch_callback: Optional[Callable[[dict], None]] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Train one outer CV fold with strictly zero outer-test influence."""
    u_tr, u_va, u_te = set(df_train["uid"]), set(df_val["uid"]), set(df_test["uid"])
    assert u_tr.isdisjoint(u_va) and u_tr.isdisjoint(u_te) and u_va.isdisjoint(u_te)
    s_tr = set(df_train["sequence_hash_md5"].astype(str))
    s_va = set(df_val["sequence_hash_md5"].astype(str))
    assert s_tr.isdisjoint(s_va), "Internal df_train/df_val share sequence_hash_md5!"

    t0 = time.time()
    set_deterministic_seed(int(seed) + int(fold_id) * 100)

    prev_threads = torch.get_num_threads()
    if prev_threads > 8:
        torch.set_num_threads(4)
    try:
        pi_freqs, rt_freqs = compute_gene_train_frequencies(df_train, panels)
        max_len = int(cfg["model"]["max_seq_len"])
        ds_tr = JointMultidrugDataset(df_train, panels, pi_freqs, rt_freqs, max_len=max_len)
        ds_va = JointMultidrugDataset(df_val, panels, pi_freqs, rt_freqs, max_len=max_len)
        ds_te = JointMultidrugDataset(df_test, panels, pi_freqs, rt_freqs, max_len=max_len)

        t_cfg = cfg["training"]
        bs = int(batch_size_override if batch_size_override is not None else t_cfg["batch_size"])
        max_epochs = int(max_epochs_override if max_epochs_override is not None else t_cfg["max_epochs"])
        patience = int(patience_override if patience_override is not None else t_cfg["early_stopping_patience"])

        dl_gen = torch.Generator().manual_seed(int(seed) + int(fold_id) * 100)
        ref_pad_dev = ds_tr.ref_pad.to(device)

        model = instantiate_joint_model(model_key, cfg["model"]).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(t_cfg["lr"]), weight_decay=float(t_cfg["weight_decay"])
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        best_val_auc = -1.0
        best_epoch = 0
        best_state = None
        wait = 0
        epochs_run = 0
        reg_w = float(t_cfg["loss_continuous_weight"])
        clip_norm = float(t_cfg["grad_clip_max_norm"])

        for epoch in range(1, max_epochs + 1):
            epochs_run = epoch
            ep_t0 = time.time()
            model.train()
            ep_loss_sum = 0.0
            ep_batches = 0
            for batch in ds_tr.iter_batches(
                batch_size=bs, shuffle=True, generator=dl_gen, include_e_ref=False, reuse_buffer=True
            ):
                optimizer.zero_grad()
                logits, regs = _forward_joint(model, batch, device, ref_pad_device=ref_pad_dev)
                loss, _ = masked_multitask_loss(
                    logits, regs, batch["y_bin"].to(device), batch["y_fc"].to(device),
                    batch["label_mask"].to(device), reg_weight=reg_w,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
                optimizer.step()
                ep_loss_sum += float(loss.detach().item())
                ep_batches += 1

            train_ep_s = time.time() - ep_t0
            val_t0 = time.time()
            _, val_probs, _ = predict_joint_loader(
                model, ds_va, device, batch_size=max(bs, 64), ref_pad_device=ref_pad_dev
            )
            val_auc, _ = compute_macro_auc_from_arrays(ds_va.y_bin, val_probs, ds_va.label_mask)
            val_ep_s = time.time() - val_t0

            lr_before = float(optimizer.param_groups[0]["lr"])
            scheduler.step(val_auc)
            lr_after = float(optimizer.param_groups[0]["lr"])

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1

            if epoch_callback is not None:
                epoch_callback({
                    "model": model_key,
                    "epoch": int(epoch),
                    "train_loss": round(ep_loss_sum / max(ep_batches, 1), 6),
                    "val_macro_auc": round(float(val_auc), 6),
                    "best_val_macro_auc": round(float(best_val_auc), 6),
                    "lr": lr_before,
                    "lr_next": lr_after,
                    "patience_wait": int(wait),
                    "train_s": round(train_ep_s, 4),
                    "val_s": round(val_ep_s, 4),
                })

            if wait >= patience:
                break

        if best_state is None:
            raise RuntimeError("No checkpoint state saved")

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        ckpt_sha = ""
        if checkpoint_path is not None:
            ckpt_sha = atomic_save_checkpoint(
                {
                    "model_key": model_key,
                    "track": track,
                    "seed": int(seed),
                    "outer_fold": int(fold_id),
                    "drug": "ALL_18_JOINT",
                    "best_epoch": int(best_epoch),
                    "best_val_macro_auc": float(best_val_auc),
                    "config_sha256": config_sha256,
                    "split_sha256": split_sha256,
                    "state_dict": best_state,
                },
                checkpoint_path,
            )

        te_logits, te_probs, te_regs = predict_joint_loader(
            model, ds_te, device, batch_size=max(bs, 64), ref_pad_device=ref_pad_dev
        )
        outer_test_auc, _ = compute_macro_auc_from_arrays(ds_te.y_bin, te_probs, ds_te.label_mask)
        oof_fold_df = predictions_matrix_to_oof_rows(
            df_test, te_logits, te_probs, te_regs, model_key, track, seed
        )

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if device.type == "cuda"
            else 0.0
        )
        meta = {
            "model": model_key,
            "track": track,
            "seed": int(seed),
            "outer_fold": int(fold_id),
            "drug": "ALL_18_JOINT",
            "n_train": int(len(df_train)),
            "n_val": int(len(df_val)),
            "n_test": int(len(df_test)),
            "actual_val_fraction": round(float(len(df_val)) / float(len(df_train) + len(df_val)), 6),
            "best_epoch": int(best_epoch),
            "epochs_run": int(epochs_run),
            "best_val_macro_auc": round(float(best_val_auc), 6),
            "outer_test_macro_auc": round(float(outer_test_auc), 6),
            "config_sha256": config_sha256,
            "split_sha256": split_sha256,
            "checkpoint_sha256": ckpt_sha,
            "peak_vram_mb": round(peak_vram_mb, 2),
            "duration_s": round(time.time() - t0, 2),
        }
        return oof_fold_df, meta
    finally:
        if prev_threads > 8:
            torch.set_num_threads(prev_threads)


def _checkpoint_is_resumable(
    ckpt_path: Path,
    fold_oof_path: Path,
    config_sha256: str,
    expected_rows: int,
    split_sha256: Optional[str] = None,
    expected_model: Optional[str] = None,
    expected_track: Optional[str] = None,
    expected_seed: Optional[int] = None,
    expected_fold: Optional[int] = None,
    expected_drug: Optional[str] = None,
    expected_keys: Optional[pd.DataFrame] = None,
) -> bool:
    if not ckpt_path.exists() or not fold_oof_path.exists():
        return False
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt.get("config_sha256") != config_sha256:
            return False
        if split_sha256 is not None and ckpt.get("split_sha256") != split_sha256:
            return False
        if expected_model is not None and ckpt.get("model_key") != expected_model:
            return False
        if expected_track is not None and ckpt.get("track") != expected_track:
            return False
        if expected_seed is not None and int(ckpt.get("seed", -999999)) != int(expected_seed):
            return False
        if expected_fold is not None and int(ckpt.get("outer_fold", -999999)) != int(expected_fold):
            return False
        if expected_drug is not None and ckpt.get("drug") != expected_drug:
            return False
        if not isinstance(ckpt.get("state_dict"), dict) or len(ckpt["state_dict"]) == 0:
            return False
        for t in ckpt["state_dict"].values():
            if not torch.is_tensor(t) or (t.is_floating_point() and not torch.isfinite(t).all()):
                return False

        df = pd.read_csv(fold_oof_path)
        if list(df.columns) != OOF_COLUMNS or len(df) != expected_rows:
            return False
        if expected_keys is not None:
            key_cols = ["uid", "drug", "sample_idx"]
            cur_k = df[key_cols].sort_values(["drug", "sample_idx"]).reset_index(drop=True)
            exp_k = expected_keys[key_cols].sort_values(["drug", "sample_idx"]).reset_index(drop=True)
            if not cur_k.equals(exp_k):
                return False
        return True
    except Exception:
        return False


def run_joint_outer_cv(
    model_key: str,
    cfg: dict,
    config_sha256: str,
    output_dir: Optional[Path] = None,
    tracks: Sequence[str] = ("track_b", "track_a"),
    seeds: Sequence[int] = (42, 123, 456, 789, 101112),
    device: Optional[torch.device] = None,
    panels: Optional[Dict[str, dict]] = None,
    splits_dir: Optional[Path] = None,
    resume: bool = True,
    force: bool = False,
    log_fn: Callable[[str], None] = print,
    max_epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    strict_track_counts: bool = True,
) -> dict:
    """Execute complete 5-seed outer CV for EXP401_Joint or JointSharedNoDrugControl."""
    out_dir = get_output_dir(output_dir)
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    panels = panels or load_source_panels(cache_in_ram=True)
    ckpt_dir = out_dir / "checkpoints" / model_key
    fold_cache_dir = out_dir / "predictions" / "_fold_cache" / model_key
    pred_dir = out_dir / "predictions"
    history_csv = out_dir / "logs" / f"training_history_{model_key}.csv"

    summary = {"model": model_key, "tracks": {}}
    for track in tracks:
        df_track = load_unified_track_table(track, splits_dir=splits_dir)
        integrity = verify_track_integrity(df_track, track, check_expected_counts=strict_track_counts)
        split_sha = compute_track_provenance_hash(track, splits_dir=splits_dir, df_track=df_track)
        folds = sorted(df_track["fold"].unique().tolist())

        exp_track_keys = predictions_matrix_to_oof_rows(
            df_track,
            np.zeros((len(df_track), len(DRUG_ORDER)), dtype=np.float64),
            np.full((len(df_track), len(DRUG_ORDER)), 0.5, dtype=np.float64),
            None,
            model_key,
            track,
            -1,
        )[["uid", "drug", "sample_idx"]]

        per_seed_oofs = []
        for seed in seeds:
            seed_oof_path = pred_dir / f"oof_{model_key}_{track}_seed{seed}.csv"
            seed_meta_exp = {
                "model": model_key,
                "track": track,
                "seed": int(seed),
                "config_sha256": config_sha256,
                "split_sha256": split_sha,
            }
            cached_seed = validate_resumable_oof(
                seed_oof_path, expected_meta=seed_meta_exp, expected_rows=integrity["total_labels"],
                expected_keys=exp_track_keys, resume=resume, force=force,
            )
            if cached_seed is not None:
                log_fn(f"[Resume Hit] {seed_oof_path.name}")
                per_seed_oofs.append(cached_seed)
                continue

            fold_dfs = []
            for fold_id in folds:
                df_test = df_track[df_track["fold"] == fold_id].reset_index(drop=True)
                df_tv = df_track[df_track["fold"] != fold_id].reset_index(drop=True)
                expected_fold_labels = int(sum(df_test[f"fc_{d}"].notna().sum() for d in DRUG_ORDER))
                exp_fold_keys = predictions_matrix_to_oof_rows(
                    df_test,
                    np.zeros((len(df_test), len(DRUG_ORDER)), dtype=np.float64),
                    np.full((len(df_test), len(DRUG_ORDER)), 0.5, dtype=np.float64),
                    None,
                    model_key,
                    track,
                    seed,
                )[["uid", "drug", "sample_idx"]]

                ckpt_path = ckpt_dir / f"{track}_seed{seed}_fold{fold_id}_best.pt"
                fold_oof_path = fold_cache_dir / f"{track}_seed{seed}_fold{fold_id}.csv"

                if not force and (ckpt_path.exists() or fold_oof_path.exists()):
                    if not resume:
                        raise FileExistsError(f"Artifact exists at {ckpt_path.name} without --force.")
                    if _checkpoint_is_resumable(
                        ckpt_path, fold_oof_path, config_sha256=config_sha256,
                        expected_rows=expected_fold_labels, split_sha256=split_sha,
                        expected_model=model_key, expected_track=track, expected_seed=seed,
                        expected_fold=fold_id, expected_drug="ALL_18_JOINT", expected_keys=exp_fold_keys,
                    ):
                        log_fn(f"[Fold Resume] {model_key} {track} seed={seed} fold={fold_id}")
                        fold_dfs.append(pd.read_csv(fold_oof_path))
                        continue
                    raise RuntimeError(f"Incompatible fold resume artifact for {model_key} {track} s={seed} f={fold_id}")

                df_tr, df_va = split_internal_train_val(
                    df_tv, seed=seed, fold_id=fold_id, val_fraction=cfg["splits"]["internal_validation_fraction"]
                )
                split_info = summarize_internal_split(df_tr, df_va)
                assert split_info["internal_sequence_overlap"] == 0

                oof_fold_df, meta = train_joint_single_fold(
                    model_key=model_key, cfg=cfg, config_sha256=config_sha256, panels=panels,
                    df_train=df_tr, df_val=df_va, df_test=df_test, track=track, seed=seed,
                    fold_id=fold_id, device=dev, checkpoint_path=ckpt_path,
                    max_epochs_override=max_epochs_override, patience_override=patience_override,
                    batch_size_override=batch_size_override, split_sha256=split_sha,
                )
                atomic_write_csv(oof_fold_df, fold_oof_path)
                append_history_record(history_csv, meta)
                fold_dfs.append(oof_fold_df)

            seed_oof = (
                pd.concat(fold_dfs, ignore_index=True)
                .sort_values(["drug", "sample_idx"])
                .reset_index(drop=True)
            )
            assert len(seed_oof) == integrity["total_labels"]
            write_oof_with_metadata(seed_oof, seed_oof_path, seed_meta_exp)
            per_seed_oofs.append(seed_oof)

        if len(per_seed_oofs) == len(seeds) and len(seeds) > 1:
            ens_path = pred_dir / f"oof_{model_key}_{track}_seed_ensemble.csv"
            ens_meta_exp = {
                "model": f"{model_key} [5-Seed Ensemble]",
                "track": track,
                "seed": -1,
                "seeds": [int(s) for s in seeds],
                "config_sha256": config_sha256,
                "split_sha256": split_sha,
            }
            cached_ens = validate_resumable_oof(
                ens_path, expected_meta=ens_meta_exp, expected_rows=integrity["total_labels"],
                expected_keys=exp_track_keys, resume=resume, force=force,
            )
            if cached_ens is None:
                ens_df = assemble_seed_ensemble(per_seed_oofs, model_key, track)
                write_oof_with_metadata(ens_df, ens_path, ens_meta_exp)

        summary["tracks"][track] = {
            "n_seeds_completed": len(per_seed_oofs),
            "split_sha256": split_sha,
            "integrity": integrity,
        }
    return summary
