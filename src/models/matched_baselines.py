"""
Matched Baselines Runner for EXP-401 Fair Comparison Protocol:
  1. M01_Matched: AdaptiveFusionESM2Matched trained under identical unified
     outer folds, 5 seeds, 85/15 internal early stopping, and train-only frequencies.
  2. M06Max_Matched: StandardScaler + balanced LogisticRegression on pooled_max.npy.
  3. M07_Matched: Binary mutation-matrix XGBClassifier across 5 seeds.
"""

import math
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.special import logit as sp_logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.data.joint_dataset import (
    DRUG_ORDER,
    DRUG_TO_CLASS,
    DRUG_TO_IDX,
    compute_fold_mutation_frequencies,
    compute_rare_weights_for_sequences,
    load_source_panels,
)
from src.utilities.paths import get_embeddings_dir
from src.utilities.trainer_core import (
    OOF_COLUMNS,
    _checkpoint_is_resumable,
    append_history_record,
    assemble_seed_ensemble,
    atomic_save_checkpoint,
    atomic_write_csv,
    compute_track_provenance_hash,
    load_unified_track_table,
    set_deterministic_seed,
    split_internal_train_val,
    validate_resumable_oof,
    verify_track_integrity,
    write_oof_with_metadata,
)

SOURCE_PANEL_BY_CLASS = {"PI": "PI", "NRTI": "NRTI", "NNRTI": "NNRTI"}


def extract_rare_summary_features(
    sequences: Sequence[str],
    rarity_weights: np.ndarray,
    mutation_masks: np.ndarray,
) -> np.ndarray:
    """Compute 16-dim rare-mutation summary vector matching per-drug AdaptiveFusion."""
    features = []
    for i, seq in enumerate(sequences):
        rw = np.asarray(rarity_weights[i], dtype=np.float32)
        mm = mutation_masks[i] > 0.5
        mut_rw = rw[mm] if np.any(mm) else np.array([1.0], dtype=np.float32)
        log_rw = np.log(np.clip(mut_rw, 1.0, 50.0))
        feat = [
            float(np.mean(log_rw)),
            float(np.max(log_rw)),
            float(np.sum(log_rw)),
            float(np.sum(mm)),
            float(len(seq)),
            float(np.sum(log_rw > math.log(5.0))),
            float(np.sum(log_rw > math.log(10.0))),
            float(np.std(log_rw) if len(log_rw) > 1 else 0.0),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        features.append(feat[:16])
    return np.asarray(features, dtype=np.float32)


def build_mutation_matrix(sequences: Sequence[str], reference: str) -> np.ndarray:
    """Binary per-position non-reference substitution matrix for M07_Matched."""
    mat = np.zeros((len(sequences), len(reference)), dtype=np.float32)
    for i, seq in enumerate(sequences):
        for pos, aa in enumerate(seq[: len(reference)]):
            if aa.isalpha() and aa.upper() != reference[pos].upper():
                mat[i, pos] = 1.0
    return mat


class AdaptiveFusionESM2Matched(nn.Module):
    """Per-drug M01_Matched architecture (`1,558,788` trainable parameters)."""

    def __init__(
        self,
        input_dim: int = 1280,
        n_drugs: int = 18,
        drug_dim: int = 32,
        attention_hidden_dim: int = 256,
        summary_dim: int = 16,
        fusion_dim: int = 256,
        dropout: float = 0.15,
        gamma_init: float = 0.5,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.drug_dim = drug_dim
        self.summary_dim = summary_dim
        self.drug_embedding = nn.Embedding(n_drugs, drug_dim)

        self.esm_v = nn.Linear(input_dim, attention_hidden_dim)
        self.esm_v_drug = nn.Linear(drug_dim, attention_hidden_dim)
        self.esm_u = nn.Linear(input_dim, attention_hidden_dim)
        self.esm_u_drug = nn.Linear(drug_dim, attention_hidden_dim)
        self.esm_w = nn.Linear(attention_hidden_dim, 1)

        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

        self.delta_proj = nn.Sequential(
            nn.Linear(input_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.rare_encoder = nn.Sequential(
            nn.Linear(summary_dim, 64),
            nn.ReLU(),
            nn.Linear(64, fusion_dim),
        )
        self.esm_proj = nn.Sequential(
            nn.Linear(input_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(fusion_dim * 3 + drug_dim, 128),
            nn.ReLU(),
            nn.Linear(128, fusion_dim),
            nn.Sigmoid(),
        )
        self.fused_layer = nn.Sequential(
            nn.Linear(fusion_dim + drug_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(fusion_dim, 1)
        self.regressor = nn.Linear(fusion_dim, 1)

    def compute_attention_weights(
        self,
        x: torch.Tensor,
        drug_ids: torch.Tensor,
        rarity_weights: Optional[torch.Tensor] = None,
        mutation_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        e_d = self.drug_embedding(drug_ids).unsqueeze(1)
        v = torch.tanh(self.esm_v(x) + self.esm_v_drug(e_d))
        u = torch.sigmoid(self.esm_u(x) + self.esm_u_drug(e_d))
        scores = self.esm_w(v * u).squeeze(-1)
        if rarity_weights is not None:
            clamped = torch.clamp(rarity_weights, min=1.0, max=50.0)
            log_rarity = torch.log(clamped)
            if mutation_mask is not None:
                log_rarity = log_rarity * mutation_mask.float()
            scores = scores + self.gamma * log_rarity
        return F.softmax(scores, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        delta_x: torch.Tensor,
        drug_ids: torch.Tensor,
        rare_summary: torch.Tensor,
        rarity_weights: Optional[torch.Tensor] = None,
        mutation_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = self.compute_attention_weights(
            x, drug_ids, rarity_weights=rarity_weights, mutation_mask=mutation_mask
        )
        pooled_esm = torch.bmm(attn.unsqueeze(1), x).squeeze(1)
        pooled_delta = torch.bmm(attn.unsqueeze(1), delta_x).squeeze(1)

        h_esm = self.esm_proj(pooled_esm)
        h_delta = self.delta_proj(pooled_delta)
        h_rare = self.rare_encoder(rare_summary)
        e_d = self.drug_embedding(drug_ids)

        g = self.gate_net(torch.cat([h_esm, h_delta, h_rare, e_d], dim=-1))
        h_fused = g * h_esm + (1.0 - g) * h_delta + 0.2 * h_rare
        out = self.fused_layer(torch.cat([h_fused, e_d], dim=-1))
        return self.classifier(out), self.regressor(out), attn


def _rows_to_oof_df(
    df_sub: pd.DataFrame,
    drug: str,
    logits: np.ndarray,
    probs: np.ndarray,
    pred_log_fc: Optional[np.ndarray],
    model_name: str,
    track: str,
    seed: int,
) -> pd.DataFrame:
    fc_vals = df_sub[f"fc_{drug}"].to_numpy(dtype=np.float64)
    if not np.isfinite(logits).all() or not np.isfinite(probs).all():
        raise ValueError(f"Non-finite prediction for {model_name} {drug} {track} s={seed}")
    return pd.DataFrame({
        "uid": df_sub["uid"].values,
        "gene_class": df_sub["gene_class"].values,
        "protein": df_sub["protein"].values,
        "drug": drug,
        "sample_idx": df_sub["sample_idx"].astype(int).values,
        "seq_id": df_sub["seq_id"].astype(str).values,
        "canonical_isolate_id": df_sub["canonical_isolate_id"].astype(str).values,
        "sequence_hash_md5": df_sub["sequence_hash_md5"].astype(str).values,
        "fold": df_sub["fold"].astype(int).values,
        "label": (fc_vals >= 3.0).astype(int),
        "fc_true": fc_vals,
        "logit": logits.astype(np.float64),
        "prob": probs.astype(np.float64),
        "pred_log10_fc": pred_log_fc.astype(np.float64) if pred_log_fc is not None else np.nan,
        "model": model_name,
        "track": track,
        "seed": int(seed),
    }, columns=OOF_COLUMNS)


def train_m01_single_drug_fold(
    drug: str,
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_te: pd.DataFrame,
    panels: Dict[str, dict],
    cfg: dict,
    config_sha256: str,
    track: str,
    seed: int,
    fold_id: int,
    device: torch.device,
    checkpoint_path: Optional[Path] = None,
    max_epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    model_key: str = "M01_Matched",
    use_mse_loss: bool = False,
    small_batch_below_800: Optional[int] = None,
    split_sha256: str = "",
) -> Tuple[pd.DataFrame, dict]:
    """Train matched M01 on one (drug, fold) using group-disjoint ~85/15 early stopping."""
    assert set(df_tr["uid"]).isdisjoint(set(df_va["uid"]))
    assert set(df_tr["uid"]).isdisjoint(set(df_te["uid"]))
    assert set(df_va["uid"]).isdisjoint(set(df_te["uid"]))
    assert set(df_tr["sequence_hash_md5"].astype(str)).isdisjoint(
        set(df_va["sequence_hash_md5"].astype(str))
    )

    t0 = time.time()
    set_deterministic_seed(int(seed) + int(fold_id) * 100)
    panel = panels[SOURCE_PANEL_BY_CLASS[DRUG_TO_CLASS[drug]]]
    ref_seq = panel["ref_sequence"]
    ref_emb_t = torch.from_numpy(np.asarray(panel["ref_embedding"], dtype=np.float32)).to(device)
    drug_idx = DRUG_TO_IDX[drug]

    def _prep_subset(sub_df: pd.DataFrame, train_freqs: np.ndarray):
        idxs = sub_df["sample_idx"].astype(int).to_numpy()
        seqs = [panel["sequences"][i] for i in idxs]
        emb = np.asarray(panel["embeddings"][idxs], dtype=np.float32)
        mm, rw = compute_rare_weights_for_sequences(seqs, ref_seq, train_freqs)
        rs = extract_rare_summary_features(seqs, rw, mm)
        fc = sub_df[f"fc_{drug}"].to_numpy(dtype=np.float64)
        y_b = (fc >= 3.0).astype(np.float32)
        y_c = np.log10(np.clip(fc, 0.01, None)).astype(np.float32)
        return emb, mm, rw, rs, y_b, y_c

    tr_seqs = [panel["sequences"][int(i)] for i in df_tr["sample_idx"].astype(int)]
    train_freqs = compute_fold_mutation_frequencies(tr_seqs, ref_seq)

    x_tr, mm_tr, rw_tr, rs_tr, y_tr, yc_tr = _prep_subset(df_tr, train_freqs)
    x_va, mm_va, rw_va, rs_va, y_va, _ = _prep_subset(df_va, train_freqs)
    x_te, mm_te, rw_te, rs_te, _, _ = _prep_subset(df_te, train_freqs)

    model = AdaptiveFusionESM2Matched(
        input_dim=1280, n_drugs=18, drug_dim=32, attention_hidden_dim=256,
        summary_dim=16, fusion_dim=256, dropout=0.15, gamma_init=0.5,
    ).to(device)

    t_cfg = cfg["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=float(t_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5)
    crit_bce = nn.BCEWithLogitsLoss()
    crit_reg = nn.MSELoss() if use_mse_loss else nn.SmoothL1Loss()

    bs = (
        int(small_batch_below_800)
        if (small_batch_below_800 is not None and len(df_tr) < 800)
        else int(t_cfg["batch_size"])
    )
    max_epochs = int(max_epochs_override if max_epochs_override is not None else t_cfg["max_epochs"])
    patience = int(patience_override if patience_override is not None else t_cfg["early_stopping_patience"])
    clip_norm = float(t_cfg["grad_clip_max_norm"])

    xt_t, mm_t, rw_t, rs_t = torch.from_numpy(x_tr), torch.from_numpy(mm_tr), torch.from_numpy(rw_tr), torch.from_numpy(rs_tr)
    yb_t, yc_t = torch.from_numpy(y_tr), torch.from_numpy(yc_tr)

    def _predict_np(x_arr, mm_arr, rw_arr, rs_arr):
        model.eval()
        logits_l, probs_l, regs_l = [], [], []
        with torch.no_grad():
            for i in range(0, len(x_arr), 64):
                bx = torch.from_numpy(x_arr[i : i + 64]).to(device)
                bdx = bx - ref_emb_t.unsqueeze(0)
                bdid = torch.full((len(bx),), drug_idx, dtype=torch.long, device=device)
                lg, rg, _ = model(
                    bx, bdx, bdid, torch.from_numpy(rs_arr[i : i + 64]).to(device),
                    rarity_weights=torch.from_numpy(rw_arr[i : i + 64]).to(device),
                    mutation_mask=torch.from_numpy(mm_arr[i : i + 64]).to(device),
                )
                logits_l.append(lg.cpu().numpy().ravel())
                probs_l.append(torch.sigmoid(lg).cpu().numpy().ravel())
                regs_l.append(rg.cpu().numpy().ravel())
        return np.concatenate(logits_l), np.concatenate(probs_l), np.concatenate(regs_l)

    best_val_auc, best_epoch, best_state, wait, epochs_run = -1.0, 0, None, 0, 0
    dl_gen = torch.Generator().manual_seed(int(seed) + int(fold_id) * 100)

    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        perm = torch.randperm(len(df_tr), generator=dl_gen)
        for i in range(0, len(df_tr), bs):
            b = perm[i : i + bs]
            bx = xt_t[b].to(device)
            bdx = bx - ref_emb_t.unsqueeze(0)
            bdid = torch.full((len(b),), drug_idx, dtype=torch.long, device=device)
            lg, rg, _ = model(
                bx, bdx, bdid, rs_t[b].to(device),
                rarity_weights=rw_t[b].to(device), mutation_mask=mm_t[b].to(device),
            )
            loss = crit_bce(lg, yb_t[b].to(device).unsqueeze(1)) + 0.5 * crit_reg(rg, yc_t[b].to(device).unsqueeze(1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()

        _, val_probs, _ = _predict_np(x_va, mm_va, rw_va, rs_va)
        val_auc = float(roc_auc_score(y_va, val_probs)) if len(np.unique(y_va)) > 1 else 0.5
        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ckpt_sha = ""
    if checkpoint_path is not None:
        ckpt_sha = atomic_save_checkpoint(
            {
                "model_key": model_key, "track": track, "seed": int(seed), "outer_fold": int(fold_id),
                "drug": drug, "best_epoch": int(best_epoch), "best_val_auc": float(best_val_auc),
                "config_sha256": config_sha256, "split_sha256": split_sha256, "state_dict": best_state,
            },
            checkpoint_path,
        )

    te_logits, te_probs, te_regs = _predict_np(x_te, mm_te, rw_te, rs_te)
    oof_df = _rows_to_oof_df(df_te, drug, te_logits, te_probs, te_regs, model_key, track, seed)
    te_auc = float(roc_auc_score(oof_df["label"], oof_df["prob"])) if oof_df["label"].nunique() > 1 else 0.5
    meta = {
        "model": model_key, "track": track, "seed": int(seed), "outer_fold": int(fold_id), "drug": drug,
        "n_train": int(len(df_tr)), "n_val": int(len(df_va)), "n_test": int(len(df_te)), "batch_size": int(bs),
        "reg_loss": "MSELoss" if use_mse_loss else "SmoothL1Loss", "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run), "best_val_auc": round(best_val_auc, 6),
        "outer_test_auc": round(te_auc, 6), "config_sha256": config_sha256, "split_sha256": split_sha256,
        "checkpoint_sha256": ckpt_sha, "duration_s": round(time.time() - t0, 2),
    }
    return oof_df, meta


def _expected_track_keys_for_df(df_track: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df_track.itertuples(index=False):
        for d in DRUG_ORDER:
            if np.isfinite(getattr(r, f"fc_{d}")):
                rows.append({"uid": r.uid, "drug": d, "sample_idx": int(r.sample_idx)})
    return pd.DataFrame(rows)


def run_m06_max_matched(
    cfg: dict,
    output_dir: Path,
    tracks: Sequence[str],
    splits_dir: Optional[Path] = None,
    seed: int = 42,
    log_fn: Callable[[str], None] = print,
    config_sha256: str = "",
    resume: bool = True,
    force: bool = False,
    strict_track_counts: bool = True,
    max_embs: Optional[Dict[str, np.ndarray]] = None,
    embeddings_dir: Optional[Path] = None,
) -> dict:
    """Run deterministic matched M06Max_Matched on unified outer splits using `{panel}_pooled_max.npy`."""
    edir = get_embeddings_dir(embeddings_dir)
    if max_embs is None:
        max_embs = {g: np.load(edir / f"{g}_pooled_max.npy", mmap_mode="r") for g in ["PI", "NRTI", "NNRTI"]}
    pred_dir = output_dir / "predictions"
    summary = {}
    for track in tracks:
        df_track = load_unified_track_table(track, splits_dir=splits_dir)
        integrity = verify_track_integrity(df_track, track, check_expected_counts=strict_track_counts)
        split_sha = compute_track_provenance_hash(track, splits_dir=splits_dir, df_track=df_track)
        folds = sorted(df_track["fold"].unique().tolist())
        exp_keys = _expected_track_keys_for_df(df_track)

        out_path = pred_dir / f"oof_M06Max_Matched_{track}_seed{seed}.csv"
        meta_exp = {"model": "M06Max_Matched", "track": track, "seed": int(seed), "config_sha256": config_sha256, "split_sha256": split_sha}
        cached = validate_resumable_oof(
            out_path, expected_meta=meta_exp, expected_rows=integrity["total_labels"],
            expected_keys=exp_keys, resume=resume, force=force,
        )
        if cached is not None:
            summary[track] = {"rows": len(cached), "split_sha256": split_sha}
            continue

        drug_dfs = []
        for drug in DRUG_ORDER:
            emb_g = max_embs[SOURCE_PANEL_BY_CLASS[DRUG_TO_CLASS[drug]]]
            sub = df_track[df_track[f"fc_{drug}"].notna()].reset_index(drop=True)
            fold_dfs = []
            for fold_id in folds:
                df_tr = sub[sub["fold"] != fold_id].reset_index(drop=True)
                df_te = sub[sub["fold"] == fold_id].reset_index(drop=True)
                y_tr = (df_tr[f"fc_{drug}"].to_numpy(dtype=np.float64) >= 3.0).astype(int)
                x_tr = np.asarray(emb_g[df_tr["sample_idx"].astype(int).to_numpy()], dtype=np.float32)
                x_te = np.asarray(emb_g[df_te["sample_idx"].astype(int).to_numpy()], dtype=np.float32)

                scaler = StandardScaler()
                x_tr_s = scaler.fit_transform(x_tr)
                x_te_s = scaler.transform(x_te)
                clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=42)
                clf.fit(x_tr_s, y_tr)
                probs = np.clip(clf.predict_proba(x_te_s)[:, 1], 1e-7, 1.0 - 1e-7)
                logits = clf.decision_function(x_te_s)
                fold_dfs.append(_rows_to_oof_df(df_te, drug, logits, probs, None, "M06Max_Matched", track, seed))
            drug_dfs.append(pd.concat(fold_dfs, ignore_index=True))
        full_df = pd.concat(drug_dfs, ignore_index=True).sort_values(["drug", "sample_idx"]).reset_index(drop=True)
        write_oof_with_metadata(full_df, out_path, meta_exp)
        log_fn(f"[M06Max_Matched | {track}] Saved {out_path.name} ({len(full_df)} rows)")
        summary[track] = {"rows": len(full_df), "split_sha256": split_sha}
    return summary


def run_m07_xgb_matched(
    cfg: dict,
    output_dir: Path,
    tracks: Sequence[str],
    seeds: Sequence[int],
    panels: Optional[Dict[str, dict]] = None,
    splits_dir: Optional[Path] = None,
    log_fn: Callable[[str], None] = print,
    config_sha256: str = "",
    resume: bool = True,
    force: bool = False,
    strict_track_counts: bool = True,
) -> dict:
    """Run matched 5-seed M07_Matched binary mutation XGBoost baseline."""
    panels = panels or load_source_panels(cache_in_ram=False)
    pred_dir = output_dir / "predictions"
    mut_mats = {
        g: build_mutation_matrix(panels[g]["sequences"], panels[g]["ref_sequence"])
        for g in ["PI", "NRTI", "NNRTI"]
    }
    summary = {}
    for track in tracks:
        df_track = load_unified_track_table(track, splits_dir=splits_dir)
        integrity = verify_track_integrity(df_track, track, check_expected_counts=strict_track_counts)
        split_sha = compute_track_provenance_hash(track, splits_dir=splits_dir, df_track=df_track)
        folds = sorted(df_track["fold"].unique().tolist())
        exp_keys = _expected_track_keys_for_df(df_track)
        per_seed_oofs = []
        for seed in seeds:
            out_path = pred_dir / f"oof_M07_Matched_{track}_seed{seed}.csv"
            seed_meta_exp = {"model": "M07_Matched", "track": track, "seed": int(seed), "config_sha256": config_sha256, "split_sha256": split_sha}
            cached = validate_resumable_oof(
                out_path, expected_meta=seed_meta_exp, expected_rows=integrity["total_labels"],
                expected_keys=exp_keys, resume=resume, force=force,
            )
            if cached is not None:
                per_seed_oofs.append(cached)
                continue

            drug_dfs = []
            for drug in DRUG_ORDER:
                m_mat = mut_mats[SOURCE_PANEL_BY_CLASS[DRUG_TO_CLASS[drug]]]
                sub = df_track[df_track[f"fc_{drug}"].notna()].reset_index(drop=True)
                fold_dfs = []
                for fold_id in folds:
                    df_tr = sub[sub["fold"] != fold_id].reset_index(drop=True)
                    df_te = sub[sub["fold"] == fold_id].reset_index(drop=True)
                    y_tr = (df_tr[f"fc_{drug}"].to_numpy(dtype=np.float64) >= 3.0).astype(int)
                    n_pos = int(y_tr.sum())
                    spw = float(len(y_tr) - n_pos) / float(n_pos) if n_pos > 0 else 1.0
                    clf = xgb.XGBClassifier(
                        n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, scale_pos_weight=spw, random_state=int(seed), n_jobs=4, eval_metric="logloss",
                    )
                    clf.fit(m_mat[df_tr["sample_idx"].astype(int).to_numpy()], y_tr)
                    probs = np.clip(clf.predict_proba(m_mat[df_te["sample_idx"].astype(int).to_numpy()])[:, 1], 1e-7, 1.0 - 1e-7)
                    fold_dfs.append(_rows_to_oof_df(df_te, drug, sp_logit(probs), probs, None, "M07_Matched", track, seed))
                drug_dfs.append(pd.concat(fold_dfs, ignore_index=True))
            seed_df = pd.concat(drug_dfs, ignore_index=True).sort_values(["drug", "sample_idx"]).reset_index(drop=True)
            write_oof_with_metadata(seed_df, out_path, seed_meta_exp)
            per_seed_oofs.append(seed_df)

        if len(per_seed_oofs) == len(seeds) and len(seeds) > 1:
            ens_path = pred_dir / f"oof_M07_Matched_{track}_seed_ensemble.csv"
            ens_meta_exp = {
                "model": "M07_Matched [5-Seed Ensemble]", "track": track, "seed": -1,
                "seeds": [int(s) for s in seeds], "config_sha256": config_sha256, "split_sha256": split_sha,
            }
            if validate_resumable_oof(ens_path, expected_meta=ens_meta_exp, expected_rows=integrity["total_labels"], expected_keys=exp_keys, resume=resume, force=force) is None:
                write_oof_with_metadata(assemble_seed_ensemble(per_seed_oofs, "M07_Matched", track), ens_path, ens_meta_exp)
        summary[track] = {"n_seeds": len(per_seed_oofs), "split_sha256": split_sha}
    return summary


def run_m01_matched_outer_cv(
    cfg: dict,
    config_sha256: str,
    output_dir: Path,
    tracks: Sequence[str],
    seeds: Sequence[int],
    device: torch.device,
    panels: Optional[Dict[str, dict]] = None,
    splits_dir: Optional[Path] = None,
    resume: bool = True,
    force: bool = False,
    log_fn: Callable[[str], None] = print,
    model_key: str = "M01_Matched",
    use_mse_loss: bool = False,
    small_batch_below_800: Optional[int] = None,
    strict_track_counts: bool = True,
    max_epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
) -> dict:
    """Run 5-seed matched M01_Matched outer CV cleanly with 85/15 group-disjoint validation."""
    panels = panels or load_source_panels(cache_in_ram=True)
    pred_dir = output_dir / "predictions"
    ckpt_dir = output_dir / "checkpoints" / model_key
    fold_cache_dir = output_dir / "predictions" / "_fold_cache" / model_key
    history_csv = output_dir / "logs" / f"training_history_{model_key}.csv"

    summary = {}
    for track in tracks:
        df_track = load_unified_track_table(track, splits_dir=splits_dir)
        integrity = verify_track_integrity(df_track, track, check_expected_counts=strict_track_counts)
        split_sha = compute_track_provenance_hash(track, splits_dir=splits_dir, df_track=df_track)
        folds = sorted(df_track["fold"].unique().tolist())
        exp_keys = _expected_track_keys_for_df(df_track)
        per_seed_oofs = []

        for seed in seeds:
            seed_oof_path = pred_dir / f"oof_{model_key}_{track}_seed{seed}.csv"
            seed_meta_exp = {"model": model_key, "track": track, "seed": int(seed), "config_sha256": config_sha256, "split_sha256": split_sha}
            cached_seed = validate_resumable_oof(
                seed_oof_path, expected_meta=seed_meta_exp, expected_rows=integrity["total_labels"],
                expected_keys=exp_keys, resume=resume, force=force,
            )
            if cached_seed is not None:
                per_seed_oofs.append(cached_seed)
                continue

            drug_dfs = []
            for drug in DRUG_ORDER:
                sub = df_track[df_track[f"fc_{drug}"].notna()].reset_index(drop=True)
                fold_dfs = []
                for fold_id in folds:
                    df_te = sub[sub["fold"] == fold_id].reset_index(drop=True)
                    df_tv = sub[sub["fold"] != fold_id].reset_index(drop=True)
                    exp_fold_keys = df_te[["uid", "sample_idx"]].assign(drug=drug)[["uid", "drug", "sample_idx"]]
                    ckpt_p = ckpt_dir / f"{track}_seed{seed}_{drug}_fold{fold_id}_best.pt"
                    fold_oof_p = fold_cache_dir / f"{track}_seed{seed}_{drug}_fold{fold_id}.csv"
                    if not force and (ckpt_p.exists() or fold_oof_p.exists()) and _checkpoint_is_resumable(
                        ckpt_p, fold_oof_p, config_sha256=config_sha256, expected_rows=len(df_te),
                        split_sha256=split_sha, expected_model=model_key, expected_track=track,
                        expected_seed=seed, expected_fold=fold_id, expected_drug=drug, expected_keys=exp_fold_keys,
                    ):
                        fold_dfs.append(pd.read_csv(fold_oof_p))
                        continue

                    df_tr, df_va = split_internal_train_val(
                        df_tv, seed=seed, fold_id=fold_id,
                        val_fraction=cfg["splits"]["internal_validation_fraction"], drug=drug,
                    )
                    f_df, meta = train_m01_single_drug_fold(
                        drug=drug, df_tr=df_tr, df_va=df_va, df_te=df_te, panels=panels,
                        cfg=cfg, config_sha256=config_sha256, track=track, seed=seed,
                        fold_id=fold_id, device=device, checkpoint_path=ckpt_p,
                        max_epochs_override=max_epochs_override, patience_override=patience_override,
                        model_key=model_key, use_mse_loss=use_mse_loss,
                        small_batch_below_800=small_batch_below_800, split_sha256=split_sha,
                    )
                    atomic_write_csv(f_df, fold_oof_p)
                    append_history_record(history_csv, meta)
                    fold_dfs.append(f_df)
                drug_dfs.append(pd.concat(fold_dfs, ignore_index=True))

            seed_df = pd.concat(drug_dfs, ignore_index=True).sort_values(["drug", "sample_idx"]).reset_index(drop=True)
            write_oof_with_metadata(seed_df, seed_oof_path, seed_meta_exp)
            per_seed_oofs.append(seed_df)

        if len(per_seed_oofs) == len(seeds) and len(seeds) > 1:
            ens_path = pred_dir / f"oof_{model_key}_{track}_seed_ensemble.csv"
            ens_meta_exp = {
                "model": f"{model_key} [5-Seed Ensemble]", "track": track, "seed": -1,
                "seeds": [int(s) for s in seeds], "config_sha256": config_sha256, "split_sha256": split_sha,
            }
            if validate_resumable_oof(ens_path, expected_meta=ens_meta_exp, expected_rows=integrity["total_labels"], expected_keys=exp_keys, resume=resume, force=force) is None:
                write_oof_with_metadata(assemble_seed_ensemble(per_seed_oofs, model_key, track), ens_path, ens_meta_exp)
        summary[track] = {"n_seeds": len(per_seed_oofs), "split_sha256": split_sha}
    return summary
