#!/usr/bin/env python3
"""
Portable Rare-Mutation-Specific Track B Performance Evaluation for EXP-402 vs. EXP-401.

Tier-2 script requiring local unified splits (`data/splits/`), processed panels
(`data/processed/`), and aligned out-of-fold (OOF) predictions for EXP-401 and
EXP-402. Supports `--smoke-test` on synthetic leak-free fixtures without external data.
"""

import argparse
import concurrent.futures
import json
import logging
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
from Bio import SeqIO
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.joint_dataset import (
    AA_TO_IDX,
    DRUG_ORDER,
    DRUG_TO_CLASS,
    HIV_PROTEASE_REFERENCE,
    HIV_RT_REFERENCE,
    compute_fold_mutation_frequencies,
)
from src.interpretability.drm_annotations import PI_DRM_ALL, RT_DRM_ALL
from src.utilities.paths import get_processed_dir, get_splits_dir
from src.utilities.trainer_core import load_unified_track_table, sha256_file

SEEDS = [42, 123, 456, 789, 101112]
N_BOOT = 5000
BOOT_SEED = 20261208


def load_panel_sequences(processed_dir: Optional[Path] = None) -> Dict[str, dict]:
    """Load processed phenotypes and FASTA sequences without requiring `.npy` embeddings."""
    pdir = get_processed_dir(processed_dir)
    panels: Dict[str, dict] = {}
    for source_panel in ("PI", "NRTI", "NNRTI"):
        pheno = pd.read_csv(pdir / f"{source_panel}_phenotypes.csv")
        records = list(SeqIO.parse(pdir / f"{source_panel}_sequences.fasta", "fasta"))
        seqs = [str(r.seq).strip().upper() for r in records]
        assert len(pheno) == len(seqs), f"Row mismatch in {source_panel}: {len(pheno)} vs {len(seqs)}"
        panels[source_panel] = {
            "phenotypes": pheno,
            "sequences": seqs,
            "fasta_ids": [str(r.id) for r in records],
            "ref_sequence": HIV_PROTEASE_REFERENCE if source_panel == "PI" else HIV_RT_REFERENCE,
        }
    return panels


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        prev = max(prev, val)
        adj[idx] = prev
    return [round(float(x), 6) for x in adj]


def build_training_only_rarity_table(
    df_track: pd.DataFrame,
    panels: Dict[str, dict],
    logger: logging.Logger,
) -> pd.DataFrame:
    """Compute per-sample mutation rarity strictly from outer-fold training partitions."""
    records = []
    for fold_id in sorted(df_track["fold"].unique().tolist()):
        tr = df_track[df_track["fold"] != fold_id]
        te = df_track[df_track["fold"] == fold_id]
        assert set(tr["sequence_hash_md5"]).isdisjoint(set(te["sequence_hash_md5"]))
        assert set(tr["uid"]).isdisjoint(set(te["uid"]))

        pi_seqs_tr = [
            panels["PI"]["sequences"][int(r["sample_idx"])]
            for _, r in tr[tr["gene_class"] == "PI"].iterrows()
        ]
        rt_seqs_tr = [
            panels[str(r["gene_class"])]["sequences"][int(r["sample_idx"])]
            for _, r in tr[tr["gene_class"].isin(["NRTI", "NNRTI"])].iterrows()
        ]
        pi_freq = compute_fold_mutation_frequencies(pi_seqs_tr, HIV_PROTEASE_REFERENCE)
        rt_freq = compute_fold_mutation_frequencies(rt_seqs_tr, HIV_RT_REFERENCE)

        for _, r in te.iterrows():
            gc = str(r["gene_class"])
            seq = panels[gc]["sequences"][int(r["sample_idx"])]
            ref = HIV_PROTEASE_REFERENCE if gc == "PI" else HIV_RT_REFERENCE
            freq_mat = pi_freq if gc == "PI" else rt_freq
            drm_set = PI_DRM_ALL if gc == "PI" else RT_DRM_ALL

            all_freqs: List[float] = []
            drm_freqs: List[float] = []
            has_m184v = bool(gc in ("NRTI", "NNRTI") and seq[183] == "V")
            has_k103n = bool(gc in ("NRTI", "NNRTI") and seq[102] == "N")

            for pos0, (aa, ref_aa) in enumerate(zip(seq, ref)):
                if aa != ref_aa:
                    f_val = float(freq_mat[pos0, AA_TO_IDX[aa]])
                    all_freqs.append(f_val)
                    if (pos0 + 1) in drm_set:
                        drm_freqs.append(f_val)

            min_all = min(all_freqs) if all_freqs else np.nan
            min_drm = min(drm_freqs) if drm_freqs else np.nan
            if not all_freqs or min_all >= 0.05:
                band_all = "wild_type_or_ge_5pct"
            elif min_all == 0.0:
                band_all = "unseen_0pct"
            elif min_all < 0.01:
                band_all = "rare_0_to_1pct"
            else:
                band_all = "low_1_to_5pct"

            records.append({
                "uid": str(r["uid"]),
                "gene_class": gc,
                "fold": int(fold_id),
                "sequence_hash_md5": str(r["sequence_hash_md5"]),
                "canonical_isolate_id": str(r["canonical_isolate_id"]),
                "n_mut": len(all_freqs),
                "n_drm_mut": len(drm_freqs),
                "min_all_freq": min_all,
                "min_drm_freq": min_drm,
                "n_mut_lt_1pct": sum(1 for x in all_freqs if x < 0.01),
                "n_mut_lt_5pct": sum(1 for x in all_freqs if x < 0.05),
                "n_drm_lt_1pct": sum(1 for x in drm_freqs if x < 0.01),
                "n_drm_lt_5pct": sum(1 for x in drm_freqs if x < 0.05),
                "has_any_mut_unseen": bool(all_freqs and min_all == 0.0),
                "has_any_mut_lt_1pct": bool(all_freqs and min_all < 0.01),
                "has_any_mut_lt_5pct": bool(all_freqs and min_all < 0.05),
                "has_drm_mut_lt_1pct": bool(drm_freqs and min_drm < 0.01),
                "has_drm_mut_lt_5pct": bool(drm_freqs and min_drm < 0.05),
                "has_drm_mut_ge_1pct_only": bool(drm_freqs and min_drm >= 0.01),
                "has_drm_mut_ge_5pct_only": bool(drm_freqs and min_drm >= 0.05),
                "is_wt_at_drms": bool(not drm_freqs),
                "has_m184v": has_m184v,
                "has_k103n": has_k103n,
                "all_mut_band": band_all,
            })

    rdf = pd.DataFrame(records)
    assert len(rdf) == len(df_track)
    assert rdf["uid"].nunique() == len(df_track)
    logger.info("Built training-only rarity table for %d samples.", len(rdf))
    return rdf


def _precompute_drug_groups(y: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]
    is_new = np.r_[True, p_s[1:] != p_s[:-1]]
    has_ties = not bool(is_new.all())
    gid = np.cumsum(is_new) - 1 if has_ties else np.empty(0, dtype=np.int64)
    n_groups = (int(gid[-1]) + 1) if has_ties else len(y_s)
    return order, gid, y_s, n_groups, has_ties


def _weighted_auc_ap(
    order: np.ndarray, gid: np.ndarray, y_s: np.ndarray, n_groups: int, has_ties: bool, w_orig: np.ndarray
) -> Tuple[float, float]:
    w_s = w_orig[order]
    if has_ties:
        tp_g = np.bincount(gid, weights=w_s * y_s, minlength=n_groups)
        fp_g = np.bincount(gid, weights=w_s * (1 - y_s), minlength=n_groups)
    else:
        tp_g = w_s * y_s
        fp_g = w_s * (1 - y_s)
    pos_w, neg_w = tp_g.sum(), fp_g.sum()
    if pos_w == 0 or neg_w == 0:
        return np.nan, np.nan
    cum_tp = np.cumsum(tp_g)
    cum_fp = np.cumsum(fp_g)
    auc = 1.0 - float(np.sum(tp_g * ((cum_fp - fp_g) + 0.5 * fp_g)) / (pos_w * neg_w))
    tot_g = cum_tp + cum_fp
    valid = tp_g > 0
    ap = float(np.sum((cum_tp[valid] / tot_g[valid]) * tp_g[valid]) / pos_w)
    return auc, ap


def paired_cluster_bootstrap_stratum(
    base_df: pd.DataFrame,
    probs_402_list: List[np.ndarray],
    probs_401_list: List[np.ndarray],
    mask: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    single_drug: str = "",
) -> dict:
    """Paired cluster bootstrap grouped by `sequence_hash_md5` preserving cross-drug clusters."""
    sub_idx = np.flatnonzero(mask)
    sub_df = base_df.iloc[sub_idx].reset_index(drop=True)
    clusters = sub_df["sequence_hash_md5"].astype(str).to_numpy()
    _, inv = np.unique(clusters, return_inverse=True)
    n_clusters = int(inv.max()) + 1

    drugs = [single_drug] if single_drug else list(DRUG_ORDER)
    y_vec = sub_df["label"].to_numpy(dtype=np.int64)
    d_vec = sub_df["drug"].to_numpy()
    p402_sub = [p[sub_idx] for p in probs_402_list]
    p401_sub = [p[sub_idx] for p in probs_401_list]

    pre_drugs = []
    for d in drugs:
        dm = np.flatnonzero(d_vec == d)
        if len(dm) < 2:
            continue
        yd = y_vec[dm]
        if yd.min() == yd.max():
            continue
        pre_drugs.append((inv[dm], [_precompute_drug_groups(yd, p[dm]) for p in p402_sub], [_precompute_drug_groups(yd, p[dm]) for p in p401_sub]))

    def _eval_w(w_c: np.ndarray) -> Tuple[float, float, float, float]:
        aucs_402, aucs_401, aps_402, aps_401 = [], [], [], []
        for inv_d, g402, g401 in pre_drugs:
            w_d = w_c[inv_d]
            sa2, sa1, sp2, sp1 = [], [], [], []
            ok = True
            for grp2, grp1 in zip(g402, g401):
                a2, ap2 = _weighted_auc_ap(*grp2, w_d)
                a1, ap1 = _weighted_auc_ap(*grp1, w_d)
                if not np.isfinite(a2) or not np.isfinite(a1):
                    ok = False
                    break
                sa2.append(a2); sa1.append(a1); sp2.append(ap2); sp1.append(ap1)
            if ok:
                aucs_402.append(float(np.mean(sa2)))
                aucs_401.append(float(np.mean(sa1)))
                aps_402.append(float(np.mean(sp2)))
                aps_401.append(float(np.mean(sp1)))
        if not aucs_402:
            return np.nan, np.nan, np.nan, np.nan
        return float(np.mean(aucs_402)), float(np.mean(aucs_401)), float(np.mean(aps_402)), float(np.mean(aps_401))

    pt_402_auc, pt_401_auc, pt_402_ap, pt_401_ap = _eval_w(np.ones(n_clusters, dtype=np.int64))
    rng = np.random.default_rng(seed)
    boot_auc, boot_ap, degen = [], [], 0
    for _ in range(n_boot):
        w_c = np.bincount(rng.integers(0, n_clusters, size=n_clusters), minlength=n_clusters)
        a2, a1, ap2, ap1 = _eval_w(w_c)
        if not np.isfinite(a2) or not np.isfinite(a1):
            degen += 1
            continue
        boot_auc.append(a2 - a1)
        boot_ap.append(ap2 - ap1)

    b_auc = np.asarray(boot_auc, dtype=np.float64)
    b_ap = np.asarray(boot_ap, dtype=np.float64)
    nv = len(b_auc)
    p_auc = min(1.0, 2.0 * min((int(np.sum(b_auc >= 0.0)) + 1) / (nv + 1), (int(np.sum(b_auc <= 0.0)) + 1) / (nv + 1)))
    p_ap = min(1.0, 2.0 * min((int(np.sum(b_ap >= 0.0)) + 1) / (nv + 1), (int(np.sum(b_ap <= 0.0)) + 1) / (nv + 1)))
    return {
        "n_clusters": int(n_clusters),
        "n_obs": int(len(sub_df)),
        "n_boot_valid": int(nv),
        "degenerate_draws": int(degen),
        "exp402_auroc": round(pt_402_auc, 5),
        "exp401_auroc": round(pt_401_auc, 5),
        "delta_auroc": round(pt_402_auc - pt_401_auc, 5),
        "auroc_ci95_low": round(float(np.percentile(b_auc, 2.5)), 5),
        "auroc_ci95_high": round(float(np.percentile(b_auc, 97.5)), 5),
        "auroc_p_boot_plus1": round(float(p_auc), 6),
        "exp402_auprc": round(pt_402_ap, 5),
        "exp401_auprc": round(pt_401_ap, 5),
        "delta_auprc": round(pt_402_ap - pt_401_ap, 5),
        "auprc_ci95_low": round(float(np.percentile(b_ap, 2.5)), 5),
        "auprc_ci95_high": round(float(np.percentile(b_ap, 97.5)), 5),
        "auprc_p_boot_plus1": round(float(p_ap), 6),
    }


def compute_subset_macro_metrics(df: pd.DataFrame, mask: np.ndarray) -> dict:
    sub = df.loc[mask]
    y_all = sub["label"].to_numpy(dtype=np.int64)
    p_all = sub["prob"].to_numpy(dtype=np.float64)
    n_obs = int(len(sub))
    drug_aucs, drug_aps, drug_recs, drug_precs, drug_briers = [], [], [], [], []
    for d in DRUG_ORDER:
        dm = sub["drug"] == d
        if int(dm.sum()) < 2:
            continue
        yd = sub.loc[dm, "label"].to_numpy(dtype=np.int64)
        pd_ = sub.loc[dm, "prob"].to_numpy(dtype=np.float64)
        if len(np.unique(yd)) < 2:
            continue
        pred = (pd_ >= 0.5).astype(np.int64)
        drug_aucs.append(float(roc_auc_score(yd, pd_)))
        drug_aps.append(float(average_precision_score(yd, pd_)))
        drug_recs.append(float(recall_score(yd, pred, zero_division=0)))
        drug_precs.append(float(precision_score(yd, pred, zero_division=0)))
        drug_briers.append(float(brier_score_loss(yd, pd_)))
    pooled_pred = (p_all >= 0.5).astype(np.int64)
    n_res = int(y_all.sum())
    return {
        "n_obs": n_obs,
        "n_sequences": int(sub["sequence_hash_md5"].nunique()),
        "n_isolates": int(sub["canonical_isolate_id"].nunique()),
        "n_resistant": n_res,
        "resistant_pct": round(100.0 * n_res / n_obs, 2) if n_obs > 0 else np.nan,
        "n_drugs_evaluable": len(drug_aucs),
        "macro_auroc": float(np.mean(drug_aucs)) if drug_aucs else np.nan,
        "macro_auprc": float(np.mean(drug_aps)) if drug_aps else np.nan,
        "macro_recall_05": float(np.mean(drug_recs)) if drug_recs else np.nan,
        "macro_precision_05": float(np.mean(drug_precs)) if drug_precs else np.nan,
        "macro_brier": float(np.mean(drug_briers)) if drug_briers else np.nan,
        "pooled_auroc": float(roc_auc_score(y_all, p_all)) if len(np.unique(y_all)) == 2 else np.nan,
        "pooled_auprc": float(average_precision_score(y_all, p_all)) if len(np.unique(y_all)) == 2 else np.nan,
        "pooled_recall_05": float(recall_score(y_all, pooled_pred, zero_division=0)) if n_obs else np.nan,
        "pooled_precision_05": float(precision_score(y_all, pooled_pred, zero_division=0)) if n_obs else np.nan,
        "pooled_brier": float(brier_score_loss(y_all, p_all)) if n_obs else np.nan,
    }


def load_aligned_oofs(exp401_oof_dir: Path, exp402_oof_dir: Path, logger: logging.Logger) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    oofs_401, oofs_402 = {}, {}
    key_cols = ["uid", "drug", "sample_idx", "fold", "label", "sequence_hash_md5"]
    ref_keys = None
    for s in [*SEEDS, "ensemble"]:
        tag = f"seed{s}" if s != "ensemble" else "seed_ensemble"
        d1 = pd.read_csv(exp401_oof_dir / f"oof_EXP401_Joint_track_b_{tag}.csv").sort_values(["drug", "sample_idx"]).reset_index(drop=True)
        d2 = pd.read_csv(exp402_oof_dir / f"oof_EXP402_MHA_MeanMax_track_b_{tag}.csv").sort_values(["drug", "sample_idx"]).reset_index(drop=True)
        assert len(d1) == len(d2) == 28164 and d1[key_cols].equals(d2[key_cols])
        assert np.allclose(d1["fc_true"].to_numpy(), d2["fc_true"].to_numpy(), atol=1e-12)
        if ref_keys is None:
            ref_keys = d1[key_cols]
        else:
            assert ref_keys.equals(d1[key_cols])
        oofs_401[str(s)] = d1
        oofs_402[str(s)] = d2
    logger.info("Verified exact 28,164-row OOF alignment across all 5 seeds + ensemble.")
    return oofs_401, oofs_402


_FORK_CTX = None


def _fork_stratum(job):
    base_df, p402_s, p401_s, p402_e, p401_e, prim_ids, drm_ids, n_boot = _FORK_CTX
    idx_s, s_id, s_desc, mask, is_ens = job
    res = paired_cluster_bootstrap_stratum(
        base_df, p402_e if is_ens else p402_s, p401_e if is_ens else p401_s,
        mask, n_boot=n_boot, seed=BOOT_SEED + (100 if is_ens else 0) + idx_s,
    )
    fam = "primary_all_mut_thresholds" if s_id in prim_ids else ("drm_mut_thresholds" if s_id in drm_ids else "exploratory_subgroups")
    return {"stratum_id": s_id, "stratum_desc": s_desc, "family": fam, "regime": ("5-Seed Ensemble" if is_ens else "5-Seed Mean"), **res}


def _fork_drug(job):
    base_df, p402_s, p401_s, p402_e, p401_e, _, _, _ = _FORK_CTX
    s_id, d_idx, d, dm, is_ens, n_res, n_tot = job
    res = paired_cluster_bootstrap_stratum(
        base_df, p402_e if is_ens else p402_s, p401_e if is_ens else p401_s,
        dm, n_boot=2000, seed=BOOT_SEED + (600 if is_ens else 500) + d_idx, single_drug=d,
    )
    return {"stratum_id": s_id, "drug": d, "gene_class": DRUG_TO_CLASS[d], "regime": ("5-Seed Ensemble" if is_ens else "5-Seed Mean"), "n_resistant": n_res, "resistant_pct": round(100.0 * n_res / n_tot, 2), **res}


def run_smoke_test() -> dict:
    """Offline leak-free synthetic verification of weighted AUROC/AUPRC & cluster bootstrap."""
    rng = np.random.default_rng(7)
    n_seq = 36
    rows = []
    for i in range(n_seq):
        lbl = 1 if i % 3 == 0 else 0
        p2 = np.clip((0.90 if lbl else 0.10) + rng.normal(0.0, 0.06), 0.01, 0.99)
        p1 = np.clip((0.60 if lbl else 0.40) + rng.normal(0.0, 0.25), 0.01, 0.99)
        for d in ("ATV", "3TC", "EFV"):
            rows.append({"uid": f"U_{i}", "drug": d, "label": lbl, "sequence_hash_md5": f"H_{i}", "canonical_isolate_id": f"I_{i}", "p2": p2, "p1": p1})
    df = pd.DataFrame(rows)
    res = paired_cluster_bootstrap_stratum(df, [df["p2"].to_numpy()], [df["p1"].to_numpy()], np.ones(len(df), dtype=bool), n_boot=200, seed=42)
    assert res["n_clusters"] == n_seq and res["degenerate_draws"] == 0 and res["delta_auroc"] > 0.0
    return {"smoke_test_status": "PASS", **res}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rare-mutation stratified Track B evaluation (Tier-2 or --smoke-test).")
    p.add_argument("--splits-dir", type=Path, default=None, help="Unified splits directory")
    p.add_argument("--processed-dir", type=Path, default=None, help="Processed HIVDB panel CSV/FASTA directory")
    p.add_argument("--exp401-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp401" / "predictions")
    p.add_argument("--exp402-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "predictions")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "rare_mutation")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--smoke-test", action="store_true", help="Run offline synthetic cluster-bootstrap check")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        print(json.dumps(run_smoke_test(), indent=2))
        return 0

    sdir = get_splits_dir(args.splits_dir)
    pdir = get_processed_dir(args.processed_dir)
    for req, msg in (
        (sdir, "unified splits"),
        (pdir, "processed panels"),
        (args.exp401_oof_dir, "EXP-401 OOF predictions"),
        (args.exp402_oof_dir, "EXP-402 OOF predictions"),
    ):
        if not req.exists():
            print(f"Missing Tier-2 dependency ({msg}): {req}\nPublished aggregate tables are in results/exp402/rare_mutation/.", file=sys.stderr)
            return 2

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("rare_mut")

    df_track = load_unified_track_table("track_b", splits_dir=sdir)
    panels = load_panel_sequences(pdir)
    rarity_df = build_training_only_rarity_table(df_track, panels, logger)
    rarity_df.to_csv(args.out_dir / "sample_rarity_annotations.csv", index=False)

    oofs_401, oofs_402 = load_aligned_oofs(args.exp401_oof_dir, args.exp402_oof_dir, logger)
    base_df = oofs_402["ensemble"].merge(rarity_df.drop(columns=["fold", "sequence_hash_md5", "canonical_isolate_id", "gene_class"]), on="uid", how="left", validate="many_to_one")

    strata = [
        ("all_28164", "All Track B observations", np.ones(len(base_df), dtype=bool)),
        ("all_mut_lt_1pct", "Any non-ref mutation < 1% in outer train", base_df["has_any_mut_lt_1pct"].to_numpy()),
        ("all_mut_ge_1pct", "No mutation < 1% (>=1% or WT)", ~base_df["has_any_mut_lt_1pct"].to_numpy()),
        ("all_mut_lt_5pct", "Any non-ref mutation < 5% in outer train", base_df["has_any_mut_lt_5pct"].to_numpy()),
        ("all_mut_ge_5pct", "No mutation < 5% (>=5% or WT)", ~base_df["has_any_mut_lt_5pct"].to_numpy()),
        ("all_mut_unseen_0pct", "Unseen mutation (0% in outer train)", base_df["has_any_mut_unseen"].to_numpy()),
        ("all_mut_0_to_1pct", "Rare mutation (0% < freq < 1%)", (base_df["all_mut_band"] == "rare_0_to_1pct").to_numpy()),
        ("all_mut_1_to_5pct", "Low-freq mutation (1% <= freq < 5%)", (base_df["all_mut_band"] == "low_1_to_5pct").to_numpy()),
        ("drm_mut_lt_1pct", "Known DRM position mutation < 1%", base_df["has_drm_mut_lt_1pct"].to_numpy()),
        ("drm_mut_ge_1pct_only", "DRM+ samples with all DRMs >= 1%", base_df["has_drm_mut_ge_1pct_only"].to_numpy()),
        ("drm_mut_lt_5pct", "Known DRM position mutation < 5%", base_df["has_drm_mut_lt_5pct"].to_numpy()),
        ("drm_mut_ge_5pct_only", "DRM+ samples with all DRMs >= 5%", base_df["has_drm_mut_ge_5pct_only"].to_numpy()),
        ("wt_at_drms", "Wild-type at all known DRM positions", base_df["is_wt_at_drms"].to_numpy()),
        ("drm_lt_5pct_no_m184v_k103n", "DRM < 5% without canonical M184V or K103N", (base_df["has_drm_mut_lt_5pct"] & (~base_df["has_m184v"]) & (~base_df["has_k103n"])).to_numpy()),
        ("low_sample4_drugs", "Low-sample/low-prevalence drugs (RPV, ETR, TDF, DDI)", base_df["drug"].isin(["RPV", "ETR", "TDF", "DDI"]).to_numpy()),
    ]

    metric_rows = []
    keys = ("macro_auroc", "macro_auprc", "macro_recall_05", "macro_precision_05", "macro_brier", "pooled_auroc", "pooled_auprc", "pooled_recall_05", "pooled_precision_05", "pooled_brier")
    for s_id, s_desc, mask in strata:
        for model_label, oof_map in [("EXP402_MHA_MeanMax", oofs_402), ("EXP401_Joint", oofs_401)]:
            sm = [compute_subset_macro_metrics(oof_map[str(s)], mask) for s in SEEDS]
            m_row = {"stratum_id": s_id, "stratum_desc": s_desc, "model": model_label, "regime": "5-Seed Mean +/- SD", **{k: sm[0][k] for k in ("n_obs", "n_sequences", "n_isolates", "n_resistant", "resistant_pct", "n_drugs_evaluable")}}
            for k in keys:
                vals = [r[k] for r in sm]
                m_row[k] = round(float(np.mean(vals)), 5)
                m_row[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 5)
            metric_rows.append(m_row)
            em = compute_subset_macro_metrics(oof_map["ensemble"], mask)
            e_row = {"stratum_id": s_id, "stratum_desc": s_desc, "model": model_label, "regime": "5-Seed Ensemble", **{k: em[k] for k in ("n_obs", "n_sequences", "n_isolates", "n_resistant", "resistant_pct", "n_drugs_evaluable")}}
            for k in keys:
                e_row[k] = round(float(em[k]), 5)
                e_row[f"{k}_sd"] = 0.0
            metric_rows.append(e_row)
    pd.DataFrame(metric_rows).to_csv(args.out_dir / "rare_mutation_stratum_metrics.csv", index=False)

    p402_s = [oofs_402[str(s)]["prob"].to_numpy(dtype=np.float64) for s in SEEDS]
    p401_s = [oofs_401[str(s)]["prob"].to_numpy(dtype=np.float64) for s in SEEDS]
    p402_e = [oofs_402["ensemble"]["prob"].to_numpy(dtype=np.float64)]
    p401_e = [oofs_401["ensemble"]["prob"].to_numpy(dtype=np.float64)]
    prim_ids = {"all_mut_lt_1pct", "all_mut_ge_1pct", "all_mut_lt_5pct", "all_mut_ge_5pct"}
    drm_ids = {"drm_mut_lt_1pct", "drm_mut_ge_1pct_only", "drm_mut_lt_5pct", "drm_mut_ge_5pct_only"}

    s_jobs = [(i, sid, desc, m, ens) for i, (sid, desc, m) in enumerate(strata) for ens in (False, True)]
    d_jobs = []
    for sid, ms in [("all_mut_lt_1pct", base_df["has_any_mut_lt_1pct"].to_numpy()), ("all_mut_ge_1pct", ~base_df["has_any_mut_lt_1pct"].to_numpy()), ("drm_mut_lt_5pct", base_df["has_drm_mut_lt_5pct"].to_numpy()), ("drm_mut_ge_5pct_only", base_df["has_drm_mut_ge_5pct_only"].to_numpy())]:
        for di, d in enumerate(DRUG_ORDER):
            dm = ms & (base_df["drug"].to_numpy() == d)
            sy = base_df.loc[dm, "label"].to_numpy(dtype=np.int64)
            if len(sy) >= 10 and len(np.unique(sy)) == 2 and int(sy.sum()) >= 3 and int((1 - sy).sum()) >= 3:
                d_jobs.extend([(sid, di, d, dm, ens, int(sy.sum()), len(sy)) for ens in (False, True)])

    global _FORK_CTX
    _FORK_CTX = (base_df, p402_s, p401_s, p402_e, p401_e, prim_ids, drm_ids, N_BOOT)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
        boot_rows = list(ex.map(_fork_stratum, s_jobs))
        drug_rows = list(ex.map(_fork_drug, d_jobs))

    boot_df = pd.DataFrame(boot_rows)
    boot_df["auroc_holm_p"] = np.nan
    boot_df["auprc_holm_p"] = np.nan
    for (_, _), grp in boot_df.groupby(["family", "regime"]):
        boot_df.loc[grp.index, "auroc_holm_p"] = holm_adjust(grp["auroc_p_boot_plus1"].tolist())
        boot_df.loc[grp.index, "auprc_holm_p"] = holm_adjust(grp["auprc_p_boot_plus1"].tolist())
    boot_df["auroc_holm_sig_005"] = boot_df["auroc_holm_p"] < 0.05
    boot_df.to_csv(args.out_dir / "rare_mutation_paired_bootstrap.csv", index=False)

    pd_df = pd.DataFrame(drug_rows)
    pd_df["auroc_holm_p"] = np.nan
    for (_, _), grp in pd_df.groupby(["stratum_id", "regime"]):
        pd_df.loc[grp.index, "auroc_holm_p"] = holm_adjust(grp["auroc_p_boot_plus1"].tolist())
    pd_df.to_csv(args.out_dir / "rare_mutation_per_drug_strata.csv", index=False)

    prov = {
        "script": "scripts/exp402/run_exp402_rare_mutation_eval.py",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "n_boot_strata": N_BOOT,
        "n_boot_per_drug": 2000,
        "boot_seed": BOOT_SEED,
        "duration_s": round(time.time() - t0, 2),
        "exp402_ensemble_oof_sha256": sha256_file(args.exp402_oof_dir / "oof_EXP402_MHA_MeanMax_track_b_seed_ensemble.csv"),
        "exp401_ensemble_oof_sha256": sha256_file(args.exp401_oof_dir / "oof_EXP401_Joint_track_b_seed_ensemble.csv"),
    }
    (args.out_dir / "rare_mutation_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
