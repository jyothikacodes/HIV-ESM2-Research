#!/usr/bin/env python3
"""
Portable Residue-Level Cross-Attention & Biological Association Analysis (Tier-2 GPU).

Extracts eval-mode cross-attention weights (`return_attention=True`) and context gate
activations directly from saved Track B checkpoints of EXP402_MHA_MeanMax and
EXP401_Joint (zero retraining), verifies forward-pass logit fidelity against saved
OOF predictions, and computes head specialization, DRM permutation enrichment, and
paired vs. unpaired M184V / K103N hotspot comparisons.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.data.joint_dataset import (
    AA_TO_IDX,
    DRUG_ORDER,
    DRUG_TO_CLASS,
    HIV_PROTEASE_REFERENCE,
    HIV_RT_REFERENCE,
    JointMultidrugDataset,
    compute_fold_mutation_frequencies,
    load_source_panels,
)
from src.interpretability.drm_annotations import (
    DRUG_SPECIFIC_DRMS,
    NNRTI_DRM_CLASS,
    NRTI_DRM_CLASS,
    PI_DRM_CLASS,
    verify_hxb2_drm_anchors,
)
from src.models.joint_multidrug import JointMultidrugModel
from src.utilities.paths import get_embeddings_dir, get_processed_dir, get_ref_embeddings_dir, get_splits_dir
from src.utilities.trainer_core import compute_gene_train_frequencies, instantiate_joint_model, load_unified_track_table, split_internal_train_val
import run_exp402_rare_mutation_eval as p2

SEEDS = [42, 123, 456, 789, 101112]
N_PERM = 10000
PERM_SEED = 20261208


def resolve_exp402_checkpoint(ckpt_dir: Path, seed: int, fold_id: int) -> Path:
    """Resolve Stage 7 checkpoint under either portable trainer or internal Stage 7 naming."""
    candidates = [
        ckpt_dir / f"EXP402_MHA_MeanMax_track_b_seed{seed}_fold{fold_id}.pt",
        ckpt_dir / f"track_b_seed{seed}_fold{fold_id}_best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Missing EXP-402 checkpoint for seed={seed}, fold={fold_id}; expected one of: "
        + ", ".join(str(p) for p in candidates)
    )


@torch.no_grad()
def extract_model_attention_and_gates(
    df_track: pd.DataFrame,
    panels: Dict[str, dict],
    cfg: dict,
    exp401_ckpt_dir: Path,
    exp402_ckpt_dir: Path,
    exp401_oof_dir: Path,
    exp402_oof_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> dict:
    max_len = int(cfg["model"]["max_seq_len"])
    val_frac = float(cfg["splits"]["internal_validation_fraction"])
    oof_402_ref = pd.read_csv(exp402_oof_dir / "oof_EXP402_MHA_MeanMax_track_b_seed_ensemble.csv").sort_values(["drug", "sample_idx"]).reset_index(drop=True)
    oof_401_ref = pd.read_csv(exp401_oof_dir / "oof_EXP401_Joint_track_b_seed_ensemble.csv").sort_values(["drug", "sample_idx"]).reset_index(drop=True)
    n_obs = len(oof_402_ref)
    assert n_obs == len(oof_401_ref) == 28164
    uid_drug_to_row = {(str(u), str(d)): i for i, (u, d) in enumerate(zip(oof_402_ref["uid"], oof_402_ref["drug"]))}

    attn_402_sum = np.zeros((n_obs, 4, max_len), dtype=np.float64)
    attn_401_sum = np.zeros((n_obs, max_len), dtype=np.float64)
    gate_402_sum = np.zeros(n_obs, dtype=np.float64)
    gate_401_sum = np.zeros(n_obs, dtype=np.float64)
    logit_402_sum = np.zeros(n_obs, dtype=np.float64)
    logit_401_sum = np.zeros(n_obs, dtype=np.float64)
    gamma_402_rows, gamma_401_rows = [], []

    for seed in SEEDS:
        oof_402_seed = pd.read_csv(exp402_oof_dir / f"oof_EXP402_MHA_MeanMax_track_b_seed{seed}.csv").sort_values(["drug", "sample_idx"]).reset_index(drop=True)
        oof_401_seed = pd.read_csv(exp401_oof_dir / f"oof_EXP401_Joint_track_b_seed{seed}.csv").sort_values(["drug", "sample_idx"]).reset_index(drop=True)
        sl2, sl1 = np.zeros(n_obs, dtype=np.float64), np.zeros(n_obs, dtype=np.float64)

        for fold_id in (1, 2, 3):
            df_tv = df_track[df_track["fold"] != fold_id].reset_index(drop=True)
            df_te = df_track[df_track["fold"] == fold_id].reset_index(drop=True)
            df_tr, _ = split_internal_train_val(df_tv, seed=int(seed), fold_id=fold_id, val_fraction=val_frac, group_col="sequence_hash_md5")
            pi_f, rt_f = compute_gene_train_frequencies(df_tr, panels)
            ds_te = JointMultidrugDataset(df_te, panels, pi_f, rt_f, max_len=max_len)
            ref_pad_dev = ds_te.ref_pad.to(device)

            ck2 = torch.load(resolve_exp402_checkpoint(exp402_ckpt_dir, int(seed), fold_id), map_location="cpu", weights_only=False)
            m2 = instantiate_joint_model("EXP402_MHA_MeanMax", cfg["model"]).to(device)
            m2.load_state_dict({k: v.to(device) for k, v in ck2["state_dict"].items()}, strict=True); m2.eval()
            gamma_402_rows.append({"seed": seed, "fold": fold_id, **{f"gamma_h{h}": float(ck2["state_dict"]["gamma"][h]) for h in range(4)}})

            ck1 = torch.load(exp401_ckpt_dir / f"track_b_seed{seed}_fold{fold_id}_best.pt", map_location="cpu", weights_only=False)
            m1 = JointMultidrugModel(d_in=1280, d_model=256, n_heads=4, d_ff=512, max_len=240, num_drugs=18, num_classes=3, num_genes=2, dropout=0.15, gamma_init=0.5).to(device)
            m1.load_state_dict({k: v.to(device) for k, v in ck1["state_dict"].items()}, strict=True); m1.eval()
            gamma_401_rows.append({"seed": seed, "fold": fold_id, "gamma": float(ck1["state_dict"]["gamma"])})

            gb2, gb1 = [], []
            h2 = m2.gate_net.register_forward_hook(lambda _m, _i, o: gb2.append(o.mean(dim=-1).detach().cpu().numpy()))
            h1 = m1.gate_net.register_forward_hook(lambda _m, _i, o: gb1.append(o.mean(dim=-1).detach().cpu().numpy()))
            try:
                l2_l, a2_l, l1_l, a1_l = [], [], [], []
                for b in ds_te.iter_batches(batch_size=64, shuffle=False, include_e_ref=False, reuse_buffer=False):
                    gids = b["gene_id"].to(device); er = ref_pad_dev[gids]; ep = b["e_pat"].to(device)
                    mm, rm, rw = b["mut_mask"].to(device), b["residue_mask"].to(device), b["rare_weights"].to(device)
                    l2, _, a2 = m2(ep, er, mm, gids, rm, rw, return_attention=True)
                    l1, _, a1 = m1(ep, er, mm, gids, rm, rw, return_attention=True)
                    l2_l.append(l2.cpu().numpy()); a2_l.append(a2.cpu().numpy())
                    l1_l.append(l1.cpu().numpy()); a1_l.append(a1.cpu().numpy())
            finally:
                h2.remove(); h1.remove()

            te_l2, te_a2, te_g2 = np.concatenate(l2_l), np.concatenate(a2_l), np.concatenate(gb2)
            te_l1, te_a1, te_g1 = np.concatenate(l1_l), np.concatenate(a1_l), np.concatenate(gb1)
            uids_te = df_te["uid"].astype(str).tolist()
            for di, dr in enumerate(DRUG_ORDER):
                vals = pd.to_numeric(df_te[f"fc_{dr}"], errors="coerce").to_numpy(dtype=np.float64)
                for ri in np.flatnonzero(np.isfinite(vals)):
                    oi = uid_drug_to_row[(uids_te[ri], dr)]
                    attn_402_sum[oi] += te_a2[ri, :, di, :]
                    attn_401_sum[oi] += te_a1[ri, di, :]
                    gate_402_sum[oi] += float(te_g2[ri, di])
                    gate_401_sum[oi] += float(te_g1[ri, di])
                    sl2[oi] = float(te_l2[ri, di]); sl1[oi] = float(te_l1[ri, di])

        assert float(np.max(np.abs(sl2 - oof_402_seed["logit"].to_numpy()))) < 1e-4
        assert float(np.max(np.abs(sl1 - oof_401_seed["logit"].to_numpy()))) < 1e-4
        logit_402_sum += sl2; logit_401_sum += sl1
        logger.info("Extracted seed=%d attention & gate weights cleanly.", seed)

    ns = float(len(SEEDS))
    assert float(np.max(np.abs(logit_402_sum / ns - oof_402_ref["logit"].to_numpy()))) < 1e-4
    assert float(np.max(np.abs(logit_401_sum / ns - oof_401_ref["logit"].to_numpy()))) < 1e-4
    return {
        "oof_df": oof_402_ref, "attn_402": (attn_402_sum / ns).astype(np.float32), "attn_401": (attn_401_sum / ns).astype(np.float32),
        "gate_402": (gate_402_sum / ns).astype(np.float32), "gate_401": (gate_401_sum / ns).astype(np.float32),
        "gamma_402_df": pd.DataFrame(gamma_402_rows), "gamma_401_df": pd.DataFrame(gamma_401_rows),
    }


def analyze_head_specialization(ext: dict, df_track: pd.DataFrame, panels: Dict[str, dict], out_dir: Path) -> None:
    oof_df = ext["oof_df"]
    attn_402, attn_401 = ext["attn_402"], ext["attn_401"]
    freq_by_fg = {}
    for fid in (1, 2, 3):
        tr = df_track[df_track["fold"] != fid]
        freq_by_fg[(fid, "PI")] = compute_fold_mutation_frequencies([panels["PI"]["sequences"][int(r["sample_idx"])] for _, r in tr[tr["gene_class"] == "PI"].iterrows()], HIV_PROTEASE_REFERENCE)
        freq_by_fg[(fid, "RT")] = compute_fold_mutation_frequencies([panels[str(r["gene_class"])]["sequences"][int(r["sample_idx"])] for _, r in tr[tr["gene_class"].isin(["NRTI", "NNRTI"])].iterrows()], HIV_RT_REFERENCE)

    n_obs = len(oof_df)
    mut_m, rare1_m, low15_m, comm5_m, ddrm_m = [np.zeros((n_obs, 240), dtype=bool) for _ in range(5)]
    lens = np.zeros(n_obs, dtype=np.int64)
    for i, row in enumerate(oof_df.itertuples(index=False)):
        gc = str(row.gene_class)
        gene = "PI" if gc == "PI" else "RT"
        lens[i] = 99 if gene == "PI" else 240
        seq, ref, fm = panels[gc]["sequences"][int(row.sample_idx)], (HIV_PROTEASE_REFERENCE if gene == "PI" else HIV_RT_REFERENCE), freq_by_fg[(int(row.fold), gene)]
        for p0, (aa, r_aa) in enumerate(zip(seq, ref)):
            if aa != r_aa:
                mut_m[i, p0] = True
                fv = float(fm[p0, AA_TO_IDX[aa]])
                if fv < 0.01: rare1_m[i, p0] = True
                elif fv < 0.05: low15_m[i, p0] = True
                else: comm5_m[i, p0] = True
        for p1 in DRUG_SPECIFIC_DRMS[str(row.drug)]: ddrm_m[i, p1 - 1] = True

    def _sum(name: str, amat: np.ndarray, gm: float, gs: float) -> dict:
        eps = 1e-12
        ents, t1, t10, mm_l, mpr, wpr, r1, l15, c5, dm_l, de_l = [[] for _ in range(11)]
        for i in range(n_obs):
            L = int(lens[i]); p = amat[i, :L].astype(np.float64); p = p / max(p.sum(), eps)
            ents.append(-np.sum(p * np.log(np.clip(p, eps, None))) / np.log(L))
            ps = np.sort(p)[::-1]; t1.append(ps[0]); t10.append(ps[:10].sum())
            mm, wt = mut_m[i, :L], ~mut_m[i, :L]
            if mm.any() and wt.any(): mm_l.append(p[mm].sum()); mpr.append(p[mm].mean()); wpr.append(p[wt].mean())
            if rare1_m[i, :L].any(): r1.append(p[rare1_m[i, :L]].mean())
            if low15_m[i, :L].any(): l15.append(p[low15_m[i, :L]].mean())
            if comm5_m[i, :L].any(): c5.append(p[comm5_m[i, :L]].mean())
            dm = ddrm_m[i, :L]; d_m = p[dm].sum(); dm_l.append(d_m); de_l.append(d_m / (dm.sum() / L))
        mp, wp = float(np.mean(mpr)), float(np.mean(wpr))
        return {
            "model_head": name, "gamma_mean": round(gm, 5), "gamma_sd": round(gs, 5),
            "norm_entropy_mean": round(float(np.mean(ents)), 5), "top1_mass_mean": round(float(np.mean(t1)), 5), "top10_mass_mean": round(float(np.mean(t10)), 5),
            "mutated_total_mass": round(float(np.mean(mm_l)), 5), "mut_per_residue_attn": round(mp, 6), "wt_per_residue_attn": round(wp, 6),
            "mut_vs_wt_per_res_ratio": round(mp / max(wp, eps), 3),
            "rare_lt1pct_per_res_attn": round(float(np.mean(r1)), 6), "low_1_5pct_per_res_attn": round(float(np.mean(l15)), 6),
            "common_ge5pct_per_res_attn": round(float(np.mean(c5)), 6),
            "drug_drm_total_mass": round(float(np.mean(dm_l)), 5), "drug_drm_fold_enrichment": round(float(np.mean(de_l)), 4),
        }

    g402, g401 = ext["gamma_402_df"], ext["gamma_401_df"]
    rows = [_sum(f"EXP402_Head_{h}", attn_402[:, h, :], float(g402[f"gamma_h{h}"].mean()), float(g402[f"gamma_h{h}"].std(ddof=1))) for h in range(4)]
    rows.append(_sum("EXP402_Head_Mean", attn_402.mean(axis=1), np.nan, np.nan))
    rows.append(_sum("EXP401_SingleHead", attn_401, float(g401["gamma"].mean()), float(g401["gamma"].std(ddof=1))))
    pd.DataFrame(rows).to_csv(out_dir / "head_gamma_and_specialization.csv", index=False)

    gdf = oof_df[["drug", "gene_class", "label"]].assign(gate_402_z_attn_weight=ext["gate_402"], gate_401_z_attn_weight=ext["gate_401"])
    gdf.groupby(["gene_class", "drug"], as_index=False).agg(n_obs=("label", "count"), gate_402_mean=("gate_402_z_attn_weight", "mean"), gate_402_sd=("gate_402_z_attn_weight", "std"), gate_401_mean=("gate_401_z_attn_weight", "mean"), gate_401_sd=("gate_401_z_attn_weight", "std")).to_csv(out_dir / "context_gate_summary.csv", index=False)


def analyze_drm_enrichment_and_hotspots(ext: dict, panels: Dict[str, dict], out_dir: Path) -> None:
    oof_df, attn_402, attn_401 = ext["oof_df"], ext["attn_402"], ext["attn_401"]
    attn_402_m = attn_402.mean(axis=1)
    rng = np.random.default_rng(PERM_SEED)
    enr_rows, top_rows = [], []

    for drug in DRUG_ORDER:
        gc = DRUG_TO_CLASS[drug]
        L, ref = (99, HIV_PROTEASE_REFERENCE) if gc == "PI" else (240, HIV_RT_REFERENCE)
        drm_set = DRUG_SPECIFIC_DRMS[drug]
        c_set = PI_DRM_CLASS if gc == "PI" else (NRTI_DRM_CLASS if gc == "NRTI" else NNRTI_DRM_CLASS)
        n_drm = len(drm_set)
        dm = (oof_df["drug"] == drug).to_numpy()
        sub = oof_df.loc[dm].copy(); sub["orig_idx"] = np.flatnonzero(dm)
        res_g = sub[sub["label"] == 1].groupby("sequence_hash_md5")["orig_idx"].apply(list).tolist()
        sus_g = sub[sub["label"] == 0].groupby("sequence_hash_md5")["orig_idx"].apply(list).tolist()

        for mkey, amat in [("EXP402_Head_Mean", attn_402_m), ("EXP402_Head_0", attn_402[:, 0, :]), ("EXP402_Head_3", attn_402[:, 3, :]), ("EXP401_SingleHead", attn_401)]:
            res_p = np.stack([amat[g, :L].mean(axis=0) for g in res_g]).mean(axis=0)
            sus_p = np.stack([amat[g, :L].mean(axis=0) for g in sus_g]).mean(axis=0)
            diff_p = res_p - sus_p
            for ptype, vec in [("resistant_mean", res_p), ("res_minus_sus_diff", diff_p)]:
                ranks = np.argsort(vec)[::-1] + 1
                top10, top20 = set(int(x) for x in ranks[:10]), set(int(x) for x in ranks[:20])
                hits20, exp20 = len(top20 & drm_set), 20.0 * (n_drm / float(L))
                t20_arr = np.array(list(top20), dtype=np.int64)
                null_hits = np.array([int(np.isin(t20_arr, rng.choice(np.arange(1, L + 1), size=n_drm, replace=False)).sum()) for _ in range(N_PERM)])
                enr_rows.append({
                    "drug": drug, "gene_class": gc, "seq_len": L, "n_res_seq_clusters": len(res_g), "n_sus_seq_clusters": len(sus_g),
                    "n_drug_drms": n_drm, "model": mkey, "profile_type": ptype,
                    "top10_drm_hits": len(top10 & drm_set), "top20_drm_hits": hits20,
                    "expected_top20_random": round(exp20, 3), "top20_fold_enrichment": round(hits20 / exp20, 3),
                    "perm_p_top20": round(float((int((null_hits >= hits20).sum()) + 1) / (N_PERM + 1)), 6),
                    "res_drm_total_mass": round(float(sum(res_p[p - 1] for p in drm_set)), 5),
                    "top10_positions": ",".join(str(int(x)) for x in ranks[:10]),
                })
            if mkey in ("EXP402_Head_Mean", "EXP401_SingleHead"):
                for rk, pos1 in enumerate(np.argsort(diff_p)[::-1][:15] + 1, start=1):
                    p1 = int(pos1)
                    top_rows.append({
                        "drug": drug, "gene_class": gc, "model": mkey, "rank_by_res_minus_sus": rk, "pos_1idx": p1, "ref_aa": ref[p1 - 1],
                        "is_drug_specific_drm": p1 in drm_set, "is_class_drm": p1 in c_set,
                        "res_mean_attn": round(float(res_p[p1 - 1]), 6), "sus_mean_attn": round(float(sus_p[p1 - 1]), 6), "diff_res_minus_sus": round(float(diff_p[p1 - 1]), 6),
                    })

    enr_df = pd.DataFrame(enr_rows); enr_df["perm_holm_p"] = np.nan
    for (_, _), grp in enr_df.groupby(["model", "profile_type"]): enr_df.loc[grp.index, "perm_holm_p"] = p2.holm_adjust(grp["perm_p_top20"].tolist())
    enr_df["perm_holm_sig_005"] = enr_df["perm_holm_p"] < 0.05
    enr_df.to_csv(out_dir / "drm_enrichment_by_drug.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out_dir / "top_attended_residues_by_drug.csv", index=False)

    # Hotspot analyses
    hotspot_specs = [
        ("M184V", "RT", 184, {"V"}, ["3TC", "ABC"], ["AZT", "TDF", "EFV", "NVP"]),
        ("K103N", "RT", 103, {"N"}, ["EFV", "NVP"], ["ETR", "RPV", "3TC", "TDF"]),
        ("K65R", "RT", 65, {"R"}, ["TDF", "DDI", "ABC"], ["AZT", "EFV", "NVP"]),
        ("Y181C", "RT", 181, {"C"}, ["NVP", "ETR", "RPV", "EFV"], ["3TC", "AZT"]),
        ("G190A", "RT", 190, {"A", "S", "E"}, ["NVP", "EFV", "ETR"], ["3TC", "TDF"]),
        ("T215YF", "RT", 215, {"Y", "F"}, ["AZT", "D4T"], ["3TC", "EFV", "NVP"]),
        ("L90M", "PI", 90, {"M"}, ["NFV", "SQV", "ATV"], ["DRV", "TPV"]),
        ("V82A", "PI", 82, {"A", "F", "T", "S"}, ["IDV", "LPV", "ATV", "FPV"], ["DRV", "NFV"]),
        ("I84V", "PI", 84, {"V"}, ["DRV", "LPV", "ATV", "SQV", "TPV"], ["NFV"]),
    ]
    aa_cache = {}
    for _, gene, pos1, _, _, _ in hotspot_specs:
        if (gene, pos1) not in aa_cache:
            aa_cache[(gene, pos1)] = [("" if ("PI" if str(r.gene_class) == "PI" else "RT") != gene else panels[str(r.gene_class)]["sequences"][int(r.sample_idx)][pos1 - 1]) for r in oof_df.itertuples(index=False)]

    rows_out, spec_rows = [], []
    for hname, gene, pos1, mut_aas, t_drugs, c_drugs in hotspot_specs:
        ref = HIV_PROTEASE_REFERENCE if gene == "PI" else HIV_RT_REFERENCE
        ref_aa, pos0, L, aas = ref[pos1 - 1], pos1 - 1, len(ref), np.array(aa_cache[(gene, pos1)])
        for drug in t_drugs + c_drugs:
            dm = (oof_df["drug"].to_numpy() == drug)
            sub = oof_df.loc[dm, ["sequence_hash_md5", "label", "fc_true"]].copy(); sub["orig_idx"] = np.flatnonzero(dm); sub["aa"] = aas[dm]
            for mlabel, amat in [("EXP402_Head_Mean", attn_402_m), ("EXP402_Head_0", attn_402[:, 0, :]), ("EXP402_Head_1", attn_402[:, 1, :]), ("EXP402_Head_2", attn_402[:, 2, :]), ("EXP402_Head_3", attn_402[:, 3, :]), ("EXP401_SingleHead", attn_401)]:
                sm = sub.copy(); sm["pos_attn"] = amat[sm["orig_idx"].to_numpy(), pos0]
                sm["pos_rank"] = 1 + np.sum(amat[sm["orig_idx"].to_numpy(), :L] > sm["pos_attn"].to_numpy()[:, None], axis=1)
                ms = sm[sm["aa"].isin(mut_aas)].groupby("sequence_hash_md5").agg(pos_attn=("pos_attn", "mean"), pos_rank=("pos_rank", "mean"), res=("label", "mean"))
                ws = sm[sm["aa"] == ref_aa].groupby("sequence_hash_md5").agg(pos_attn=("pos_attn", "mean"), pos_rank=("pos_rank", "mean"), res=("label", "mean"))
                if len(ms) < 5 or len(ws) < 5: continue
                _, pm = mannwhitneyu(ms["pos_attn"].to_numpy(), ws["pos_attn"].to_numpy(), alternative="two-sided")
                rows_out.append({
                    "hotspot": hname, "gene": gene, "pos_1idx": pos1, "ref_aa": ref_aa, "drug": drug,
                    "drug_role": ("target_drug" if drug in t_drugs else "comparator_drug"), "model": mlabel,
                    "n_mut_seq_clusters": len(ms), "n_wt_seq_clusters": len(ws),
                    "mut_resistant_rate": round(float(ms["res"].mean()), 4), "wt_resistant_rate": round(float(ws["res"].mean()), 4),
                    "mut_mean_attn": round(float(ms["pos_attn"].mean()), 6), "wt_mean_attn": round(float(ws["pos_attn"].mean()), 6),
                    "attn_ratio_mut_over_wt": round(float(ms["pos_attn"].mean() / max(ws["pos_attn"].mean(), 1e-12)), 3),
                    "mut_median_rank": round(float(ms["pos_rank"].median()), 1), "wt_median_rank": round(float(ws["pos_rank"].median()), 1), "mwu_p": round(float(pm), 8),
                })
        if hname in ("M184V", "K103N"):
            pairs = [("3TC", "AZT"), ("3TC", "TDF"), ("ABC", "AZT")] if hname == "M184V" else [("EFV", "ETR"), ("EFV", "RPV"), ("NVP", "ETR"), ("NVP", "RPV")]
            for dt, dc in pairs:
                for ml, amat in [("EXP402_Head_Mean", attn_402_m), ("EXP401_SingleHead", attn_401)]:
                    st = oof_df[oof_df["drug"] == dt].copy(); st["orig_idx"] = st.index; st = st[aas[st["orig_idx"].to_numpy()] != ""]
                    st = st[pd.Series(aas[st["orig_idx"].to_numpy()], index=st.index).isin(mut_aas)]
                    st["attn"] = amat[st["orig_idx"].to_numpy(), pos0]; gt = st.groupby("sequence_hash_md5")["attn"].mean()
                    sc = oof_df[oof_df["drug"] == dc].copy(); sc["orig_idx"] = sc.index
                    sc = sc[pd.Series(aas[sc["orig_idx"].to_numpy()], index=sc.index).isin(mut_aas)]
                    sc["attn"] = amat[sc["orig_idx"].to_numpy(), pos0]; gc_s = sc.groupby("sequence_hash_md5")["attn"].mean()
                    common = gt.index.intersection(gc_s.index)
                    if len(common) < 10: continue
                    vt, vc = gt.loc[common].to_numpy(), gc_s.loc[common].to_numpy()
                    _, pw = wilcoxon(vt, vc, alternative="two-sided")
                    spec_rows.append({"hotspot": hname, "target_drug": dt, "comparator_drug": dc, "model": ml, "n_paired_seq_clusters": len(common), "target_mean_attn": round(float(vt.mean()), 6), "comparator_mean_attn": round(float(vc.mean()), 6), "delta_target_minus_comp": round(float((vt - vc).mean()), 6), "wilcoxon_p": round(float(pw), 8)})

    out_df = pd.DataFrame(rows_out); out_df["mwu_holm_p"] = np.nan
    for _, grp in out_df.groupby("model"): out_df.loc[grp.index, "mwu_holm_p"] = p2.holm_adjust(grp["mwu_p"].tolist())
    out_df.to_csv(out_dir / "m184v_k103n_hotspot_analysis.csv", index=False)
    spec_df = pd.DataFrame(spec_rows); spec_df["wilcoxon_holm_p"] = p2.holm_adjust(spec_df["wilcoxon_p"].tolist()) if len(spec_df) else []
    spec_df.to_csv(out_dir / "hotspot_drug_specificity_paired.csv", index=False)


def main() -> int:
    p = argparse.ArgumentParser(description="Extract EXP-402/EXP-401 OOF residue attention & biological associations (Tier-2 GPU).")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "exp402_c1_config.json")
    p.add_argument("--splits-dir", type=Path, default=None)
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--embeddings-dir", type=Path, default=None)
    p.add_argument("--ref-embeddings-dir", type=Path, default=None)
    p.add_argument("--exp401-ckpt-dir", type=Path, default=REPO_ROOT / "outputs" / "exp401" / "checkpoints" / "EXP401_Joint")
    p.add_argument("--exp402-ckpt-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "checkpoints" / "EXP402_MHA_MeanMax")
    p.add_argument("--exp401-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp401" / "predictions")
    p.add_argument("--exp402-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "predictions")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "residue_interpretability")
    args = p.parse_args()

    sdir, pdir, edir, rdir = get_splits_dir(args.splits_dir), get_processed_dir(args.processed_dir), get_embeddings_dir(args.embeddings_dir), get_ref_embeddings_dir(args.ref_embeddings_dir)
    for req, msg in ((sdir, "splits"), (pdir, "processed panels"), (edir, "ESM-2 embeddings"), (args.exp401_ckpt_dir, "EXP-401 checkpoints"), (args.exp402_ckpt_dir, "EXP-402 checkpoints"), (args.exp401_oof_dir, "EXP-401 OOFs"), (args.exp402_oof_dir, "EXP-402 OOFs")):
        if not req.exists():
            print(f"Missing Tier-2 prerequisite ({msg}): {req}\nPublished aggregate tables are in results/exp402/residue_interpretability/.", file=sys.stderr)
            return 2
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for 30-checkpoint attention extraction (see docs/reproducibility.md).")

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("res_interp")
    verify_hxb2_drm_anchors()
    cfg = json.loads(args.config.read_text())
    df_track = load_unified_track_table("track_b", splits_dir=sdir)
    panels = load_source_panels(cache_in_ram=True, processed_dir=pdir, embeddings_dir=edir, ref_embeddings_dir=rdir)
    device = torch.device("cuda:0")
    ext = extract_model_attention_and_gates(df_track, panels, cfg, args.exp401_ckpt_dir, args.exp402_ckpt_dir, args.exp401_oof_dir, args.exp402_oof_dir, device, logger)
    analyze_head_specialization(ext, df_track, panels, args.out_dir)
    analyze_drm_enrichment_and_hotspots(ext, panels, args.out_dir)
    prov = {"script": "scripts/exp402/run_exp402_residue_interpretation.py", "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "gpu_name": torch.cuda.get_device_name(device), "n_perm": N_PERM, "perm_seed": PERM_SEED, "duration_s": round(time.time() - t0, 2)}
    (args.out_dir / "residue_interpretation_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
