#!/usr/bin/env python3
"""
Portable Seed-Level & Sequence-Cluster Uncertainty Intervals for EXP-402 Figures 2 & 3 (Tier-2 GPU).

Reads saved Track B checkpoints & OOFs for EXP402_MHA_MeanMax and EXP401_Joint and
computes 5-seed Mean +/- SD head/gate statistics plus 2,000-draw sequence-cluster
bootstrap 95% CIs and IQRs for paired and unpaired M184V / K103N contrasts.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.data.joint_dataset import (
    AA_TO_IDX,
    DRUG_ORDER,
    HIV_PROTEASE_REFERENCE,
    HIV_RT_REFERENCE,
    JointMultidrugDataset,
    compute_fold_mutation_frequencies,
    load_source_panels,
)
from src.models.joint_multidrug import JointMultidrugModel
from src.utilities.paths import get_embeddings_dir, get_processed_dir, get_ref_embeddings_dir, get_splits_dir
from src.utilities.trainer_core import compute_gene_train_frequencies, instantiate_joint_model, load_unified_track_table, split_internal_train_val
import run_exp402_residue_interpretation as p3

N_BOOT_CI = 2000
BOOT_SEED = 20261209


def _cluster_boot_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT_CI) -> Tuple[float, float, float, float, float]:
    n = len(vals)
    q25, q75 = np.percentile(vals, [25.0, 75.0])
    boots = vals[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi), float(q25), float(q75)


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description="Compute seed & cluster-bootstrap figure uncertainty intervals (Tier-2 GPU).")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "exp402_c1_config.json")
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--embeddings-dir", type=Path, default=None)
    ap.add_argument("--ref-embeddings-dir", type=Path, default=None)
    ap.add_argument("--exp401-ckpt-dir", type=Path, default=REPO_ROOT / "outputs" / "exp401" / "checkpoints" / "EXP401_Joint")
    ap.add_argument("--exp402-ckpt-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "checkpoints" / "EXP402_MHA_MeanMax")
    ap.add_argument("--exp402-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "predictions")
    ap.add_argument("--rarity-annotations-csv", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "rare_mutation" / "sample_rarity_annotations.csv")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "residue_interpretability")
    args = ap.parse_args()

    sdir, pdir, edir, rdir = get_splits_dir(args.splits_dir), get_processed_dir(args.processed_dir), get_embeddings_dir(args.embeddings_dir), get_ref_embeddings_dir(args.ref_embeddings_dir)
    for req, msg in ((sdir, "splits"), (pdir, "processed"), (edir, "embeddings"), (args.exp401_ckpt_dir, "EXP-401 checkpoints"), (args.exp402_ckpt_dir, "EXP-402 checkpoints"), (args.exp402_oof_dir, "EXP-402 OOFs"), (args.rarity_annotations_csv, "sample_rarity_annotations.csv")):
        if not req.exists():
            print(f"Missing Tier-2 dependency ({msg}): {req}\nPublished uncertainty tables are in results/exp402/residue_interpretability/.", file=sys.stderr)
            return 2
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for checkpoint inference.")

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("fig_unc")

    device = torch.device("cuda:0")
    cfg = json.loads(args.config.read_text())
    df_track = load_unified_track_table("track_b", splits_dir=sdir)
    panels = load_source_panels(cache_in_ram=True, processed_dir=pdir, embeddings_dir=edir, ref_embeddings_dir=rdir)
    rarity_df = pd.read_csv(args.rarity_annotations_csv).set_index("uid")

    max_len = int(cfg["model"]["max_seq_len"])
    val_frac = float(cfg["splits"]["internal_validation_fraction"])
    oof_ref = pd.read_csv(args.exp402_oof_dir / "oof_EXP402_MHA_MeanMax_track_b_seed_ensemble.csv").sort_values(["drug", "sample_idx"]).reset_index(drop=True)
    n_obs = len(oof_ref)
    uid_drug_to_row = {(str(u), str(d)): i for i, (u, d) in enumerate(zip(oof_ref["uid"], oof_ref["drug"]))}

    freq_by_fg = {}
    for fid in (1, 2, 3):
        tr = df_track[df_track["fold"] != fid]
        freq_by_fg[(fid, "PI")] = compute_fold_mutation_frequencies([panels["PI"]["sequences"][int(r["sample_idx"])] for _, r in tr[tr["gene_class"] == "PI"].iterrows()], HIV_PROTEASE_REFERENCE)
        freq_by_fg[(fid, "RT")] = compute_fold_mutation_frequencies([panels[str(r["gene_class"])]["sequences"][int(r["sample_idx"])] for _, r in tr[tr["gene_class"].isin(["NRTI", "NNRTI"])].iterrows()], HIV_RT_REFERENCE)

    mut_mask, rare1_m, low15_m, comm5_m = [np.zeros((n_obs, 240), dtype=bool) for _ in range(4)]
    lens = np.zeros(n_obs, dtype=np.int64)
    rt184_aa, rt103_aa = [""] * n_obs, [""] * n_obs
    for i, row in enumerate(oof_ref.itertuples(index=False)):
        gc = str(row.gene_class)
        gene = "PI" if gc == "PI" else "RT"
        lens[i] = 99 if gene == "PI" else 240
        seq, ref, fm = panels[gc]["sequences"][int(row.sample_idx)], (HIV_PROTEASE_REFERENCE if gene == "PI" else HIV_RT_REFERENCE), freq_by_fg[(int(row.fold), gene)]
        if gene == "RT":
            rt184_aa[i], rt103_aa[i] = seq[183], seq[102]
        for p0, (aa, r_aa) in enumerate(zip(seq, ref)):
            if aa != r_aa:
                mut_mask[i, p0] = True
                fv = float(fm[p0, AA_TO_IDX[aa]])
                if fv < 0.01: rare1_m[i, p0] = True
                elif fv < 0.05: low15_m[i, p0] = True
                else: comm5_m[i, p0] = True
    wt_mask = (~mut_mask) & (np.arange(240)[None, :] < lens[:, None])
    obs_rare, obs_low, obs_common, obs_wt = [np.flatnonzero(m.any(axis=1)) for m in (rare1_m, low15_m, comm5_m, wt_mask)]

    attn_402_sum, attn_401_sum = np.zeros((n_obs, 4, max_len), dtype=np.float64), np.zeros((n_obs, max_len), dtype=np.float64)
    seed_head_rows, seed_gate_rows = [], []
    for seed in p3.SEEDS:
        a402_s = np.zeros((n_obs, 4, max_len), dtype=np.float32)
        g402_s, g401_s = np.zeros(n_obs, dtype=np.float32), np.zeros(n_obs, dtype=np.float32)
        gamma_folds = []
        for fid in (1, 2, 3):
            df_tv = df_track[df_track["fold"] != fid].reset_index(drop=True)
            df_te = df_track[df_track["fold"] == fid].reset_index(drop=True)
            df_tr, _ = split_internal_train_val(df_tv, seed=int(seed), fold_id=fid, val_fraction=val_frac, group_col="sequence_hash_md5")
            pi_f, rt_f = compute_gene_train_frequencies(df_tr, panels)
            ds_te = JointMultidrugDataset(df_te, panels, pi_f, rt_f, max_len=max_len)
            rpd = ds_te.ref_pad.to(device)
            ck2 = torch.load(p3.resolve_exp402_checkpoint(args.exp402_ckpt_dir, int(seed), fid), map_location="cpu", weights_only=False)
            m2 = instantiate_joint_model("EXP402_MHA_MeanMax", cfg["model"]).to(device); m2.load_state_dict({k: v.to(device) for k, v in ck2["state_dict"].items()}, strict=True); m2.eval()
            gamma_folds.append(ck2["state_dict"]["gamma"].numpy().astype(np.float64))
            ck1 = torch.load(args.exp401_ckpt_dir / f"track_b_seed{seed}_fold{fid}_best.pt", map_location="cpu", weights_only=False)
            m1 = JointMultidrugModel(d_in=1280, d_model=256, n_heads=4, d_ff=512, max_len=240, num_drugs=18, num_classes=3, num_genes=2, dropout=0.15, gamma_init=0.5).to(device)
            m1.load_state_dict({k: v.to(device) for k, v in ck1["state_dict"].items()}, strict=True); m1.eval()
            gb2, gb1 = [], []
            h2 = m2.gate_net.register_forward_hook(lambda _m, _i, o: gb2.append(o.mean(dim=-1).detach().cpu().numpy()))
            h1 = m1.gate_net.register_forward_hook(lambda _m, _i, o: gb1.append(o.mean(dim=-1).detach().cpu().numpy()))
            try:
                a2_l, a1_l = [], []
                for b in ds_te.iter_batches(batch_size=256, shuffle=False, include_e_ref=False, reuse_buffer=False):
                    gids = b["gene_id"].to(device)
                    _, _, a2 = m2(b["e_pat"].to(device), rpd[gids], b["mut_mask"].to(device), gids, b["residue_mask"].to(device), b["rare_weights"].to(device), return_attention=True)
                    _, _, a1 = m1(b["e_pat"].to(device), rpd[gids], b["mut_mask"].to(device), gids, b["residue_mask"].to(device), b["rare_weights"].to(device), return_attention=True)
                    a2_l.append(a2.cpu().numpy()); a1_l.append(a1.cpu().numpy())
            finally:
                h2.remove(); h1.remove()
            te_a2, te_g2, te_a1, te_g1 = np.concatenate(a2_l), np.concatenate(gb2), np.concatenate(a1_l), np.concatenate(gb1)
            uids_te = df_te["uid"].astype(str).tolist()
            for di, dr in enumerate(DRUG_ORDER):
                vals = pd.to_numeric(df_te[f"fc_{dr}"], errors="coerce").to_numpy(dtype=np.float64)
                for ri in np.flatnonzero(np.isfinite(vals)):
                    oi = uid_drug_to_row[(uids_te[ri], dr)]
                    a402_s[oi] = te_a2[ri, :, di, :]; attn_402_sum[oi] += te_a2[ri, :, di, :]; attn_401_sum[oi] += te_a1[ri, di, :]
                    g402_s[oi] = float(te_g2[ri, di]); g401_s[oi] = float(te_g1[ri, di])

        sgm = np.mean(gamma_folds, axis=0)
        for h in range(4):
            ah = a402_s[:, h, :]
            seed_head_rows.append({
                "seed": int(seed), "head": f"Head {h}", "gamma_seed_mean": float(sgm[h]),
                "rare_lt1pct": float(((ah[obs_rare] * rare1_m[obs_rare]).sum(axis=1) / rare1_m[obs_rare].sum(axis=1)).mean()),
                "low_1_5pct": float(((ah[obs_low] * low15_m[obs_low]).sum(axis=1) / low15_m[obs_low].sum(axis=1)).mean()),
                "common_ge5pct": float(((ah[obs_common] * comm5_m[obs_common]).sum(axis=1) / comm5_m[obs_common].sum(axis=1)).mean()),
                "wild_type": float(((ah[obs_wt] * wt_mask[obs_wt]).sum(axis=1) / wt_mask[obs_wt].sum(axis=1)).mean()),
            })
        gs = pd.DataFrame({"drug": oof_ref["drug"], "gene_class": oof_ref["gene_class"], "g402": g402_s, "g401": g401_s}).groupby(["gene_class", "drug"], as_index=False).mean()
        gs["seed"] = int(seed); seed_gate_rows.append(gs)

    sh_df = pd.DataFrame(seed_head_rows)
    pd.DataFrame([{"head": h, "n_seeds": len(g), **{f"{c}_mean": round(float(g[c].mean()), 6) for c in ("gamma_seed_mean", "rare_lt1pct", "low_1_5pct", "common_ge5pct", "wild_type")}, **{f"{c}_seed_sd": round(float(g[c].std(ddof=1)), 6) for c in ("gamma_seed_mean", "rare_lt1pct", "low_1_5pct", "common_ge5pct", "wild_type")}} for h, g in sh_df.groupby("head")]).to_csv(args.out_dir / "head_specialization_seed_uncertainty.csv", index=False)
    pd.concat(seed_gate_rows, ignore_index=True).groupby(["gene_class", "drug"], as_index=False).agg(gate_402_seed_mean=("g402", "mean"), gate_402_seed_sd=("g402", lambda s: float(np.std(s, ddof=1))), gate_401_seed_mean=("g401", "mean"), gate_401_seed_sd=("g401", lambda s: float(np.std(s, ddof=1)))).to_csv(args.out_dir / "context_gate_seed_uncertainty.csv", index=False)

    ns = float(len(p3.SEEDS))
    a402_m, a401_m = (attn_402_sum / ns).mean(axis=1), attn_401_sum / ns
    om = oof_ref[["uid", "drug", "sequence_hash_md5", "label"]].copy()
    om["n_drm_mut"] = om["uid"].map(rarity_df["n_drm_mut"]).astype(int); om["n_mut"] = om["uid"].map(rarity_df["n_mut"]).astype(int)
    om["rt184_aa"], om["rt103_aa"] = rt184_aa, rt103_aa

    rng = np.random.default_rng(BOOT_SEED)
    unp = []
    for hname, acol, maa, waa, p0, dlist in [("M184V", "rt184_aa", "V", "M", 183, ["3TC", "ABC", "TDF", "AZT", "EFV", "NVP"]), ("K103N", "rt103_aa", "N", "K", 102, ["EFV", "NVP", "ETR", "RPV", "3TC", "TDF"])]:
        for d in dlist:
            dm = (om["drug"] == d).to_numpy(); sb = om.loc[dm].copy(); sb["orig_idx"] = np.flatnonzero(dm)
            for ml, amat in [("EXP402_Head_Mean", a402_m), ("EXP401_SingleHead", a401_m)]:
                sub = sb.copy(); sub["attn"] = amat[sub["orig_idx"].to_numpy(), p0]
                for gname, aa_t in [("carrier", maa), ("wild_type", waa)]:
                    gd = sub[sub[acol] == aa_t].groupby("sequence_hash_md5", as_index=False).agg(attn=("attn", "mean"), res=("label", "mean"), n_drm=("n_drm_mut", "mean"), n_mut=("n_mut", "mean"))
                    mv, lo, hi, q25, q75 = _cluster_boot_ci(gd["attn"].to_numpy(), rng)
                    unp.append({"hotspot": hname, "drug": d, "model": ml, "group": gname, "n_seq_clusters": len(gd), "resistant_rate": round(float(gd["res"].mean()), 4), "mean_drm_mut": round(float(gd["n_drm"].mean()), 2), "mean_total_mut": round(float(gd["n_mut"].mean()), 2), "mean_attn": round(mv, 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6), "median_attn": round(float(gd["attn"].median()), 6), "iqr_q25": round(q25, 6), "iqr_q75": round(q75, 6)})
    pd.DataFrame(unp).to_csv(args.out_dir / "hotspot_unpaired_ci.csv", index=False)

    prows = []
    for hname, acol, maa, p0, pairs in [("M184V", "rt184_aa", "V", 183, [("3TC", "AZT"), ("3TC", "TDF"), ("ABC", "AZT"), ("3TC", "EFV")]), ("K103N", "rt103_aa", "N", 102, [("EFV", "ETR"), ("EFV", "RPV"), ("NVP", "ETR"), ("NVP", "RPV"), ("EFV", "3TC")])]:
        for dt, dc in pairs:
            for ml, amat in [("EXP402_Head_Mean", a402_m), ("EXP401_SingleHead", a401_m)]:
                mt, mc = (om["drug"] == dt) & (om[acol] == maa), (om["drug"] == dc) & (om[acol] == maa)
                st = om.loc[mt, ["sequence_hash_md5", "label"]].copy(); st["attn"] = amat[np.flatnonzero(mt.to_numpy()), p0]; gt = st.groupby("sequence_hash_md5").agg(attn=("attn", "mean"), res=("label", "mean"))
                sc = om.loc[mc, ["sequence_hash_md5", "label"]].copy(); sc["attn"] = amat[np.flatnonzero(mc.to_numpy()), p0]; gc = sc.groupby("sequence_hash_md5").agg(attn=("attn", "mean"), res=("label", "mean"))
                com = gt.index.intersection(gc.index)
                vt, vc = gt.loc[com, "attn"].to_numpy(), gc.loc[com, "attn"].to_numpy()
                md, lo, hi, q25, q75 = _cluster_boot_ci(vt - vc, rng); _, pw = wilcoxon(vt, vc, alternative="two-sided")
                prows.append({"hotspot": hname, "target_drug": dt, "comparator_drug": dc, "pair_label": f"{dt} − {dc}", "model": ml, "n_paired_seq_clusters": len(com), "target_res_rate": round(float(gt.loc[com, "res"].mean()), 4), "comp_res_rate": round(float(gc.loc[com, "res"].mean()), 4), "target_mean_attn": round(float(vt.mean()), 6), "comp_mean_attn": round(float(vc.mean()), 6), "mean_delta": round(md, 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6), "median_delta": round(float(np.median(vt - vc)), 6), "iqr_q25": round(q25, 6), "iqr_q75": round(q75, 6), "wilcoxon_p": round(float(pw), 8)})
    pdf = pd.DataFrame(prows); pdf["wilcoxon_holm_p"] = p3.p2.holm_adjust(pdf["wilcoxon_p"].tolist())
    pdf.to_csv(args.out_dir / "hotspot_paired_specificity_ci.csv", index=False)
    logger.info("Computed uncertainty tables cleanly in %.2fs.", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
