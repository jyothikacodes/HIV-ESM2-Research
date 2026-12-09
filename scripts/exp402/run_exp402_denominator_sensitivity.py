#!/usr/bin/env python3
"""
Portable Mutation-Frequency Denominator Sensitivity Analysis for EXP-402 vs. EXP-401.

Tier-2 script comparing primary panel-row outer-train frequencies against:
  - `unique_seq` (deduplicated by `sequence_hash_md5` per gene in outer train)
  - `unique_isolate` (deduplicated by `canonical_isolate_id` per gene in outer train)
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
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.data.joint_dataset import (
    AA_TO_IDX,
    HIV_PROTEASE_REFERENCE,
    HIV_RT_REFERENCE,
    compute_fold_mutation_frequencies,
)
from src.interpretability.drm_annotations import PI_DRM_ALL, RT_DRM_ALL
from src.utilities.paths import get_processed_dir, get_splits_dir
from src.utilities.trainer_core import load_unified_track_table
import run_exp402_rare_mutation_eval as p2


def build_rarity_for_denominator(
    df_track: pd.DataFrame,
    panels: Dict[str, dict],
    mode: str,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    dedup_col = "sequence_hash_md5" if mode == "unique_seq" else "canonical_isolate_id"
    records = []
    denom_stats: Dict[str, dict] = {}
    for fold_id in sorted(df_track["fold"].unique().tolist()):
        tr = df_track[df_track["fold"] != fold_id]
        te = df_track[df_track["fold"] == fold_id]
        assert set(tr["sequence_hash_md5"]).isdisjoint(set(te["sequence_hash_md5"]))
        assert set(tr["canonical_isolate_id"]).isdisjoint(set(te["canonical_isolate_id"]))

        tr_pi = tr[tr["gene_class"] == "PI"].drop_duplicates(subset=[dedup_col])
        tr_rt = tr[tr["gene_class"].isin(["NRTI", "NNRTI"])].drop_duplicates(subset=[dedup_col])
        denom_stats[f"fold{fold_id}"] = {"pi_denom": int(len(tr_pi)), "rt_denom": int(len(tr_rt))}

        pi_freq = compute_fold_mutation_frequencies([panels["PI"]["sequences"][int(r["sample_idx"])] for _, r in tr_pi.iterrows()], HIV_PROTEASE_REFERENCE)
        rt_freq = compute_fold_mutation_frequencies([panels[str(r["gene_class"])]["sequences"][int(r["sample_idx"])] for _, r in tr_rt.iterrows()], HIV_RT_REFERENCE)

        for _, r in te.iterrows():
            gc = str(r["gene_class"])
            seq = panels[gc]["sequences"][int(r["sample_idx"])]
            ref = HIV_PROTEASE_REFERENCE if gc == "PI" else HIV_RT_REFERENCE
            freq_mat = pi_freq if gc == "PI" else rt_freq
            drm_set = PI_DRM_ALL if gc == "PI" else RT_DRM_ALL
            all_freqs = [float(freq_mat[pos0, AA_TO_IDX[aa]]) for pos0, (aa, ref_aa) in enumerate(zip(seq, ref)) if aa != ref_aa]
            drm_freqs = [float(freq_mat[pos0, AA_TO_IDX[aa]]) for pos0, (aa, ref_aa) in enumerate(zip(seq, ref)) if aa != ref_aa and (pos0 + 1) in drm_set]
            min_all = min(all_freqs) if all_freqs else np.nan
            min_drm = min(drm_freqs) if drm_freqs else np.nan
            records.append({
                "uid": str(r["uid"]),
                "has_any_mut_unseen": bool(all_freqs and min_all == 0.0),
                "has_any_mut_0_to_1pct": bool(all_freqs and 0.0 < min_all < 0.01),
                "has_any_mut_lt_1pct": bool(all_freqs and min_all < 0.01),
                "has_any_mut_lt_5pct": bool(all_freqs and min_all < 0.05),
                "has_drm_mut_lt_1pct": bool(drm_freqs and min_drm < 0.01),
                "has_drm_mut_ge_1pct_only": bool(drm_freqs and min_drm >= 0.01),
                "has_drm_mut_lt_5pct": bool(drm_freqs and min_drm < 0.05),
                "has_drm_mut_ge_5pct_only": bool(drm_freqs and min_drm >= 0.05),
            })
    return pd.DataFrame(records), denom_stats


_CTX = None


def _worker(job):
    base_df, p402_s, p401_s, p402_e, p401_e, prim_ids, drm_ids = _CTX
    denom_mode, idx_s, s_id, s_desc, mask, is_ens = job
    b_seed = p2.BOOT_SEED + (2100 if denom_mode == "unique_seq" else 3100) + (100 if is_ens else 0) + idx_s
    res = p2.paired_cluster_bootstrap_stratum(base_df, p402_e if is_ens else p402_s, p401_e if is_ens else p401_s, mask, n_boot=p2.N_BOOT, seed=b_seed)
    fam = "primary_all_mut_thresholds" if s_id in prim_ids else ("drm_mut_thresholds" if s_id in drm_ids else "exploratory_subgroups")
    return {"denominator": denom_mode, "stratum_id": s_id, "stratum_desc": s_desc, "family": fam, "regime": ("5-Seed Ensemble" if is_ens else "5-Seed Mean"), **res}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mutation-frequency denominator sensitivity analysis (Tier-2).")
    p.add_argument("--splits-dir", type=Path, default=None)
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--exp401-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp401" / "predictions")
    p.add_argument("--exp402-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "predictions")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "rare_mutation")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sdir = get_splits_dir(args.splits_dir)
    pdir = get_processed_dir(args.processed_dir)
    rare_ann_path = args.out_dir / "sample_rarity_annotations.csv"
    rare_boot_path = args.out_dir / "rare_mutation_paired_bootstrap.csv"
    for req, msg in (
        (sdir, "unified splits"),
        (pdir, "processed panels"),
        (args.exp401_oof_dir, "EXP-401 OOFs"),
        (args.exp402_oof_dir, "EXP-402 OOFs"),
        (rare_ann_path, "run_exp402_rare_mutation_eval outputs"),
    ):
        if not req.exists():
            print(f"Missing Tier-2 input ({msg}): {req}\nSee results/exp402/rare_mutation/ for published aggregate tables.", file=sys.stderr)
            return 2

    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("denom_sens")
    df_track = load_unified_track_table("track_b", splits_dir=sdir)
    panels = p2.load_panel_sequences(pdir)
    oofs_401, oofs_402 = p2.load_aligned_oofs(args.exp401_oof_dir, args.exp402_oof_dir, logger)
    panel_ann = pd.read_csv(rare_ann_path)
    panel_ann["has_any_mut_0_to_1pct"] = panel_ann["all_mut_band"] == "rare_0_to_1pct"
    panel_boot = pd.read_csv(rare_boot_path)
    base_oof = oofs_402["ensemble"].copy()

    seq_ann, seq_stats = build_rarity_for_denominator(df_track, panels, "unique_seq")
    iso_ann, iso_stats = build_rarity_for_denominator(df_track, panels, "unique_isolate")

    p_m, s_m, i_m = panel_ann.set_index("uid"), seq_ann.set_index("uid"), iso_ann.set_index("uid")
    overlap_rows = []
    for s_id, col in [("all_mut_lt_1pct", "has_any_mut_lt_1pct"), ("all_mut_lt_5pct", "has_any_mut_lt_5pct"), ("all_mut_unseen_0pct", "has_any_mut_unseen"), ("all_mut_0_to_1pct", "has_any_mut_0_to_1pct"), ("drm_mut_lt_1pct", "has_drm_mut_lt_1pct"), ("drm_mut_lt_5pct", "has_drm_mut_lt_5pct")]:
        vp = p_m[col].to_numpy(dtype=bool)
        vp_o = base_oof["uid"].map(p_m[col]).to_numpy(dtype=bool)
        for cname, alt_m in [("unique_seq", s_m), ("unique_isolate", i_m)]:
            va = alt_m.loc[p_m.index, col].to_numpy(dtype=bool)
            va_o = base_oof["uid"].map(alt_m[col]).to_numpy(dtype=bool)
            overlap_rows.append({
                "stratum_id": s_id, "alt_denominator": cname,
                "n_samples_panel_row": int(vp.sum()), "n_samples_alt": int(va.sum()),
                "delta_samples": int(va.sum()) - int(vp.sum()),
                "sample_jaccard": round(int((vp & va).sum()) / max(int((vp | va).sum()), 1), 5),
                "sample_agreement_pct": round(100.0 * float((vp == va).mean()), 3),
                "n_obs_panel_row": int(vp_o.sum()), "n_obs_alt": int(va_o.sum()),
                "obs_agreement_pct": round(100.0 * float((vp_o == va_o).mean()), 3),
            })
    pd.DataFrame(overlap_rows).to_csv(args.out_dir / "rare_mutation_denominator_overlap.csv", index=False)

    p402_s = [oofs_402[str(s)]["prob"].to_numpy(dtype=np.float64) for s in p2.SEEDS]
    p401_s = [oofs_401[str(s)]["prob"].to_numpy(dtype=np.float64) for s in p2.SEEDS]
    p402_e = [oofs_402["ensemble"]["prob"].to_numpy(dtype=np.float64)]
    p401_e = [oofs_401["ensemble"]["prob"].to_numpy(dtype=np.float64)]
    prim_ids = {"all_mut_lt_1pct", "all_mut_ge_1pct", "all_mut_lt_5pct", "all_mut_ge_5pct"}
    drm_ids = {"drm_mut_lt_1pct", "drm_mut_ge_1pct_only", "drm_mut_lt_5pct", "drm_mut_ge_5pct_only"}

    jobs = []
    for mode_name, ann_df in [("unique_seq", seq_ann), ("unique_isolate", iso_ann)]:
        amap = ann_df.set_index("uid")
        sdefs = [
            ("all_mut_lt_1pct", "Any non-ref mutation < 1% in outer train", base_oof["uid"].map(amap["has_any_mut_lt_1pct"]).to_numpy(dtype=bool)),
            ("all_mut_ge_1pct", "No mutation < 1% (>=1% or WT)", ~base_oof["uid"].map(amap["has_any_mut_lt_1pct"]).to_numpy(dtype=bool)),
            ("all_mut_lt_5pct", "Any non-ref mutation < 5% in outer train", base_oof["uid"].map(amap["has_any_mut_lt_5pct"]).to_numpy(dtype=bool)),
            ("all_mut_ge_5pct", "No mutation < 5% (>=5% or WT)", ~base_oof["uid"].map(amap["has_any_mut_lt_5pct"]).to_numpy(dtype=bool)),
            ("all_mut_unseen_0pct", "Unseen mutation (0% in outer train)", base_oof["uid"].map(amap["has_any_mut_unseen"]).to_numpy(dtype=bool)),
            ("all_mut_0_to_1pct", "Rare mutation (0% < freq < 1%)", base_oof["uid"].map(amap["has_any_mut_0_to_1pct"]).to_numpy(dtype=bool)),
            ("drm_mut_lt_1pct", "Known DRM position mutation < 1%", base_oof["uid"].map(amap["has_drm_mut_lt_1pct"]).to_numpy(dtype=bool)),
            ("drm_mut_ge_1pct_only", "DRM+ samples with all DRMs >= 1%", base_oof["uid"].map(amap["has_drm_mut_ge_1pct_only"]).to_numpy(dtype=bool)),
            ("drm_mut_lt_5pct", "Known DRM position mutation < 5%", base_oof["uid"].map(amap["has_drm_mut_lt_5pct"]).to_numpy(dtype=bool)),
            ("drm_mut_ge_5pct_only", "DRM+ samples with all DRMs >= 5%", base_oof["uid"].map(amap["has_drm_mut_ge_5pct_only"]).to_numpy(dtype=bool)),
        ]
        for idx_s, (sid, desc, mask) in enumerate(sdefs):
            jobs.extend([(mode_name, idx_s, sid, desc, mask, False), (mode_name, idx_s, sid, desc, mask, True)])

    global _CTX
    _CTX = (base_oof, p402_s, p401_s, p402_e, p401_e, prim_ids, drm_ids)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
        alt_df = pd.DataFrame(list(ex.map(_worker, jobs)))

    alt_df["auroc_holm_p"] = np.nan
    alt_df["auprc_holm_p"] = np.nan
    for (_, _, _), grp in alt_df.groupby(["denominator", "family", "regime"]):
        alt_df.loc[grp.index, "auroc_holm_p"] = p2.holm_adjust(grp["auroc_p_boot_plus1"].tolist())
        alt_df.loc[grp.index, "auprc_holm_p"] = p2.holm_adjust(grp["auprc_p_boot_plus1"].tolist())
    alt_df["auroc_holm_sig_005"] = alt_df["auroc_holm_p"] < 0.05

    prim_sub = panel_boot[panel_boot["stratum_id"].isin(set(alt_df["stratum_id"]))].copy()
    prim_sub.insert(0, "denominator", "panel_row_primary")
    comb_df = pd.concat([prim_sub, alt_df[prim_sub.columns]], axis=0, ignore_index=True).sort_values(["stratum_id", "regime", "denominator"]).reset_index(drop=True)
    comb_df.to_csv(args.out_dir / "rare_mutation_denominator_sensitivity.csv", index=False)

    prov = {
        "script": "scripts/exp402/run_exp402_denominator_sensitivity.py",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "n_boot": p2.N_BOOT,
        "boot_seed_base": p2.BOOT_SEED,
        "unique_seq_denominators": seq_stats,
        "unique_isolate_denominators": iso_stats,
        "duration_s": round(time.time() - t0, 2),
    }
    (args.out_dir / "denominator_sensitivity_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
