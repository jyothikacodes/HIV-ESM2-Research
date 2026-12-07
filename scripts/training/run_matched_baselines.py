#!/usr/bin/env python3
"""
Portable matched-baseline runner for EXP-401 fair comparison protocol:
  - M01_Matched: 18 per-drug AdaptiveFusionESM2 models under identical unified splits
  - M06Max_Matched: StandardScaler + balanced LogisticRegression on pooled_max ESM-2
  - M07_Matched: Binary mutation-matrix XGBClassifier (5 seeds)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.joint_dataset import load_source_panels
from src.interpretability.mechanism_decomposition import count_trainable_parameters
from src.models.matched_baselines import (
    AdaptiveFusionESM2Matched,
    run_m01_matched_outer_cv,
    run_m06_max_matched,
    run_m07_xgb_matched,
)
from src.utilities.paths import (
    get_embeddings_dir,
    get_output_dir,
    get_processed_dir,
    get_ref_embeddings_dir,
    get_splits_dir,
)


def run_preflight_check() -> dict:
    """Verify M01_Matched parameter count (`1,558,788`) and forward pass on CPU."""
    torch.manual_seed(42)
    mdl = AdaptiveFusionESM2Matched(input_dim=1280, n_drugs=18, drug_dim=32, attention_hidden_dim=256, summary_dim=16, fusion_dim=256)
    n_params = count_trainable_parameters(mdl)
    assert n_params == 1558788, f"AdaptiveFusionESM2Matched params {n_params} != 1,558,788"

    bs, seq_len = 3, 99
    logits, regs, attn = mdl(
        torch.randn(bs, seq_len, 1280),
        torch.randn(bs, seq_len, 1280),
        torch.zeros(bs, dtype=torch.long),
        torch.zeros(bs, 16),
        rarity_weights=torch.ones(bs, seq_len),
        mutation_mask=torch.ones(bs, seq_len),
    )
    assert logits.shape == (bs, 1) and regs.shape == (bs, 1) and attn.shape == (bs, seq_len)
    return {"preflight_status": "PASS", "m01_matched_per_drug_params": n_params}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run EXP-401 matched baselines (M01_Matched, M06Max_Matched, M07_Matched).")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "exp401_config.json")
    p.add_argument("--baseline", choices=["M01_Matched", "M06Max_Matched", "M07_Matched", "ALL"], default="ALL")
    p.add_argument("--track", choices=["track_b", "track_a", "ALL"], default="track_b")
    p.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--splits-dir", type=Path, default=None)
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--embeddings-dir", type=Path, default=None)
    p.add_argument("--ref-embeddings-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--preflight-check", action="store_true")
    p.add_argument("--execute-approved", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.preflight_check:
        print(json.dumps(run_preflight_check(), indent=2))
        return 0

    if not args.execute_approved:
        print(
            "Dry check mode: pass --preflight-check for CPU baseline verification,\n"
            "or --execute-approved once prepared splits and embeddings are available."
        )
        return 0

    cfg_bytes = args.config.read_bytes()
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    seeds: List[int] = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [int(s) for s in cfg["seeds"]]
    )
    tracks = ("track_b", "track_a") if args.track == "ALL" else (args.track,)
    targets = ["M01_Matched", "M06Max_Matched", "M07_Matched"] if args.baseline == "ALL" else [args.baseline]
    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    out_dir = get_output_dir(args.output_dir)
    sdir = get_splits_dir(args.splits_dir)
    edir = get_embeddings_dir(args.embeddings_dir)
    panels = load_source_panels(
        cache_in_ram=True,
        processed_dir=get_processed_dir(args.processed_dir),
        embeddings_dir=edir,
        ref_embeddings_dir=get_ref_embeddings_dir(args.ref_embeddings_dir),
    )

    summaries = {}
    if "M06Max_Matched" in targets:
        summaries["M06Max_Matched"] = run_m06_max_matched(
            cfg=cfg, output_dir=out_dir, tracks=tracks, splits_dir=sdir,
            seed=42, config_sha256=cfg_sha, resume=not args.no_resume,
            force=args.force, embeddings_dir=edir,
        )
    if "M07_Matched" in targets:
        summaries["M07_Matched"] = run_m07_xgb_matched(
            cfg=cfg, output_dir=out_dir, tracks=tracks, seeds=seeds,
            panels=panels, splits_dir=sdir, config_sha256=cfg_sha,
            resume=not args.no_resume, force=args.force,
        )
    if "M01_Matched" in targets:
        summaries["M01_Matched"] = run_m01_matched_outer_cv(
            cfg=cfg, config_sha256=cfg_sha, output_dir=out_dir, tracks=tracks,
            seeds=seeds, device=dev, panels=panels, splits_dir=sdir,
            resume=not args.no_resume, force=args.force,
        )
    print(json.dumps(summaries, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
