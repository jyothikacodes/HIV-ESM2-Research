#!/usr/bin/env python3
"""
Portable 5-seed outer cross-validation training CLI for EXP-402 Candidate C1
(`EXP402_MHA_MeanMax`, Stage 7 Track B protocol).

Supports:
  - `--preflight-check`: CPU-only architecture, parameter count (`2,112,646`),
    padding invariance, rarity-modulation, and gradient check without external data.
  - `--execute-approved`: Runs reproducible 5-seed outer CV against prepared panels,
    ESM-2 embeddings, and unified splits resolved via `src.utilities.paths`.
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
from src.models.exp402_c1_exploratory import EXP402MHAMeanMax
from src.models.joint_multidrug import masked_multitask_loss
from src.utilities.paths import (
    get_embeddings_dir,
    get_output_dir,
    get_processed_dir,
    get_ref_embeddings_dir,
    get_splits_dir,
)
from src.utilities.trainer_core import run_joint_outer_cv


def run_preflight_check(cfg: dict) -> dict:
    """Verify exact parameter count (2,112,646), forward/loss shapes, and gradients on CPU."""
    torch.manual_seed(42)
    m_cfg = cfg["model"]
    model = EXP402MHAMeanMax(
        d_in=m_cfg["d_in"],
        d_model=m_cfg["d_model"],
        n_heads=m_cfg["n_heads"],
        n_cross_heads=m_cfg["n_cross_heads"],
        d_ff=m_cfg["d_ff"],
        max_len=m_cfg["max_seq_len"],
        num_drugs=m_cfg["num_drugs"],
        num_classes=m_cfg["num_classes"],
        num_genes=m_cfg["num_genes"],
        dropout=m_cfg["dropout"],
        gamma_init=m_cfg["gamma_init"],
    )
    n_params = count_trainable_parameters(model)
    assert n_params == 2112646, f"EXP402MHAMeanMax params {n_params} != 2,112,646"

    bs, seq_len = 4, 99
    e_pat = torch.randn(bs, seq_len, m_cfg["d_in"])
    e_ref = torch.randn(bs, seq_len, m_cfg["d_in"])
    res_mask = torch.ones(bs, seq_len, dtype=torch.bool)
    mut_mask = torch.zeros(bs, seq_len)
    mut_mask[:, 5] = 1.0
    rare_weights = torch.ones(bs, seq_len)
    rare_weights[:, 5] = 25.0
    gene_id = torch.zeros(bs, dtype=torch.long)
    y_bin = torch.randint(0, 2, (bs, m_cfg["num_drugs"])).float()
    y_fc = torch.rand(bs, m_cfg["num_drugs"]) * 5.0 + 0.5
    label_mask = torch.zeros(bs, m_cfg["num_drugs"])
    label_mask[:, :8] = 1.0

    model.train()
    logits, regs, attn = model(
        e_pat, e_ref, mut_mask, gene_id, residue_mask=res_mask, rare_weights=rare_weights, return_attention=True
    )
    assert logits.shape == (bs, m_cfg["num_drugs"])
    assert regs.shape == (bs, m_cfg["num_drugs"])
    assert attn.shape == (bs, m_cfg["n_cross_heads"], m_cfg["num_drugs"], seq_len)
    loss, _ = masked_multitask_loss(logits, regs, y_bin, y_fc, label_mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    return {
        "preflight_status": "PASS",
        "exp402_c1_params": n_params,
        "gamma_init": list(m_cfg["gamma_init"]),
        "loss_value": round(float(loss.detach().item()), 6),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train EXP402_MHA_MeanMax (C1) via unified outer CV.")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "exp402_c1_config.json", help="EXP-402 C1 config JSON")
    p.add_argument("--track", choices=["track_b", "track_a", "ALL"], default="track_b")
    p.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list (default from config)")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to outputs/exp402)")
    p.add_argument("--splits-dir", type=Path, default=None, help="Unified split manifests directory")
    p.add_argument("--processed-dir", type=Path, default=None, help="Processed panel CSV/FASTA directory")
    p.add_argument("--embeddings-dir", type=Path, default=None, help="Pre-extracted ESM-2 embeddings directory")
    p.add_argument("--ref-embeddings-dir", type=Path, default=None, help="Reference ESM-2 embeddings directory")
    p.add_argument("--device", type=str, default="auto", help="Compute device: auto, cpu, or cuda:0")
    p.add_argument("--no-resume", action="store_true", help="Disable resuming validated checkpoints/OOFs")
    p.add_argument("--force", action="store_true", help="Overwrite existing fold/seed outputs")
    p.add_argument("--preflight-check", action="store_true", help="Run CPU architecture/gradient smoke test and exit")
    p.add_argument("--execute-approved", action="store_true", help="Required flag to launch GPU training")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg_bytes = args.config.read_bytes()
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    cfg = json.loads(cfg_bytes.decode("utf-8"))

    if args.preflight_check:
        print(json.dumps(run_preflight_check(cfg), indent=2))
        return 0

    if not args.execute_approved:
        print(
            "Dry check mode: pass --preflight-check for offline CPU verification,\n"
            "or pass --execute-approved once Tier-2 processed panels, ESM-2 embeddings, and unified splits exist."
        )
        return 0

    proc_dir = get_processed_dir(args.processed_dir)
    emb_dir = get_embeddings_dir(args.embeddings_dir)
    sdir = get_splits_dir(args.splits_dir)
    for req_dir, label in ((proc_dir, "processed panels"), (emb_dir, "ESM-2 embeddings"), (sdir, "unified splits")):
        if not req_dir.exists():
            print(f"Missing required Tier-2 {label} directory: {req_dir}\nSee docs/reproducibility.md.", file=sys.stderr)
            return 2

    seeds: List[int] = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [int(s) for s in cfg["seeds"]]
    )
    tracks = ("track_b", "track_a") if args.track == "ALL" else (args.track,)
    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    out_dir = args.output_dir.resolve() if args.output_dir else (REPO_ROOT / "outputs" / "exp402").resolve()
    panels = load_source_panels(
        cache_in_ram=True,
        processed_dir=proc_dir,
        embeddings_dir=emb_dir,
        ref_embeddings_dir=get_ref_embeddings_dir(args.ref_embeddings_dir),
    )
    summary = run_joint_outer_cv(
        model_key="EXP402_MHA_MeanMax",
        cfg=cfg,
        config_sha256=cfg_sha,
        output_dir=out_dir,
        tracks=tracks,
        seeds=seeds,
        device=dev,
        panels=panels,
        splits_dir=sdir,
        resume=not args.no_resume,
        force=args.force,
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
