#!/usr/bin/env python3
"""
Portable multi-seed outer cross-validation training script for EXP401_Joint and
JointSharedNoDrugControl.

Supports:
  - --preflight-check: CPU-safe forward/backward/parameter/masking smoke verification
    requiring zero external datasets or checkpoints.
  - --execute-approved: Runs reproducible 5-seed outer CV on prepared processed data,
    ESM-2 embeddings, and unified splits.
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
from src.models.joint_multidrug import (
    JointMultidrugModel,
    JointSharedNoDrugControl,
    masked_multitask_loss,
)
from src.utilities.paths import (
    get_embeddings_dir,
    get_output_dir,
    get_processed_dir,
    get_ref_embeddings_dir,
    get_splits_dir,
)
from src.utilities.trainer_core import run_joint_outer_cv


def run_preflight_check(cfg: dict) -> dict:
    """Verify exact parameter counts, masked loss, gradient finiteness, and forward shapes on CPU."""
    torch.manual_seed(42)
    m_cfg = cfg["model"]
    joint = JointMultidrugModel(
        d_in=m_cfg["d_in"], d_model=m_cfg["d_model"], n_heads=m_cfg["n_heads"],
        d_ff=m_cfg["d_ff"], max_len=m_cfg["max_seq_len"], num_drugs=m_cfg["num_drugs"],
        num_classes=m_cfg["num_classes"], num_genes=m_cfg["num_genes"],
        dropout=m_cfg["dropout"], gamma_init=m_cfg["gamma_init"],
    )
    ctrl = JointSharedNoDrugControl(
        d_in=m_cfg["d_in"], d_model=m_cfg["d_model"], n_heads=m_cfg["n_heads"],
        d_ff=m_cfg["d_ff"], max_len=m_cfg["max_seq_len"], num_drugs=m_cfg["num_drugs"],
        num_genes=m_cfg["num_genes"], dropout=m_cfg["dropout"],
    )
    n_joint = count_trainable_parameters(joint)
    n_ctrl = count_trainable_parameters(ctrl)
    assert n_joint == 1915011, f"EXP401_Joint params {n_joint} != 1,915,011"
    assert n_ctrl == 1260068, f"JointSharedNoDrugControl params {n_ctrl} != 1,260,068"

    bs, seq_len = 4, 99
    e_seq = torch.randn(bs, seq_len, m_cfg["d_in"])
    e_ref = torch.randn(bs, seq_len, m_cfg["d_in"])
    attn_mask = torch.ones(bs, seq_len, dtype=torch.bool)
    mut_mask = torch.zeros(bs, seq_len)
    mut_mask[:, 5] = 1.0
    rare_weights = torch.ones(bs, seq_len)
    gene_id = torch.zeros(bs, dtype=torch.long)
    y_bin = torch.randint(0, 2, (bs, m_cfg["num_drugs"])).float()
    y_fc = torch.rand(bs, m_cfg["num_drugs"]) * 5.0 + 0.5
    label_mask = torch.zeros(bs, m_cfg["num_drugs"])
    label_mask[:, :8] = 1.0

    for name, mdl in [("EXP401_Joint", joint), ("JointSharedNoDrugControl", ctrl)]:
        mdl.train()
        logits, regs = mdl(e_seq, e_ref, mut_mask, gene_id, residue_mask=attn_mask, rare_weights=rare_weights)
        assert logits.shape == (bs, m_cfg["num_drugs"]), f"{name} logits shape mismatch"
        assert regs.shape == (bs, m_cfg["num_drugs"]), f"{name} regs shape mismatch"
        loss, _ = masked_multitask_loss(logits, regs, y_bin, y_fc, label_mask)
        assert torch.isfinite(loss), f"{name} non-finite loss"
        loss.backward()
        grad_ok = all(torch.isfinite(p.grad).all() for p in mdl.parameters() if p.grad is not None)
        assert grad_ok, f"{name} non-finite gradients"

    return {
        "preflight_status": "PASS",
        "exp401_joint_params": n_joint,
        "joint_shared_no_drug_control_params": n_ctrl,
        "loss_value": round(float(loss.detach().item()), 6),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train EXP401_Joint and JointSharedNoDrugControl via unified outer CV.")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "exp401_config.json", help="Experiment JSON config")
    p.add_argument("--model", choices=["EXP401_Joint", "JointSharedNoDrugControl", "ALL"], default="EXP401_Joint")
    p.add_argument("--track", choices=["track_b", "track_a", "ALL"], default="track_b")
    p.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list (default from config)")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for checkpoints/predictions/logs")
    p.add_argument("--splits-dir", type=Path, default=None, help="Unified split manifests directory")
    p.add_argument("--processed-dir", type=Path, default=None, help="Processed panel CSV/FASTA directory")
    p.add_argument("--embeddings-dir", type=Path, default=None, help="Pre-extracted ESM-2 embeddings directory")
    p.add_argument("--ref-embeddings-dir", type=Path, default=None, help="Reference ESM-2 embeddings directory")
    p.add_argument("--device", type=str, default="auto", help="Compute device: auto, cpu, or cuda:0")
    p.add_argument("--no-resume", action="store_true", help="Disable resuming from existing validated checkpoints/OOFs")
    p.add_argument("--force", action="store_true", help="Overwrite existing fold/seed outputs")
    p.add_argument("--preflight-check", action="store_true", help="Run CPU architecture/gradient smoke verification and exit")
    p.add_argument("--execute-approved", action="store_true", help="Required flag to launch multi-seed training")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg_bytes = args.config.read_bytes()
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    cfg = json.loads(cfg_bytes.decode("utf-8"))

    if args.preflight_check:
        res = run_preflight_check(cfg)
        print(json.dumps(res, indent=2))
        return 0

    if not args.execute_approved:
        print(
            "Dry check mode: pass --preflight-check for offline architecture verification,\n"
            "or pass --execute-approved once processed data, embeddings, and unified splits are ready."
        )
        return 0

    seeds: List[int] = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [int(s) for s in cfg["seeds"]]
    )
    models = ["EXP401_Joint", "JointSharedNoDrugControl"] if args.model == "ALL" else [args.model]
    tracks = ("track_b", "track_a") if args.track == "ALL" else (args.track,)
    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    panels = load_source_panels(
        cache_in_ram=True,
        processed_dir=get_processed_dir(args.processed_dir),
        embeddings_dir=get_embeddings_dir(args.embeddings_dir),
        ref_embeddings_dir=get_ref_embeddings_dir(args.ref_embeddings_dir),
    )
    out_dir = get_output_dir(args.output_dir)
    sdir = get_splits_dir(args.splits_dir)

    all_summaries = {}
    for m_key in models:
        all_summaries[m_key] = run_joint_outer_cv(
            model_key=m_key,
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
    print(json.dumps(all_summaries, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
