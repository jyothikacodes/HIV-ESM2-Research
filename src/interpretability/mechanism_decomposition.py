"""
Verified ablation decomposition & architectural inspection utilities.

Note on scope:
  EXP-401 Stage 2 verified mechanistic separation through matched ablation
  comparisons (`M01_Matched` -> `JointSharedNoDrugControl` -> `EXP401_Joint`)
  rather than saving per-residue attribution maps or Integrated Gradients over
  the 80 neural checkpoints. This module therefore computes verified causal
  decompositions directly from audited per-drug evaluation CSVs without
  fabricating unsupported biological residue attributions.
"""

import pandas as pd
import torch.nn as nn


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total trainable scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_per_drug_causal_decomposition(
    per_drug_df: pd.DataFrame,
    track: str = "track_b",
    regime: str = "5-Seed Mean +/- SD",
) -> pd.DataFrame:
    """
    Decompose per-drug AUROC gains on unified splits into:
      - Shared-backbone effect: `JointSharedNoDrugControl - M01_Matched`
      - Drug-conditioning effect: `EXP401_Joint - JointSharedNoDrugControl`
      - Total joint effect: `EXP401_Joint - M01_Matched`
    """
    track_df = per_drug_df[per_drug_df["track"] == track].copy()
    bases = ("M01_Matched", "JointSharedNoDrugControl", "EXP401_Joint")
    target_labels = [f"{b} [{regime}]" for b in bases]
    if set(target_labels).issubset(set(track_df["model"].unique())):
        sub = track_df[track_df["model"].isin(target_labels)]
        piv = sub.pivot(index="drug", columns="model", values="roc_auc")
        m01_s = piv[f"M01_Matched [{regime}]"]
        ctrl_s = piv[f"JointSharedNoDrugControl [{regime}]"]
        jnt_s = piv[f"EXP401_Joint [{regime}]"]
    elif "Mean" in regime:
        def _mean_series(base: str) -> pd.Series:
            sub_b = track_df[track_df["model"].str.startswith(f"{base} [Seed ")]
            return sub_b.groupby("drug")["roc_auc"].mean()

        m01_s = _mean_series("M01_Matched")
        ctrl_s = _mean_series("JointSharedNoDrugControl")
        jnt_s = _mean_series("EXP401_Joint")
    else:
        raise ValueError(f"Requested regime {regime!r} not found in per_drug_df['model']")

    drugs = jnt_s.index.tolist()
    m01_vals = m01_s.reindex(drugs).values
    ctrl_vals = ctrl_s.reindex(drugs).values
    jnt_vals = jnt_s.reindex(drugs).values

    out = pd.DataFrame({
        "drug": drugs,
        "m01_auc": m01_vals,
        "control_auc": ctrl_vals,
        "joint_auc": jnt_vals,
        "shared_backbone_delta": (ctrl_vals - m01_vals).round(5),
        "drug_conditioning_delta": (jnt_vals - ctrl_vals).round(5),
        "total_joint_delta": (jnt_vals - m01_vals).round(5),
    })
    return out.sort_values("total_joint_delta", ascending=False).reset_index(drop=True)
