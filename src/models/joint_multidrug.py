"""
EXP-401 Primary Joint Multi-Drug Architecture (`JointMultidrugModel`),
Shared-Backbone No-Drug Ablation Control (`JointSharedNoDrugControl`), and
masked multitask loss.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.joint_dataset import DRUG_TO_CLASS_IDX


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding over residue coordinates (0..max_len-1)."""

    def __init__(self, d_model: int, max_len: int = 240) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, length: int) -> torch.Tensor:
        return self.pe[:, :length, :]


class ResidualFFN(nn.Module):
    """Post-LN feedforward block."""

    def __init__(self, d_model: int = 256, d_ff: int = 512, dropout: float = 0.15) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.fc2(self.drop(self.act(self.fc1(x)))))


class SharedSequenceEncoder(nn.Module):
    """
    Shared residue encoder across PI (99 aa) and RT (240 aa) proteins.
    Padded positions are masked out in self-attention and zeroed after encoding.
    """

    def __init__(
        self,
        d_in: int = 1280,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 512,
        max_len: int = 240,
        num_genes: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj_pat = nn.Linear(d_in, d_model)
        self.proj_diff = nn.Linear(d_in, d_model)
        self.proj_mut = nn.Linear(1, d_model)
        self.gene_embed = nn.Embedding(num_genes, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)

        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.ffn = ResidualFFN(d_model=d_model, d_ff=d_ff, dropout=dropout)

    def forward(
        self,
        e_pat: torch.Tensor,
        e_ref: torch.Tensor,
        mut_mask: torch.Tensor,
        gene_ids: torch.Tensor,
        residue_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = e_pat.shape
        if residue_mask is None:
            residue_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=e_pat.device)
        res_bool = residue_mask.bool()
        key_padding_mask = ~res_bool

        delta_e = e_pat - e_ref
        h = (
            self.proj_pat(e_pat)
            + self.proj_diff(delta_e)
            + self.proj_mut(mut_mask.unsqueeze(-1).float())
            + self.gene_embed(gene_ids).unsqueeze(1)
            + self.pos_enc(seq_len).to(dtype=e_pat.dtype, device=e_pat.device)
        )
        h = self.in_drop(self.in_norm(h))
        h = h * res_bool.unsqueeze(-1).to(h.dtype)

        attn_out, _ = self.self_attn(
            h, h, h, key_padding_mask=key_padding_mask, need_weights=False
        )
        h = self.attn_norm(h + attn_out)
        h = self.ffn(h)
        h = h * res_bool.unsqueeze(-1).to(h.dtype)
        return h


class JointMultidrugModel(nn.Module):
    """
    EXP-401 Joint Multi-Drug Architecture (1,915,011 trainable parameters):
    shared PR/RT encoder + hierarchical class+drug queries + rarity-modulated
    drug cross-attention + adaptive gating + shared conditioned readout trunk.
    """

    def __init__(
        self,
        d_in: int = 1280,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 512,
        max_len: int = 240,
        num_drugs: int = 18,
        num_classes: int = 3,
        num_genes: int = 2,
        dropout: float = 0.15,
        gamma_init: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_drugs = num_drugs
        self.encoder = SharedSequenceEncoder(
            d_in=d_in,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=max_len,
            num_genes=num_genes,
            dropout=dropout,
        )

        self.register_buffer(
            "drug_to_class_idx",
            torch.tensor(DRUG_TO_CLASS_IDX, dtype=torch.long),
            persistent=True,
        )
        self.drug_embed = nn.Embedding(num_drugs, d_model)
        self.class_embed = nn.Embedding(num_classes, d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.attn_drop = nn.Dropout(dropout)
        self.cross_norm = nn.LayerNorm(d_model)
        self.cross_ffn = ResidualFFN(d_model=d_model, d_ff=d_ff, dropout=dropout)

        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 3, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.Sigmoid(),
        )

        self.readout_trunk = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.binary_head = nn.Linear(d_model, 1)
        self.regression_head = nn.Linear(d_model, 1)

    def _get_drug_conditioning(self, drug_ids: torch.Tensor) -> torch.Tensor:
        class_ids = self.drug_to_class_idx[drug_ids]
        return self.drug_embed(drug_ids) + self.class_embed(class_ids)

    def forward(
        self,
        e_pat: torch.Tensor,
        e_ref: torch.Tensor,
        mut_mask: torch.Tensor,
        gene_ids: torch.Tensor,
        residue_mask: Optional[torch.Tensor] = None,
        rare_weights: Optional[torch.Tensor] = None,
        drug_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        bsz, seq_len, _ = e_pat.shape
        if residue_mask is None:
            residue_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=e_pat.device)
        res_bool = residue_mask.bool()
        res_float = res_bool.to(e_pat.dtype)

        h = self.encoder(e_pat, e_ref, mut_mask, gene_ids, residue_mask=res_bool)

        denom = res_float.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_global = (h * res_float.unsqueeze(-1)).sum(dim=1) / denom

        if drug_ids is None:
            target_ids = torch.arange(self.num_drugs, device=e_pat.device, dtype=torch.long)
            q_cond = self._get_drug_conditioning(target_ids).unsqueeze(0).expand(bsz, -1, -1)
        elif drug_ids.ndim == 0:
            q_cond = self._get_drug_conditioning(drug_ids.view(1)).unsqueeze(0).expand(bsz, -1, -1)
        elif drug_ids.ndim == 1:
            q_cond = self._get_drug_conditioning(drug_ids).unsqueeze(0).expand(bsz, -1, -1)
        elif drug_ids.ndim == 2:
            q_cond = self._get_drug_conditioning(drug_ids)
        else:
            raise ValueError(f"Unsupported drug_ids ndim={drug_ids.ndim}")

        n_queries = q_cond.shape[1]

        q = self.q_proj(q_cond)
        k = self.k_proj(h)
        v = self.v_proj(h)

        scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_model)
        if rare_weights is not None:
            clamped = torch.clamp(rare_weights, min=1.0, max=50.0)
            log_rarity = torch.log(clamped) * mut_mask.float()
            scores = scores + self.gamma * log_rarity.unsqueeze(1)

        scores = scores.masked_fill(~res_bool.unsqueeze(1), -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = attn_weights * res_float.unsqueeze(1)
        attn_weights_drop = self.attn_drop(attn_weights)

        z_attn = torch.bmm(attn_weights_drop, v)
        z_attn = self.cross_norm(q_cond + z_attn)
        z_attn = self.cross_ffn(z_attn)

        h_global_exp = h_global.unsqueeze(1).expand(-1, n_queries, -1)
        gate = self.gate_net(torch.cat([z_attn, h_global_exp, q_cond], dim=-1))
        fused = gate * z_attn + (1.0 - gate) * h_global_exp

        trunk_out = self.readout_trunk(torch.cat([fused, q_cond], dim=-1))
        logits = self.binary_head(trunk_out).squeeze(-1)
        reg_preds = self.regression_head(trunk_out).squeeze(-1)

        if return_attention:
            return logits, reg_preds, attn_weights
        return logits, reg_preds


class JointSharedNoDrugControl(nn.Module):
    """
    EXP-401 Ablation Control (1,260,068 trainable parameters):
    Identical SharedSequenceEncoder and global masked pooling with separate linear
    heads per drug and zero drug-token conditioning.
    """

    def __init__(
        self,
        d_in: int = 1280,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 512,
        max_len: int = 240,
        num_drugs: int = 18,
        num_genes: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_drugs = num_drugs
        self.encoder = SharedSequenceEncoder(
            d_in=d_in,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=max_len,
            num_genes=num_genes,
            dropout=dropout,
        )
        self.trunk = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.binary_head = nn.Linear(d_model, num_drugs)
        self.regression_head = nn.Linear(d_model, num_drugs)

    def forward(
        self,
        e_pat: torch.Tensor,
        e_ref: torch.Tensor,
        mut_mask: torch.Tensor,
        gene_ids: torch.Tensor,
        residue_mask: Optional[torch.Tensor] = None,
        rare_weights: Optional[torch.Tensor] = None,
        drug_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        del rare_weights, drug_ids, return_attention
        bsz, seq_len, _ = e_pat.shape
        if residue_mask is None:
            residue_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=e_pat.device)
        res_bool = residue_mask.bool()
        res_float = res_bool.to(e_pat.dtype)

        h = self.encoder(e_pat, e_ref, mut_mask, gene_ids, residue_mask=res_bool)
        denom = res_float.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_global = (h * res_float.unsqueeze(-1)).sum(dim=1) / denom

        feat = self.trunk(h_global)
        logits = self.binary_head(feat)
        reg_preds = self.regression_head(feat)
        return logits, reg_preds


def masked_multitask_loss(
    binary_logits: torch.Tensor,
    reg_preds: torch.Tensor,
    y_bin: torch.Tensor,
    y_fc: torch.Tensor,
    label_mask: torch.Tensor,
    reg_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Masked BCEWithLogits + SmoothL1 loss with zero gradient for missing labels."""
    valid = (label_mask > 0.5) & torch.isfinite(y_bin)
    safe_y_bin = torch.where(valid, y_bin, torch.zeros_like(y_bin))
    bce_elem = F.binary_cross_entropy_with_logits(binary_logits, safe_y_bin, reduction="none")
    bce_elem = torch.where(valid, bce_elem, torch.zeros_like(bce_elem))

    reg_valid = valid & torch.isfinite(y_fc)
    safe_y_fc = torch.where(reg_valid, y_fc, torch.zeros_like(y_fc))
    reg_elem = F.smooth_l1_loss(reg_preds, safe_y_fc, beta=0.5, reduction="none")
    reg_elem = torch.where(reg_valid, reg_elem, torch.zeros_like(reg_elem))

    drug_counts = valid.sum(dim=0).float()
    active_drugs = drug_counts > 0
    if active_drugs.any():
        per_drug_bce = bce_elem.sum(dim=0)[active_drugs] / drug_counts[active_drugs]
        loss_bin = per_drug_bce.mean()
    else:
        loss_bin = binary_logits.sum() * 0.0

    reg_counts = reg_valid.sum(dim=0).float()
    active_reg = reg_counts > 0
    if active_reg.any():
        per_drug_reg = reg_elem.sum(dim=0)[active_reg] / reg_counts[active_reg]
        loss_reg = per_drug_reg.mean()
    else:
        loss_reg = reg_preds.sum() * 0.0

    total = loss_bin + reg_weight * loss_reg
    stats = {
        "loss_total": float(total.detach().item()),
        "loss_bin": float(loss_bin.detach().item()),
        "loss_reg": float(loss_reg.detach().item()),
        "active_labels": int(valid.sum().item()),
        "active_drugs": int(active_drugs.sum().item()),
    }
    return total, stats
