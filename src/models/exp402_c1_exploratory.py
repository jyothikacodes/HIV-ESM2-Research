"""
EXP-402 Candidate C1 Architecture: EXP402MHAMeanMax.

PROVENANCE & SCOPE NOTE:
  This architecture (2,112,646 trainable parameters) extends EXP401_Joint with
  4-head rarity-modulated drug cross-attention (`gamma_init = (0.0, 0.25, 0.5, 1.0)`)
  and masked hybrid [h_mean, h_max] global residue pooling. It completed full
  5-seed Track B Stage 7 evaluation (15 checkpoints across seeds 42, 123, 456, 789,
  101112) as well as post-hoc rare-mutation and residue-attention follow-up analyses
  in `results/exp402/`. Track A confirmation remains out of scope for Stage 7.
"""

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.joint_dataset import DRUG_TO_CLASS_IDX
from src.models.joint_multidrug import ResidualFFN, SharedSequenceEncoder


class EXP402MHAMeanMax(nn.Module):
    """
    Exploratory Candidate C1: 4-head drug cross-attention with learned per-head
    rarity modulation (`gamma`) and padding-safe masked hybrid [h_mean, h_max] pooling.
    """

    def __init__(
        self,
        d_in: int = 1280,
        d_model: int = 256,
        n_heads: int = 4,
        n_cross_heads: int = 4,
        d_ff: int = 512,
        max_len: int = 240,
        num_drugs: int = 18,
        num_classes: int = 3,
        num_genes: int = 2,
        dropout: float = 0.15,
        gamma_init: Sequence[float] = (0.0, 0.25, 0.5, 1.0),
    ) -> None:
        super().__init__()
        if d_model % n_cross_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_cross_heads={n_cross_heads}")
        if len(gamma_init) != n_cross_heads:
            raise ValueError(f"len(gamma_init)={len(gamma_init)} != n_cross_heads={n_cross_heads}")

        self.d_model = d_model
        self.n_cross_heads = int(n_cross_heads)
        self.d_head = d_model // int(n_cross_heads)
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
        self.out_proj = nn.Linear(d_model, d_model)
        self.gamma = nn.Parameter(torch.tensor(list(gamma_init), dtype=torch.float32))
        self.attn_drop = nn.Dropout(dropout)
        self.cross_norm = nn.LayerNorm(d_model)
        self.cross_ffn = ResidualFFN(d_model=d_model, d_ff=d_ff, dropout=dropout)

        self.mean_max_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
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

    @staticmethod
    def _masked_mean_max(h: torch.Tensor, residue_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        res_bool = residue_mask.bool()
        res_f = res_bool.to(h.dtype)
        denom = res_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mean = (h * res_f.unsqueeze(-1)).sum(dim=1) / denom

        has_valid = res_bool.any(dim=1, keepdim=True)
        h_for_max = h.masked_fill(~res_bool.unsqueeze(-1), float("-inf"))
        h_max = h_for_max.max(dim=1).values
        h_max = torch.where(has_valid, h_max, torch.zeros_like(h_max))
        return h_mean, h_max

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

        h = self.encoder(e_pat, e_ref, mut_mask, gene_ids, residue_mask=res_bool)
        h_mean, h_max = self._masked_mean_max(h, res_bool)
        h_global = self.mean_max_proj(torch.cat([h_mean, h_max], dim=-1))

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
        q = self.q_proj(q_cond).view(bsz, n_queries, self.n_cross_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_cross_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_cross_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if rare_weights is not None:
            clamped = torch.clamp(rare_weights, min=1.0, max=50.0)
            log_rarity = torch.log(clamped) * mut_mask.float()
            scores = scores + self.gamma.view(1, self.n_cross_heads, 1, 1) * log_rarity.view(bsz, 1, 1, seq_len)

        scores = scores.masked_fill(~res_bool.view(bsz, 1, 1, seq_len), float("-inf"))
        has_valid = res_bool.view(bsz, 1, 1, seq_len).any(dim=-1, keepdim=True)
        scores = torch.where(has_valid, scores, torch.zeros_like(scores))
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = attn_weights * res_bool.view(bsz, 1, 1, seq_len).to(attn_weights.dtype)

        z_heads = torch.matmul(self.attn_drop(attn_weights), v)
        z_concat = z_heads.transpose(1, 2).contiguous().view(bsz, n_queries, self.d_model)
        z_attn = self.cross_norm(q_cond + self.out_proj(z_concat))
        z_attn = self.cross_ffn(z_attn)

        h_glob_exp = h_global.unsqueeze(1).expand(-1, n_queries, -1)
        gate = self.gate_net(torch.cat([z_attn, h_glob_exp, q_cond], dim=-1))
        fused = gate * z_attn + (1.0 - gate) * h_glob_exp

        trunk_out = self.readout_trunk(torch.cat([fused, q_cond], dim=-1))
        logits = self.binary_head(trunk_out).squeeze(-1)
        reg_preds = self.regression_head(trunk_out).squeeze(-1)

        if return_attention:
            return logits, reg_preds, attn_weights
        return logits, reg_preds
