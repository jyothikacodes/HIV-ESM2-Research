"""Unit & invariant tests for EXP-401 architectures, masking, rarity weighting, and exploratory C1."""

import torch

from src.data.joint_dataset import (
    HIV_PROTEASE_REFERENCE,
    compute_fold_mutation_frequencies,
    compute_rare_weights_for_sequences,
    md5_sequence,
)
from src.interpretability.mechanism_decomposition import count_trainable_parameters
from src.models.exp402_c1_exploratory import EXP402MHAMeanMax
from src.models.joint_multidrug import (
    JointMultidrugModel,
    JointSharedNoDrugControl,
    masked_multitask_loss,
)
from src.models.matched_baselines import AdaptiveFusionESM2Matched


def test_exact_parameter_counts():
    assert count_trainable_parameters(JointMultidrugModel()) == 1915011
    assert count_trainable_parameters(JointSharedNoDrugControl()) == 1260068
    assert count_trainable_parameters(AdaptiveFusionESM2Matched()) == 1558788
    assert count_trainable_parameters(EXP402MHAMeanMax()) == 2112646


def test_joint_model_padding_invariance_and_gradient_masking():
    torch.manual_seed(42)
    model = JointMultidrugModel()
    model.train()

    bs, seq_len = 2, 240
    e_pat = torch.randn(bs, seq_len, 1280)
    e_ref = torch.randn(bs, seq_len, 1280)
    mut_mask = torch.zeros(bs, seq_len)
    mut_mask[0, 12] = 1.0
    mut_mask[1, 180] = 1.0
    rare_weights = torch.ones(bs, seq_len)
    rare_weights[0, 12] = 10.0
    gene_ids = torch.tensor([0, 1], dtype=torch.long)

    residue_mask = torch.zeros(bs, seq_len, dtype=torch.bool)
    residue_mask[0, :99] = True
    residue_mask[1, :240] = True

    enc_out = model.encoder(e_pat, e_ref, mut_mask, gene_ids, residue_mask=residue_mask)
    assert float(enc_out[0, 99:].abs().max()) == 0.0

    # Altering padded tail of PI sample must produce identical logits/attn
    e_pat_pert = e_pat.clone()
    e_pat_pert[0, 99:] += 50.0
    logits_1, regs_1, attn_1 = model(
        e_pat, e_ref, mut_mask, gene_ids, residue_mask=residue_mask, rare_weights=rare_weights, return_attention=True
    )
    logits_2, regs_2, attn_2 = model(
        e_pat_pert, e_ref, mut_mask, gene_ids, residue_mask=residue_mask, rare_weights=rare_weights, return_attention=True
    )
    model.eval()
    with torch.no_grad():
        l1, r1, a1 = model(e_pat, e_ref, mut_mask, gene_ids, residue_mask=residue_mask, rare_weights=rare_weights, return_attention=True)
        l2, r2, a2 = model(e_pat_pert, e_ref, mut_mask, gene_ids, residue_mask=residue_mask, rare_weights=rare_weights, return_attention=True)
    assert torch.allclose(l1, l2, atol=1e-5)
    assert torch.allclose(r1, r2, atol=1e-5)
    assert float(a1[0, :, 99:].abs().max()) == 0.0

    model.train()
    logits_raw = torch.randn(bs, 18, requires_grad=True)
    regs_raw = torch.randn(bs, 18, requires_grad=True)
    y_bin = torch.randint(0, 2, (bs, 18)).float()
    y_fc = torch.rand(bs, 18) * 4.0 + 0.2
    label_mask = torch.zeros(bs, 18)
    label_mask[:, :8] = 1.0  # Only PI tasks active

    loss, stats = masked_multitask_loss(logits_raw, regs_raw, y_bin, y_fc, label_mask)
    assert stats["active_drugs"] == 8 and stats["active_labels"] == 16
    loss.backward()
    assert float(logits_raw.grad[:, 8:].abs().max()) == 0.0
    assert float(regs_raw.grad[:, 8:].abs().max()) == 0.0


def test_exploratory_c1_forward_and_control_forward():
    torch.manual_seed(7)
    bs, seq_len = 2, 99
    e_pat = torch.randn(bs, seq_len, 1280)
    e_ref = torch.randn(bs, seq_len, 1280)
    mut_mask = torch.zeros(bs, seq_len)
    gene_ids = torch.zeros(bs, dtype=torch.long)

    for mdl in (JointSharedNoDrugControl(), EXP402MHAMeanMax()):
        logits, regs = mdl(e_pat, e_ref, mut_mask, gene_ids)
        assert logits.shape == (bs, 18) and regs.shape == (bs, 18)
        assert torch.isfinite(logits).all() and torch.isfinite(regs).all()


def test_rarity_weighting_ranks_unseen_mutations_higher():
    ref = HIV_PROTEASE_REFERENCE
    seq_common = list(ref)
    seq_common[9] = "I"
    seq_rare = list(ref)
    seq_rare[81] = "A"
    train_seqs = ["".join(seq_common)] * 10 + [ref]
    freqs = compute_fold_mutation_frequencies(train_seqs, ref)
    mm, rw = compute_rare_weights_for_sequences(["".join(seq_common), "".join(seq_rare)], ref, freqs)
    assert mm[0, 9] == 1.0 and mm[1, 81] == 1.0
    assert rw[1, 81] > rw[0, 9] > 1.0
    assert md5_sequence(ref) == md5_sequence(ref.lower() + " ")
