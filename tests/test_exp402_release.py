"""Verification tests for EXP-402 Stage 7, rare-mutation, denominator-sensitivity, and privacy rules."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from src.interpretability.drm_annotations import (
    DRUG_SPECIFIC_DRMS,
    NNRTI_DRM_CLASS,
    NRTI_DRM_CLASS,
    PI_DRM_CLASS,
    verify_hxb2_drm_anchors,
)
from src.models.exp402_c1_exploratory import EXP402MHAMeanMax
from src.models.joint_multidrug import masked_multitask_loss
from src.utilities.trainer_core import instantiate_joint_model

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str):
    spec = importlib.util.spec_from_file_location("mod", str(REPO_ROOT / rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exp402_architecture_invariants_and_gradients():
    cfg = json.loads((REPO_ROOT / "configs" / "exp402_c1_config.json").read_text())
    model = instantiate_joint_model("EXP402_MHA_MeanMax", cfg["model"])
    assert sum(p.numel() for p in model.parameters()) == 2112646

    verify_hxb2_drm_anchors()
    assert len(PI_DRM_CLASS) == 36
    assert len(NRTI_DRM_CLASS) == 17 and len(NNRTI_DRM_CLASS) == 16
    assert len(DRUG_SPECIFIC_DRMS) == 18

    # Padding invariance for PI length=99
    torch.manual_seed(11)
    m_small = EXP402MHAMeanMax(d_in=32, d_model=64, n_heads=4, n_cross_heads=4, d_ff=128, max_len=240, dropout=0.0)
    m_small.eval()
    e_pat = torch.randn(2, 240, 32)
    e_ref = torch.randn(2, 240, 32)
    mut_mask = torch.zeros(2, 240)
    mut_mask[0, 10] = 1.0
    rw = torch.ones(2, 240)
    rw[0, 10] = 30.0
    gids = torch.tensor([0, 1], dtype=torch.long)
    rm = torch.zeros(2, 240, dtype=torch.bool)
    rm[0, :99] = True
    rm[1, :240] = True

    e_pert = e_pat.clone()
    e_pert[0, 99:] += 25.0
    with torch.no_grad():
        l1, r1, a1 = m_small(e_pat, e_ref, mut_mask, gids, residue_mask=rm, rare_weights=rw, return_attention=True)
        l2, r2, a2 = m_small(e_pert, e_ref, mut_mask, gids, residue_mask=rm, rare_weights=rw, return_attention=True)
    assert a1.shape == (2, 4, 18, 240)
    assert torch.allclose(l1, l2, atol=1e-5)
    assert torch.allclose(r1, r2, atol=1e-5)
    assert float(a1[0, :, :, 99:].abs().max()) == 0.0

    # End-to-end gradient flow including gamma, mean_max_proj, gate_net, and readout heads
    m_small.train()
    y_b = torch.randint(0, 2, (2, 18)).float()
    y_f = torch.rand(2, 18) * 3.0 + 0.5
    lmask = torch.ones(2, 18)
    loss, _ = masked_multitask_loss(l1_tr := m_small(e_pat, e_ref, mut_mask, gids, residue_mask=rm, rare_weights=rw)[0], torch.zeros_like(l1_tr), y_b, y_f, lmask)
    assert torch.isfinite(loss)
    loss.backward()
    assert m_small.gamma.grad is not None and torch.isfinite(m_small.gamma.grad).all()


def test_exp402_stage7_and_followup_tables_reconcile_with_readme():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    seed_df = pd.read_csv(REPO_ROOT / "results" / "exp402" / "stage7" / "SEED_LEVEL_METRICS.csv")
    ens_df = pd.read_csv(REPO_ROOT / "results" / "exp402" / "stage7" / "ENSEMBLE_METRICS.csv")
    paired = pd.read_csv(REPO_ROOT / "results" / "exp402" / "stage7" / "PAIRED_COMPARISONS.csv")
    rare_boot = pd.read_csv(REPO_ROOT / "results" / "exp402" / "rare_mutation" / "rare_mutation_paired_bootstrap.csv")
    dsens = pd.read_csv(REPO_ROOT / "results" / "exp402" / "rare_mutation" / "rare_mutation_denominator_sensitivity.csv")

    c1_mean = seed_df[seed_df["model"] == "EXP402_MHA_MeanMax [5-Seed Mean +/- SD]"].iloc[0]
    assert pytest.approx(c1_mean["macro_roc_auc"], abs=1e-5) == 0.95466
    assert pytest.approx(c1_mean["macro_roc_auc_std"], abs=1e-5) == 0.00252
    assert "0.95466" in readme and "0.00252" in readme

    c1_ens = ens_df[ens_df["model"] == "EXP402_MHA_MeanMax [5-Seed Ensemble]"].iloc[0]
    assert pytest.approx(c1_ens["macro_roc_auc"], abs=1e-5) == 0.96224
    assert "0.96224" in readme

    p_mean = paired[(paired["candidate_model"] == "EXP402_MHA_MeanMax [5-Seed Mean]") & (paired["comparator_model"] == "EXP401_Joint [5-Seed Mean]")].iloc[0]
    assert bool(p_mean["holm_significant_005"]) is True
    assert pytest.approx(p_mean["holm_adjusted_p"], abs=1e-6) == 0.008999

    p_ens = paired[(paired["candidate_model"] == "EXP402_MHA_MeanMax [5-Seed Ensemble]") & (paired["comparator_model"] == "EXP401_Joint [5-Seed Ensemble]")].iloc[0]
    assert bool(p_ens["holm_significant_005"]) is False

    lt1 = rare_boot[(rare_boot["stratum_id"] == "all_mut_lt_1pct") & (rare_boot["regime"] == "5-Seed Mean")].iloc[0]
    assert bool(lt1["auroc_holm_sig_005"]) is True
    assert set(dsens["denominator"]) == {"panel_row_primary", "unique_seq", "unique_isolate"}


def test_exp402_privacy_no_isolate_level_annotations_published():
    assert not list(REPO_ROOT.rglob("sample_rarity_annotations.csv"))
    assert not list(REPO_ROOT.rglob("*.log"))


def test_exp402_offline_scripts_preflight_smoke_and_figures(tmp_path):
    trainer_mod = _load_script("scripts/exp402/run_exp402_trainer.py")
    cfg = json.loads((REPO_ROOT / "configs" / "exp402_c1_config.json").read_text())
    pre = trainer_mod.run_preflight_check(cfg)
    assert pre["preflight_status"] == "PASS" and pre["exp402_c1_params"] == 2112646

    rare_mod = _load_script("scripts/exp402/run_exp402_rare_mutation_eval.py")
    r_smoke = rare_mod.run_smoke_test()
    assert r_smoke["smoke_test_status"] == "PASS" and r_smoke["degenerate_draws"] == 0

    s7_mod = _load_script("scripts/exp402/evaluate_exp402_stage7.py")
    s_smoke = s7_mod.run_smoke_test()
    assert s_smoke["smoke_test_status"] == "PASS"
    assert s_smoke["m06max_single_seed_included"] is True
    assert s_smoke["paired_rows"] == 10
    assert s_smoke["isolate_sensitivity_rows"] == 10
    assert s_smoke["per_drug_metric_rows"] == 180
    assert s_smoke["per_drug_paired_rows"] == 36
    assert s_smoke["low_sample4_paired_rows"] == 8

    fig_mod = _load_script("scripts/exp402/generate_exp402_figures_and_validate.py")
    val = fig_mod.validate_public_exp402_tables(REPO_ROOT / "results" / "exp402")
    assert val["tier1_validation_status"] == "PASS"
    fig_mod.make_figures(REPO_ROOT / "results" / "exp402", tmp_path)
    for fn in (
        "fig1_rare_mutation_comparison.png",
        "fig2_head_gamma_specialization.png",
        "fig3_m184v_k103n_hotspot_specificity.png",
        "fig4_drm_enrichment_18drugs.png",
    ):
        assert (tmp_path / fn).exists() and (tmp_path / fn).stat().st_size > 20_000


def test_exp402_checkpoint_resolution_and_rare_mut_no_embeddings(tmp_path):
    res_mod = _load_script("scripts/exp402/run_exp402_residue_interpretation.py")
    ck_a = tmp_path / "EXP402_MHA_MeanMax_track_b_seed42_fold1.pt"
    ck_a.write_bytes(b"a")
    assert res_mod.resolve_exp402_checkpoint(tmp_path, 42, 1) == ck_a

    ck_b_dir = tmp_path / "trainer_ckpts"
    ck_b_dir.mkdir()
    ck_b = ck_b_dir / "track_b_seed42_fold1_best.pt"
    ck_b.write_bytes(b"b")
    assert res_mod.resolve_exp402_checkpoint(ck_b_dir, 42, 1) == ck_b
    with pytest.raises(FileNotFoundError):
        res_mod.resolve_exp402_checkpoint(ck_b_dir, 42, 2)

    rare_mod = _load_script("scripts/exp402/run_exp402_rare_mutation_eval.py")
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    for p, seq in [("PI", "A" * 99), ("NRTI", "M" * 240), ("NNRTI", "G" * 240)]:
        pd.DataFrame({"uid": [f"{p}_0"]}).to_csv(proc_dir / f"{p}_phenotypes.csv", index=False)
        (proc_dir / f"{p}_sequences.fasta").write_text(f">{p}_0\n{seq}\n", encoding="utf-8")
    panels = rare_mod.load_panel_sequences(proc_dir)
    assert set(panels.keys()) == {"PI", "NRTI", "NNRTI"}
    assert len(panels["PI"]["sequences"][0]) == 99

    s7_mod = _load_script("scripts/exp402/evaluate_exp402_stage7.py")
    import numpy as np
    rng = np.random.default_rng(19)
    d402, d401, out = tmp_path / "o402", tmp_path / "o401", tmp_path / "s7_no_m06"
    d402.mkdir(); d401.mkdir()
    for m, bdir, sh in [("EXP402_MHA_MeanMax", d402, 2.2), *[(cm, d401, cs) for cm, cs in [("EXP401_Joint", 2.0), ("JointSharedNoDrugControl", 1.5), ("M01_Matched", 1.1), ("M07_Matched", 1.1)]]]:
        sds = []
        for s in (42, 123):
            df = s7_mod._make_synthetic_oof_df(rng, 24, m, sh, s)
            df.to_csv(bdir / f"oof_{m}_track_b_seed{s}.csv", index=False); sds.append(df)
        ens = sds[0].copy(); ens["prob"] = 0.5 * (sds[0]["prob"] + sds[1]["prob"]); ens["logit"] = 0.5 * (sds[0]["logit"] + sds[1]["logit"]); ens["seed"] = -1
        ens.to_csv(bdir / f"oof_{m}_track_b_seed_ensemble.csv", index=False)
    res_no_m06 = s7_mod.evaluate_stage7(d402, d401, out, n_boot=50, expected_rows=24 * 18, seeds=[42, 123])
    assert res_no_m06["m06max_single_seed_included"] is False
    assert res_no_m06["paired_rows"] == 8
    for fn in (
        "SEED_LEVEL_METRICS.csv",
        "ENSEMBLE_METRICS.csv",
        "PER_DRUG_METRICS.csv",
        "PAIRED_COMPARISONS.csv",
        "PAIRED_ISOLATE_SENSITIVITY.csv",
        "PAIRED_PER_DRUG_COMPARISONS.csv",
        "PAIRED_LOW_SAMPLE_COMPARISONS.csv",
    ):
        assert (out / fn).exists()
        pub_cols = list(pd.read_csv(REPO_ROOT / "results" / "exp402" / "stage7" / fn, nrows=0).columns)
        gen_cols = list(pd.read_csv(out / fn, nrows=0).columns)
        assert gen_cols == pub_cols, f"Schema mismatch on {fn}: {gen_cols} != {pub_cols}"
