"""Verification tests for cluster-bootstrap engine, calibration metrics, and published result reconciliation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.cluster_bootstrap import (
    SequenceClusterBootstrapEngine,
    compute_ece,
    compute_oof_recalibrated_probs,
    holm_bonferroni,
    paired_cluster_comparison_family,
    validate_oof_dataframe,
)
from src.interpretability.mechanism_decomposition import compute_per_drug_causal_decomposition

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_published_headline_metrics_reconcile_with_readme():
    summ = pd.read_csv(REPO_ROOT / "results" / "summary" / "EVALUATION_SUMMARY.csv")
    ens = pd.read_csv(REPO_ROOT / "results" / "summary" / "ENSEMBLE_METRICS.csv")
    paired = pd.read_csv(REPO_ROOT / "results" / "statistics" / "PAIRED_COMPARISONS.csv")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    expected_track_b_mean = {
        "EXP401_Joint [5-Seed Mean +/- SD]": (0.95319, 0.00245),
        "JointSharedNoDrugControl [5-Seed Mean +/- SD]": (0.94798, 0.00371),
        "M07_Matched [5-Seed Mean +/- SD]": (0.94679, 0.00048),
        "M01_Matched [5-Seed Mean +/- SD]": (0.94435, 0.00294),
        "M06Max_Matched [Seed 42]": (0.94134, 0.0),
    }
    for model_name, (exp_auc, exp_sd) in expected_track_b_mean.items():
        row = summ[(summ["track"] == "track_b") & (summ["model"] == model_name)].iloc[0]
        assert pytest.approx(row["macro_roc_auc"], abs=1e-5) == exp_auc
        assert pytest.approx(row["macro_roc_auc_std"], abs=1e-5) == exp_sd
        assert f"{exp_auc:.5f}" in readme_text

    row_ens = ens[(ens["track"] == "track_b") & (ens["model"] == "EXP401_Joint [5-Seed Ensemble]")].iloc[0]
    assert pytest.approx(row_ens["macro_roc_auc"], abs=1e-5) == 0.96129
    assert "0.96129" in readme_text

    row_ta = ens[(ens["track"] == "track_a") & (ens["model"] == "EXP401_Joint [5-Seed Ensemble]")].iloc[0]
    assert pytest.approx(row_ta["macro_roc_auc"], abs=1e-5) == 0.96412
    assert "0.96412" in readme_text

    primary_p = paired[(paired["track"] == "track_b") & (paired["family"] == "track_b_mean_primary")]
    assert len(primary_p) == 4
    assert primary_p["holm_significant_005"].all()


def test_causal_decomposition_matches_rpv_and_ddi_findings():
    per_drug = pd.read_csv(REPO_ROOT / "results" / "per_drug" / "PER_DRUG_METRICS.csv")
    decomp = compute_per_drug_causal_decomposition(per_drug, track="track_b", regime="5-Seed Mean +/- SD")
    assert len(decomp) == 18

    rpv = decomp[decomp["drug"] == "RPV"].iloc[0]
    assert rpv["shared_backbone_delta"] > 0.035
    assert rpv["drug_conditioning_delta"] < 0.0

    ddi = decomp[decomp["drug"] == "DDI"].iloc[0]
    assert ddi["drug_conditioning_delta"] > 0.04


def test_holm_bonferroni_and_cluster_bootstrap():
    adj = holm_bonferroni([0.04, 0.001, 0.02, 0.50])
    assert pytest.approx(adj, abs=1e-9) == [0.08, 0.004, 0.06, 0.50]

    rng = np.random.default_rng(123)
    rows_cand, rows_comp = [], []
    for i in range(60):
        lbl = 1 if i % 3 == 0 else 0
        z_c = (2.5 if lbl else -2.2) + rng.normal(0.0, 0.35)
        z_b = (0.4 if lbl else -0.3) + rng.normal(0.0, 1.0)
        base = {
            "uid": f"PI_{i}", "gene_class": "PI", "protein": "PR", "drug": "ATV", "sample_idx": i,
            "canonical_isolate_id": f"iso_{i // 2}", "sequence_hash_md5": f"seq_{i // 2}",
            "fold": (i % 3) + 1, "label": lbl, "fc_true": 4.0 if lbl else 1.0,
        }
        rows_cand.append({**base, "logit": z_c, "prob": float(1.0 / (1.0 + np.exp(-z_c)))})
        rows_comp.append({**base, "logit": z_b, "prob": float(1.0 / (1.0 + np.exp(-z_b)))})

    df_c = validate_oof_dataframe(pd.DataFrame(rows_cand), expected_rows=60, expected_drugs=1)
    df_b = validate_oof_dataframe(pd.DataFrame(rows_comp), expected_rows=60, expected_drugs=1)
    res = paired_cluster_comparison_family(
        {"cand": df_c, "comp": df_b}, pairs=[("cand", "comp")], track="track_b", family_name="unit", n_boot=200
    )
    assert res.iloc[0]["n_clusters"] == 30
    assert res.iloc[0]["delta_macro_auc"] > 0.05
    assert bool(res.iloc[0]["holm_significant_005"]) is True

    cal = compute_oof_recalibrated_probs(df_c)
    assert compute_ece(cal, df_c["label"].to_numpy()) >= 0.0


def test_panel_bridge_splits_and_evaluator_schema_parity(tmp_path):
    import importlib.util

    def _load(rel: str):
        spec = importlib.util.spec_from_file_location("mod", str(REPO_ROOT / rel))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    prep = _load("scripts/preprocessing/prepare_exp401_panels.py")
    splits_mod = _load("scripts/preprocessing/build_splits_and_audit.py")
    eval_mod = _load("scripts/evaluation/evaluate_exp401.py")

    from src.data.joint_dataset import HIV_PROTEASE_REFERENCE, HIV_RT_REFERENCE

    raw_d, proc_d, split_d = tmp_path / "raw", tmp_path / "processed", tmp_path / "splits"
    cw_p = tmp_path / "derived" / "crosswalk_sample_to_sequence.csv"
    raw_d.mkdir()

    def _mut(seq: str, pos: int, idx: int) -> str:
        s = list(seq)
        aas = "ACDEFGHIKLMNPQRSTVWY"
        s[pos] = aas[(aas.index(s[pos]) + 1 + (idx % 18)) % len(aas)]
        return "".join(s)

    pi_rows = [
        {"SeqID": f"P{i}", "AASequence": _mut(HIV_PROTEASE_REFERENCE, 10 + i, i), "ATV": 5.0 if i < 6 else 1.0, "DRV": 1.1}
        for i in range(12)
    ] + [{"SeqID": "P_EXCL", "AASequence": HIV_PROTEASE_REFERENCE, "ATV": np.nan, "DRV": np.nan}]
    nrti_rows = [
        {"SeqID": f"R{i}", "AASequence": _mut(HIV_RT_REFERENCE, 60 + i, i), "3TC": 12.0 if i < 5 else 0.9, "TDF": 1.2}
        for i in range(10)
    ]
    nnrti_rows = [
        {"SeqID": f"R{i}" if i < 2 else f"N{i}", "AASequence": _mut(HIV_RT_REFERENCE, 100 + i, i), "EFV": 15.0 if i < 3 else 1.1, "RPV": 1.2}
        for i in range(6)
    ]
    pd.DataFrame(pi_rows).to_csv(raw_d / "PI_DataSet.txt", sep="\t", index=False)
    pd.DataFrame(nrti_rows).to_csv(raw_d / "NRTI_DataSet.txt", sep="\t", index=False)
    pd.DataFrame(nnrti_rows).to_csv(raw_d / "NNRTI_DataSet.txt", sep="\t", index=False)

    meta = prep.prepare_panels_and_crosswalk(raw_d, proc_d, cw_p)
    assert meta["total_sequences"] == 29
    assert meta["evaluated_sequences"] == 28 and meta["excluded_sequences"] == 1

    split_summary = splits_mod.build_splits(proc_d, cw_p, split_d)
    assert split_summary["evaluated_samples"] == 28 and split_summary["excluded_samples"] == 1
    assert split_summary["track_b_unified"]["sequence_crossings"] == 0
    assert split_summary["track_a_unified"]["isolate_crossings"] == 0

    eval_smoke = eval_mod.run_smoke_test(n_boot=100)
    assert eval_smoke["smoke_test_status"] == "PASS"
    assert eval_smoke["schema_verified_tables"] == 11
