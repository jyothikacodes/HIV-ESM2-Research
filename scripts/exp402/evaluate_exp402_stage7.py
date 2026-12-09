#!/usr/bin/env python3
"""
Portable Stage 7 Evaluation CLI for EXP402_MHA_MeanMax vs EXP-401 Comparators.

Mirrors the verified EXP-401 / Stage 7 Track B evaluation protocol on aligned
28,164-row OOF CSVs, reproducing all seven Stage 7 tables (`SEED_LEVEL_METRICS.csv`,
`ENSEMBLE_METRICS.csv`, `PER_DRUG_METRICS.csv`, `PAIRED_COMPARISONS.csv`,
`PAIRED_ISOLATE_SENSITIVITY.csv`, `PAIRED_PER_DRUG_COMPARISONS.csv`, and
`PAIRED_LOW_SAMPLE_COMPARISONS.csv`). When `oof_M06Max_Matched_track_b_seed42.csv`
is present, M06Max_Matched is included and clearly labeled as a single-seed comparator.
Supports `--smoke-test` offline.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.joint_dataset import DRUG_ORDER, DRUG_TO_CLASS
from src.evaluation.cluster_bootstrap import (
    LOW_SAMPLE_DRUGS,
    compute_drug_metrics,
    paired_cluster_comparison_family,
    paired_per_drug_cluster_comparison_family,
    paired_seed_mean_cluster_comparison_family,
    validate_oof_dataframe,
)
from scripts.evaluation.evaluate_exp401 import _aggregate_seed_mean_row, _safe_mean, _summarize_macro_row

SEEDS = [42, 123, 456, 789, 101112]
COMPARATORS = ["EXP401_Joint", "JointSharedNoDrugControl", "M01_Matched", "M07_Matched"]
M06MAX_FILENAME = "oof_M06Max_Matched_track_b_seed42.csv"
STAGE7_MACRO_COLUMNS = [
    "track",
    "model",
    "macro_roc_auc",
    "macro_roc_auc_std",
    "pi_macro_auc",
    "nrti_macro_auc",
    "nnrti_macro_auc",
    "difficult5_macro_auc",
    "low_sample4_macro_auc",
    "macro_pr_auc_trapz",
    "macro_ap_score",
    "macro_brier_score",
    "macro_ece",
    "macro_ece_recalibrated",
    "macro_brier_recalibrated",
    "macro_acc_05",
    "macro_sens_05",
    "macro_spec_05",
    "macro_f1_05",
    "macro_acc_youden",
    "macro_log10_fc_rmse",
    "macro_log10_fc_mae",
    "macro_log10_fc_spearman",
]


def _per_drug_mean_row(m_name: str, drug: str, per_seed_dicts: List[Dict[str, dict]], ens_dm: Dict[str, dict]) -> dict:
    return {
        "model": f"{m_name} [5-Seed Mean +/- SD]",
        "drug": drug,
        "gene_class": DRUG_TO_CLASS[drug],
        "n_samples": ens_dm[drug]["n_samples"],
        "n_resistant": ens_dm[drug]["n_resistant"],
        "roc_auc": round(float(np.mean([dm[drug]["roc_auc"] for dm in per_seed_dicts])), 5),
        "roc_auc_sd": round(float(np.std([dm[drug]["roc_auc"] for dm in per_seed_dicts], ddof=1)), 5) if len(per_seed_dicts) > 1 else 0.0,
        "pr_auc_trapz": round(float(np.mean([dm[drug]["pr_auc_trapz"] for dm in per_seed_dicts])), 5),
        "brier_score": round(float(np.mean([dm[drug]["brier_score"] for dm in per_seed_dicts])), 5),
        "ece": round(float(np.mean([dm[drug]["ece"] for dm in per_seed_dicts])), 5),
        "ece_recalibrated": round(float(np.mean([dm[drug]["ece_recalibrated"] for dm in per_seed_dicts])), 5),
        "log10_fc_rmse": _safe_mean([dm[drug]["log10_fc_rmse"] for dm in per_seed_dicts]),
        "log10_fc_spearman": _safe_mean([dm[drug]["log10_fc_spearman"] for dm in per_seed_dicts]),
    }


def _per_drug_ens_row(m_name: str, drug: str, ens_dm: Dict[str, dict]) -> dict:
    return {
        "model": f"{m_name} [5-Seed Ensemble]",
        "drug": drug,
        "gene_class": DRUG_TO_CLASS[drug],
        "n_samples": ens_dm[drug]["n_samples"],
        "n_resistant": ens_dm[drug]["n_resistant"],
        "roc_auc": round(float(ens_dm[drug]["roc_auc"]), 5),
        "roc_auc_sd": 0.0,
        "pr_auc_trapz": round(float(ens_dm[drug]["pr_auc_trapz"]), 5),
        "brier_score": round(float(ens_dm[drug]["brier_score"]), 5),
        "ece": round(float(ens_dm[drug]["ece"]), 5),
        "ece_recalibrated": round(float(ens_dm[drug]["ece_recalibrated"]), 5),
        "log10_fc_rmse": round(float(ens_dm[drug]["log10_fc_rmse"]), 5) if np.isfinite(ens_dm[drug]["log10_fc_rmse"]) else np.nan,
        "log10_fc_spearman": round(float(ens_dm[drug]["log10_fc_spearman"]), 5) if np.isfinite(ens_dm[drug]["log10_fc_spearman"]) else np.nan,
    }


def evaluate_stage7(exp402_oof_dir: Path, exp401_oof_dir: Path, out_dir: Path, n_boot: int = 10000, expected_rows: int = 28164, seeds: List[int] = SEEDS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    c1_seeds = [validate_oof_dataframe(pd.read_csv(exp402_oof_dir / f"oof_EXP402_MHA_MeanMax_track_b_seed{s}.csv"), expected_rows=expected_rows, expected_drugs=18) for s in seeds]
    c1_ens = validate_oof_dataframe(pd.read_csv(exp402_oof_dir / "oof_EXP402_MHA_MeanMax_track_b_seed_ensemble.csv"), expected_rows=expected_rows, expected_drugs=18)

    comp_seeds, comp_ens = {}, {}
    for m in COMPARATORS:
        comp_seeds[m] = [validate_oof_dataframe(pd.read_csv(exp401_oof_dir / f"oof_{m}_track_b_seed{s}.csv"), expected_rows=expected_rows, expected_drugs=18) for s in seeds]
        comp_ens[m] = validate_oof_dataframe(pd.read_csv(exp401_oof_dir / f"oof_{m}_track_b_seed_ensemble.csv"), expected_rows=expected_rows, expected_drugs=18)

    m06_path = exp401_oof_dir / M06MAX_FILENAME
    has_m06 = m06_path.exists()
    m06_df = validate_oof_dataframe(pd.read_csv(m06_path), expected_rows=expected_rows, expected_drugs=18) if has_m06 else None

    seed_rows, ens_rows, per_drug_rows = [], [], []
    for m_name, m_s, m_e in [("EXP402_MHA_MeanMax", c1_seeds, c1_ens), *[(m, comp_seeds[m], comp_ens[m]) for m in COMPARATORS]]:
        s_rows, per_seed_dicts = [], []
        for s, df_s in zip(seeds, m_s):
            dm = {d: compute_drug_metrics(df_s[df_s["drug"] == d]) for d in DRUG_ORDER}
            per_seed_dicts.append(dm)
            rs = _summarize_macro_row("track_b", f"{m_name} [Seed {s}]", dm)
            seed_rows.append(rs); s_rows.append(rs)
        seed_rows.append(_aggregate_seed_mean_row("track_b", m_name, s_rows))
        ens_dm = {d: compute_drug_metrics(m_e[m_e["drug"] == d]) for d in DRUG_ORDER}
        ens_rows.append(_summarize_macro_row("track_b", f"{m_name} [5-Seed Ensemble]", ens_dm))
        for d in DRUG_ORDER:
            per_drug_rows.append(_per_drug_mean_row(m_name, d, per_seed_dicts, ens_dm))
            per_drug_rows.append(_per_drug_ens_row(m_name, d, ens_dm))

    pd.DataFrame(seed_rows)[STAGE7_MACRO_COLUMNS].to_csv(out_dir / "SEED_LEVEL_METRICS.csv", index=False)
    pd.DataFrame(ens_rows)[STAGE7_MACRO_COLUMNS].to_csv(out_dir / "ENSEMBLE_METRICS.csv", index=False)
    pd.DataFrame(per_drug_rows).to_csv(out_dir / "PER_DRUG_METRICS.csv", index=False)

    mean_map = {"EXP402_MHA_MeanMax [5-Seed Mean]": c1_seeds, **{f"{m} [5-Seed Mean]": comp_seeds[m] for m in COMPARATORS}}
    ens_map = {"EXP402_MHA_MeanMax [5-Seed Ensemble]": c1_ens, **{f"{m} [5-Seed Ensemble]": comp_ens[m] for m in COMPARATORS}}
    mean_pairs = [("EXP402_MHA_MeanMax [5-Seed Mean]", f"{m} [5-Seed Mean]") for m in COMPARATORS]
    ens_pairs = [("EXP402_MHA_MeanMax [5-Seed Ensemble]", f"{m} [5-Seed Ensemble]") for m in COMPARATORS]
    if has_m06 and m06_df is not None:
        m06_label = "M06Max_Matched [Seed 42]"
        mean_map[m06_label] = [m06_df]
        ens_map[m06_label] = m06_df
        mean_pairs.append(("EXP402_MHA_MeanMax [5-Seed Mean]", m06_label))
        ens_pairs.append(("EXP402_MHA_MeanMax [5-Seed Ensemble]", m06_label))

    paired_seq = pd.concat([
        paired_seed_mean_cluster_comparison_family(mean_map, mean_pairs, track="track_b", family_name="c1_vs_exp401_5seed_mean_seq_cluster", n_boot=n_boot, seed=42, cluster_col="sequence_hash_md5"),
        paired_cluster_comparison_family(ens_map, ens_pairs, track="track_b", family_name="c1_vs_exp401_5seed_ens_seq_cluster", n_boot=n_boot, seed=42, cluster_col="sequence_hash_md5"),
    ], ignore_index=True)
    paired_seq.to_csv(out_dir / "PAIRED_COMPARISONS.csv", index=False)

    paired_iso = pd.concat([
        paired_seed_mean_cluster_comparison_family(mean_map, mean_pairs, track="track_b", family_name="c1_vs_exp401_5seed_mean_isolate_sens", n_boot=n_boot, seed=42, cluster_col="canonical_isolate_id"),
        paired_cluster_comparison_family(ens_map, ens_pairs, track="track_b", family_name="c1_vs_exp401_5seed_ens_isolate_sens", n_boot=n_boot, seed=42, cluster_col="canonical_isolate_id"),
    ], ignore_index=True)
    paired_iso.to_csv(out_dir / "PAIRED_ISOLATE_SENSITIVITY.csv", index=False)

    per_drug_paired = pd.concat([
        paired_per_drug_cluster_comparison_family(mean_map, "EXP402_MHA_MeanMax [5-Seed Mean]", "EXP401_Joint [5-Seed Mean]", track="track_b", family_name="c1_vs_exp401_per_drug_5seed_mean", drugs_subset=DRUG_ORDER, n_boot=n_boot, seed=42),
        paired_per_drug_cluster_comparison_family(ens_map, "EXP402_MHA_MeanMax [5-Seed Ensemble]", "EXP401_Joint [5-Seed Ensemble]", track="track_b", family_name="c1_vs_exp401_per_drug_5seed_ens", drugs_subset=DRUG_ORDER, n_boot=n_boot, seed=42),
    ], ignore_index=True)
    per_drug_paired.to_csv(out_dir / "PAIRED_PER_DRUG_COMPARISONS.csv", index=False)

    low4_paired = pd.concat([
        paired_per_drug_cluster_comparison_family(mean_map, "EXP402_MHA_MeanMax [5-Seed Mean]", "EXP401_Joint [5-Seed Mean]", track="track_b", family_name="c1_vs_exp401_low4_5seed_mean", drugs_subset=LOW_SAMPLE_DRUGS, n_boot=n_boot, seed=42),
        paired_per_drug_cluster_comparison_family(ens_map, "EXP402_MHA_MeanMax [5-Seed Ensemble]", "EXP401_Joint [5-Seed Ensemble]", track="track_b", family_name="c1_vs_exp401_low4_5seed_ens", drugs_subset=LOW_SAMPLE_DRUGS, n_boot=n_boot, seed=42),
    ], ignore_index=True)
    low4_paired.to_csv(out_dir / "PAIRED_LOW_SAMPLE_COMPARISONS.csv", index=False)

    return {
        "status": "PASS",
        "m06max_single_seed_included": has_m06,
        "paired_rows": len(paired_seq),
        "isolate_sensitivity_rows": len(paired_iso),
        "per_drug_metric_rows": len(per_drug_rows),
        "per_drug_paired_rows": len(per_drug_paired),
        "low_sample4_paired_rows": len(low4_paired),
        "seed_rows": len(seed_rows),
        "ens_rows": len(ens_rows),
    }


def _make_synthetic_oof_df(rng: np.random.Generator, n_seq: int, model: str, shift: float, seed: int) -> pd.DataFrame:
    rows = []
    for d in DRUG_ORDER:
        for i in range(n_seq):
            fc = 5.0 if i % 3 == 0 else 1.0
            lbl = int(fc >= 3.0)
            z = (shift if lbl else -shift) + rng.normal(0, 0.5)
            rows.append({"uid": f"{DRUG_TO_CLASS[d]}_{i}", "gene_class": DRUG_TO_CLASS[d], "protein": "PI" if DRUG_TO_CLASS[d] == "PI" else "RT", "drug": d, "sample_idx": i, "seq_id": f"s{i}", "canonical_isolate_id": f"iso{i}", "sequence_hash_md5": f"h{i}", "fold": (i % 3) + 1, "label": lbl, "fc_true": fc, "logit": z, "prob": float(1.0 / (1.0 + np.exp(-z))), "pred_log10_fc": np.log10(fc), "model": model, "track": "track_b", "seed": seed})
    return pd.DataFrame(rows)


def run_smoke_test() -> dict:
    rng = np.random.default_rng(7)
    n_seq = 36
    with tempfile.TemporaryDirectory() as tmp:
        d402, d401, out = Path(tmp) / "p402", Path(tmp) / "p401", Path(tmp) / "res"
        d402.mkdir(); d401.mkdir()
        for m, base_dir, sh in [("EXP402_MHA_MeanMax", d402, 2.3), *[(m, d401, s) for m, s in [("EXP401_Joint", 2.0), ("JointSharedNoDrugControl", 1.5), ("M01_Matched", 1.1), ("M07_Matched", 1.1)]]]:
            sds = []
            for s in (42, 123):
                df = _make_synthetic_oof_df(rng, n_seq, m, sh, s)
                df.to_csv(base_dir / f"oof_{m}_track_b_seed{s}.csv", index=False); sds.append(df)
            ens = sds[0].copy(); ens["prob"] = 0.5 * (sds[0]["prob"] + sds[1]["prob"]); ens["logit"] = 0.5 * (sds[0]["logit"] + sds[1]["logit"]); ens["seed"] = -1
            ens.to_csv(base_dir / f"oof_{m}_track_b_seed_ensemble.csv", index=False)
        _make_synthetic_oof_df(rng, n_seq, "M06Max_Matched [Seed 42]", 1.0, 42).to_csv(d401 / M06MAX_FILENAME, index=False)
        res = evaluate_stage7(d402, d401, out, n_boot=100, expected_rows=n_seq * 18, seeds=[42, 123])
    return {"smoke_test_status": "PASS", **res}


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate EXP-402 Stage 7 Track B OOFs (Tier-2 or --smoke-test).")
    p.add_argument("--exp402-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "predictions")
    p.add_argument("--exp401-oof-dir", type=Path, default=REPO_ROOT / "outputs" / "exp401" / "predictions")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "exp402" / "results")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if args.smoke_test:
        print(json.dumps(run_smoke_test(), indent=2))
        return 0
    for d, lbl in ((args.exp402_oof_dir, "EXP-402 OOFs"), (args.exp401_oof_dir, "EXP-401 OOFs")):
        if not d.exists():
            print(f"Missing Tier-2 {lbl} directory: {d}\nPublished results are in results/exp402/stage7/.", file=sys.stderr)
            return 2
    print(json.dumps(evaluate_stage7(args.exp402_oof_dir, args.exp401_oof_dir, args.out_dir, n_boot=args.n_boot), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
