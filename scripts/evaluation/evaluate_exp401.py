#!/usr/bin/env python3
"""
Aligned OOF Evaluation & Exact-Sequence-Cluster / Isolate-Cluster Bootstrap CLI
for EXP-401.

Emits tables matching the verified schema and column definitions under `results/`:
  - EVALUATION_SUMMARY.csv (per-seed, 5-seed Mean +/- SD, 5-seed Ensemble, M06Max)
  - SEED_LEVEL_METRICS.csv & ENSEMBLE_METRICS.csv
  - PER_DRUG_METRICS.csv (all per-seed, ensemble, and deterministic runs)
  - PER_FOLD_METRICS.csv
  - CALIBRATION_SUMMARY.csv & reliability_bins_{track}.csv
  - PAIRED_COMPARISONS.csv (5-seed mean primary family + 5-seed ensemble family)
  - PAIRED_ISOLATE_SENSITIVITY.csv (canonical_isolate_id sensitivity)
  - PAIRED_LOW_SAMPLE_COMPARISONS.csv (m=4 across comparators)
  - PAIRED_PER_DRUG_COMPARISONS.csv (m=18 across comparators)
  - PAIRED_FAMILY_MANIFEST.csv

Includes --smoke-test mode verifying schema parity on synthetic aligned OOF fixtures
in a temporary directory without modifying published results/.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.joint_dataset import DRUG_CLASSES, DRUG_ORDER, DRUG_TO_CLASS
from src.evaluation.cluster_bootstrap import (
    DIFFICULT_DRUGS,
    LOW_SAMPLE_DRUGS,
    compute_drug_metrics,
    compute_fold_metrics_table,
    paired_cluster_comparison_family,
    paired_per_drug_cluster_comparison_family,
    paired_seed_mean_cluster_comparison_family,
    validate_oof_dataframe,
)
from src.utilities.paths import get_output_dir
from src.utilities.trainer_core import atomic_write_csv

MULTI_SEED_MODELS = ["EXP401_Joint", "JointSharedNoDrugControl", "M01_Matched", "M07_Matched"]

SUMMARY_MACRO_KEYS = [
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
    "macro_sens_youden",
    "macro_spec_youden",
    "macro_f1_youden",
    "macro_log10_fc_rmse",
    "macro_log10_fc_mae",
    "macro_log10_fc_pearson",
    "macro_log10_fc_spearman",
]

CALIBRATION_COLS = [
    "track",
    "model",
    "macro_brier_score",
    "macro_ece",
    "macro_brier_recalibrated",
    "macro_ece_recalibrated",
    "macro_acc_05",
    "macro_sens_05",
    "macro_spec_05",
    "macro_f1_05",
    "macro_acc_youden",
    "macro_sens_youden",
    "macro_spec_youden",
    "macro_f1_youden",
]


def _safe_mean(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return round(float(np.mean(fin)), 5) if len(fin) > 0 else float("nan")


def _summarize_macro_row(track: str, model_label: str, d_mets: Dict[str, dict], macro_std: float = 0.0) -> dict:
    drugs_present = list(d_mets.keys())
    pi_drugs = [d for d in DRUG_CLASSES["PI"] if d in d_mets]
    nrti_drugs = [d for d in DRUG_CLASSES["NRTI"] if d in d_mets]
    nnrti_drugs = [d for d in DRUG_CLASSES["NNRTI"] if d in d_mets]
    diff_drugs = [d for d in DIFFICULT_DRUGS if d in d_mets]
    low_drugs = [d for d in LOW_SAMPLE_DRUGS if d in d_mets]

    return {
        "track": track,
        "model": model_label,
        "macro_roc_auc": _safe_mean([d_mets[d]["roc_auc"] for d in drugs_present]),
        "macro_roc_auc_std": round(float(macro_std), 5),
        "pi_macro_auc": _safe_mean([d_mets[d]["roc_auc"] for d in pi_drugs]),
        "nrti_macro_auc": _safe_mean([d_mets[d]["roc_auc"] for d in nrti_drugs]),
        "nnrti_macro_auc": _safe_mean([d_mets[d]["roc_auc"] for d in nnrti_drugs]),
        "difficult5_macro_auc": _safe_mean([d_mets[d]["roc_auc"] for d in diff_drugs]),
        "low_sample4_macro_auc": _safe_mean([d_mets[d]["roc_auc"] for d in low_drugs]),
        "macro_pr_auc_trapz": _safe_mean([d_mets[d]["pr_auc_trapz"] for d in drugs_present]),
        "macro_ap_score": _safe_mean([d_mets[d]["ap_score"] for d in drugs_present]),
        "macro_brier_score": _safe_mean([d_mets[d]["brier_score"] for d in drugs_present]),
        "macro_ece": _safe_mean([d_mets[d]["ece"] for d in drugs_present]),
        "macro_ece_recalibrated": _safe_mean([d_mets[d]["ece_recalibrated"] for d in drugs_present]),
        "macro_brier_recalibrated": _safe_mean([d_mets[d]["brier_recalibrated"] for d in drugs_present]),
        "macro_acc_05": _safe_mean([d_mets[d]["acc_05"] for d in drugs_present]),
        "macro_sens_05": _safe_mean([d_mets[d]["sens_05"] for d in drugs_present]),
        "macro_spec_05": _safe_mean([d_mets[d]["spec_05"] for d in drugs_present]),
        "macro_f1_05": _safe_mean([d_mets[d]["f1_05"] for d in drugs_present]),
        "macro_acc_youden": _safe_mean([d_mets[d]["acc_youden"] for d in drugs_present]),
        "macro_sens_youden": _safe_mean([d_mets[d]["sens_youden"] for d in drugs_present]),
        "macro_spec_youden": _safe_mean([d_mets[d]["spec_youden"] for d in drugs_present]),
        "macro_f1_youden": _safe_mean([d_mets[d]["f1_youden"] for d in drugs_present]),
        "macro_log10_fc_rmse": _safe_mean([d_mets[d]["log10_fc_rmse"] for d in drugs_present]),
        "macro_log10_fc_mae": _safe_mean([d_mets[d]["log10_fc_mae"] for d in drugs_present]),
        "macro_log10_fc_pearson": _safe_mean([d_mets[d]["log10_fc_pearson"] for d in drugs_present]),
        "macro_log10_fc_spearman": _safe_mean([d_mets[d]["log10_fc_spearman"] for d in drugs_present]),
    }


def _aggregate_seed_mean_row(track: str, model_base: str, seed_summary_rows: List[dict]) -> dict:
    out = {
        "track": track,
        "model": f"{model_base} [5-Seed Mean +/- SD]",
        "macro_roc_auc": _safe_mean([r["macro_roc_auc"] for r in seed_summary_rows]),
        "macro_roc_auc_std": round(
            float(np.std([r["macro_roc_auc"] for r in seed_summary_rows], ddof=1)), 5
        ) if len(seed_summary_rows) > 1 else 0.0,
    }
    for key in (
        "pi_macro_auc",
        "nrti_macro_auc",
        "nnrti_macro_auc",
        "difficult5_macro_auc",
        "low_sample4_macro_auc",
        *SUMMARY_MACRO_KEYS,
    ):
        out[key] = _safe_mean([r[key] for r in seed_summary_rows])
    return out


def _compute_reliability_bins(df_oof: pd.DataFrame, track: str, model_label: str, n_bins: int = 10) -> List[dict]:
    probs = df_oof["prob"].to_numpy(dtype=np.float64)
    labels = df_oof["label"].to_numpy(dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_tot = max(len(probs), 1)
    rows = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        cnt = int(mask.sum())
        rows.append({
            "track": track,
            "model": model_label,
            "bin_idx": i,
            "bin_lower": round(lo, 2),
            "bin_upper": round(hi, 2),
            "count": cnt,
            "proportion": round(cnt / float(n_tot), 6),
            "mean_confidence": round(float(np.mean(probs[mask])), 6) if cnt > 0 else float("nan"),
            "empirical_positive_rate": round(float(np.mean(labels[mask])), 6) if cnt > 0 else float("nan"),
        })
    return rows


def evaluate_predictions(
    predictions_dir: Path,
    eval_out_dir: Path,
    n_boot: int = 10000,
    tracks: Sequence[str] = ("track_b", "track_a"),
    seeds: Sequence[int] = (42, 123, 456, 789, 101112),
    expected_rows: Optional[int] = 28164,
    expected_drugs: Optional[int] = 18,
    allow_partial_seeds: bool = False,
) -> dict:
    """Execute aligned OOF evaluation matching the full verified EXP-401 results schema."""
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    all_summary: List[dict] = []
    seed_level_rows: List[dict] = []
    ensemble_rows: List[dict] = []
    all_per_drug: List[dict] = []
    all_per_fold: List[pd.DataFrame] = []
    all_paired_macro: List[pd.DataFrame] = []
    all_paired_per_drug: List[pd.DataFrame] = []
    all_paired_low_sample: List[pd.DataFrame] = []
    all_paired_isolate_sens: List[pd.DataFrame] = []
    family_manifest_rows: List[dict] = []
    rel_bins_by_track: Dict[str, List[dict]] = {}

    for track in tracks:
        track_ens_oofs: Dict[str, pd.DataFrame] = {}
        track_seed_lists: Dict[str, List[pd.DataFrame]] = {}
        rel_bins_by_track[track] = []

        for m in MULTI_SEED_MODELS:
            seed_paths = [predictions_dir / f"oof_{m}_{track}_seed{s}.csv" for s in seeds]
            present = [p.exists() for p in seed_paths]
            if not any(present):
                continue
            if not all(present) and not allow_partial_seeds:
                missing_names = [p.name for p, ok in zip(seed_paths, present) if not ok]
                raise FileNotFoundError(f"Missing seed prediction files for {m} on {track}: {missing_names}")

            seed_summary_rows, seed_dfs = [], []
            for s, p in zip(seeds, seed_paths):
                if not p.exists():
                    continue
                df_s = validate_oof_dataframe(pd.read_csv(p), expected_rows=expected_rows, expected_drugs=expected_drugs)
                seed_dfs.append(df_s)
                lbl = f"{m} [Seed {s}]"
                d_mets = {d: compute_drug_metrics(df_s[df_s["drug"] == d]) for d in DRUG_ORDER if (df_s["drug"] == d).any()}
                for d, dm in d_mets.items():
                    all_per_drug.append({"track": track, "model": lbl, "drug_class": DRUG_TO_CLASS[d], "drug": d, **dm})
                all_per_fold.append(compute_fold_metrics_table(df_s, lbl, track))
                row_s = _summarize_macro_row(track, lbl, d_mets, macro_std=0.0)
                seed_summary_rows.append(row_s)
                seed_level_rows.append(row_s)
                all_summary.append(row_s)

            if len(seed_dfs) == len(seeds):
                track_seed_lists[f"{m} [5-Seed Mean]"] = seed_dfs
                mean_row = _aggregate_seed_mean_row(track, m, seed_summary_rows)
                seed_level_rows.append(mean_row)
                all_summary.append(mean_row)

            p_ens = predictions_dir / f"oof_{m}_{track}_seed_ensemble.csv"
            if p_ens.exists():
                df_e = validate_oof_dataframe(pd.read_csv(p_ens), expected_rows=expected_rows, expected_drugs=expected_drugs)
                lbl_e = f"{m} [5-Seed Ensemble]"
                track_ens_oofs[lbl_e] = df_e
                d_mets_e = {d: compute_drug_metrics(df_e[df_e["drug"] == d]) for d in DRUG_ORDER if (df_e["drug"] == d).any()}
                for d, dm in d_mets_e.items():
                    all_per_drug.append({"track": track, "model": lbl_e, "drug_class": DRUG_TO_CLASS[d], "drug": d, **dm})
                all_per_fold.append(compute_fold_metrics_table(df_e, lbl_e, track))
                ens_row = _summarize_macro_row(track, lbl_e, d_mets_e, macro_std=0.0)
                ensemble_rows.append(ens_row)
                all_summary.append(ens_row)
                rel_bins_by_track[track].extend(_compute_reliability_bins(df_e, track, lbl_e))

        p_m06 = predictions_dir / f"oof_M06Max_Matched_{track}_seed42.csv"
        if p_m06.exists():
            df_m6 = validate_oof_dataframe(pd.read_csv(p_m06), expected_rows=expected_rows, expected_drugs=expected_drugs)
            lbl6 = "M06Max_Matched [Seed 42]"
            track_ens_oofs[lbl6] = df_m6
            track_seed_lists[lbl6] = [df_m6]
            d_mets6 = {d: compute_drug_metrics(df_m6[df_m6["drug"] == d]) for d in DRUG_ORDER if (df_m6["drug"] == d).any()}
            for d, dm in d_mets6.items():
                all_per_drug.append({"track": track, "model": lbl6, "drug_class": DRUG_TO_CLASS[d], "drug": d, **dm})
            all_per_fold.append(compute_fold_metrics_table(df_m6, lbl6, track))
            m06_row = _summarize_macro_row(track, lbl6, d_mets6, macro_std=0.0)
            ensemble_rows.append(m06_row)
            all_summary.append(m06_row)
            rel_bins_by_track[track].extend(_compute_reliability_bins(df_m6, track, lbl6))

        mean_pairs = [
            ("EXP401_Joint [5-Seed Mean]", comp)
            for comp in ("M01_Matched [5-Seed Mean]", "JointSharedNoDrugControl [5-Seed Mean]", "M07_Matched [5-Seed Mean]", "M06Max_Matched [Seed 42]")
            if "EXP401_Joint [5-Seed Mean]" in track_seed_lists and comp in track_seed_lists
        ]
        if mean_pairs:
            sub_mean = {m: track_seed_lists[m] for pair in mean_pairs for m in pair}
            all_paired_macro.append(paired_seed_mean_cluster_comparison_family(sub_mean, mean_pairs, track=track, family_name=f"{track}_mean_primary", n_boot=n_boot, cluster_col="sequence_hash_md5"))
            all_paired_isolate_sens.append(paired_seed_mean_cluster_comparison_family(sub_mean, mean_pairs, track=track, family_name=f"{track}_mean_isolate_sensitivity", n_boot=n_boot, cluster_col="canonical_isolate_id"))
            for cand_m, comp_m in mean_pairs:
                all_paired_per_drug.append(paired_per_drug_cluster_comparison_family(sub_mean, cand_m, comp_m, track=track, family_name=f"{track}_mean_per_drug_m18", drugs_subset=DRUG_ORDER, n_boot=n_boot, cluster_col="sequence_hash_md5"))
                all_paired_low_sample.append(paired_per_drug_cluster_comparison_family(sub_mean, cand_m, comp_m, track=track, family_name=f"{track}_mean_low_sample_m4", drugs_subset=LOW_SAMPLE_DRUGS, n_boot=n_boot, cluster_col="sequence_hash_md5"))
            for fam_name, res_unit, m_cnt in (
                (f"{track}_mean_primary", "sequence_hash_md5", len(mean_pairs)),
                (f"{track}_mean_isolate_sensitivity", "canonical_isolate_id", len(mean_pairs)),
                (f"{track}_mean_per_drug_m18", "sequence_hash_md5", len(DRUG_ORDER)),
                (f"{track}_mean_low_sample_m4", "sequence_hash_md5", len(LOW_SAMPLE_DRUGS)),
            ):
                family_manifest_rows.append({"track": track, "family": fam_name, "resampling_unit": res_unit, "m_hypotheses": m_cnt, "included_pairs": "; ".join(f"{c} vs {b}" for c, b in mean_pairs), "reported_untested_or_sensitivity_models": "None", "status": "EXECUTED"})

        ens_pairs = [
            ("EXP401_Joint [5-Seed Ensemble]", comp)
            for comp in ("M01_Matched [5-Seed Ensemble]", "JointSharedNoDrugControl [5-Seed Ensemble]", "M07_Matched [5-Seed Ensemble]", "M06Max_Matched [Seed 42]")
            if "EXP401_Joint [5-Seed Ensemble]" in track_ens_oofs and comp in track_ens_oofs
        ]
        if ens_pairs:
            sub_ens = {m: track_ens_oofs[m] for pair in ens_pairs for m in pair}
            all_paired_macro.append(paired_cluster_comparison_family(sub_ens, ens_pairs, track=track, family_name=f"{track}_ens_secondary", n_boot=n_boot, cluster_col="sequence_hash_md5"))
            all_paired_isolate_sens.append(paired_cluster_comparison_family(sub_ens, ens_pairs, track=track, family_name=f"{track}_ens_isolate_sensitivity", n_boot=n_boot, cluster_col="canonical_isolate_id"))
            for cand_m, comp_m in ens_pairs:
                all_paired_per_drug.append(paired_per_drug_cluster_comparison_family(sub_ens, cand_m, comp_m, track=track, family_name=f"{track}_ens_per_drug_m18", drugs_subset=DRUG_ORDER, n_boot=n_boot, cluster_col="sequence_hash_md5"))
                all_paired_low_sample.append(paired_per_drug_cluster_comparison_family(sub_ens, cand_m, comp_m, track=track, family_name=f"{track}_ens_low_sample_m4", drugs_subset=LOW_SAMPLE_DRUGS, n_boot=n_boot, cluster_col="sequence_hash_md5"))
            for fam_name, res_unit in ((f"{track}_ens_secondary", "sequence_hash_md5"), (f"{track}_ens_isolate_sensitivity", "canonical_isolate_id")):
                family_manifest_rows.append({"track": track, "family": fam_name, "resampling_unit": res_unit, "m_hypotheses": len(ens_pairs), "included_pairs": "; ".join(f"{c} vs {b}" for c, b in ens_pairs), "reported_untested_or_sensitivity_models": "None", "status": "EXECUTED"})

    written = []
    if all_summary:
        df_sum = pd.DataFrame(all_summary)
        atomic_write_csv(df_sum, eval_out_dir / "EVALUATION_SUMMARY.csv")
        atomic_write_csv(df_sum[CALIBRATION_COLS], eval_out_dir / "CALIBRATION_SUMMARY.csv")
        written.extend(["EVALUATION_SUMMARY.csv", "CALIBRATION_SUMMARY.csv"])
    if seed_level_rows:
        atomic_write_csv(pd.DataFrame(seed_level_rows), eval_out_dir / "SEED_LEVEL_METRICS.csv")
        written.append("SEED_LEVEL_METRICS.csv")
    if ensemble_rows:
        atomic_write_csv(pd.DataFrame(ensemble_rows), eval_out_dir / "ENSEMBLE_METRICS.csv")
        written.append("ENSEMBLE_METRICS.csv")
    if all_per_drug:
        atomic_write_csv(pd.DataFrame(all_per_drug), eval_out_dir / "PER_DRUG_METRICS.csv")
        written.append("PER_DRUG_METRICS.csv")
    if all_per_fold:
        atomic_write_csv(pd.concat(all_per_fold, ignore_index=True), eval_out_dir / "PER_FOLD_METRICS.csv")
        written.append("PER_FOLD_METRICS.csv")
    if all_paired_macro:
        atomic_write_csv(pd.concat(all_paired_macro, ignore_index=True), eval_out_dir / "PAIRED_COMPARISONS.csv")
        written.append("PAIRED_COMPARISONS.csv")
    if all_paired_per_drug:
        atomic_write_csv(pd.concat(all_paired_per_drug, ignore_index=True), eval_out_dir / "PAIRED_PER_DRUG_COMPARISONS.csv")
        written.append("PAIRED_PER_DRUG_COMPARISONS.csv")
    if all_paired_low_sample:
        atomic_write_csv(pd.concat(all_paired_low_sample, ignore_index=True), eval_out_dir / "PAIRED_LOW_SAMPLE_COMPARISONS.csv")
        written.append("PAIRED_LOW_SAMPLE_COMPARISONS.csv")
    if all_paired_isolate_sens:
        atomic_write_csv(pd.concat(all_paired_isolate_sens, ignore_index=True), eval_out_dir / "PAIRED_ISOLATE_SENSITIVITY.csv")
        written.append("PAIRED_ISOLATE_SENSITIVITY.csv")
    if family_manifest_rows:
        atomic_write_csv(pd.DataFrame(family_manifest_rows), eval_out_dir / "PAIRED_FAMILY_MANIFEST.csv")
        written.append("PAIRED_FAMILY_MANIFEST.csv")
    for track, rows in rel_bins_by_track.items():
        if rows:
            fname = f"reliability_bins_{track}.csv"
            atomic_write_csv(pd.DataFrame(rows), eval_out_dir / fname)
            written.append(fname)

    return {"tracks_evaluated": list(tracks), "files_written": written, "summary_rows": len(all_summary)}


def run_smoke_test(n_boot: int = 200) -> dict:
    """Verify full evaluation pipeline and exact column alignment with published results CSVs."""
    rng = np.random.default_rng(42)
    n_seq = 60
    seq_hashes = [f"seq_{i:04d}" for i in range(n_seq)]

    with tempfile.TemporaryDirectory() as tmp:
        pred_dir = Path(tmp) / "predictions"
        out_dir = Path(tmp) / "results"
        pred_dir.mkdir(parents=True, exist_ok=True)

        def _make_df(model: str, seed: int, shift: float):
            rows = []
            for d in DRUG_ORDER:
                for i in range(n_seq):
                    fc = 6.0 if (i % 3 == 0) else 1.2
                    lbl = int(fc >= 3.0)
                    z = (shift if lbl == 1 else -shift * 0.8) + rng.normal(0.0, 0.7)
                    rows.append({
                        "uid": f"{DRUG_TO_CLASS[d]}_{i}", "gene_class": DRUG_TO_CLASS[d],
                        "protein": "PI" if DRUG_TO_CLASS[d] == "PI" else "RT", "drug": d, "sample_idx": i,
                        "seq_id": f"s_{i}", "canonical_isolate_id": f"iso_{i}", "sequence_hash_md5": seq_hashes[i],
                        "fold": (i % 3) + 1, "label": lbl, "fc_true": fc, "logit": z,
                        "prob": float(1.0 / (1.0 + np.exp(-z))), "pred_log10_fc": np.log10(fc),
                        "model": model, "track": "track_b", "seed": seed,
                    })
            return pd.DataFrame(rows)

        for model, shift in [("EXP401_Joint", 2.4), ("JointSharedNoDrugControl", 1.8), ("M01_Matched", 1.1), ("M07_Matched", 1.2)]:
            dfs = []
            for s in (42, 123):
                df_s = _make_df(model, s, shift)
                df_s.to_csv(pred_dir / f"oof_{model}_track_b_seed{s}.csv", index=False)
                dfs.append(df_s)
            df_ens = dfs[0].copy()
            df_ens["prob"] = 0.5 * (dfs[0]["prob"] + dfs[1]["prob"])
            df_ens["logit"] = 0.5 * (dfs[0]["logit"] + dfs[1]["logit"])
            df_ens["seed"] = -1
            df_ens.to_csv(pred_dir / f"oof_{model}_track_b_seed_ensemble.csv", index=False)
        _make_df("M06Max_Matched", 42, 0.9).to_csv(pred_dir / "oof_M06Max_Matched_track_b_seed42.csv", index=False)

        res = evaluate_predictions(
            pred_dir, out_dir, n_boot=n_boot, tracks=("track_b",), seeds=(42, 123),
            expected_rows=n_seq * len(DRUG_ORDER), expected_drugs=18,
        )
        schema_pairs = [
            (out_dir / "EVALUATION_SUMMARY.csv", REPO_ROOT / "results" / "summary" / "EVALUATION_SUMMARY.csv"),
            (out_dir / "ENSEMBLE_METRICS.csv", REPO_ROOT / "results" / "summary" / "ENSEMBLE_METRICS.csv"),
            (out_dir / "SEED_LEVEL_METRICS.csv", REPO_ROOT / "results" / "summary" / "SEED_LEVEL_METRICS.csv"),
            (out_dir / "PER_DRUG_METRICS.csv", REPO_ROOT / "results" / "per_drug" / "PER_DRUG_METRICS.csv"),
            (out_dir / "CALIBRATION_SUMMARY.csv", REPO_ROOT / "results" / "calibration" / "CALIBRATION_SUMMARY.csv"),
            (out_dir / "PAIRED_COMPARISONS.csv", REPO_ROOT / "results" / "statistics" / "PAIRED_COMPARISONS.csv"),
            (out_dir / "PAIRED_PER_DRUG_COMPARISONS.csv", REPO_ROOT / "results" / "statistics" / "PAIRED_PER_DRUG_COMPARISONS.csv"),
            (out_dir / "PAIRED_LOW_SAMPLE_COMPARISONS.csv", REPO_ROOT / "results" / "statistics" / "PAIRED_LOW_SAMPLE_COMPARISONS.csv"),
            (out_dir / "PAIRED_ISOLATE_SENSITIVITY.csv", REPO_ROOT / "results" / "statistics" / "PAIRED_ISOLATE_SENSITIVITY.csv"),
            (out_dir / "PAIRED_FAMILY_MANIFEST.csv", REPO_ROOT / "results" / "statistics" / "PAIRED_FAMILY_MANIFEST.csv"),
            (out_dir / "reliability_bins_track_b.csv", REPO_ROOT / "results" / "calibration" / "reliability_bins_track_b.csv"),
        ]
        for gen_p, ref_p in schema_pairs:
            c_gen = pd.read_csv(gen_p, nrows=0).columns.tolist()
            c_ref = pd.read_csv(ref_p, nrows=0).columns.tolist()
            assert c_gen == c_ref, f"Column mismatch for {gen_p.name}: {c_gen} != {c_ref}"
    return {"smoke_test_status": "PASS", "schema_verified_tables": len(schema_pairs), **res}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate EXP-401 aligned OOF predictions with cluster bootstrap.")
    p.add_argument("--output-dir", type=Path, default=None, help="Training output directory containing predictions/")
    p.add_argument("--predictions-dir", type=Path, default=None, help="Explicit predictions CSV directory")
    p.add_argument("--eval-out-dir", type=Path, default=None, help="Destination directory for summary CSVs")
    p.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples (default: 10000)")
    p.add_argument("--allow-partial-seeds", action="store_true", help="Allow evaluation if fewer than 5 seeds exist")
    p.add_argument("--smoke-test", action="store_true", help="Run offline synthetic OOF + schema-parity verification")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        print(json.dumps(run_smoke_test(), indent=2))
        return 0
    out_base = get_output_dir(args.output_dir)
    pred_dir = args.predictions_dir or (out_base / "predictions")
    if not pred_dir.exists():
        print(
            f"Predictions directory not found: {pred_dir}\n"
            "Published summary/statistical CSVs are already available in results/.\n"
            "Run with --smoke-test to verify the cluster bootstrap pipeline and CSV schemas.",
            file=sys.stderr,
        )
        return 2
    eval_dir = args.eval_out_dir or (out_base / "results")
    summary = evaluate_predictions(pred_dir, eval_dir, n_boot=args.n_boot, allow_partial_seeds=args.allow_partial_seeds)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
