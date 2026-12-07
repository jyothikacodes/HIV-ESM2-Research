"""
Aligned OOF Evaluation & Exact-Sequence-Cluster Bootstrap Pipeline for EXP-401.

Implements:
  - Per-drug, per-class, difficult-5, low-sample-4, per-fold, and macro AUROC
  - PR-AUC (AP & trapezoidal), Brier score, 10-bin ECE
  - Leak-free out-of-fold Platt recalibration and out-of-fold Youden thresholds
  - Continuous log10(FC) RMSE / MAE / Pearson / Spearman metrics
  - Exact-sequence-cluster (sequence_hash_md5) paired bootstrap preserving
    shared RT hashes across NRTI & NNRTI, with Davison-Hinkley +1 p-values
  - Canonical-isolate (canonical_isolate_id) cluster sensitivity analysis
  - Holm-Bonferroni step-down multiplicity correction
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data.joint_dataset import DRUG_CLASSES, DRUG_ORDER, DRUG_TO_CLASS

DIFFICULT_DRUGS = ["RPV", "DDI", "ETR", "TDF", "D4T"]
LOW_SAMPLE_DRUGS = ["RPV", "ETR", "TDF", "DDI"]


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down multiplicity correction."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for k, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(m - k) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        prop = float(np.mean(in_bin))
        if prop > 0.0:
            acc = float(np.mean(labels[in_bin]))
            conf = float(np.mean(probs[in_bin]))
            ece += abs(conf - acc) * prop
    return float(ece)


def validate_oof_dataframe(
    df: pd.DataFrame,
    expected_rows: Optional[int] = 28164,
    expected_drugs: Optional[int] = 18,
) -> pd.DataFrame:
    """Validate OOF schema, finiteness, probability support, and label consistency."""
    req_cols = [
        "uid", "gene_class", "drug", "sample_idx",
        "canonical_isolate_id", "sequence_hash_md5",
        "fold", "label", "fc_true", "logit", "prob",
    ]
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"OOF DataFrame missing required columns: {missing}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} OOF rows, got {len(df)}")
    if expected_drugs is not None and df["drug"].nunique() != expected_drugs:
        raise ValueError(f"Expected {expected_drugs} drugs, got {df['drug'].nunique()}")

    for col in ["fold", "label", "fc_true", "logit", "prob"]:
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy()
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite / NaN values detected in column '{col}'")

    probs = df["prob"].to_numpy(dtype=np.float64)
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("Probabilities outside [0, 1]")

    dups = int(df.duplicated(subset=["drug", "sample_idx"]).sum())
    if dups > 0:
        raise ValueError(f"Found {dups} duplicate (drug, sample_idx) rows")

    expected_lbl = (df["fc_true"].to_numpy(dtype=np.float64) >= 3.0).astype(int)
    lbl_mismatch = int((df["label"].to_numpy(dtype=int) != expected_lbl).sum())
    if lbl_mismatch > 0:
        raise ValueError(f"Found {lbl_mismatch} label != (fc_true >= 3.0) mismatches")

    return df.sort_values(["drug", "sample_idx"]).reset_index(drop=True)


def assert_oofs_aligned(dfs_by_model: Dict[str, pd.DataFrame]) -> None:
    """Verify exact row-by-row key/fold/label alignment across all compared models."""
    names = list(dfs_by_model.keys())
    if len(names) < 2:
        return
    key_cols = ["uid", "drug", "sample_idx", "fold", "label", "sequence_hash_md5", "canonical_isolate_id"]
    ref = dfs_by_model[names[0]][key_cols].reset_index(drop=True)
    for name in names[1:]:
        cur = dfs_by_model[name][key_cols].reset_index(drop=True)
        if not cur.equals(ref):
            raise AssertionError(f"Alignment mismatch between {names[0]} and {name}")


def _confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true, y_pred))
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return acc, sens, spec, f1


def compute_oof_youden_predictions(df_drug: pd.DataFrame) -> np.ndarray:
    """Leak-free OOF Youden-J threshold selection (`fold != fv` applied to `fold == fv`)."""
    folds = df_drug["fold"].to_numpy(dtype=int)
    labels = df_drug["label"].to_numpy(dtype=int)
    probs = df_drug["prob"].to_numpy(dtype=np.float64)
    preds = np.zeros(len(df_drug), dtype=int)
    for fv in np.unique(folds):
        tr_m = folds != fv
        te_m = folds == fv
        if tr_m.sum() > 0 and len(np.unique(labels[tr_m])) > 1:
            fpr, tpr, thresholds = roc_curve(labels[tr_m], probs[tr_m])
            thresh = float(thresholds[int(np.argmax(tpr - fpr))])
        else:
            thresh = 0.5
        preds[te_m] = (probs[te_m] >= thresh).astype(int)
    return preds


def compute_oof_recalibrated_probs(df_drug: pd.DataFrame) -> np.ndarray:
    """Leak-free OOF logistic recalibration (`fold != fv` fit -> `fold == fv` transform)."""
    folds = df_drug["fold"].to_numpy(dtype=int)
    labels = df_drug["label"].to_numpy(dtype=int)
    logits = df_drug["logit"].to_numpy(dtype=np.float64).reshape(-1, 1)
    raw_probs = df_drug["prob"].to_numpy(dtype=np.float64)
    cal_probs = raw_probs.copy()

    for fv in np.unique(folds):
        tr_m = folds != fv
        te_m = folds == fv
        y_tr = labels[tr_m]
        x_tr = logits[tr_m]
        if (
            tr_m.sum() >= 10
            and len(np.unique(y_tr)) > 1
            and np.isfinite(x_tr).all()
            and np.std(x_tr) > 1e-12
        ):
            clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
            clf.fit(x_tr, y_tr)
            p_te = clf.predict_proba(logits[te_m])[:, 1]
            cal_probs[te_m] = np.clip(p_te, 1e-7, 1.0 - 1e-7)
    return cal_probs


def compute_drug_metrics(df_drug: pd.DataFrame) -> dict:
    """Compute discrimination, PR, calibration (raw & OOF-recalibrated), and continuous metrics."""
    labels = df_drug["label"].to_numpy(dtype=int)
    probs = df_drug["prob"].to_numpy(dtype=np.float64)

    has_both = len(np.unique(labels)) > 1
    roc_auc = float(roc_auc_score(labels, probs)) if has_both else 0.5
    prec, rec, _ = precision_recall_curve(labels, probs)
    pr_auc_trapz = float(auc(rec, prec)) if has_both else 0.0
    ap_score = float(average_precision_score(labels, probs)) if has_both else 0.0
    brier = float(brier_score_loss(labels, probs))
    ece = compute_ece(probs, labels, n_bins=10)

    cal_probs = compute_oof_recalibrated_probs(df_drug)
    ece_recal = compute_ece(cal_probs, labels, n_bins=10)
    brier_recal = float(brier_score_loss(labels, cal_probs))

    acc05, sens05, spec05, f1_05 = _confusion_metrics(labels, (probs >= 0.5).astype(int))
    pred_youden = compute_oof_youden_predictions(df_drug)
    acc_y, sens_y, spec_y, f1_y = _confusion_metrics(labels, pred_youden)

    rmse, mae, pearson_r, rho = np.nan, np.nan, np.nan, np.nan
    if "pred_log10_fc" in df_drug.columns and df_drug["pred_log10_fc"].notna().all():
        y_logfc = np.log10(np.clip(df_drug["fc_true"].to_numpy(dtype=np.float64), 0.01, None))
        p_logfc = df_drug["pred_log10_fc"].to_numpy(dtype=np.float64)
        rmse = float(np.sqrt(np.mean((y_logfc - p_logfc) ** 2)))
        mae = float(np.mean(np.abs(y_logfc - p_logfc)))
        if len(y_logfc) > 2 and np.std(y_logfc) > 1e-12 and np.std(p_logfc) > 1e-12:
            pearson_r = float(pearsonr(y_logfc, p_logfc).statistic)
            rho = float(spearmanr(y_logfc, p_logfc).statistic)

    return {
        "n_samples": int(len(labels)),
        "n_resistant": int(labels.sum()),
        "n_susceptible": int(len(labels) - labels.sum()),
        "roc_auc": roc_auc,
        "pr_auc_trapz": pr_auc_trapz,
        "ap_score": ap_score,
        "brier_score": brier,
        "ece": ece,
        "ece_recalibrated": ece_recal,
        "brier_recalibrated": brier_recal,
        "acc_05": acc05,
        "sens_05": sens05,
        "spec_05": spec05,
        "f1_05": f1_05,
        "acc_youden": acc_y,
        "sens_youden": sens_y,
        "spec_youden": spec_y,
        "f1_youden": f1_y,
        "log10_fc_rmse": rmse,
        "log10_fc_mae": mae,
        "log10_fc_pearson": pearson_r,
        "log10_fc_spearman": rho,
    }


def compute_fold_metrics_table(df_oof: pd.DataFrame, model_label: str, track: str) -> pd.DataFrame:
    """Compute per-fold, per-drug, and fold-level macro AUROC rows."""
    rows = []
    for fv, grp_f in df_oof.groupby("fold"):
        d_aucs = []
        for d, grp_d in grp_f.groupby("drug"):
            if grp_d["label"].nunique() > 1:
                auc_val = float(roc_auc_score(grp_d["label"], grp_d["prob"]))
                d_aucs.append(auc_val)
                rows.append({
                    "track": track,
                    "model": model_label,
                    "fold": int(fv),
                    "drug": d,
                    "n_samples": int(len(grp_d)),
                    "n_resistant": int(grp_d["label"].sum()),
                    "roc_auc": auc_val,
                })
        rows.append({
            "track": track,
            "model": model_label,
            "fold": int(fv),
            "drug": "MACRO",
            "n_samples": int(len(grp_f)),
            "n_resistant": int(grp_f["label"].sum()),
            "roc_auc": float(np.mean(d_aucs)) if d_aucs else np.nan,
        })
    return pd.DataFrame(rows)


class SequenceClusterBootstrapEngine:
    """Vectorized tie-aware cluster-bootstrap AUROC engine (`sequence_hash_md5` or `canonical_isolate_id`)."""

    def __init__(self, df_ref: pd.DataFrame, cluster_col: str = "sequence_hash_md5") -> None:
        self.cluster_col = cluster_col
        clusters = df_ref[cluster_col].astype(str).to_numpy()
        uniq_c, c_inv = np.unique(clusters, return_inverse=True)
        self.n_clusters = int(len(uniq_c))
        self.drugs_present = [d for d in DRUG_ORDER if (df_ref["drug"].values == d).any()]

        self.drug_data = {}
        for d in self.drugs_present:
            rows = np.flatnonzero(df_ref["drug"].values == d)
            self.drug_data[d] = {
                "rows": rows,
                "labels": df_ref["label"].values[rows].astype(np.int64),
                "cluster_idx": c_inv[rows].astype(np.int64),
            }

    def generate_valid_draws(self, n_boot: int = 10000, seed: int = 42) -> Tuple[np.ndarray, int, int]:
        rng = np.random.default_rng(seed)
        drug_checks = {}
        for d, dd in self.drug_data.items():
            uniq_c, inv = np.unique(dd["cluster_idx"], return_inverse=True)
            pos_c = np.bincount(inv, weights=dd["labels"], minlength=len(uniq_c))
            neg_c = np.bincount(inv, weights=1 - dd["labels"], minlength=len(uniq_c))
            drug_checks[d] = (uniq_c, pos_c, neg_c)

        counts_list = []
        attempts = 0
        degenerate = 0
        while len(counts_list) < n_boot:
            attempts += 1
            if attempts > n_boot * 20:
                raise RuntimeError("Excessive degenerate bootstrap draws (>95% rejection rate)")
            draw = rng.integers(0, self.n_clusters, size=self.n_clusters)
            counts = np.bincount(draw, minlength=self.n_clusters).astype(np.int64)
            bad = False
            for uniq_c, pos_c, neg_c in drug_checks.values():
                w = counts[uniq_c]
                if np.dot(w, pos_c) == 0 or np.dot(w, neg_c) == 0:
                    bad = True
                    break
            if bad:
                degenerate += 1
                continue
            counts_list.append(counts)
        return np.vstack(counts_list), attempts, degenerate

    def eval_model_bootstraps(self, probs_full: np.ndarray, counts_matrix: np.ndarray) -> Dict[str, np.ndarray]:
        n_boot = counts_matrix.shape[0]
        drug_aucs = {}
        for d in self.drugs_present:
            dd = self.drug_data[d]
            s = probs_full[dd["rows"]].astype(np.float64)
            lbl = dd["labels"]
            c_idx = dd["cluster_idx"]
            order = np.argsort(s, kind="mergesort")
            s_ord = s[order]
            lbl_ord = lbl[order]
            c_ord = c_idx[order]

            is_new = np.empty(len(s_ord), dtype=bool)
            is_new[0] = True
            is_new[1:] = s_ord[1:] != s_ord[:-1]
            grp_id = np.cumsum(is_new) - 1
            n_grp = int(grp_id[-1]) + 1

            pos_m = lbl_ord == 1
            neg_m = lbl_ord == 0
            uniq_c = np.unique(c_ord)
            c_remap = np.searchsorted(uniq_c, c_ord)
            m_pos_t = sparse.csr_matrix(
                (np.ones(int(pos_m.sum()), dtype=np.float64), (grp_id[pos_m], c_remap[pos_m])),
                shape=(n_grp, len(uniq_c)),
            )
            m_neg_t = sparse.csr_matrix(
                (np.ones(int(neg_m.sum()), dtype=np.float64), (grp_id[neg_m], c_remap[neg_m])),
                shape=(n_grp, len(uniq_c)),
            )

            aucs_d = np.empty(n_boot, dtype=np.float64)
            w_all_t = counts_matrix[:, uniq_c].T.astype(np.float64)
            for start in range(0, n_boot, 2000):
                end = min(start + 2000, n_boot)
                w_t = w_all_t[:, start:end]
                p_g = (m_pos_t @ w_t).T
                q_g = (m_neg_t @ w_t).T
                q_cum = np.cumsum(q_g, axis=1)
                q_lt = q_cum - q_g
                u_stat = np.sum(p_g * (q_lt + 0.5 * q_g), axis=1)
                aucs_d[start:end] = u_stat / (p_g.sum(axis=1) * q_g.sum(axis=1))
            drug_aucs[d] = aucs_d
        return drug_aucs


def paired_cluster_comparison_family(
    dfs_aligned: Dict[str, pd.DataFrame],
    pairs: Sequence[Tuple[str, str]],
    track: str,
    family_name: str,
    n_boot: int = 10000,
    seed: int = 42,
    cluster_col: str = "sequence_hash_md5",
) -> pd.DataFrame:
    """Paired cluster bootstrap family across single/ensemble OOFs with Holm correction."""
    assert_oofs_aligned(dfs_aligned)
    df_ref = dfs_aligned[next(iter(dfs_aligned))]
    engine = SequenceClusterBootstrapEngine(df_ref, cluster_col=cluster_col)
    counts, attempts, degen = engine.generate_valid_draws(n_boot=n_boot, seed=seed)

    needed_models = sorted({m for pair in pairs for m in pair})
    boot_cache = {
        m: engine.eval_model_bootstraps(dfs_aligned[m]["prob"].to_numpy(dtype=np.float64), counts)
        for m in needed_models
    }

    records, raw_p = [], []
    drugs = engine.drugs_present
    min_p_bound = 2.0 / float(n_boot + 1)

    for cand_m, comp_m in pairs:
        obs_c = np.array([
            roc_auc_score(
                dfs_aligned[cand_m][dfs_aligned[cand_m]["drug"] == d]["label"],
                dfs_aligned[cand_m][dfs_aligned[cand_m]["drug"] == d]["prob"],
            )
            for d in drugs
        ])
        obs_b = np.array([
            roc_auc_score(
                dfs_aligned[comp_m][dfs_aligned[comp_m]["drug"] == d]["label"],
                dfs_aligned[comp_m][dfs_aligned[comp_m]["drug"] == d]["prob"],
            )
            for d in drugs
        ])
        boot_c = np.mean(np.column_stack([boot_cache[cand_m][d] for d in drugs]), axis=1)
        boot_b = np.mean(np.column_stack([boot_cache[comp_m][d] for d in drugs]), axis=1)
        deltas = boot_c - boot_b
        ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
        n_le = int(np.sum(deltas <= 0.0))
        n_ge = int(np.sum(deltas >= 0.0))
        p_dh = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / float(n_boot + 1)))
        raw_p.append(p_dh)
        records.append({
            "track": track,
            "family": family_name,
            "m_hypotheses": int(len(pairs)),
            "resampling_unit": cluster_col,
            "n_clusters": int(engine.n_clusters),
            "n_bootstraps": int(n_boot),
            "attempts": int(attempts),
            "degenerate_draws": int(degen),
            "min_observable_p": round(min_p_bound, 8),
            "candidate_model": cand_m,
            "comparator_model": comp_m,
            "drug": "ALL_18_MACRO",
            "candidate_macro_auc": round(float(np.mean(obs_c)), 5),
            "comparator_macro_auc": round(float(np.mean(obs_b)), 5),
            "delta_macro_auc": round(float(np.mean(obs_c) - np.mean(obs_b)), 5),
            "ci_95_lower": round(float(ci_lo), 5),
            "ci_95_upper": round(float(ci_hi), 5),
            "p_boot_plus1": round(p_dh, 6),
        })

    for rec, hp in zip(records, holm_bonferroni(raw_p)):
        rec["holm_adjusted_p"] = round(float(hp), 6)
        rec["holm_significant_005"] = bool(hp < 0.05)
    return pd.DataFrame(records)


def _normalize_model_seed_map(
    oofs_by_model: Dict[str, Union[pd.DataFrame, Sequence[pd.DataFrame]]]
) -> Tuple[Dict[str, List[pd.DataFrame]], Dict[str, pd.DataFrame]]:
    grouped: Dict[str, List[pd.DataFrame]] = {}
    flat: Dict[str, pd.DataFrame] = {}
    for m_name, val in oofs_by_model.items():
        dfs = [val] if isinstance(val, pd.DataFrame) else list(val)
        if not dfs:
            raise ValueError(f"Model '{m_name}' has empty OOF list")
        grouped[m_name] = dfs
        for idx, df_s in enumerate(dfs):
            flat[f"{m_name}__s{idx}"] = df_s
    assert_oofs_aligned(flat)
    return grouped, flat


def paired_seed_mean_cluster_comparison_family(
    oofs_by_model: Dict[str, Union[pd.DataFrame, Sequence[pd.DataFrame]]],
    pairs: Sequence[Tuple[str, str]],
    track: str,
    family_name: str,
    n_boot: int = 10000,
    seed: int = 42,
    cluster_col: str = "sequence_hash_md5",
) -> pd.DataFrame:
    """Paired cluster bootstrap over 5-seed mean macro AUROC with Holm correction."""
    grouped, _ = _normalize_model_seed_map(oofs_by_model)
    first_df = next(iter(grouped.values()))[0]
    engine = SequenceClusterBootstrapEngine(first_df, cluster_col=cluster_col)
    counts, attempts, degen = engine.generate_valid_draws(n_boot=n_boot, seed=seed)
    drugs = engine.drugs_present
    min_p_bound = 2.0 / float(n_boot + 1)

    needed = sorted({m for p in pairs for m in p})
    boot_macro_cache: Dict[str, np.ndarray] = {}
    obs_macro_cache: Dict[str, float] = {}
    for m_name in needed:
        seed_obs, seed_boots = [], []
        for df_s in grouped[m_name]:
            obs_d = [
                roc_auc_score(df_s[df_s["drug"] == d]["label"], df_s[df_s["drug"] == d]["prob"])
                for d in drugs
            ]
            seed_obs.append(float(np.mean(obs_d)))
            b_dict = engine.eval_model_bootstraps(df_s["prob"].to_numpy(dtype=np.float64), counts)
            seed_boots.append(np.mean(np.column_stack([b_dict[d] for d in drugs]), axis=1))
        obs_macro_cache[m_name] = float(np.mean(seed_obs))
        boot_macro_cache[m_name] = np.mean(np.column_stack(seed_boots), axis=1)

    records, raw_p = [], []
    for cand_m, comp_m in pairs:
        deltas = boot_macro_cache[cand_m] - boot_macro_cache[comp_m]
        ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
        n_le = int(np.sum(deltas <= 0.0))
        n_ge = int(np.sum(deltas >= 0.0))
        p_dh = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / float(n_boot + 1)))
        raw_p.append(p_dh)
        records.append({
            "track": track,
            "family": family_name,
            "m_hypotheses": int(len(pairs)),
            "resampling_unit": cluster_col,
            "n_clusters": int(engine.n_clusters),
            "n_bootstraps": int(n_boot),
            "attempts": int(attempts),
            "degenerate_draws": int(degen),
            "min_observable_p": round(min_p_bound, 8),
            "candidate_model": cand_m,
            "comparator_model": comp_m,
            "drug": "ALL_18_MACRO",
            "candidate_macro_auc": round(obs_macro_cache[cand_m], 5),
            "comparator_macro_auc": round(obs_macro_cache[comp_m], 5),
            "delta_macro_auc": round(obs_macro_cache[cand_m] - obs_macro_cache[comp_m], 5),
            "ci_95_lower": round(float(ci_lo), 5),
            "ci_95_upper": round(float(ci_hi), 5),
            "p_boot_plus1": round(p_dh, 6),
        })

    for rec, hp in zip(records, holm_bonferroni(raw_p)):
        rec["holm_adjusted_p"] = round(float(hp), 6)
        rec["holm_significant_005"] = bool(hp < 0.05)
    return pd.DataFrame(records)


def paired_per_drug_cluster_comparison_family(
    oofs_by_model: Dict[str, Union[pd.DataFrame, Sequence[pd.DataFrame]]],
    cand_m: str,
    comp_m: str,
    track: str,
    family_name: str,
    drugs_subset: Sequence[str] = DRUG_ORDER,
    n_boot: int = 10000,
    seed: int = 42,
    cluster_col: str = "sequence_hash_md5",
) -> pd.DataFrame:
    """Paired per-drug Holm-Bonferroni bootstrap family (`m=18` or `m=4`)."""
    grouped, _ = _normalize_model_seed_map({cand_m: oofs_by_model[cand_m], comp_m: oofs_by_model[comp_m]})
    first_df = grouped[cand_m][0]
    engine = SequenceClusterBootstrapEngine(first_df, cluster_col=cluster_col)
    counts, attempts, degen = engine.generate_valid_draws(n_boot=n_boot, seed=seed)
    target_drugs = [d for d in drugs_subset if d in engine.drugs_present]
    min_p_bound = 2.0 / float(n_boot + 1)

    seed_boots_by_m: Dict[str, List[Dict[str, np.ndarray]]] = {
        m_name: [
            engine.eval_model_bootstraps(df_s["prob"].to_numpy(dtype=np.float64), counts)
            for df_s in grouped[m_name]
        ]
        for m_name in (cand_m, comp_m)
    }

    records, raw_p = [], []
    for d in target_drugs:
        obs_c = float(np.mean([
            roc_auc_score(df_s[df_s["drug"] == d]["label"], df_s[df_s["drug"] == d]["prob"])
            for df_s in grouped[cand_m]
        ]))
        obs_b = float(np.mean([
            roc_auc_score(df_s[df_s["drug"] == d]["label"], df_s[df_s["drug"] == d]["prob"])
            for df_s in grouped[comp_m]
        ]))
        boot_c = np.mean(np.column_stack([sb[d] for sb in seed_boots_by_m[cand_m]]), axis=1)
        boot_b = np.mean(np.column_stack([sb[d] for sb in seed_boots_by_m[comp_m]]), axis=1)
        deltas = boot_c - boot_b
        ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
        n_le = int(np.sum(deltas <= 0.0))
        n_ge = int(np.sum(deltas >= 0.0))
        p_dh = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / float(n_boot + 1)))
        raw_p.append(p_dh)
        records.append({
            "track": track,
            "family": family_name,
            "m_hypotheses": int(len(target_drugs)),
            "resampling_unit": cluster_col,
            "n_clusters": int(engine.n_clusters),
            "n_bootstraps": int(n_boot),
            "attempts": int(attempts),
            "degenerate_draws": int(degen),
            "min_observable_p": round(min_p_bound, 8),
            "candidate_model": cand_m,
            "comparator_model": comp_m,
            "drug": d,
            "candidate_auc": round(obs_c, 5),
            "comparator_auc": round(obs_b, 5),
            "delta_auc": round(obs_c - obs_b, 5),
            "ci_95_lower": round(float(ci_lo), 5),
            "ci_95_upper": round(float(ci_hi), 5),
            "p_boot_plus1": round(p_dh, 6),
        })

    for rec, hp in zip(records, holm_bonferroni(raw_p)):
        rec["holm_adjusted_p"] = round(float(hp), 6)
        rec["holm_significant_005"] = bool(hp < 0.05)
    return pd.DataFrame(records)
