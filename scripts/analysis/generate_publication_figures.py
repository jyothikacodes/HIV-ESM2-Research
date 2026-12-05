#!/usr/bin/env python3
"""
Generate all publication figures for the upgraded HIV-ESM2-Research repository
exclusively from verified CSV/JSON artifacts in results/ and data/derived/.

Output figures:
  - figures/methodology/fig1_methodology_workflow.png
  - figures/performance/fig2_track_b_overall_comparison.png
  - figures/performance/fig3_track_a_vs_b_and_seed_variability.png
  - figures/per_drug/fig4_per_drug_auroc_comparison.png
  - figures/per_drug/fig5_low_sample_difficult_drugs.png
  - figures/interpretability/fig6_mechanism_ablation_decomposition.png
  - figures/performance/fig7_calibration_and_brier.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.joint_dataset import DRUG_ORDER, DRUG_TO_CLASS
from src.interpretability.mechanism_decomposition import compute_per_drug_causal_decomposition

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})

COLORS = {
    "EXP401_Joint": "#0072B2",
    "JointSharedNoDrugControl": "#009E73",
    "M01_Matched": "#E69F00",
    "M07_Matched": "#CC79A7",
    "M06Max_Matched": "#7F7F7F",
}
SHORT_NAMES = {
    "EXP401_Joint": "EXP401_Joint\n(+Drug Cond.)",
    "JointSharedNoDrugControl": "NoDrugControl\n(Shared Only)",
    "M07_Matched": "M07_Matched\n(XGBoost)",
    "M01_Matched": "M01_Matched\n(Per-Drug)",
    "M06Max_Matched": "M06Max\n(LogReg)",
}


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig1_methodology(split_json: dict, out_path: Path) -> None:
    """Create publication architecture & experimental design diagram."""
    fig, ax = plt.subplots(figsize=(15.4, 5.9))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 5.9)
    ax.axis("off")

    ax.text(
        7.7, 5.56,
        "EXP-401 Joint Multi-Drug Resistance Architecture & Sequence-Disjoint Evaluation Pipeline",
        ha="center", va="center", fontsize=13.2, fontweight="bold", color="#1A1A1A",
    )

    def _box(x, y, w, h, title, body, fc="#F5F8FB", ec="#2B5B84", title_color="#12355B"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.5, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=9.8, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 0.48) / 2, body, ha="center", va="center",
                fontsize=8.0, color="#222222", linespacing=1.34)

    def _arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.6, color="#4A5568"),
        )

    n_eval = split_json["evaluated_samples"]
    n_labels = split_json["total_finite_drug_evaluations"]
    tb = split_json["track_b_unified"]
    ta = split_json["track_a_unified"]

    _box(
        0.25, 2.30, 3.05, 2.60,
        "1. Stanford HIVDB Cohort",
        f"{n_eval:,} evaluated panels\n"
        f"{n_labels:,} finite drug-FC pairs\n"
        f"{tb['unique_canonical_isolate_id']:,} canonical isolates\n"
        f"{tb['unique_sequence_hash_md5']:,} unique sequences\n"
        "18 drugs: 8 PI | 6 NRTI | 4 NNRTI\n"
        "ESM-2 (650M, d=1280)",
        fc="#EEF4FA", ec="#2C5282",
    )
    _arrow(3.38, 3.60, 3.82, 3.60)

    _box(
        3.90, 2.30, 3.10, 2.60,
        "2. Anti-Leakage Splits",
        "Track B (Primary Benchmark):\n"
        "• 3-fold sequence-disjoint\n"
        f"• {tb['sequence_hashes_crossing_folds']} seq & {tb['isolate_ids_crossing_folds']} iso crossings\n"
        "Track A (Isolate-Disjoint):\n"
        f"• 5-fold ({ta['sequence_hashes_crossing_folds']} cross-fold seqs)\n"
        "85/15 group-disjoint val",
        fc="#F0FFF4", ec="#276749", title_color="#1C4532",
    )
    _arrow(7.08, 3.60, 7.52, 3.60)

    _box(
        7.60, 2.30, 3.95, 2.60,
        "3. EXP401_Joint (1,915,011 params)",
        "Shared PR (99) / RT (240) Encoder:\n"
        "• ΔESM + MutMask + GeneID + PosEnc + MHA\n"
        "Class + Drug Queries (18 drugs, 3 classes)\n"
        "Rarity Cross-Attn (+ γ·log rarity_weight)\n"
        "Train-only fold freq (zero leakage)\n"
        "Masked BCE + 0.5·SmoothL1(log10 FC)",
        fc="#FFFBEB", ec="#B7791F", title_color="#744210",
    )
    _arrow(11.63, 3.60, 12.07, 3.60)

    _box(
        12.15, 2.30, 3.00, 2.60,
        "4. Audited Evaluation",
        "5 seeds (42, 123, 456, 789, 101112)\n"
        "Mean ± SD & 5-Seed Ensemble\n"
        "Cluster Bootstrap (B=10,000):\n"
        f"• Sequence (K={tb['unique_sequence_hash_md5']:,})\n"
        f"• Isolate (K={tb['unique_canonical_isolate_id']:,})\n"
        "Holm-Bonferroni & ECE/Brier",
        fc="#FDF2F8", ec="#97266D", title_color="#702459",
    )

    _box(
        0.25, 0.25, 14.90, 1.60,
        "Matched Comparators Under Identical Unified Splits, Labels, and Resampling Units",
        "• JointSharedNoDrugControl (1,260,068 params): identical shared PR/RT encoder + global pooling, NO drug tokens or rarity cross-attention\n"
        "• M01_Matched (1,558,788 params × 18 drugs = 28.06M total): separate per-drug AdaptiveFusion ESM-2 baseline (5 seeds)\n"
        "• M07_Matched: binary mutation-matrix XGBoost baseline (5 seeds)   |   "
        "M06Max_Matched: pooled max ESM-2 + balanced Logistic Regression (seed 42)",
        fc="#F7FAFC", ec="#4A5568", title_color="#2D3748",
    )
    _save(fig, out_path)


def make_fig2_track_b_comparison(summary_df: pd.DataFrame, paired_df: pd.DataFrame, out_path: Path) -> None:
    """Track B 5-Seed Mean +/- SD vs 5-Seed Ensemble & paired cluster-bootstrap forest plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    models = ["EXP401_Joint", "JointSharedNoDrugControl", "M07_Matched", "M01_Matched", "M06Max_Matched"]
    tb = summary_df[summary_df["track"] == "track_b"]

    means, sds, enss = [], [], []
    for m in models:
        if m == "M06Max_Matched":
            r = tb[tb["model"] == "M06Max_Matched [Seed 42]"].iloc[0]
            means.append(r["macro_roc_auc"])
            sds.append(0.0)
            enss.append(np.nan)
        else:
            rm = tb[tb["model"] == f"{m} [5-Seed Mean +/- SD]"].iloc[0]
            re = tb[tb["model"] == f"{m} [5-Seed Ensemble]"].iloc[0]
            means.append(rm["macro_roc_auc"])
            sds.append(rm["macro_roc_auc_std"])
            enss.append(re["macro_roc_auc"])

    x = np.arange(len(models))
    w = 0.36

    b1 = ax1.bar(
        x - w / 2, means, width=w, yerr=sds, capsize=4,
        color=[COLORS[m] for m in models], alpha=0.88, edgecolor="#222222", linewidth=0.8,
        label="5-Seed Mean ± SD (M06Max: Seed 42)",
    )
    ens_x = [i + w / 2 for i, v in enumerate(enss) if np.isfinite(v)]
    ens_v = [v for v in enss if np.isfinite(v)]
    b2 = ax1.bar(
        ens_x, ens_v, width=w,
        color=[COLORS[models[i]] for i in range(len(models)) if np.isfinite(enss[i])],
        alpha=0.45, hatch="//", edgecolor="#222222", linewidth=0.8,
        label="5-Seed Ensemble (mean probs)",
    )

    for rect, val, sd in zip(b1, means, sds):
        ax1.text(
            rect.get_x() + rect.get_width() / 2, val + sd + 0.0008,
            f"{val:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", rotation=90,
        )
    for rect, val in zip(b2, ens_v):
        ax1.text(
            rect.get_x() + rect.get_width() / 2, val + 0.0008,
            f"{val:.4f}", ha="center", va="bottom", fontsize=8.0, rotation=90,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_NAMES[m] for m in models], fontsize=8.6)
    ax1.set_ylim(0.930, 0.971)
    ax1.set_ylabel("Macro AUROC (18 HIV Drugs)")
    ax1.set_title("A. Track B (Sequence-Disjoint) Overall Discrimination")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    p_tb = paired_df[
        (paired_df["track"] == "track_b") & (paired_df["family"] == "track_b_mean_primary")
    ].copy()
    p_tb = p_tb.sort_values("delta_macro_auc", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(p_tb))
    deltas = p_tb["delta_macro_auc"].values
    err_lo = deltas - p_tb["ci_95_lower"].values
    err_hi = p_tb["ci_95_upper"].values - deltas

    ax2.axvline(0.0, color="#666666", linestyle="--", linewidth=1.1)
    ax2.errorbar(
        deltas, y_pos, xerr=[err_lo, err_hi], fmt="o", markersize=7.5,
        color="#0072B2", ecolor="#0072B2", elinewidth=2.0, capsize=5,
    )
    comp_labels = [
        c.replace(" [5-Seed Mean]", "").replace(" [Seed 42]", " (Seed 42)")
        for c in p_tb["comparator_model"]
    ]
    for i, r in p_tb.iterrows():
        ax2.text(
            r["delta_macro_auc"], i + 0.22,
            f"+{r['delta_macro_auc']:.5f} [{r['ci_95_lower']:.5f}, {r['ci_95_upper']:.5f}]  "
            f"(p_Holm={r['holm_adjusted_p']:.4f})",
            ha="center", va="bottom", fontsize=8.3, color="#1A1A1A",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"vs {lbl}" for lbl in comp_labels], fontsize=9.5)
    ax2.set_xlim(-0.001, 0.0185)
    ax2.set_ylim(-0.5, len(p_tb) - 0.35)
    ax2.set_xlabel("Paired Δ Macro AUROC (EXP401_Joint − Comparator)")
    ax2.set_title("B. Sequence-Cluster Bootstrap (K=4,017, B=10,000, Holm m=4)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    _save(fig, out_path)


def make_fig3_track_comparison_and_seeds(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Compare Track B vs Track A across subsets and visualize 5-seed variability."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    cols = [
        ("macro_roc_auc", "All 18\nMacro"),
        ("pi_macro_auc", "PI\n(8 drugs)"),
        ("nrti_macro_auc", "NRTI\n(6 drugs)"),
        ("nnrti_macro_auc", "NNRTI\n(4 drugs)"),
        ("difficult5_macro_auc", "Difficult-5"),
        ("low_sample4_macro_auc", "Low-Sample-4"),
    ]
    tb_mean = summary_df[(summary_df["track"] == "track_b") & (summary_df["model"] == "EXP401_Joint [5-Seed Mean +/- SD]")].iloc[0]
    tb_ens = summary_df[(summary_df["track"] == "track_b") & (summary_df["model"] == "EXP401_Joint [5-Seed Ensemble]")].iloc[0]
    ta_mean = summary_df[(summary_df["track"] == "track_a") & (summary_df["model"] == "EXP401_Joint [5-Seed Mean +/- SD]")].iloc[0]
    ta_ens = summary_df[(summary_df["track"] == "track_a") & (summary_df["model"] == "EXP401_Joint [5-Seed Ensemble]")].iloc[0]

    x = np.arange(len(cols))
    w = 0.21
    s1 = [tb_mean[c] for c, _ in cols]
    s2 = [tb_ens[c] for c, _ in cols]
    s3 = [ta_mean[c] for c, _ in cols]
    s4 = [ta_ens[c] for c, _ in cols]

    ax1.bar(x - 1.5 * w, s1, w, color="#0072B2", alpha=0.88, edgecolor="#222222", linewidth=0.7, label="Track B (Seq-Disjoint) Mean")
    ax1.bar(x - 0.5 * w, s2, w, color="#0072B2", alpha=0.45, hatch="//", edgecolor="#222222", linewidth=0.7, label="Track B (Seq-Disjoint) Ens.")
    ax1.bar(x + 0.5 * w, s3, w, color="#56B4E9", alpha=0.88, edgecolor="#222222", linewidth=0.7, label="Track A (Iso-Disjoint) Mean")
    ax1.bar(x + 1.5 * w, s4, w, color="#56B4E9", alpha=0.45, hatch="//", edgecolor="#222222", linewidth=0.7, label="Track A (Iso-Disjoint) Ens.")

    for i, val in enumerate(s2):
        ax1.text(x[i] - 0.5 * w, val + 0.002, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    for i, val in enumerate(s4):
        ax1.text(x[i] + 1.5 * w, val + 0.002, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cols])
    ax1.set_ylim(0.870, 1.008)
    ax1.set_ylabel("AUROC")
    ax1.set_title("A. EXP401_Joint Across Tracks & Pharmacological Subsets")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.1, frameon=True, framealpha=0.95)

    tb_seeds = summary_df[
        (summary_df["track"] == "track_b")
        & (summary_df["model"].str.contains(r"\[Seed "))
        & (~summary_df["model"].str.startswith("M06Max"))
    ].copy()
    models = ["EXP401_Joint", "JointSharedNoDrugControl", "M07_Matched", "M01_Matched"]
    for idx, m in enumerate(models):
        sub = tb_seeds[tb_seeds["model"].str.startswith(f"{m} [Seed ")]
        vals = sub["macro_roc_auc"].values
        jitter = np.linspace(-0.14, 0.14, len(vals))
        ax2.scatter(np.full(len(vals), idx) + jitter, vals, s=55, color=COLORS[m], edgecolor="#222222", zorder=3)
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        ax2.errorbar(idx, mu, yerr=sd, fmt="_", markersize=16, markeredgewidth=2.4, color="#111111", ecolor="#111111", capsize=5, zorder=4)
        ax2.text(idx, mu + sd + 0.0012, f"SD={sd:.5f}", ha="center", va="bottom", fontsize=8.4)

    ax2.set_xticks(range(len(models)))
    ax2.set_xticklabels([SHORT_NAMES[m] for m in models], fontsize=8.8)
    ax2.set_ylim(0.938, 0.960)
    ax2.set_ylabel("Track B Individual-Seed Macro AUROC")
    ax2.set_title("B. 5-Seed Distribution & Run-to-Run Stability (Track B)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_path)


def make_fig4_per_drug(per_drug_df: pd.DataFrame, out_path: Path) -> None:
    """All 18 drugs: Track B 5-Seed Mean AUROC across EXP401_Joint and comparators."""
    tb = per_drug_df[per_drug_df["track"] == "track_b"]
    models = ["EXP401_Joint", "JointSharedNoDrugControl", "M01_Matched", "M07_Matched"]
    means = {}
    for m in models:
        sub = tb[tb["model"].str.startswith(f"{m} [Seed ")]
        means[m] = sub.groupby("drug")["roc_auc"].mean().reindex(DRUG_ORDER)

    fig, ax = plt.subplots(figsize=(14.4, 5.4))
    x = np.arange(len(DRUG_ORDER))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for off, m in zip(offsets, models):
        ax.bar(
            x + off, means[m].values, width=w, color=COLORS[m], alpha=0.88,
            edgecolor="#222222", linewidth=0.55, label=m,
        )

    ax.axvline(7.5, color="#888888", linestyle=":", linewidth=1.2)
    ax.axvline(13.5, color="#888888", linestyle=":", linewidth=1.2)
    ax.text(3.5, 0.996, "Protease Inhibitors (PI, n=8)", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#333333")
    ax.text(10.5, 0.996, "NRTIs (n=6)", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#333333")
    ax.text(15.5, 0.996, "NNRTIs (n=4)", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(DRUG_ORDER, fontweight="bold")
    ax.set_ylim(0.76, 1.005)
    ax.set_ylabel("Track B 5-Seed Mean AUROC")
    ax.set_title("Per-Drug Sequence-Disjoint Discrimination Across All 18 Antiretrovirals (Track B 5-Seed Mean)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=True)
    fig.tight_layout()
    _save(fig, out_path)


def make_fig5_difficult_drugs(per_drug_df: pd.DataFrame, out_path: Path) -> None:
    """Focused 5 difficult / 4 low-sample drug panel (Track B Mean ± SD and Ensemble)."""
    tb = per_drug_df[per_drug_df["track"] == "track_b"]
    drugs = ["DDI", "TDF", "ETR", "D4T", "RPV"]
    models = ["EXP401_Joint", "JointSharedNoDrugControl", "M01_Matched", "M07_Matched"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))
    x = np.arange(len(drugs))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    n_info = tb[tb["model"] == "EXP401_Joint [5-Seed Ensemble]"].set_index("drug")

    for off, m in zip(offsets, models):
        sub_s = tb[tb["model"].str.startswith(f"{m} [Seed ")]
        mu = sub_s.groupby("drug")["roc_auc"].mean().reindex(drugs).values
        sd = sub_s.groupby("drug")["roc_auc"].std(ddof=1).reindex(drugs).values
        ax1.bar(x + off, mu, width=w, yerr=sd, capsize=3, color=COLORS[m], alpha=0.88, edgecolor="#222222", linewidth=0.6, label=m)

        sub_e = tb[tb["model"] == f"{m} [5-Seed Ensemble]"].set_index("drug").reindex(drugs)["roc_auc"].values
        ax2.bar(x + off, sub_e, width=w, color=COLORS[m], alpha=0.70, hatch="//", edgecolor="#222222", linewidth=0.6, label=m)

    xlabels = [
        f"{d}\nn={int(n_info.loc[d, 'n_samples']):,}\n({int(n_info.loc[d, 'n_resistant'])} res)"
        for d in drugs
    ]
    for ax, ttl in [(ax1, "A. Track B 5-Seed Mean ± SD (Difficult / Low-Sample Drugs)"), (ax2, "B. Track B 5-Seed Ensemble (Difficult / Low-Sample Drugs)")]:
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.8)
        ax.set_ylim(0.76, 0.992)
        ax.set_ylabel("AUROC")
        ax.set_title(ttl)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True, framealpha=0.95)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True, framealpha=0.95)
    fig.tight_layout(w_pad=2.0)
    _save(fig, out_path)


def make_fig6_mechanism_decomposition(per_drug_df: pd.DataFrame, out_path: Path) -> None:
    """Visualize Shared-Backbone Delta vs Drug-Conditioning Delta on Track B 5-Seed Mean."""
    decomp = compute_per_drug_causal_decomposition(per_drug_df, track="track_b", regime="5-Seed Mean +/- SD")
    decomp = decomp.sort_values("total_joint_delta", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    y = np.arange(len(decomp))
    h = 0.36

    ax.axvline(0.0, color="#444444", linewidth=1.0)
    ax.barh(y - h / 2, decomp["shared_backbone_delta"], height=h, color="#009E73", alpha=0.85, edgecolor="#222222", linewidth=0.5, label="Shared-Backbone Effect (Control − M01_Matched)")
    ax.barh(y + h / 2, decomp["drug_conditioning_delta"], height=h, color="#0072B2", alpha=0.85, edgecolor="#222222", linewidth=0.5, label="Drug-Conditioning Effect (EXP401_Joint − Control)")
    ax.scatter(decomp["total_joint_delta"], y, color="#D55E00", s=45, zorder=5, label="Total Joint Gain (EXP401_Joint − M01_Matched)")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{d} ({DRUG_TO_CLASS[d]})" for d in decomp["drug"]], fontweight="bold")
    ax.set_xlabel("Track B 5-Seed Mean ΔAUROC")
    ax.set_title("Mechanistic Ablation Decomposition: Shared Multi-Drug Backbone vs Drug-Conditioning (Track B)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save(fig, out_path)


def make_fig7_calibration(cal_df: pd.DataFrame, bins_df: pd.DataFrame, out_path: Path) -> None:
    """Track B 10-bin reliability diagram and Brier / ECE / Recalibrated ECE summary."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15]})

    ens_models = ["EXP401_Joint", "JointSharedNoDrugControl", "M01_Matched", "M07_Matched"]
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.2, label="Perfect Calibration")
    for m in ens_models:
        sub = bins_df[bins_df["model"] == f"{m} [5-Seed Ensemble]"].sort_values("bin_idx")
        ax1.plot(
            sub["mean_confidence"], sub["empirical_positive_rate"],
            marker="o", markersize=5.5, linewidth=2.0, color=COLORS[m], label=m,
        )
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Mean Predicted Probability (10-Bin OOF)")
    ax1.set_ylabel("Empirical Resistance Rate")
    ax1.set_title("A. Track B 5-Seed Ensemble Reliability Diagram (N=28,164)")
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True)

    tb_cal = cal_df[cal_df["track"] == "track_b"]
    regimes = [
        ("EXP401_Joint [5-Seed Mean +/- SD]", "EXP401_Joint\n(Mean)"),
        ("EXP401_Joint [5-Seed Ensemble]", "EXP401_Joint\n(Ens.)"),
        ("JointSharedNoDrugControl [5-Seed Mean +/- SD]", "NoDrugCtrl\n(Mean)"),
        ("JointSharedNoDrugControl [5-Seed Ensemble]", "NoDrugCtrl\n(Ens.)"),
        ("M01_Matched [5-Seed Ensemble]", "M01_Matched\n(Ens.)"),
        ("M07_Matched [5-Seed Ensemble]", "M07_Matched\n(Ens.)"),
    ]
    rows = [tb_cal[tb_cal["model"] == key].iloc[0] for key, _ in regimes]
    x = np.arange(len(regimes))
    w = 0.25
    brier = [r["macro_brier_score"] for r in rows]
    ece_raw = [r["macro_ece"] for r in rows]
    ece_rec = [r["macro_ece_recalibrated"] for r in rows]

    r1 = ax2.bar(x - w, brier, width=w, color="#0072B2", alpha=0.88, edgecolor="#222222", linewidth=0.6, label="Macro Brier Score")
    r2 = ax2.bar(x, ece_raw, width=w, color="#E69F00", alpha=0.88, edgecolor="#222222", linewidth=0.6, label="Raw 10-Bin Macro ECE")
    r3 = ax2.bar(x + w, ece_rec, width=w, color="#009E73", alpha=0.88, edgecolor="#222222", linewidth=0.6, label="OOF Platt-Recalibrated ECE")

    for bars in (r1, r2, r3):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.8)
    ax2.set_ylim(0.0, 0.095)
    ax2.set_ylabel("Calibration / Probability Error (Lower is Better)")
    ax2.set_title("B. Track B Brier Score & ECE Before/After OOF Recalibration")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_path)


def main() -> int:
    with open(REPO_ROOT / "data" / "derived" / "exp401_split_verification_summary.json") as f:
        split_json = json.load(f)
    summary_df = pd.read_csv(REPO_ROOT / "results" / "summary" / "EVALUATION_SUMMARY.csv")
    paired_df = pd.read_csv(REPO_ROOT / "results" / "statistics" / "PAIRED_COMPARISONS.csv")
    per_drug_df = pd.read_csv(REPO_ROOT / "results" / "per_drug" / "PER_DRUG_METRICS.csv")
    cal_df = pd.read_csv(REPO_ROOT / "results" / "calibration" / "CALIBRATION_SUMMARY.csv")
    bins_df = pd.read_csv(REPO_ROOT / "results" / "calibration" / "reliability_bins_track_b.csv")

    make_fig1_methodology(split_json, REPO_ROOT / "figures" / "methodology" / "fig1_methodology_workflow.png")
    make_fig2_track_b_comparison(summary_df, paired_df, REPO_ROOT / "figures" / "performance" / "fig2_track_b_overall_comparison.png")
    make_fig3_track_comparison_and_seeds(summary_df, REPO_ROOT / "figures" / "performance" / "fig3_track_a_vs_b_and_seed_variability.png")
    make_fig4_per_drug(per_drug_df, REPO_ROOT / "figures" / "per_drug" / "fig4_per_drug_auroc_comparison.png")
    make_fig5_difficult_drugs(per_drug_df, REPO_ROOT / "figures" / "per_drug" / "fig5_low_sample_difficult_drugs.png")
    make_fig6_mechanism_decomposition(per_drug_df, REPO_ROOT / "figures" / "interpretability" / "fig6_mechanism_ablation_decomposition.png")
    make_fig7_calibration(cal_df, bins_df, REPO_ROOT / "figures" / "performance" / "fig7_calibration_and_brier.png")
    print("Generated all 7 publication figures in figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
