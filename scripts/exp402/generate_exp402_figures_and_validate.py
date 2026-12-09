#!/usr/bin/env python3
"""
Portable Tier-1 Offline Validation & Publication Figure Regeneration for EXP-402.

Validates all published aggregate CSV/JSON tables under `results/exp402/` and
regenerates all four publication figures under `figures/exp402/` without requiring
private raw HIVDB data, embeddings, checkpoints, or OOF prediction files.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def validate_public_exp402_tables(results_root: Path) -> dict:
    """Run automated consistency & invariant assertions over `results/exp402/`."""
    s7_dir = results_root / "stage7"
    rare_dir = results_root / "rare_mutation"
    res_dir = results_root / "residue_interpretability"

    mets = pd.read_csv(rare_dir / "rare_mutation_stratum_metrics.csv")
    boot = pd.read_csv(rare_dir / "rare_mutation_paired_bootstrap.csv")
    assert set(mets["stratum_id"]) == set(boot["stratum_id"])
    assert int(boot["degenerate_draws"].sum()) == 0
    for s_id, grp in mets.groupby("stratum_id"):
        assert grp["n_obs"].nunique() == 1, f"Unmatched n_obs in {s_id}"
        assert grp["n_sequences"].nunique() == 1, f"Unmatched n_sequences in {s_id}"
        assert grp["n_resistant"].nunique() == 1, f"Unmatched n_resistant in {s_id}"

    s7_seed = pd.read_csv(s7_dir / "SEED_LEVEL_METRICS.csv")
    s7_ens = pd.read_csv(s7_dir / "ENSEMBLE_METRICS.csv")
    c1_mean_s7 = float(s7_seed.loc[s7_seed["model"] == "EXP402_MHA_MeanMax [5-Seed Mean +/- SD]", "macro_roc_auc"].iloc[0])
    c1_mean_p2 = float(mets.loc[(mets["stratum_id"] == "all_28164") & (mets["model"] == "EXP402_MHA_MeanMax") & (mets["regime"] == "5-Seed Mean +/- SD"), "macro_auroc"].iloc[0])
    assert abs(c1_mean_s7 - c1_mean_p2) < 1e-5
    c1_ens_s7 = float(s7_ens.loc[s7_ens["model"] == "EXP402_MHA_MeanMax [5-Seed Ensemble]", "macro_roc_auc"].iloc[0])
    c1_ens_p2 = float(mets.loc[(mets["stratum_id"] == "all_28164") & (mets["model"] == "EXP402_MHA_MeanMax") & (mets["regime"] == "5-Seed Ensemble"), "macro_auroc"].iloc[0])
    assert abs(c1_ens_s7 - c1_ens_p2) < 1e-5

    n_lt1 = int(mets.loc[mets["stratum_id"] == "all_mut_lt_1pct", "n_obs"].iloc[0])
    n_ge1 = int(mets.loc[mets["stratum_id"] == "all_mut_ge_1pct", "n_obs"].iloc[0])
    assert n_lt1 + n_ge1 == 28164
    n_lt5 = int(mets.loc[mets["stratum_id"] == "all_mut_lt_5pct", "n_obs"].iloc[0])
    n_ge5 = int(mets.loc[mets["stratum_id"] == "all_mut_ge_5pct", "n_obs"].iloc[0])
    assert n_lt5 + n_ge5 == 28164

    dsens = pd.read_csv(rare_dir / "rare_mutation_denominator_sensitivity.csv")
    dover = pd.read_csv(rare_dir / "rare_mutation_denominator_overlap.csv")
    assert len(dsens) == 60 and int(dsens["degenerate_draws"].sum()) == 0
    assert set(dsens["denominator"]) == {"panel_row_primary", "unique_seq", "unique_isolate"}
    assert len(dover) == 12

    heads = pd.read_csv(res_dir / "head_gamma_and_specialization.csv")
    gammas = heads.loc[heads["model_head"].str.startswith("EXP402_Head_"), "gamma_mean"].iloc[:4].tolist()
    assert len(heads) == 6 and gammas == sorted(gammas)
    enr = pd.read_csv(res_dir / "drm_enrichment_by_drug.csv")
    hot = pd.read_csv(res_dir / "m184v_k103n_hotspot_analysis.csv")
    spec = pd.read_csv(res_dir / "hotspot_drug_specificity_paired.csv")
    gate = pd.read_csv(res_dir / "context_gate_summary.csv")
    h_unc = pd.read_csv(res_dir / "head_specialization_seed_uncertainty.csv")
    g_unc = pd.read_csv(res_dir / "context_gate_seed_uncertainty.csv")
    u_ci = pd.read_csv(res_dir / "hotspot_unpaired_ci.csv")
    p_ci = pd.read_csv(res_dir / "hotspot_paired_specificity_ci.csv")
    assert len(enr) == 144 and len(hot) == 306 and len(spec) == 14
    assert len(gate) == 18 and int(gate["n_obs"].sum()) == 28164
    assert len(h_unc) == 4 and len(g_unc) == 18 and len(u_ci) == 48 and len(p_ci) == 18

    return {
        "tier1_validation_status": "PASS",
        "oof_observations_verified": 28164,
        "all_lt1pct_obs": n_lt1,
        "all_ge1pct_obs": n_ge1,
        "all_lt5pct_obs": n_lt5,
        "all_ge5pct_obs": n_ge5,
        "gammas_h0_to_h3": gammas,
        "denominator_sensitivity_rows": len(dsens),
        "drm_enrichment_rows": len(enr),
        "hotspot_rows": len(hot),
    }


def make_figures(results_root: Path, fig_dir: Path) -> None:
    rare_dir = results_root / "rare_mutation"
    res_dir = results_root / "residue_interpretability"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0,
        "figure.dpi": 220, "axes.spines.top": False, "axes.spines.right": False,
    })

    # Figure 1
    mets = pd.read_csv(rare_dir / "rare_mutation_stratum_metrics.csv")
    boot = pd.read_csv(rare_dir / "rare_mutation_paired_bootstrap.csv")
    order_s = [
        ("all_28164", "All Track B"), ("all_mut_lt_1pct", "Any Mut <1%"), ("all_mut_ge_1pct", "Common >=1%"),
        ("all_mut_lt_5pct", "Any Mut <5%"), ("all_mut_ge_5pct", "Common >=5%"), ("all_mut_0_to_1pct", "Rare (0%, 1%)"),
        ("drm_mut_lt_1pct", "DRM <1%"), ("drm_mut_ge_1pct_only", "DRM >=1%"), ("drm_mut_lt_5pct", "DRM <5%"),
        ("drm_mut_ge_5pct_only", "DRM >=5%"), ("drm_lt_5pct_no_m184v_k103n", "DRM <5% no M184V/K103N"), ("low_sample4_drugs", "Low-Sample-4 Drugs"),
    ]
    s_ids = [s for s, _ in order_s]
    s_labels = [f"{sh}\n(n={int(mets.loc[mets['stratum_id'] == sid, 'n_obs'].iloc[0]):,})" for sid, sh in order_s]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.05, 1.08]})
    x = np.arange(len(s_ids))
    w = 0.36
    m401 = [float(mets.loc[(mets["stratum_id"] == s) & (mets["model"] == "EXP401_Joint") & (mets["regime"] == "5-Seed Mean +/- SD"), "macro_auroc"].iloc[0]) for s in s_ids]
    m402 = [float(mets.loc[(mets["stratum_id"] == s) & (mets["model"] == "EXP402_MHA_MeanMax") & (mets["regime"] == "5-Seed Mean +/- SD"), "macro_auroc"].iloc[0]) for s in s_ids]
    sd401 = [float(mets.loc[(mets["stratum_id"] == s) & (mets["model"] == "EXP401_Joint") & (mets["regime"] == "5-Seed Mean +/- SD"), "macro_auroc_sd"].iloc[0]) for s in s_ids]
    sd402 = [float(mets.loc[(mets["stratum_id"] == s) & (mets["model"] == "EXP402_MHA_MeanMax") & (mets["regime"] == "5-Seed Mean +/- SD"), "macro_auroc_sd"].iloc[0]) for s in s_ids]
    ax1.bar(x - w / 2, m401, w, yerr=sd401, capsize=2.0, label="EXP401_Joint (Mean ± 1 Seed SD, n=5)", color="#4c72b0", alpha=0.88)
    ax1.bar(x + w / 2, m402, w, yerr=sd402, capsize=2.0, label="EXP402_MHA_MeanMax (Mean ± 1 Seed SD, n=5)", color="#dd8452", alpha=0.92)
    ax1.axhline(0.5, color="#666666", linestyle=":", linewidth=0.9, label="Random Chance (0.50)")
    ax1.set_xticks(x); ax1.set_xticklabels(s_labels, rotation=36, ha="right", fontsize=7.8)
    ax1.set_ylim(0.0, 1.12); ax1.set_ylabel("Macro ROC-AUC (Full [0, 1] Scale)")
    ax1.set_title("A. Matched Track B Macro AUROC (Un-truncated [0, 1] Axis)\nError bars: ±1 across-seed SD (n=5); small differences zoomed in B")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95); ax1.grid(axis="y", linestyle="--", alpha=0.35)

    b_mean = boot[boot["regime"] == "5-Seed Mean"].set_index("stratum_id").loc[s_ids]
    b_ens = boot[boot["regime"] == "5-Seed Ensemble"].set_index("stratum_id").loc[s_ids]
    y_pos = np.arange(len(s_ids))[::-1]
    ax2.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    ax2.errorbar(b_mean["delta_auroc"], y_pos + 0.16, xerr=[b_mean["delta_auroc"] - b_mean["auroc_ci95_low"], b_mean["auroc_ci95_high"] - b_mean["delta_auroc"]], fmt="o", color="#c44e52", capsize=3, markersize=5.0, label="5-Seed Mean Δ (95% Seq-Cluster Bootstrap CI, seeds fixed)")
    ax2.errorbar(b_ens["delta_auroc"], y_pos - 0.16, xerr=[b_ens["delta_auroc"] - b_ens["auroc_ci95_low"], b_ens["auroc_ci95_high"] - b_ens["delta_auroc"]], fmt="s", color="#2ca02c", capsize=3, markersize=4.6, label="5-Seed Ensemble Δ (95% Seq-Cluster CI; ALL Ensemble AUROC n.s.)")
    for idx_y, sid in zip(y_pos, s_ids):
        hp_m, hp_e = float(b_mean.loc[sid, "auroc_holm_p"]), float(b_ens.loc[sid, "auroc_holm_p"])
        if hp_m < 0.05 and sid != "all_28164":
            ax2.text(float(b_mean.loc[sid, "auroc_ci95_high"]) + 0.0005, idx_y + 0.16, f"*p_Holm={hp_m:.3f}", fontsize=7.3, color="#c44e52", va="center")
        if hp_e >= 0.05 and sid in ("all_mut_lt_1pct", "all_mut_lt_5pct", "drm_mut_lt_5pct"):
            ax2.text(float(b_ens.loc[sid, "auroc_ci95_high"]) + 0.0005, idx_y - 0.16, f"ens n.s. ({hp_e:.2f})", fontsize=7.0, color="#2ca02c", va="center")
    ax2.set_yticks(y_pos); ax2.set_yticklabels([lbl.replace("\n", " ") for lbl in s_labels], fontsize=8.0)
    ax2.set_ylim(-0.8, len(s_ids) - 0.2); ax2.set_xlim(-0.038, 0.017)
    ax2.set_xlabel("Δ Macro ROC-AUC (EXP402_MHA_MeanMax − EXP401_Joint)")
    ax2.set_title("B. Small Effect Sizes in Paired Cluster Bootstrap (5,000 Draws)\nNote: 5-seed mean gains on rare strata; 5-seed ensemble AUROC is n.s.")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95); ax2.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout(); fig.savefig(fig_dir / "fig1_rare_mutation_comparison.png", dpi=220); plt.close(fig)

    # Figure 2
    h_unc = pd.read_csv(res_dir / "head_specialization_seed_uncertainty.csv").set_index("head").loc[[f"Head {i}" for i in range(4)]].reset_index()
    g_unc = pd.read_csv(res_dir / "context_gate_seed_uncertainty.csv").sort_values(["gene_class", "drug"]).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))
    xh, wh = np.arange(4), 0.20
    ax1.bar(xh - 1.5 * wh, h_unc["rare_lt1pct_mean"], wh, yerr=h_unc["rare_lt1pct_seed_sd"], capsize=2.5, label="Rare Mut (<1%)", color="#d62728")
    ax1.bar(xh - 0.5 * wh, h_unc["low_1_5pct_mean"], wh, yerr=h_unc["low_1_5pct_seed_sd"], capsize=2.5, label="Low-Freq Mut (1–5%)", color="#ff7f0e")
    ax1.bar(xh + 0.5 * wh, h_unc["common_ge5pct_mean"], wh, yerr=h_unc["common_ge5pct_seed_sd"], capsize=2.5, label="Common Mut (>=5%)", color="#1f77b4")
    ax1.bar(xh + 1.5 * wh, h_unc["wild_type_mean"], wh, yerr=h_unc["wild_type_seed_sd"], capsize=2.5, label="Wild-Type Residue", color="#7f7f7f")
    ax1.set_xticks(xh); ax1.set_xticklabels([f"Head {i}\n(γ={gm:.3f}±{gs:.3f})" for i, (gm, gs) in enumerate(zip(h_unc["gamma_seed_mean_mean"], h_unc["gamma_seed_mean_seed_sd"]))])
    ax1.set_ylim(0.0, 0.148); ax1.set_ylabel("Mean Attention Weight per Residue (5-Seed Mean ± SD)")
    ax1.set_title("A. Per-Head Attention Allocation Across Rarity Bins (n=5 Seeds)\nPartly Induced Architecturally by Explicit γ_h·log(w_rare) Prior in Logits")
    ax1.legend(loc="upper left", frameon=True); ax1.grid(axis="y", linestyle="--", alpha=0.35)
    xg = np.arange(len(g_unc))
    ax2.bar(xg - 0.19, g_unc["gate_401_seed_mean"], 0.38, yerr=g_unc["gate_401_seed_sd"], capsize=2.0, label="EXP401_Joint Gate (Mean ± 1 Seed SD, n=5)", color="#4c72b0", alpha=0.86)
    ax2.bar(xg + 0.19, g_unc["gate_402_seed_mean"], 0.38, yerr=g_unc["gate_402_seed_sd"], capsize=2.0, label="EXP402_MHA_MeanMax Gate (Mean ± 1 Seed SD, n=5)", color="#dd8452", alpha=0.92)
    ax2.axhline(0.5, color="#333333", linestyle=":", linewidth=1.0); ax2.set_xticks(xg); ax2.set_xticklabels(g_unc["drug"], rotation=45, ha="right", fontsize=8.2)
    ax2.set_ylim(0.0, 0.78); ax2.set_ylabel("Mean Context Gate Activation σ(·) on z_attn")
    ax2.set_title("B. Drug-Conditioned Context Gate Weight (5-Seed Mean ± SD)\nGlobal Pooling ([h_mean, h_max]) Retains ~36–47% Weight Alongside Attention")
    ax2.legend(loc="lower right", frameon=True); ax2.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout(); fig.savefig(fig_dir / "fig2_head_gamma_specialization.png", dpi=220); plt.close(fig)

    # Figure 3
    u_ci = pd.read_csv(res_dir / "hotspot_unpaired_ci.csv")
    p_ci = pd.read_csv(res_dir / "hotspot_paired_specificity_ci.csv")
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.8, 9.2), gridspec_kw={"height_ratios": [1.05, 0.95]})
    w4 = 0.19
    for ax, hname, dlist, d_labels, pos_lbl in [
        (ax1, "M184V", ["3TC", "ABC", "TDF", "AZT", "EFV", "NVP"], ["3TC*", "ABC*", "TDF", "AZT", "EFV", "NVP"], "RT Pos 184 (M184V vs 184M WT)"),
        (ax2, "K103N", ["EFV", "NVP", "ETR", "RPV", "3TC", "TDF"], ["EFV*", "NVP*", "ETR", "RPV", "3TC", "TDF"], "RT Pos 103 (K103N vs 103K WT)"),
    ]:
        sub_h = u_ci[u_ci["hotspot"] == hname]
        xd = np.arange(len(dlist))
        for offset, m_k, g_k, lbl, col in [
            (-1.5 * w4, "EXP402_Head_Mean", "carrier", "EXP402 Carrier (95% CI)", "#c44e52"),
            (-0.5 * w4, "EXP402_Head_Mean", "wild_type", "EXP402 Wild-Type (95% CI)", "#dd8452"),
            (0.5 * w4, "EXP401_SingleHead", "carrier", "EXP401 Carrier (95% CI)", "#4c72b0"),
            (1.5 * w4, "EXP401_SingleHead", "wild_type", "EXP401 Wild-Type (95% CI)", "#8c8c8c"),
        ]:
            df_s = sub_h[(sub_h["model"] == m_k) & (sub_h["group"] == g_k)].set_index("drug").loc[dlist]
            ax.bar(xd + offset, df_s["mean_attn"], w4, yerr=np.vstack([df_s["mean_attn"] - df_s["ci95_low"], df_s["ci95_high"] - df_s["mean_attn"]]), capsize=1.8, label=lbl, color=col)
        ax.set_xticks(xd); ax.set_xticklabels(d_labels); ax.set_ylim(0.0, 1.08)
        ax.set_ylabel(f"Attention at {pos_lbl.split(' (')[0]} (95% Cluster CI)")
        ax.set_title(f"{'A' if hname == 'M184V' else 'B'}. Unpaired {pos_lbl} [CONFOUNDED]\nCarriers harbor ~2× DRMs & higher resistance; associative only")
        ax.legend(loc="upper right", frameon=True, fontsize=7.5); ax.grid(axis="y", linestyle="--", alpha=0.35)
    for ax, hname, title_txt in [
        (ax3, "M184V", "C. Paired Same-Sequence M184V Δ Attention (Target − Off-Target)\nControls genetic background (identical carriers; Wilc. p_Holm < 1e-8)"),
        (ax4, "K103N", "D. Paired Same-Sequence K103N Δ Attention (1st-Gen − Comparator)\nControls genetic background (EXP402 K103N retains ~0.10–0.14 on ETR/RPV)"),
    ]:
        sp = p_ci[p_ci["hotspot"] == hname]
        pairs = sp[sp["model"] == "EXP402_Head_Mean"]["pair_label"].tolist()
        s402_p = sp[sp["model"] == "EXP402_Head_Mean"].set_index("pair_label").loc[pairs]
        s401_p = sp[sp["model"] == "EXP401_SingleHead"].set_index("pair_label").loc[pairs]
        yp = np.arange(len(pairs))[::-1]
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax.errorbar(s402_p["mean_delta"], yp + 0.14, xerr=[s402_p["mean_delta"] - s402_p["ci95_low"], s402_p["ci95_high"] - s402_p["mean_delta"]], fmt="o", color="#c44e52", capsize=3, markersize=5.5, label="EXP402_Head_Mean Paired Δ (95% Cluster CI)")
        ax.errorbar(s401_p["mean_delta"], yp - 0.14, xerr=[s401_p["mean_delta"] - s401_p["ci95_low"], s401_p["ci95_high"] - s401_p["mean_delta"]], fmt="s", color="#4c72b0", capsize=3, markersize=5.0, label="EXP401_SingleHead Paired Δ (95% Cluster CI)")
        ax.set_yticks(yp); ax.set_yticklabels([f"{pl} (n={int(s402_p.loc[pl, 'n_paired_seq_clusters'])})" for pl in pairs], fontsize=8.3)
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.6, len(pairs) - 0.3); ax.set_xlabel("Within-Carrier Paired Attention Difference Δ (Not Causal Proof)")
        ax.set_title(title_txt); ax.legend(loc="lower left", frameon=True, fontsize=7.5); ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout(); fig.savefig(fig_dir / "fig3_m184v_k103n_hotspot_specificity.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    # Figure 4
    enr = pd.read_csv(res_dir / "drm_enrichment_by_drug.csv")
    pi_drugs = enr[enr["gene_class"] == "PI"]["drug"].unique().tolist()
    rt_drugs = enr[enr["gene_class"].isin(["NRTI", "NNRTI"])]["drug"].unique().tolist()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6), gridspec_kw={"width_ratios": [0.85, 1.15]})
    wb = 0.19
    for ax, dlist, max_ceil, title_txt in [
        (ax1, pi_drugs, 99.0 / 20.0, "A. Protease Inhibitors (L = 99 aa; Theoretical Ceiling = 4.95×)"),
        (ax2, rt_drugs, 240.0 / 20.0, "B. NRTIs & NNRTIs (L = 240 aa; Theoretical Ceiling = 12.0×)"),
    ]:
        e402_r = enr[(enr["model"] == "EXP402_Head_Mean") & (enr["profile_type"] == "resistant_mean")].set_index("drug").loc[dlist]
        e402_d = enr[(enr["model"] == "EXP402_Head_Mean") & (enr["profile_type"] == "res_minus_sus_diff")].set_index("drug").loc[dlist]
        e401_r = enr[(enr["model"] == "EXP401_SingleHead") & (enr["profile_type"] == "resistant_mean")].set_index("drug").loc[dlist]
        e401_d = enr[(enr["model"] == "EXP401_SingleHead") & (enr["profile_type"] == "res_minus_sus_diff")].set_index("drug").loc[dlist]
        xd = np.arange(len(dlist))
        ax.bar(xd - 1.5 * wb, e402_r["top20_fold_enrichment"], wb, label="EXP402 Resistant-Only", color="#dd8452")
        ax.bar(xd - 0.5 * wb, e402_d["top20_fold_enrichment"], wb, label="EXP402 Res − Sus Diff", color="#c44e52")
        ax.bar(xd + 0.5 * wb, e401_r["top20_fold_enrichment"], wb, label="EXP401 Resistant-Only", color="#4c72b0")
        ax.bar(xd + 1.5 * wb, e401_d["top20_fold_enrichment"], wb, label="EXP401 Res − Sus Diff", color="#8172b3")
        ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9, label="Uniform Random Null (1.0×)")
        ax.axhline(max_ceil, color="#2ca02c", linestyle=":", linewidth=1.2, label="Class Theoretical Max (L/20)")
        for i, d in enumerate(dlist):
            if not bool(e402_d.loc[d, "perm_holm_sig_005"]):
                ax.text(i - 0.5 * wb, float(e402_d.loc[d, "top20_fold_enrichment"]) + 0.22, "ns", ha="center", va="bottom", fontsize=7.5, color="#c44e52", fontweight="bold")
            if not bool(e401_d.loc[d, "perm_holm_sig_005"]):
                ax.text(i + 1.5 * wb, float(e401_d.loc[d, "top20_fold_enrichment"]) + 0.22, "ns", ha="center", va="bottom", fontsize=7.5, color="#5a4a9c", fontweight="bold")
        ax.set_xticks(xd); ax.set_xticklabels(dlist, rotation=35, ha="right"); ax.set_ylim(0.0, max_ceil * 1.15)
        ax.set_ylabel("Top-20 IAS-USA 2022 DRM Fold Enrichment"); ax.set_title(title_txt); ax.grid(axis="y", linestyle="--", alpha=0.35)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=True, fontsize=8.0, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Top-20 Drug-Specific DRM Enrichment: Resistant-Only (18/18 EXP402) vs. Resistant − Susceptible Differential (15/18 EXP402)\n"
        "Permutation null assumes uniform exchangeability across 1..L (violated by mutation frequency & rarity prior); associative localization only",
        fontsize=9.5, y=1.01,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.96]); fig.savefig(fig_dir / "fig4_drm_enrichment_18drugs.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description="Validate public EXP-402 tables and regenerate all 4 figures (Tier-1 offline).")
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results" / "exp402")
    p.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "figures" / "exp402")
    args = p.parse_args()
    summary = validate_public_exp402_tables(args.results_dir)
    make_figures(args.results_dir, args.figures_dir)
    print(json.dumps({"summary": summary, "figures_dir": str(args.figures_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
