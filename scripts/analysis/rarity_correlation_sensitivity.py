#!/usr/bin/env python3
"""
Sensitivity analysis for the rarity-conditioned correlation of Section 6.4.

The headline claim rests on a single Spearman correlation across k = 18 drugs:
per-drug AUROC gain of EXP-401 over the matched per-drug networks (M01) against
the number of resistant labels per drug. Three drugs (RPV, DDI, TDF) are
simultaneously the scarcest in resistant labels and the largest gainers, so the
obvious objection is that they alone drive the result.

This script quantifies that, directly from the archived out-of-fold predictions:

  1. Baseline Spearman rho for both predictors (resistant count, total count).
  2. Leave-one-out: rho recomputed 18 times, dropping each drug in turn.
  3. Drop-three: rho on the 15 drugs remaining after removing RPV, DDI and TDF.
  4. Kendall tau as an alternative rank statistic.
  5. An exact-style permutation test on the rank correlation (20,000 shuffles).

Writes results/statistics/RARITY_CORRELATION_SENSITIVITY.csv.

Usage:
    python scripts/analysis/rarity_correlation_sensitivity.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OOF = REPO / "outputs" / "oof_predictions"
OUT = REPO / "results" / "statistics" / "RARITY_CORRELATION_SENSITIVITY.csv"

CANDIDATE = "EXP401_Joint"
COMPARATOR = "M01_Matched"
TRACK = "track_b"
SEEDS = (42, 123, 456, 789, 101112)
SCARCE = ("RPV", "DDI", "TDF")
N_PERM = 20_000


def per_drug_auroc(df: pd.DataFrame) -> dict[str, float]:
    return {
        drug: roc_auc_score(g["label"], g["prob"])
        for drug, g in df.groupby("drug", sort=True)
        if g["label"].nunique() == 2
    }


def load(oof_dir: Path, model: str) -> dict[int, dict[str, float]]:
    out = {}
    for seed in SEEDS:
        hits = list(oof_dir.rglob(f"oof_{model}_{TRACK}_seed{seed}.csv"))
        if not hits:
            raise SystemExit(f"missing: oof_{model}_{TRACK}_seed{seed}.csv under {oof_dir}")
        out[seed] = per_drug_auroc(pd.read_csv(hits[0], usecols=["drug", "label", "prob"]))
    return out


def perm_p(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    """Two-sided permutation p-value for Spearman rho."""
    observed = abs(spearmanr(x, y).statistic)
    y_shuffled = y.copy()
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(y_shuffled)
        if abs(spearmanr(x, y_shuffled).statistic) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (N_PERM + 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF)
    args = ap.parse_args()

    cand = load(args.oof_dir, CANDIDATE)
    comp = load(args.oof_dir, COMPARATOR)
    drugs = sorted(set.intersection(*[set(d) for d in cand.values()]))

    delta = np.array([
        np.mean([cand[s][d] for s in SEEDS]) - np.mean([comp[s][d] for s in SEEDS])
        for d in drugs
    ])

    ref = next(args.oof_dir.rglob(f"oof_{CANDIDATE}_{TRACK}_seed42.csv"))
    lab = pd.read_csv(ref, usecols=["drug", "label"])
    agg = lab.groupby("drug")["label"].agg(["sum", "count"])
    n_res = np.array([agg.loc[d, "sum"] for d in drugs], dtype=float)
    n_tot = np.array([agg.loc[d, "count"] for d in drugs], dtype=float)

    rows = []
    rng = np.random.default_rng(42)

    print("=" * 78)
    print("Rarity-conditioned correlation: sensitivity analysis")
    print(f"{CANDIDATE} vs {COMPARATOR}, {TRACK}, five-seed mean per-drug AUROC, k = {len(drugs)}")
    print("=" * 78)

    for name, x in (("resistant_count", n_res), ("total_count", n_tot)):
        rho, p = spearmanr(x, delta)
        tau, tp = kendalltau(x, delta)
        pp = perm_p(x, delta, rng)
        print(f"\n--- {name} ---")
        print(f"  baseline      rho = {rho:+.4f}  p = {p:.4f}   "
              f"tau = {tau:+.4f}  p = {tp:.4f}   permutation p = {pp:.4f}")
        rows.append(dict(predictor=name, analysis="baseline", dropped="", k=len(drugs),
                         spearman_rho=round(rho, 5), spearman_p=round(p, 5),
                         kendall_tau=round(tau, 5), kendall_p=round(tp, 5),
                         permutation_p=round(pp, 5)))

        # leave-one-out
        loo = []
        for i, d in enumerate(drugs):
            keep = np.arange(len(drugs)) != i
            r, q = spearmanr(x[keep], delta[keep])
            loo.append((d, r, q))
            rows.append(dict(predictor=name, analysis="leave_one_out", dropped=d,
                             k=len(drugs) - 1, spearman_rho=round(r, 5),
                             spearman_p=round(q, 5), kendall_tau="", kendall_p="",
                             permutation_p=""))
        rr = [r for _, r, _ in loo]
        qq = [q for _, _, q in loo]
        worst = max(loo, key=lambda t: t[1])      # closest to zero (least negative)
        best = min(loo, key=lambda t: t[1])
        print(f"  leave-one-out rho in [{min(rr):+.4f}, {max(rr):+.4f}]   "
              f"p in [{min(qq):.4f}, {max(qq):.4f}]")
        print(f"                most attenuated by dropping {worst[0]}: "
              f"rho = {worst[1]:+.4f}, p = {worst[2]:.4f}")
        print(f"                most amplified  by dropping {best[0]}: "
              f"rho = {best[1]:+.4f}, p = {best[2]:.4f}")
        print(f"                sign preserved in {sum(r < 0 for r in rr)}/{len(rr)} folds; "
              f"p < 0.05 in {sum(q < 0.05 for q in qq)}/{len(qq)}")

        # drop the three scarcest-and-largest-gaining drugs together
        keep = np.array([d not in SCARCE for d in drugs])
        r3, q3 = spearmanr(x[keep], delta[keep])
        t3, tq3 = kendalltau(x[keep], delta[keep])
        print(f"  drop {'/'.join(SCARCE)}  rho = {r3:+.4f}  p = {q3:.4f}   "
              f"tau = {t3:+.4f}  p = {tq3:.4f}   (k = {int(keep.sum())})")
        rows.append(dict(predictor=name, analysis="drop_three_scarcest",
                         dropped="|".join(SCARCE), k=int(keep.sum()),
                         spearman_rho=round(r3, 5), spearman_p=round(q3, 5),
                         kendall_tau=round(t3, 5), kendall_p=round(tq3, 5),
                         permutation_p=""))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT.relative_to(REPO)}")

    print("\nper-drug inputs:")
    print(json.dumps(
        {d: dict(n_resistant=int(r), n_total=int(t), delta_auroc=round(float(x), 5))
         for d, r, t, x in zip(drugs, n_res, n_tot, delta)},
        indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
