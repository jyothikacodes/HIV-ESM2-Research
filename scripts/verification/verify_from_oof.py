#!/usr/bin/env python3
"""
Tier-2 verification: regenerate the published headline results directly from the
stored out-of-fold (OOF) prediction files, without re-running training.

Checks, in order:

  1. INTEGRITY   every OOF CSV matches a SHA256 recorded in its .meta.json sidecar
                 (`oof_sha256` as written by training, or `oof_sha256_deposited`
                 for the Zenodo copies, which withhold the HIVDB `fc_true` column).
  2. SPLITS      the split digest recorded in every sidecar is recomputed from the
                 split manifests committed under data/provenance/splits/, closing the
                 chain from fold definition to published number, and all models within
                 a track are confirmed to share one digest (the leakage-control
                 protocol of Section 5).
  3. TABLE 4     per-seed, 5-seed-mean and 5-seed-ensemble macro AUROC recomputed
                 from raw predictions, compared with results/summary/EVALUATION_SUMMARY.csv.
  4. RARITY      the two Spearman correlations that carry the paper's central claim,
                 recomputed from per-drug deltas and resistant-label counts.

Usage:
    python scripts/verification/verify_from_oof.py
    python scripts/verification/verify_from_oof.py --oof-dir /path/to/oof_predictions

Exit status is 0 only if every check passes at the stated tolerance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OOF = REPO / "outputs" / "oof_predictions"
# Published macro AUROC lives in three files: the main comparison summary and,
# for EXP-402 (Supplementary S1), the stage-7 seed-level and ensemble tables.
SPLITS_DIR = REPO / "data" / "provenance" / "splits"
# master_sample_table.csv carries HIVDB fold-change values and ships with the Zenodo
# deposit rather than the repository; the verifier looks for it in both places.
MASTER_CANDIDATES = [
    SPLITS_DIR / "master_sample_table.csv",
    DEFAULT_OOF / "splits" / "master_sample_table.csv",
]

SUMMARY_FILES = [
    REPO / "results" / "summary" / "EVALUATION_SUMMARY.csv",
    REPO / "results" / "exp402" / "stage7" / "SEED_LEVEL_METRICS.csv",
    REPO / "results" / "exp402" / "stage7" / "ENSEMBLE_METRICS.csv",
]

# Values exactly as printed in the manuscript, for the rarity check. The p-value is
# kept as a string so agreement is judged at the precision the manuscript actually
# reports (two decimals for the total-count correlation, three for the other).
PAPER_RHO_RESISTANT = (-0.55, "0.018")
PAPER_RHO_TOTAL = (-0.33, "0.19")

TOL = 5e-5  # macro AUROC agreement tolerance (4-dp reporting)


def sha256(path: Path, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(buf):
            h.update(chunk)
    return h.hexdigest()


def macro_auroc(df: pd.DataFrame) -> float:
    """Unweighted mean of per-drug AUROC over all drugs present."""
    aucs = [
        roc_auc_score(g["label"], g["prob"])
        for _, g in df.groupby("drug", sort=True)
        if g["label"].nunique() == 2
    ]
    return float(np.mean(aucs))


def per_drug_auroc(df: pd.DataFrame) -> dict[str, float]:
    return {
        drug: roc_auc_score(g["label"], g["prob"])
        for drug, g in df.groupby("drug", sort=True)
        if g["label"].nunique() == 2
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF)
    ap.add_argument("--tolerance", type=float, default=TOL)
    args = ap.parse_args()

    if not args.oof_dir.is_dir():
        print(f"FATAL: OOF directory not found: {args.oof_dir}", file=sys.stderr)
        print("See docs/DATA_AVAILABILITY.md for the Zenodo archive.", file=sys.stderr)
        return 2

    files = sorted(args.oof_dir.rglob("oof_*.csv"))
    if not files:
        print(f"FATAL: no oof_*.csv under {args.oof_dir}", file=sys.stderr)
        return 2

    failures: list[str] = []

    # ---------------------------------------------------------------- 1. integrity
    print("=" * 74)
    print("1. INTEGRITY  (recorded SHA256 vs file on disk)")
    print("=" * 74)
    n_ok = n_nometa = n_stripped = 0
    for path in files:
        meta_path = path.with_suffix(".csv.meta.json")
        if not meta_path.exists():
            n_nometa += 1
            continue
        meta = json.loads(meta_path.read_text())
        # `oof_sha256` is the digest of the file as written by training. The Zenodo
        # deposit withholds the Stanford HIVDB fold-change column `fc_true`, whose
        # redistribution terms are unstated, so deposited files carry a second digest
        # in `oof_sha256_deposited`. Either form verifies; the analysis reads neither
        # `fc_true` nor any `fc_*` column.
        as_trained = meta.get("oof_sha256")
        as_deposited = meta.get("oof_sha256_deposited")
        if as_trained is None and as_deposited is None:
            n_nometa += 1
            continue
        actual = sha256(path)
        if as_trained is not None and actual == as_trained:
            n_ok += 1
        elif as_deposited is not None and actual == as_deposited:
            n_ok += 1
            n_stripped += 1
        else:
            failures.append(f"checksum mismatch: {path.name}")
            print(f"  MISMATCH  {path.name}")
    print(f"  {n_ok} verified, {n_nometa} without a recorded digest, "
          f"{len(failures)} mismatched")
    if n_stripped:
        print(f"  ({n_stripped} matched the deposited digest, i.e. without fc_true)")

    # ---------------------------------------------------------------- 2. splits
    print()
    print("=" * 74)
    print("2. SPLITS  (digest chain: committed fold manifests -> sidecars)")
    print("=" * 74)
    by_track: dict[str, set[str]] = defaultdict(set)
    for path in files:
        meta_path = path.with_suffix(".csv.meta.json")
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("split_sha256") and meta.get("track"):
            by_track[meta["track"]].add(meta["split_sha256"])

    for track in sorted(by_track):
        digests = by_track[track]
        if len(digests) == 1:
            print(f"  OK        {track}: all models share split digest "
                  f"{next(iter(digests))[:16]}")
        else:
            failures.append(f"{track} spans {len(digests)} distinct split digests")
            print(f"  FAIL      {track}: {len(digests)} distinct split digests")

    # Recompute the digest from the split manifests themselves. This mirrors
    # compute_track_provenance_hash() in the training code:
    #   SHA256( track || sha256(master_sample_table) || sha256(track_folds) )
    # where the inner digests are their lowercase hex strings, UTF-8 encoded.
    master = next((c for c in MASTER_CANDIDATES if c.exists()), None)
    if master is None:
        print("  SKIPPED   master_sample_table.csv not found; cannot close the chain")
        print(f"            looked in: {', '.join(str(c) for c in MASTER_CANDIDATES)}")
    else:
        master_digest = sha256(master)
        for track in sorted(by_track):
            fold_file = SPLITS_DIR / f"{track}_unified_folds.csv"
            if not fold_file.exists():
                print(f"  SKIPPED   {track}: {fold_file.name} not found")
                continue
            h = hashlib.sha256()
            h.update(track.encode("utf-8"))
            h.update(master_digest.encode("utf-8"))
            h.update(sha256(fold_file).encode("utf-8"))
            derived = h.hexdigest()
            recorded = next(iter(by_track[track]))
            if derived == recorded:
                print(f"  OK        {track}: digest recomputed from "
                      f"{fold_file.name} + {master.name} matches the sidecars")
            else:
                failures.append(
                    f"{track}: digest from split manifests ({derived[:16]}) does not "
                    f"match the value recorded in the sidecars ({recorded[:16]})"
                )
                print(f"  FAIL      {track}: recomputed {derived[:16]} != "
                      f"recorded {recorded[:16]}")

    # ---------------------------------------------------------------- 3. table 4
    print()
    print("=" * 74)
    print("3. TABLE 4  (macro AUROC recomputed from raw predictions)")
    print("=" * 74)
    published: dict[tuple[str, str], float] = {}
    for src in SUMMARY_FILES:
        if not src.exists():
            failures.append(f"published summary missing: {src.relative_to(REPO)}")
            print(f"  MISSING   {src.relative_to(REPO)}")
            continue
        for _, r in pd.read_csv(src).iterrows():
            published[(r["track"], r["model"])] = r["macro_roc_auc"]

    seed_auc: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    per_drug: dict[tuple[str, str, int], dict[str, float]] = {}
    recomputed: dict[tuple[str, str], float] = {}

    for path in files:
        if "pilot" in path.name:
            continue  # single-fold pilots are not part of Table 4
        meta_path = path.with_suffix(".csv.meta.json")
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        # Ensemble sidecars already carry the suffix inside meta["model"].
        model = meta["model"].replace(" [5-Seed Ensemble]", "").strip()
        track = meta["track"]
        df = pd.read_csv(path, usecols=["drug", "label", "prob", "seed"])
        auc = macro_auroc(df)
        if "ensemble" in path.name:
            recomputed[(track, f"{model} [5-Seed Ensemble]")] = auc
        else:
            seed = int(meta["seed"])
            seed_auc[(track, model)][seed] = auc
            recomputed[(track, f"{model} [Seed {seed}]")] = auc
            per_drug[(track, model, seed)] = per_drug_auroc(df)

    for (track, model), seeds in seed_auc.items():
        if len(seeds) == 5:
            vals = np.array([seeds[s] for s in sorted(seeds)])
            recomputed[(track, f"{model} [5-Seed Mean +/- SD]")] = float(vals.mean())

    worst = 0.0
    for key in sorted(recomputed):
        got = recomputed[key]
        ref = published.get(key)
        if ref is None:
            print(f"  (no published row)  {key[0]:8s} {key[1]}")
            continue
        delta = abs(got - ref)
        worst = max(worst, delta)
        if delta <= args.tolerance:
            flag = "OK      "
        else:
            flag = "MISMATCH"
            failures.append(
                f"{key[0]} {key[1]}: recomputed {got:.6f} vs published {ref:.6f} "
                f"(delta {delta:.6f})"
            )
        print(f"  {flag}  {key[0]:8s} {key[1]:48s} "
              f"recomputed {got:.5f}  published {ref:.5f}")
    print(f"  largest absolute deviation: {worst:.6f} (tolerance {args.tolerance})")

    # ---------------------------------------------------------------- 4. rarity
    print()
    print("=" * 74)
    print("4. RARITY  (Spearman correlations, Track B, EXP-401 vs M01, 5-seed mean)")
    print("=" * 74)
    cand_seeds = {s: d for (t, m, s), d in per_drug.items()
                  if t == "track_b" and m == "EXP401_Joint"}
    comp_seeds = {s: d for (t, m, s), d in per_drug.items()
                  if t == "track_b" and m == "M01_Matched"}

    if len(cand_seeds) == 5 and len(comp_seeds) == 5:
        drugs = sorted(set.intersection(*[set(d) for d in cand_seeds.values()]))
        delta = np.array([
            np.mean([cand_seeds[s][d] for s in cand_seeds])
            - np.mean([comp_seeds[s][d] for s in comp_seeds])
            for d in drugs
        ])

        ref = next(p for p in files
                   if p.name == "oof_EXP401_Joint_track_b_seed42.csv")
        lab = pd.read_csv(ref, usecols=["drug", "label"])
        counts = lab.groupby("drug")["label"].agg(["sum", "count"])
        n_res = np.array([counts.loc[d, "sum"] for d in drugs], dtype=float)
        n_tot = np.array([counts.loc[d, "count"] for d in drugs], dtype=float)

        for name, x, (paper_rho, paper_p) in (
            ("resistant", n_res, PAPER_RHO_RESISTANT),
            ("total    ", n_tot, PAPER_RHO_TOTAL),
        ):
            rho, pval = spearmanr(x, delta)
            ndp = len(paper_p.split(".")[1])
            agree = round(rho, 2) == paper_rho and f"{pval:.{ndp}f}" == paper_p
            if not agree:
                failures.append(
                    f"rho vs {name.strip()} count: recomputed {rho:+.4f} (p = {pval:.4f}) "
                    f"does not round to the printed {paper_rho:+.2f}, p = {paper_p}"
                )
            print(f"  rho vs {name} count : {rho:+.4f}  p = {pval:.4f}    "
                  f"manuscript: {paper_rho:+.2f}, p = {paper_p}    "
                  f"{'match' if agree else 'DIFFERS AT PRINTED PRECISION'}")

        scarce = [(d, int(r), float(x)) for d, r, x in zip(drugs, n_res, delta) if r < 200]
        print(f"  drugs with <200 resistant labels: "
              f"{[(d, r, round(g, 4)) for d, r, g in scarce]}")
        abundant = [(d, abs(float(x))) for d, r, x in zip(drugs, n_res, delta) if r > 700]
        if abundant:
            top = max(abundant, key=lambda t: t[1])
            print(f"  drugs with >700 resistant labels: {len(abundant)}, "
                  f"largest |delta| = {top[1]:.4f} ({top[0]})")
    else:
        failures.append("rarity check skipped: need 5 seeds of EXP401_Joint and M01_Matched")
        print("  SKIPPED (incomplete seed coverage)")

    # ---------------------------------------------------------------- verdict
    print()
    print("=" * 74)
    if failures:
        print(f"RESULT: FAIL  ({len(failures)} problem(s))")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("RESULT: PASS  every published macro AUROC reproduces from stored predictions")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
