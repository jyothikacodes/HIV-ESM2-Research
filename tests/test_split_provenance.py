"""Offline checks on the fold manifests committed under data/provenance/splits/.

These run from a bare checkout with no downloads and no GPU. They assert the
leakage-control property the evaluation protocol rests on: under Track B no
amino-acid sequence hash appears in more than one fold.
"""

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = REPO_ROOT / "data" / "provenance" / "splits"

EXPECTED_PANELS = 5846
EXPECTED_SEQUENCES = 4017
EXPECTED_ISOLATES = 4373


def _load(track):
    path = SPLITS / f"{track}_unified_folds.csv"
    if not path.exists():
        pytest.skip(f"{path.relative_to(REPO_ROOT)} not present")
    return pd.read_csv(path)


@pytest.mark.parametrize("track", ["track_a", "track_b"])
def test_fold_manifest_cohort_counts(track):
    df = _load(track)
    assert len(df) == EXPECTED_PANELS
    assert df["sequence_hash_md5"].nunique() == EXPECTED_SEQUENCES
    assert df["canonical_isolate_id"].nunique() == EXPECTED_ISOLATES
    assert df["uid"].is_unique


def test_track_b_has_no_sequence_crossings():
    """Track B groups on exact amino-acid sequence: every hash sits in one fold."""
    df = _load("track_b")
    folds_per_sequence = df.groupby("sequence_hash_md5")["fold"].nunique()
    crossings = folds_per_sequence[folds_per_sequence > 1]
    assert crossings.empty, (
        f"{len(crossings)} sequence hashes span multiple Track B folds"
    )


def test_track_b_has_no_isolate_crossings():
    df = _load("track_b")
    folds_per_isolate = df.groupby("canonical_isolate_id")["fold"].nunique()
    crossings = folds_per_isolate[folds_per_isolate > 1]
    assert crossings.empty, (
        f"{len(crossings)} canonical isolates span multiple Track B folds"
    )


def test_track_b_uses_three_folds_and_track_a_five():
    assert sorted(_load("track_b")["fold"].unique()) == [1, 2, 3]
    assert sorted(_load("track_a")["fold"].unique()) == [1, 2, 3, 4, 5]
