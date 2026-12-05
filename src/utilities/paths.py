"""
Configurable, portable filesystem resolution for HIV-ESM2-Research.

No machine-specific absolute paths are hardcoded. Every directory defaults to a
repository-relative location and can be overridden via environment variables or
explicit CLI flags.
"""

import os
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(
    os.environ.get("HIV_ESM2_REPO_ROOT", Path(__file__).resolve().parents[2])
).resolve()


def _resolve_dir(env_key: str, default_rel: str, override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    val = os.environ.get(env_key)
    if val:
        return Path(val).expanduser().resolve()
    return (REPO_ROOT / default_rel).resolve()


def get_raw_data_dir(override: Optional[Path] = None) -> Path:
    return _resolve_dir("HIV_RAW_DATA_DIR", "data/raw", override)


def get_processed_dir(override: Optional[Path] = None) -> Path:
    return _resolve_dir("HIV_ESM2_PROCESSED_DIR", "data/processed", override)


def get_embeddings_dir(override: Optional[Path] = None) -> Path:
    return _resolve_dir("HIV_ESM2_EMBEDDINGS_DIR", "data/embeddings", override)


def get_ref_embeddings_dir(override: Optional[Path] = None) -> Path:
    return _resolve_dir("HIV_ESM2_REF_EMBEDDINGS_DIR", "data/embeddings/reference", override)


def get_splits_dir(override: Optional[Path] = None) -> Path:
    return _resolve_dir("HIV_ESM2_SPLITS_DIR", "data/splits", override)


def get_crosswalk_path(override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    val = os.environ.get("HIV_ESM2_CROSSWALK_CSV")
    if val:
        return Path(val).expanduser().resolve()
    return (REPO_ROOT / "data" / "derived" / "crosswalk_sample_to_sequence.csv").resolve()


def get_output_dir(override: Optional[Path] = None) -> Path:
    return _resolve_dir("HIV_ESM2_OUTPUT_DIR", "outputs/exp401", override)
