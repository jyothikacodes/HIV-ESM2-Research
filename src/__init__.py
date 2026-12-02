"""
HIV-ESM2-EnhancedResearch: Benchmarking ESM-2 and Mutation Representations for
HIV-1 Drug Resistance Prediction.

Research Authors: Jyothika A P and Divya Srija

This package provides:
- Deterministic, leakage-safe Stanford HIVDB preprocessing and clustering (`preprocessing`)
- Sequence-cluster-disjoint validation and statistical testing (`evaluation`)
- Legacy HIVDB parsing, ESM-2 feature extraction, modeling, evaluation, and
  visualization utilities adapted from `hayden-farquhar/HIV-ESM-2` (v1.0.2,
  MIT License, Copyright (c) 2026 Hayden Farquhar)
"""

__version__ = "2.2.0"
__author__ = "Jyothika A P, Divya Srija"
__license__ = "MIT"

import importlib

_PUBLIC_SUBMODULES = (
    "data_processing",
    "feature_engineering",
    "models",
    "evaluation",
    "visualization",
    "preprocessing",
)

__all__ = list(_PUBLIC_SUBMODULES)


def __getattr__(name: str):
    """Lazily load retained public submodules without importing optional/excluded code."""
    if name in _PUBLIC_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_PUBLIC_SUBMODULES))

