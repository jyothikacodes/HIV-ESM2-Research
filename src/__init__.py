"""
HIV-ESM2-Research: Multi-Drug ESM-2 Representation Learning and Sequence-Aware
Evaluation for HIV-1 Phenotypic Drug Resistance Prediction.

Research Authors: Jyothika A P, Divya Srija and Chandra Mohan Dasari
"""

__version__ = "3.1.2"
__author__ = "Jyothika A P, Divya Srija, Chandra Mohan Dasari"
__license__ = "MIT"

import importlib

_PUBLIC_SUBMODULES = (
    "data",
    "data_processing",
    "feature_engineering",
    "models",
    "evaluation",
    "interpretability",
    "visualization",
    "preprocessing",
    "utilities",
)

__all__ = list(_PUBLIC_SUBMODULES)


def __getattr__(name: str):
    if name in _PUBLIC_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_PUBLIC_SUBMODULES))
