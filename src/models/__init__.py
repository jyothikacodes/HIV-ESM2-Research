"""
Models for HIV-1 drug resistance prediction.

Preserves backward compatibility with legacy classifiers while exposing
EXP-401 joint multi-drug architectures (`JointMultidrugModel`,
`JointSharedNoDrugControl`) and exploratory `EXP402MHAMeanMax`.
"""

import importlib

from .legacy_models import (
    AttentionWeightedClassifier,
    EmbeddingDataset,
    MultiHeadAttentionPoolingClassifier,
    collate_embeddings,
    compare_models,
    get_default_xgb_params,
    per_drug_training,
    train_attention_model,
    train_logistic_regression,
    train_multihead_attention_model,
    train_random_forest,
    train_svm,
    train_xgboost,
)

__all__ = [
    "AttentionWeightedClassifier",
    "EmbeddingDataset",
    "MultiHeadAttentionPoolingClassifier",
    "collate_embeddings",
    "compare_models",
    "get_default_xgb_params",
    "per_drug_training",
    "train_attention_model",
    "train_logistic_regression",
    "train_multihead_attention_model",
    "train_random_forest",
    "train_svm",
    "train_xgboost",
    "JointMultidrugModel",
    "JointSharedNoDrugControl",
    "SharedSequenceEncoder",
    "masked_multitask_loss",
    "EXP402MHAMeanMax",
    "AdaptiveFusionESM2Matched",
]

_LAZY_MAP = {
    "JointMultidrugModel": ("joint_multidrug", "JointMultidrugModel"),
    "JointSharedNoDrugControl": ("joint_multidrug", "JointSharedNoDrugControl"),
    "SharedSequenceEncoder": ("joint_multidrug", "SharedSequenceEncoder"),
    "masked_multitask_loss": ("joint_multidrug", "masked_multitask_loss"),
    "EXP402MHAMeanMax": ("exp402_c1_exploratory", "EXP402MHAMeanMax"),
    "AdaptiveFusionESM2Matched": ("matched_baselines", "AdaptiveFusionESM2Matched"),
}


def __getattr__(name: str):
    if name in _LAZY_MAP:
        mod_name, attr_name = _LAZY_MAP[name]
        mod = importlib.import_module(f".{mod_name}", __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
