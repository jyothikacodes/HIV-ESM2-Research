"""
Models for HIV-1 drug resistance prediction.

Maintains complete backward compatibility with legacy classifiers while
providing multi-task architectures, continuous regressors, and biologically guided attention.
"""

# Re-export legacy model functions and classes for backward compatibility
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
    # Legacy symbols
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
]
