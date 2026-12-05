"""
Evaluation, validation protocols, and statistical testing.
"""

from .legacy_evaluation import (
    bootstrap_auc,
    cluster_similarity_cv,
    compare_esm2_vs_baseline,
    compute_auc,
    compute_calibration_metrics,
    compute_classification_metrics,
    delong_test,
    isotonic_calibration,
    platt_scaling,
    stratified_cv,
    temperature_scaling,
)
from .grouped_validation import (
    GroupedValidationSplitter,
    cluster_sequences_by_identity,
    compute_sequence_hamming_distance,
)
from .statistical_comparison import (
    benjamini_hochberg_correction,
    compute_bootstrap_confidence_interval,
    compute_delong_pvalue,
    paired_wilcoxon_multidrug_test,
)
from .cluster_bootstrap import (
    DIFFICULT_DRUGS,
    LOW_SAMPLE_DRUGS,
    SequenceClusterBootstrapEngine,
    assert_oofs_aligned,
    compute_drug_metrics,
    compute_ece,
    compute_fold_metrics_table,
    compute_oof_recalibrated_probs,
    compute_oof_youden_predictions,
    holm_bonferroni,
    paired_cluster_comparison_family,
    paired_per_drug_cluster_comparison_family,
    paired_seed_mean_cluster_comparison_family,
    validate_oof_dataframe,
)

__all__ = [
    "bootstrap_auc", "cluster_similarity_cv", "compare_esm2_vs_baseline",
    "compute_auc", "compute_calibration_metrics", "compute_classification_metrics",
    "delong_test", "isotonic_calibration", "platt_scaling", "stratified_cv", "temperature_scaling",
    "GroupedValidationSplitter", "cluster_sequences_by_identity", "compute_sequence_hamming_distance",
    "benjamini_hochberg_correction", "compute_bootstrap_confidence_interval",
    "compute_delong_pvalue", "paired_wilcoxon_multidrug_test",
    "DIFFICULT_DRUGS", "LOW_SAMPLE_DRUGS", "SequenceClusterBootstrapEngine",
    "assert_oofs_aligned", "compute_drug_metrics", "compute_ece",
    "compute_fold_metrics_table", "compute_oof_recalibrated_probs",
    "compute_oof_youden_predictions", "holm_bonferroni",
    "paired_cluster_comparison_family", "paired_per_drug_cluster_comparison_family",
    "paired_seed_mean_cluster_comparison_family", "validate_oof_dataframe",
]
