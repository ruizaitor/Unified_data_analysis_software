"""
Conector de entrenamiento para PyTorch (`spectral.ml`):
`SpectralDataset`, particionado agrupado sin fuga de datos (`group_id`) y normalización.
"""

from spectral.ml.dataset import (
    CONDITION_FEATURES,
    HAS_TORCH,
    ConditionNormalizationStats,
    SpectralDataset,
    compute_condition_stats,
)
from spectral.ml.splits import (
    GroupSplitResult,
    group_train_val_test_split,
    verify_no_data_leakage,
)

__all__ = [
    "CONDITION_FEATURES",
    "ConditionNormalizationStats",
    "GroupSplitResult",
    "HAS_TORCH",
    "SpectralDataset",
    "compute_condition_stats",
    "group_train_val_test_split",
    "verify_no_data_leakage",
]
