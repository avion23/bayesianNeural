from .core import run_training, compute_coverage_metrics
# Removed TrainingResult, TrainingMetrics - using simple dictionaries now
from .config import (
    get_default_config,
    get_preset_config,
    validate_config,
    merge_configs,
)

__all__ = [
    "run_training",
    # "TrainingResult", # Removed - using dictionaries
    # "TrainingMetrics", # Removed - using dictionaries
    "get_default_config",
    "get_preset_config",
    "validate_config",
    "merge_configs",
]
