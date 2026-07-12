"""Compatibility re-exports for the canonical PFP-BNN package."""
from canonical_bnn.core import (
    CANONICAL_BNN_API_VERSION, EPS_VARIANCE, LOG_VARIANCE_MAX,
    LOG_VARIANCE_MIN, LOG_VARIANCE_RANGE, NPNActivation, VariationalLayer,
    npn_moments, raw_variance_to_log_var, student_t_direction_probability,
    student_t_moment_match,
)

__all__ = [name for name in globals() if not name.startswith("_")]
