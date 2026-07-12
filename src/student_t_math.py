"""Compatibility re-exports for canonical Student-t mathematics."""
from canonical_bnn.student_t_math import (
    _betainc_lentz,
    _log_beta,
    _student_t_cdf_general,
    student_t_quantile,
)

__all__ = ["_betainc_lentz", "_log_beta", "_student_t_cdf_general", "student_t_quantile"]
