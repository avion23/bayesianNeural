"""Core configuration, probability primitives, and analytical BNN model."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .backend import (
        BackendName,
        BackendUnavailableError,
        ResolvedBackend,
        available_backends,
        is_backend_available,
        resolve_backend,
    )
    from .config import (
        DYNAMIC_FEATURES,
        FEATURE_NAMES,
        DataConfig,
        DeviceName,
        InitMethod,
        LossMode,
        ModelConfig,
        OptimizerName,
        RunConfig,
        RuntimeConfig,
        TargetMode,
        TrainConfig,
        override_config,
    )
    from .model import (
        LOG_VARIANCE_MAX,
        LOG_VARIANCE_MIN,
        LOG_VARIANCE_RANGE,
        BayesianLinear,
        BayesianReturnModel,
        ClampStats,
        ModelOutput,
        NPNActivation,
        PrecomputedInputs,
    )
    from .paired import (
        JointForecastOutput,
        PairedReturnVolatilityModel,
        joint_output_from_model_outputs,
    )
    from .probability import (
        elbo_gaussian_nll,
        gaussian_crps,
        gaussian_crps_numpy,
        gaussian_kl_divergence,
        gaussian_log_prob,
        gaussian_nll,
        inverse_softplus,
        lognormal_aleatoric_moments,
        normal_quantile,
        npn_moments,
        npn_moments_and_offdiag_utri,
        npn_moments_diagnostic,
        npn_offdiag_covariance,
        predictive_gaussian_nll,
        predictive_nll_crps_hybrid,
        spiegelhalter_sigmoid_moment,
        spiegelhalter_sigmoid_moments,
    )
    from .weight_space import (
        LayerWeightAudit,
        WeightAuditReport,
        audit_model_weights,
        compile_analytical_weights,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BackendName": (".backend", "BackendName"),
    "BackendUnavailableError": (".backend", "BackendUnavailableError"),
    "BayesianLinear": (".model", "BayesianLinear"),
    "BayesianReturnModel": (".model", "BayesianReturnModel"),
    "ClampStats": (".model", "ClampStats"),
    "DYNAMIC_FEATURES": (".config", "DYNAMIC_FEATURES"),
    "DataConfig": (".config", "DataConfig"),
    "DeviceName": (".config", "DeviceName"),
    "FEATURE_NAMES": (".config", "FEATURE_NAMES"),
    "InitMethod": (".config", "InitMethod"),
    "JointForecastOutput": (".paired", "JointForecastOutput"),
    "LOG_VARIANCE_MAX": (".model", "LOG_VARIANCE_MAX"),
    "LOG_VARIANCE_MIN": (".model", "LOG_VARIANCE_MIN"),
    "LOG_VARIANCE_RANGE": (".model", "LOG_VARIANCE_RANGE"),
    "LayerWeightAudit": (".weight_space", "LayerWeightAudit"),
    "LossMode": (".config", "LossMode"),
    "ModelConfig": (".config", "ModelConfig"),
    "ModelOutput": (".model", "ModelOutput"),
    "NPNActivation": (".model", "NPNActivation"),
    "OptimizerName": (".config", "OptimizerName"),
    "PairedReturnVolatilityModel": (".paired", "PairedReturnVolatilityModel"),
    "PrecomputedInputs": (".model", "PrecomputedInputs"),
    "ResolvedBackend": (".backend", "ResolvedBackend"),
    "RunConfig": (".config", "RunConfig"),
    "RuntimeConfig": (".config", "RuntimeConfig"),
    "TargetMode": (".config", "TargetMode"),
    "TrainConfig": (".config", "TrainConfig"),
    "WeightAuditReport": (".weight_space", "WeightAuditReport"),
    "audit_model_weights": (".weight_space", "audit_model_weights"),
    "available_backends": (".backend", "available_backends"),
    "compile_analytical_weights": (".weight_space", "compile_analytical_weights"),
    "elbo_gaussian_nll": (".probability", "elbo_gaussian_nll"),
    "gaussian_crps": (".probability", "gaussian_crps"),
    "gaussian_crps_numpy": (".probability", "gaussian_crps_numpy"),
    "gaussian_kl_divergence": (".probability", "gaussian_kl_divergence"),
    "gaussian_log_prob": (".probability", "gaussian_log_prob"),
    "gaussian_nll": (".probability", "gaussian_nll"),
    "inverse_softplus": (".probability", "inverse_softplus"),
    "is_backend_available": (".backend", "is_backend_available"),
    "joint_output_from_model_outputs": (".paired", "joint_output_from_model_outputs"),
    "lognormal_aleatoric_moments": (".probability", "lognormal_aleatoric_moments"),
    "normal_quantile": (".probability", "normal_quantile"),
    "npn_moments": (".probability", "npn_moments"),
    "npn_moments_and_offdiag_utri": (".probability", "npn_moments_and_offdiag_utri"),
    "npn_moments_diagnostic": (".probability", "npn_moments_diagnostic"),
    "npn_offdiag_covariance": (".probability", "npn_offdiag_covariance"),
    "override_config": (".config", "override_config"),
    "predictive_gaussian_nll": (".probability", "predictive_gaussian_nll"),
    "predictive_nll_crps_hybrid": (".probability", "predictive_nll_crps_hybrid"),
    "resolve_backend": (".backend", "resolve_backend"),
    "spiegelhalter_sigmoid_moment": (".probability", "spiegelhalter_sigmoid_moment"),
    "spiegelhalter_sigmoid_moments": (".probability", "spiegelhalter_sigmoid_moments"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "BackendName",
    "BackendUnavailableError",
    "BayesianLinear",
    "BayesianReturnModel",
    "ClampStats",
    "DYNAMIC_FEATURES",
    "DataConfig",
    "DeviceName",
    "FEATURE_NAMES",
    "InitMethod",
    "JointForecastOutput",
    "LOG_VARIANCE_MAX",
    "LOG_VARIANCE_MIN",
    "LOG_VARIANCE_RANGE",
    "LayerWeightAudit",
    "LossMode",
    "ModelConfig",
    "ModelOutput",
    "NPNActivation",
    "OptimizerName",
    "PairedReturnVolatilityModel",
    "PrecomputedInputs",
    "ResolvedBackend",
    "RunConfig",
    "RuntimeConfig",
    "TargetMode",
    "TrainConfig",
    "WeightAuditReport",
    "audit_model_weights",
    "available_backends",
    "compile_analytical_weights",
    "elbo_gaussian_nll",
    "gaussian_crps",
    "gaussian_crps_numpy",
    "gaussian_kl_divergence",
    "gaussian_log_prob",
    "gaussian_nll",
    "inverse_softplus",
    "is_backend_available",
    "joint_output_from_model_outputs",
    "lognormal_aleatoric_moments",
    "normal_quantile",
    "npn_moments",
    "npn_moments_and_offdiag_utri",
    "npn_moments_diagnostic",
    "npn_offdiag_covariance",
    "override_config",
    "predictive_gaussian_nll",
    "predictive_nll_crps_hybrid",
    "resolve_backend",
    "spiegelhalter_sigmoid_moment",
    "spiegelhalter_sigmoid_moments",
]
