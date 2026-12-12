"""Validated configuration and narrow frozen views for the analytical volatility BNN."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

FEATURE_NAMES: tuple[str, ...] = (
    "open_log_return",
    "high_log_return",
    "low_log_return",
    "close_log_return",
    "volume_log_return",
    "lag1_close_log_return",
)
DYNAMIC_FEATURES: int = len(FEATURE_NAMES)

TargetMode = Literal["log_realized_volatility", "horizon_return"]
LossMode = Literal[
    "elbo_gaussian",
    "predictive_gaussian",
    "hybrid_predictive_crps",
]
DeviceName = Literal["auto", "cpu", "cuda", "mps"]
OptimizerName = Literal["adamw", "muon_ngvi"]
InitMethod = Literal["random", "wsp2"]
RhoUpdateMode = Literal["ngvi_corrected", "direct_adam", "fisher_exact"]

_TARGET_MODES: tuple[str, ...] = ("log_realized_volatility", "horizon_return")
_LOSS_MODES: tuple[str, ...] = (
    "elbo_gaussian",
    "predictive_gaussian",
    "hybrid_predictive_crps",
)
_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda", "mps")
_OPTIMIZERS: tuple[str, ...] = ("adamw", "muon_ngvi")
_INIT_METHODS: tuple[str, ...] = ("random", "wsp2")
_RHO_UPDATE_MODES: tuple[str, ...] = ("ngvi_corrected", "direct_adam", "fisher_exact")


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _require_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    return float(value)


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Narrow frozen view of data preparation and split configuration."""

    window_size: int
    horizon: int
    target_mode: TargetMode
    input_features: int
    rv_horizons: tuple[int, ...]
    gk_horizons: tuple[int, ...]
    semivariance_horizons: tuple[int, ...]
    train_fraction: float
    validation_fraction: float
    train_stride: int
    evaluation_stride: int
    expected_interval_ns: int
    gap_tolerance: float
    bv_horizons: tuple[int, ...] = ()
    harq_horizons: tuple[int, ...] = ()

    @property
    def resolved_train_stride(self) -> int:
        return self.train_stride or self.horizon

    @property
    def resolved_evaluation_stride(self) -> int:
        return self.evaluation_stride or self.horizon

    @property
    def resolved_dynamic_features(self) -> int:
        return self.input_features if self.input_features > 0 else DYNAMIC_FEATURES

    @property
    def resolved_static_features(self) -> int:
        return (
            len(self.rv_horizons)
            + len(self.gk_horizons)
            + len(self.semivariance_horizons)
            + 3 * len(self.bv_horizons)
            + 2 * len(self.harq_horizons)
        )


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Narrow frozen view of Bayesian neural network architecture and priors."""

    window_size: int
    dynamic_features: int
    static_features: int
    hidden_sizes: tuple[int, ...]
    use_summary_skip: bool
    stein_alpha: float
    input_leak: float
    prior_std: float
    rho_init: float
    std_floor: float
    variance_floor: float
    num_rv_static_features: int | None = None

    def __post_init__(self) -> None:
        if self.num_rv_static_features is not None:
            rv_count = _require_int(self.num_rv_static_features, "num_rv_static_features")
            if not 0 <= rv_count <= self.static_features:
                raise ValueError("num_rv_static_features must be in [0, static_features]")
            object.__setattr__(self, "num_rv_static_features", rv_count)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Narrow frozen view of optimization, ELBO objective, and selection settings."""

    loss_mode: LossMode
    eb_enabled: bool
    effective_sample_size: float
    batch_size: int
    epochs: int
    patience: int
    min_epochs: int
    learning_rate: float
    gradient_clip: float
    kl_weight: float
    kl_warmup_epochs: int
    selection_val_tail_fraction: float
    skip_mu_lr_scale: float = 3.0
    rho_lr_scale: float = 2.0
    eb_burnin_epochs: int = 3
    eb_prior_floor: float = 0.0
    free_bits_per_neuron: float = 0.0
    hybrid_crps_weight: float = 0.5
    optimizer: OptimizerName = "adamw"
    muon_lr_scale: float = 1.0
    init_method: InitMethod = "random"
    wsp2_use_swim: bool = True
    rho_update_mode: RhoUpdateMode = "ngvi_corrected"

    def __post_init__(self) -> None:
        if self.rho_update_mode not in _RHO_UPDATE_MODES:
            raise ValueError(f"rho_update_mode must be one of: {', '.join(_RHO_UPDATE_MODES)}")


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Narrow frozen view of execution device, threading, and PRNG seed."""

    seed: int
    num_threads: int
    device: DeviceName


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for the analytical diagonal-PFP Bayesian neural network."""

    window_size: int = 61
    horizon: int = 549
    target_mode: TargetMode = "log_realized_volatility"
    # Zero resolves to DYNAMIC_FEATURES (6); nonzero sets an explicit dynamic feature width.
    input_features: int = 0
    # Causal trailing close-to-close, Garman-Klass intrabar range, downside
    # semivariance, Bipower/Jump variation, and HARQ quarticity horizons (in bars)
    # provided as static_inputs.
    rv_horizons: tuple[int, ...] = ()
    gk_horizons: tuple[int, ...] = ()
    semivariance_horizons: tuple[int, ...] = ()
    bv_horizons: tuple[int, ...] = ()
    harq_horizons: tuple[int, ...] = ()
    # Hidden-layer widths (any positive depth >= 1).
    hidden_sizes: tuple[int, ...] = (64, 32)
    use_summary_skip: bool = True
    stein_alpha: float = 0.10
    input_leak: float = 0.05

    prior_std: float = 0.1
    rho_init: float = -4.0
    std_floor: float = 1e-4
    variance_floor: float = 1e-6
    eb_enabled: bool = True
    loss_mode: LossMode = "elbo_gaussian"
    effective_sample_size: float = 0.0

    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    # Zero resolves to horizon; positive train_stride < horizon is permitted
    # for overlapping training windows while evaluation remains non-overlapping.
    train_stride: int = 0
    evaluation_stride: int = 0
    expected_interval_ns: int = 0
    gap_tolerance: float = 0.01

    batch_size: int = 256
    epochs: int = 60
    patience: int = 25
    min_epochs: int = 5
    learning_rate: float = 1e-3
    gradient_clip: float = 10.0
    kl_weight: float = 0.5
    kl_warmup_epochs: int = 5

    seed: int = 0
    # Zero caps PyTorch CPU intra-op threads to min(4, cpu_count); >= 1 pins threads.
    num_threads: int = 0
    device: DeviceName = "cpu"

    selection_val_tail_fraction: float = 1.0
    skip_mu_lr_scale: float = 3.0
    rho_lr_scale: float = 2.0
    eb_burnin_epochs: int = 3
    eb_prior_floor: float = 0.0
    free_bits_per_neuron: float = 0.0
    hybrid_crps_weight: float = 0.5
    optimizer: OptimizerName = "adamw"
    muon_lr_scale: float = 1.0
    init_method: InitMethod = "random"
    wsp2_use_swim: bool = True
    rho_update_mode: RhoUpdateMode = "ngvi_corrected"

    def __post_init__(self) -> None:
        for int_field in (
            "window_size",
            "horizon",
            "input_features",
            "train_stride",
            "evaluation_stride",
            "expected_interval_ns",
            "batch_size",
            "epochs",
            "patience",
            "min_epochs",
            "kl_warmup_epochs",
            "eb_burnin_epochs",
            "seed",
            "num_threads",
        ):
            object.__setattr__(self, int_field, _require_int(getattr(self, int_field), int_field))

        if self.window_size <= 0 or self.horizon <= 0:
            raise ValueError("window_size and horizon must be positive")
        if self.input_features < 0:
            raise ValueError("input_features must be non-negative")

        for field_name in (
            "rv_horizons",
            "gk_horizons",
            "semivariance_horizons",
            "bv_horizons",
            "harq_horizons",
        ):
            raw = getattr(self, field_name)
            if not isinstance(raw, (tuple, list)):
                raise ValueError(f"{field_name} must be a sequence of positive integers")
            horizons = tuple(_require_int(value, field_name) for value in raw)
            if any(value <= 0 for value in horizons):
                raise ValueError(f"{field_name} must contain positive integers")
            if len(set(horizons)) != len(horizons):
                raise ValueError(f"{field_name} must contain unique horizons")
            object.__setattr__(self, field_name, horizons)

        if not isinstance(self.hidden_sizes, (tuple, list)) or len(self.hidden_sizes) < 1:
            raise ValueError("hidden_sizes must be one or more positive integers")
        hidden = tuple(_require_int(value, "hidden_sizes") for value in self.hidden_sizes)
        if any(value <= 0 for value in hidden):
            raise ValueError("hidden_sizes must be one or more positive integers")
        object.__setattr__(self, "hidden_sizes", hidden)

        if not isinstance(self.use_summary_skip, bool):
            raise ValueError("use_summary_skip must be a boolean")
        if not isinstance(self.eb_enabled, bool):
            raise ValueError("eb_enabled must be a boolean")
        if self.target_mode not in _TARGET_MODES:
            raise ValueError("target_mode must be one of: " + ", ".join(_TARGET_MODES))
        if self.loss_mode not in _LOSS_MODES:
            raise ValueError("loss_mode must be one of: " + ", ".join(_LOSS_MODES))
        if self.device not in _DEVICES:
            raise ValueError(f"device must be one of: {', '.join(_DEVICES)}")
        if self.optimizer not in _OPTIMIZERS:
            raise ValueError(f"optimizer must be one of: {', '.join(_OPTIMIZERS)}")
        if self.init_method not in _INIT_METHODS:
            raise ValueError(f"init_method must be one of: {', '.join(_INIT_METHODS)}")
        if not isinstance(self.wsp2_use_swim, bool):
            raise ValueError("wsp2_use_swim must be a boolean")
        if self.rho_update_mode not in _RHO_UPDATE_MODES:
            raise ValueError(f"rho_update_mode must be one of: {', '.join(_RHO_UPDATE_MODES)}")

        for float_field in (
            "stein_alpha",
            "input_leak",
            "prior_std",
            "rho_init",
            "std_floor",
            "variance_floor",
            "effective_sample_size",
            "train_fraction",
            "validation_fraction",
            "gap_tolerance",
            "learning_rate",
            "gradient_clip",
            "kl_weight",
            "selection_val_tail_fraction",
            "skip_mu_lr_scale",
            "rho_lr_scale",
            "eb_prior_floor",
            "free_bits_per_neuron",
            "hybrid_crps_weight",
            "muon_lr_scale",
        ):
            object.__setattr__(
                self, float_field, _require_float(getattr(self, float_field), float_field)
            )

        if not math.isfinite(self.stein_alpha) or self.stein_alpha < 0.0:
            raise ValueError("stein_alpha must be non-negative")
        if not math.isfinite(self.input_leak) or not 0.0 <= self.input_leak < 1.0:
            raise ValueError("input_leak must be in [0, 1)")
        if not math.isfinite(self.effective_sample_size) or self.effective_sample_size < 0.0:
            raise ValueError("effective_sample_size must be non-negative")
        for name, value in (
            ("prior_std", self.prior_std),
            ("std_floor", self.std_floor),
            ("variance_floor", self.variance_floor),
            ("learning_rate", self.learning_rate),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not math.isfinite(self.rho_init):
            raise ValueError("rho_init must be finite")
        if not math.isfinite(self.train_fraction) or not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be between zero and one")
        if not math.isfinite(self.validation_fraction) or not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between zero and one")
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train_fraction + validation_fraction must be below one")
        if self.expected_interval_ns < 0:
            raise ValueError("expected_interval_ns must be non-negative")
        if not math.isfinite(self.gap_tolerance) or not 0.0 <= self.gap_tolerance < 1.0:
            raise ValueError("gap_tolerance must be in [0, 1)")
        if self.train_stride < 0 or self.evaluation_stride < 0:
            raise ValueError("strides must be non-negative")
        if self.resolved_evaluation_stride < self.horizon:
            raise ValueError(
                "evaluation_stride must be at least horizon; overlapping evaluation "
                "targets are not supported"
            )
        for name, value in (
            ("batch_size", self.batch_size),
            ("epochs", self.epochs),
            ("patience", self.patience),
            ("min_epochs", self.min_epochs),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.num_threads < 0:
            raise ValueError("num_threads must be non-negative")
        if self.min_epochs > self.epochs:
            raise ValueError("min_epochs cannot exceed epochs")
        if self.kl_warmup_epochs < 0:
            raise ValueError("kl_warmup_epochs must be non-negative")
        if not math.isfinite(self.gradient_clip) or self.gradient_clip < 0.0:
            raise ValueError("gradient_clip must be non-negative")
        if not math.isfinite(self.kl_weight) or self.kl_weight < 0.0:
            raise ValueError("kl_weight must be non-negative")
        for name, value in (
            ("skip_mu_lr_scale", self.skip_mu_lr_scale),
            ("rho_lr_scale", self.rho_lr_scale),
            ("muon_lr_scale", self.muon_lr_scale),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.eb_burnin_epochs < 0:
            raise ValueError("eb_burnin_epochs must be non-negative")
        for name, value in (
            ("eb_prior_floor", self.eb_prior_floor),
            ("free_bits_per_neuron", self.free_bits_per_neuron),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if not math.isfinite(self.hybrid_crps_weight) or not 0.0 <= self.hybrid_crps_weight <= 1.0:
            raise ValueError("hybrid_crps_weight must be in [0, 1]")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if (
            not math.isfinite(self.selection_val_tail_fraction)
            or not 0.0 < self.selection_val_tail_fraction <= 1.0
        ):
            raise ValueError("selection_val_tail_fraction must be in (0, 1]")

    @property
    def resolved_train_stride(self) -> int:
        return self.train_stride or self.horizon

    @property
    def resolved_evaluation_stride(self) -> int:
        return self.evaluation_stride or self.horizon

    @property
    def resolved_dynamic_features(self) -> int:
        return self.input_features if self.input_features > 0 else DYNAMIC_FEATURES

    @property
    def resolved_static_features(self) -> int:
        return (
            len(self.rv_horizons)
            + len(self.gk_horizons)
            + len(self.semivariance_horizons)
            + 3 * len(self.bv_horizons)
            + 2 * len(self.harq_horizons)
        )

    @property
    def resolved_input_features(self) -> int:
        return self.resolved_dynamic_features + self.resolved_static_features

    @property
    def data_config(self) -> DataConfig:
        return DataConfig(
            window_size=self.window_size,
            horizon=self.horizon,
            target_mode=self.target_mode,
            input_features=self.input_features,
            rv_horizons=self.rv_horizons,
            gk_horizons=self.gk_horizons,
            semivariance_horizons=self.semivariance_horizons,
            bv_horizons=self.bv_horizons,
            harq_horizons=self.harq_horizons,
            train_fraction=self.train_fraction,
            validation_fraction=self.validation_fraction,
            train_stride=self.train_stride,
            evaluation_stride=self.evaluation_stride,
            expected_interval_ns=self.expected_interval_ns,
            gap_tolerance=self.gap_tolerance,
        )

    @property
    def model_config(self) -> ModelConfig:
        static = self.resolved_static_features
        rv_count = len(self.rv_horizons)
        num_rv = rv_count if rv_count <= static else None
        return ModelConfig(
            window_size=self.window_size,
            dynamic_features=self.resolved_dynamic_features,
            static_features=static,
            hidden_sizes=self.hidden_sizes,
            use_summary_skip=self.use_summary_skip,
            stein_alpha=self.stein_alpha,
            input_leak=self.input_leak,
            prior_std=self.prior_std,
            rho_init=self.rho_init,
            std_floor=self.std_floor,
            variance_floor=self.variance_floor,
            num_rv_static_features=num_rv,
        )

    @property
    def train_config(self) -> TrainConfig:
        return TrainConfig(
            loss_mode=self.loss_mode,
            eb_enabled=self.eb_enabled,
            effective_sample_size=self.effective_sample_size,
            batch_size=self.batch_size,
            epochs=self.epochs,
            patience=self.patience,
            min_epochs=self.min_epochs,
            learning_rate=self.learning_rate,
            gradient_clip=self.gradient_clip,
            kl_weight=self.kl_weight,
            kl_warmup_epochs=self.kl_warmup_epochs,
            selection_val_tail_fraction=self.selection_val_tail_fraction,
            skip_mu_lr_scale=self.skip_mu_lr_scale,
            rho_lr_scale=self.rho_lr_scale,
            eb_burnin_epochs=self.eb_burnin_epochs,
            eb_prior_floor=self.eb_prior_floor,
            free_bits_per_neuron=self.free_bits_per_neuron,
            hybrid_crps_weight=self.hybrid_crps_weight,
            optimizer=self.optimizer,
            muon_lr_scale=self.muon_lr_scale,
            init_method=self.init_method,
            wsp2_use_swim=self.wsp2_use_swim,
            rho_update_mode=self.rho_update_mode,
        )

    @property
    def runtime_config(self) -> RuntimeConfig:
        return RuntimeConfig(
            seed=self.seed,
            num_threads=self.num_threads,
            device=self.device,
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["hidden_sizes"] = list(self.hidden_sizes)
        value["rv_horizons"] = list(self.rv_horizons)
        value["gk_horizons"] = list(self.gk_horizons)
        value["semivariance_horizons"] = list(self.semivariance_horizons)
        value["bv_horizons"] = list(self.bv_horizons)
        value["harq_horizons"] = list(self.harq_horizons)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> RunConfig:
        if not isinstance(value, dict):
            raise ValueError("configuration must be an object")
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError("unknown configuration keys: " + ", ".join(unknown))
        data = dict(value)
        for tuple_key in (
            "hidden_sizes",
            "rv_horizons",
            "gk_horizons",
            "semivariance_horizons",
            "bv_horizons",
            "harq_horizons",
        ):
            if tuple_key in data:
                raw = data[tuple_key]
                if not isinstance(raw, (list, tuple)):
                    raise ValueError(f"{tuple_key} must be a list or tuple of integers")
                data[tuple_key] = tuple(_require_int(x, tuple_key) for x in raw)
        return cls(**data)


def override_config(config: RunConfig, **overrides: Any) -> RunConfig:
    """Return a validated copy with explicitly supplied values replaced."""
    value = config.to_dict()
    value.update({key: item for key, item in overrides.items() if item is not None})
    return RunConfig.from_dict(value)


__all__ = [
    "DYNAMIC_FEATURES",
    "DataConfig",
    "DeviceName",
    "FEATURE_NAMES",
    "InitMethod",
    "LossMode",
    "ModelConfig",
    "OptimizerName",
    "RhoUpdateMode",
    "RunConfig",
    "RuntimeConfig",
    "TargetMode",
    "TrainConfig",
    "override_config",
]
