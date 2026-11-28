"""Validated configuration for the analytical diagonal Gaussian volatility BNN."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

_DEVICES = ("auto", "cpu", "cuda", "mps")
_TARGET_MODES = ("delayed_return", "log_realized_volatility")
_LOSS_MODES = ("elbo_gaussian", "elbo_student_t", "elbo_crps")
# Must equal len(FEATURE_NAMES) in bayesian_neural.data; a test guards the
# equality because importing data.py here would create a circular import.
_DEFAULT_INPUT_FEATURES = 6


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for the analytical diagonal-PFP Bayesian neural network."""

    window_size: int = 61
    horizon: int = 549
    gamma: float = 0.9998
    target_mode: str = "log_realized_volatility"
    # Zero resolves to 6 + len(rv_horizons) + len(gk_horizons) + len(semivariance_horizons);
    # nonzero sets an explicit total input feature width for externally augmented splits.
    input_features: int = 0
    # Causal trailing close-to-close, Garman-Klass intrabar range, and downside
    # semivariance log-variance horizons (in bars) appended by prepare_data/latest_window.
    rv_horizons: tuple[int, ...] = ()
    gk_horizons: tuple[int, ...] = ()
    semivariance_horizons: tuple[int, ...] = ()
    # Hidden-layer widths (any positive depth >= 1).
    hidden_sizes: tuple[int, ...] = (64, 32)
    variance_skip_channels: tuple[int, ...] = ()
    use_summary_skip: bool = True
    stein_alpha: float = 0.10
    input_leak: float = 0.05

    prior_std: float = 0.1
    rho_init: float = -4.0
    std_floor: float = 1e-4
    variance_floor: float = 1e-6
    eb_enabled: bool = True
    loss_mode: str = "elbo_gaussian"
    student_t_df: float = 4.5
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
    weight_decay: float = 0.0
    gradient_clip: float = 10.0
    kl_weight: float = 0.5
    kl_warmup_epochs: int = 5

    seed: int = 0
    # Zero leaves PyTorch's native thread pool unchanged; >= 1 pins threads.
    num_threads: int = 0
    device: str = "cpu"

    fee_bps: float = 0.0
    trade_threshold: float = 0.0
    threshold_sweep: tuple[float, ...] = ()

    selection_val_tail_fraction: float = 1.0

    def __post_init__(self) -> None:
        if self.window_size <= 0 or self.horizon <= 0:
            raise ValueError("window_size and horizon must be positive")
        if self.input_features < 0:
            raise ValueError("input_features must be non-negative")
        for field_name in ("rv_horizons", "gk_horizons", "semivariance_horizons"):
            horizons = tuple(getattr(self, field_name))
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in horizons
            ):
                raise ValueError(f"{field_name} must contain positive integers")
            object.__setattr__(self, field_name, horizons)
        extra_count = (
            len(self.rv_horizons)
            + len(self.gk_horizons)
            + len(self.semivariance_horizons)
        )
        if (
            self.input_features > 0
            and extra_count > 0
            and self.input_features != _DEFAULT_INPUT_FEATURES + extra_count
        ):
            raise ValueError(
                f"input_features={self.input_features} conflicts with "
                f"{extra_count} configured multi-scale horizon features"
            )
        if (
            not isinstance(self.hidden_sizes, (tuple, list))
            or len(self.hidden_sizes) < 1
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in self.hidden_sizes
            )
        ):
            raise ValueError("hidden_sizes must be one or more positive integers")
        object.__setattr__(
            self, "hidden_sizes", tuple(int(v) for v in self.hidden_sizes)
        )
        skip_channels = tuple(self.variance_skip_channels)
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in skip_channels
        ):
            raise ValueError("variance_skip_channels must contain integers")
        if len(set(skip_channels)) != len(skip_channels):
            raise ValueError("variance_skip_channels must be unique")
        if any(
            value < 0 or value >= self.resolved_input_features
            for value in skip_channels
        ):
            raise ValueError(
                "variance_skip_channels entries must index the input features "
                f"(0..{self.resolved_input_features - 1})"
            )
        object.__setattr__(self, "variance_skip_channels", skip_channels)
        if not isinstance(self.use_summary_skip, bool):
            raise ValueError("use_summary_skip must be a boolean")
        if not isinstance(self.eb_enabled, bool):
            raise ValueError("eb_enabled must be a boolean")
        if self.target_mode not in _TARGET_MODES:
            raise ValueError("target_mode must be one of: " + ", ".join(_TARGET_MODES))
        if self.loss_mode not in _LOSS_MODES:
            raise ValueError("loss_mode must be one of: " + ", ".join(_LOSS_MODES))
        if not math.isfinite(self.student_t_df) or self.student_t_df <= 2.0:
            raise ValueError("student_t_df must be strictly greater than 2")
        if not math.isfinite(self.stein_alpha) or self.stein_alpha < 0.0:
            raise ValueError("stein_alpha must be non-negative")
        if not math.isfinite(self.input_leak) or not 0.0 <= self.input_leak < 1.0:
            raise ValueError("input_leak must be in [0, 1)")
        if (
            not math.isfinite(self.effective_sample_size)
            or self.effective_sample_size < 0.0
        ):
            raise ValueError("effective_sample_size must be non-negative")
        if not math.isfinite(self.gamma) or not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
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
        if (
            not math.isfinite(self.train_fraction)
            or not 0.0 < self.train_fraction < 1.0
        ):
            raise ValueError("train_fraction must be between zero and one")
        if (
            not math.isfinite(self.validation_fraction)
            or not 0.0 < self.validation_fraction < 1.0
        ):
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
        if (
            not math.isfinite(self.weight_decay)
            or not math.isfinite(self.gradient_clip)
            or self.weight_decay < 0.0
            or self.gradient_clip < 0.0
        ):
            raise ValueError("weight_decay and gradient_clip must be non-negative")
        if not math.isfinite(self.kl_weight) or self.kl_weight < 0.0:
            raise ValueError("kl_weight must be non-negative")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.device not in _DEVICES:
            raise ValueError(f"device must be one of: {', '.join(_DEVICES)}")
        if (
            not math.isfinite(self.fee_bps)
            or not math.isfinite(self.trade_threshold)
            or self.fee_bps < 0.0
            or self.trade_threshold < 0.0
        ):
            raise ValueError("fee_bps and trade_threshold must be non-negative")
        if any(
            not math.isfinite(value) or value < 0.0 for value in self.threshold_sweep
        ):
            raise ValueError("threshold_sweep values must be non-negative")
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
    def resolved_input_features(self) -> int:
        if self.input_features > 0:
            return self.input_features
        return (
            _DEFAULT_INPUT_FEATURES
            + len(self.rv_horizons)
            + len(self.gk_horizons)
            + len(self.semivariance_horizons)
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["threshold_sweep"] = list(self.threshold_sweep)
        value["hidden_sizes"] = list(self.hidden_sizes)
        value["rv_horizons"] = list(self.rv_horizons)
        value["gk_horizons"] = list(self.gk_horizons)
        value["semivariance_horizons"] = list(self.semivariance_horizons)
        value["variance_skip_channels"] = list(self.variance_skip_channels)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RunConfig":
        if not isinstance(value, dict):
            raise ValueError("configuration must be an object")
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError("unknown configuration keys: " + ", ".join(unknown))
        data = dict(value)
        if "threshold_sweep" in data:
            data["threshold_sweep"] = tuple(float(x) for x in data["threshold_sweep"])
        for tuple_key in (
            "hidden_sizes",
            "rv_horizons",
            "gk_horizons",
            "semivariance_horizons",
            "variance_skip_channels",
        ):
            if tuple_key in data:
                data[tuple_key] = tuple(int(x) for x in data[tuple_key])
        return cls(**data)


def override_config(config: RunConfig, **overrides: Any) -> RunConfig:
    """Return a validated copy with explicitly supplied values replaced."""
    value = config.to_dict()
    value.update({key: item for key, item in overrides.items() if item is not None})
    return RunConfig.from_dict(value)
