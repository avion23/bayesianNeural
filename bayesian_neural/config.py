"""Validated configuration for the exact sampling-free Bayesian pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

_ACTIVATIONS = ("relu", "silu", "tanh")
_DEVICES = ("auto", "cpu", "cuda")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Complete configuration for one causal forward-return model.

    The temporal encoder and relative-noise map are deterministic. The final
    time-varying linear state and global observation variance form a conjugate
    Normal-Inverse-Gamma dynamic model. Bayesian integration and the
    prequential objective are analytical; no posterior samples are drawn.
    """

    window_size: int = 64
    horizon: int = 5
    encoder_channels: int = 32
    encoder_blocks: int = 6
    kernel_size: int = 3
    activation: str = "silu"

    # Fixed isotropic prior: learning both feature scale and prior scale creates
    # an unidentifiable h -> c h, alpha -> c^2 alpha direction.
    prior_precision: float = 100.0
    variance_shape_prior: float = 2.5
    variance_scale_prior: float = 1.5

    process_std_init: float = 0.02
    minimum_process_std: float = 1e-5
    maximum_process_std: float = 0.50

    # Exact beta-gamma precision evolution.  Keeping the upper bound below one
    # prevents predictive Student-t degrees of freedom from diverging and lets
    # the model adapt its global volatility after shocks without sampling.
    variance_discount_init: float = 0.98
    minimum_variance_discount: float = 0.75
    maximum_variance_discount: float = 0.995

    relative_noise_log_range: float = 2.0
    covariance_jitter: float = 1e-10

    rich_enabled: bool = True
    rich_anchors: int = 512
    rich_anchor_pool_multiplier: int = 8
    rich_ridge: float = 1e-4
    rich_strength: float = 1.0
    rich_jitter: float = 1e-10
    rich_max_condition_number: float = 1e6

    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    # Zero means horizon. Target intervals must not overlap.
    train_stride: int = 0
    evaluation_stride: int = 0
    expected_interval_ns: int = 0
    gap_tolerance: float = 0.01

    evidence_batch_size: int = 4096
    filter_chunk_size: int = 512
    static_epochs: int = 10
    dynamic_epochs: int = 40
    minimum_dynamic_epochs: int = 5
    patience: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_clip: float = 1.0

    # Deterministic empirical-Bayes coordinate tuning of process scale and
    # variance discount after fitting the Rich-BLL transform. Training only.
    process_search_iterations: int = 24
    process_search_tolerance: float = 1e-4

    noise_log_regularization: float = 1e-4
    process_log_regularization: float = 1e-5
    variance_discount_log_regularization: float = 1e-5
    feature_energy_regularization: float = 1e-6

    seed: int = 0
    num_threads: int = 1
    device: str = "auto"

    fee_bps: float = 0.0
    trade_threshold: float = 0.0
    threshold_sweep: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.window_size <= 0 or self.horizon <= 0:
            raise ValueError("window_size and horizon must be positive")
        if self.encoder_channels < 2 or self.encoder_blocks <= 0:
            raise ValueError("encoder_channels >= 2 and encoder_blocks > 0 required")
        if self.kernel_size < 2:
            raise ValueError("kernel_size must be at least two")
        if self.activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of: {', '.join(_ACTIVATIONS)}")
        if self.receptive_field < self.window_size:
            raise ValueError(
                "the causal encoder receptive field must cover window_size; "
                "increase encoder_blocks or kernel_size"
            )

        positive = {
            "prior_precision": self.prior_precision,
            "variance_scale_prior": self.variance_scale_prior,
            "process_std_init": self.process_std_init,
            "minimum_process_std": self.minimum_process_std,
            "maximum_process_std": self.maximum_process_std,
            "relative_noise_log_range": self.relative_noise_log_range,
            "covariance_jitter": self.covariance_jitter,
            "rich_ridge": self.rich_ridge,
            "rich_jitter": self.rich_jitter,
            "rich_max_condition_number": self.rich_max_condition_number,
            "learning_rate": self.learning_rate,
            "process_search_tolerance": self.process_search_tolerance,
        }
        for name, value in positive.items():
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.variance_shape_prior <= 1.0:
            raise ValueError("variance_shape_prior must be greater than one")
        if not (
            self.minimum_process_std
            < self.process_std_init
            < self.maximum_process_std
        ):
            raise ValueError(
                "minimum_process_std < process_std_init < maximum_process_std required"
            )
        if not (
            2.0 / 3.0
            < self.minimum_variance_discount
            < self.variance_discount_init
            < self.maximum_variance_discount
            < 1.0
        ):
            raise ValueError(
                "variance discounts must satisfy 2/3 < minimum < init < "
                "maximum < 1"
            )
        if self.minimum_variance_discount * self.variance_shape_prior <= 1.0:
            raise ValueError(
                "minimum_variance_discount * variance_shape_prior must exceed "
                "one for finite predictive variance"
            )
        if self.rich_anchors <= 0 or self.rich_anchor_pool_multiplier <= 0:
            raise ValueError("Rich-BLL anchor counts must be positive")
        if (
            self.rich_enabled
            and self.rich_strength > 0.0
            and self.rich_anchors < self.posterior_dimension
        ):
            raise ValueError(
                "rich_anchors must be at least the Bayesian-head dimension"
            )
        if self.rich_strength < 0.0:
            raise ValueError("rich_strength must be non-negative")

        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be between zero and one")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between zero and one")
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train_fraction + validation_fraction must be below one")
        if self.expected_interval_ns < 0:
            raise ValueError("expected_interval_ns must be non-negative")
        if not 0.0 <= self.gap_tolerance < 1.0:
            raise ValueError("gap_tolerance must be in [0, 1)")
        if self.train_stride < 0 or self.evaluation_stride < 0:
            raise ValueError("strides must be non-negative")
        if self.resolved_train_stride < self.horizon:
            raise ValueError(
                "train_stride must be at least horizon; overlapping targets "
                "invalidate the independent conjugate likelihood"
            )
        if self.resolved_evaluation_stride < self.horizon:
            raise ValueError("evaluation_stride must be at least horizon")

        integer_positive = {
            "evidence_batch_size": self.evidence_batch_size,
            "filter_chunk_size": self.filter_chunk_size,
            "static_epochs": self.static_epochs,
            "dynamic_epochs": self.dynamic_epochs,
            "minimum_dynamic_epochs": self.minimum_dynamic_epochs,
            "patience": self.patience,
            "process_search_iterations": self.process_search_iterations,
        }
        for name, value in integer_positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.minimum_dynamic_epochs > self.dynamic_epochs:
            raise ValueError("minimum_dynamic_epochs cannot exceed dynamic_epochs")
        if self.weight_decay < 0.0 or self.gradient_clip < 0.0:
            raise ValueError("weight_decay and gradient_clip must be non-negative")
        for name in (
            "noise_log_regularization",
            "process_log_regularization",
            "variance_discount_log_regularization",
            "feature_energy_regularization",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.num_threads <= 0:
            raise ValueError("num_threads must be positive")
        if self.device not in _DEVICES:
            raise ValueError(f"device must be one of: {', '.join(_DEVICES)}")
        if self.fee_bps < 0.0 or self.trade_threshold < 0.0:
            raise ValueError("fee_bps and trade_threshold must be non-negative")
        if any(value < 0.0 for value in self.threshold_sweep):
            raise ValueError("threshold_sweep values must be non-negative")

    @property
    def receptive_field(self) -> int:
        return 1 + (self.kernel_size - 1) * (2**self.encoder_blocks - 1)

    @property
    def posterior_dimension(self) -> int:
        return 3 * self.encoder_channels + 3

    @property
    def resolved_train_stride(self) -> int:
        return self.train_stride or self.horizon

    @property
    def resolved_evaluation_stride(self) -> int:
        return self.evaluation_stride or self.horizon

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["threshold_sweep"] = list(self.threshold_sweep)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RunConfig":
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError("unknown configuration keys: " + ", ".join(unknown))
        data = dict(value)
        if "threshold_sweep" in data:
            data["threshold_sweep"] = tuple(float(x) for x in data["threshold_sweep"])
        return cls(**data)


def override_config(config: RunConfig, **overrides: Any) -> RunConfig:
    value = config.to_dict()
    value.update({key: item for key, item in overrides.items() if item is not None})
    return RunConfig.from_dict(value)
