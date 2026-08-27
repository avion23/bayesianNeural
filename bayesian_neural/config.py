"""Validated configuration for one deterministic Bayesian return model."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


_ACTIVATIONS = ("relu", "silu", "tanh")
_BETA_SCHEDULES = ("linear", "cosine")
_DEVICES = ("auto", "cpu", "cuda", "mps")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Complete, serializable configuration.

    The rewrite deliberately supports one market stream and one target:
    aggregate forward log return over ``horizon`` bars.  There are no hidden
    target modes, compatibility flags, moving priors, or Monte Carlo options.
    """

    window_size: int = 64
    horizon: int = 5
    hidden_sizes: tuple[int, ...] = (128, 64)
    activation: str = "silu"

    prior_std: float = 0.10
    posterior_std_init: float = 0.10
    student_t_df: float = 5.0
    minimum_scale: float = 1e-4

    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    train_stride: int = 1
    evaluation_stride: int = 0
    expected_interval_ns: int = 0
    gap_tolerance: float = 0.01

    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 100
    beta_warmup_epochs: int = 10
    beta_schedule: str = "cosine"
    patience: int = 15
    minimum_epochs: int = 5
    gradient_clip: float = 1.0
    seed: int = 0
    workers: int = 0
    device: str = "auto"

    fee_bps: float = 0.0
    trade_threshold: float = 0.0
    threshold_sweep: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if not self.hidden_sizes or any(width <= 0 for width in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive widths")
        if self.hidden_sizes[-1] < 2:
            raise ValueError("the final hidden width must be at least two")
        if self.activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of: {', '.join(_ACTIVATIONS)}")

        if self.prior_std <= 0.0:
            raise ValueError("prior_std must be positive")
        if self.posterior_std_init <= 1e-6:
            raise ValueError("posterior_std_init must exceed 1e-6")
        if self.student_t_df <= 2.0:
            raise ValueError("student_t_df must be greater than two")
        if self.minimum_scale <= 0.0:
            raise ValueError("minimum_scale must be positive")

        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be between zero and one")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between zero and one")
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train_fraction + validation_fraction must be below one")
        if self.train_stride <= 0:
            raise ValueError("train_stride must be positive")
        if self.evaluation_stride < 0:
            raise ValueError("evaluation_stride must be non-negative")
        if self.expected_interval_ns < 0:
            raise ValueError("expected_interval_ns must be non-negative")
        if not 0.0 <= self.gap_tolerance < 1.0:
            raise ValueError("gap_tolerance must be in [0, 1)")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if not 1 <= self.beta_warmup_epochs <= self.epochs:
            raise ValueError("beta_warmup_epochs must be in [1, epochs]")
        if self.beta_schedule not in _BETA_SCHEDULES:
            raise ValueError(
                f"beta_schedule must be one of: {', '.join(_BETA_SCHEDULES)}"
            )
        if self.patience <= 0:
            raise ValueError("patience must be positive")
        if not 1 <= self.minimum_epochs <= self.epochs:
            raise ValueError("minimum_epochs must be in [1, epochs]")
        if self.gradient_clip < 0.0:
            raise ValueError("gradient_clip must be non-negative")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.workers < 0:
            raise ValueError("workers must be non-negative")
        if self.device not in _DEVICES:
            raise ValueError(f"device must be one of: {', '.join(_DEVICES)}")

        if self.fee_bps < 0.0:
            raise ValueError("fee_bps must be non-negative")
        if self.trade_threshold < 0.0:
            raise ValueError("trade_threshold must be non-negative")
        if any(value < 0.0 for value in self.threshold_sweep):
            raise ValueError("threshold_sweep values must be non-negative")

    @property
    def resolved_evaluation_stride(self) -> int:
        """Non-overlapping target stride used for validation and test."""
        return self.evaluation_stride or self.horizon

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["hidden_sizes"] = list(self.hidden_sizes)
        value["threshold_sweep"] = list(self.threshold_sweep)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RunConfig":
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError("unknown configuration keys: " + ", ".join(unknown))
        data = dict(value)
        if "hidden_sizes" in data:
            data["hidden_sizes"] = tuple(int(width) for width in data["hidden_sizes"])
        if "threshold_sweep" in data:
            data["threshold_sweep"] = tuple(
                float(threshold) for threshold in data["threshold_sweep"]
            )
        return cls(**data)


def override_config(config: RunConfig, **overrides: Any) -> RunConfig:
    """Return a new validated configuration with explicit overrides."""
    value = config.to_dict()
    value.update({key: item for key, item in overrides.items() if item is not None})
    return RunConfig.from_dict(value)
