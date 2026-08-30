"""Validated configuration for the delayed-reward diagonal Gaussian BNN."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

_DEVICES = ("auto", "cpu", "cuda")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for the one supported delayed-return training path.

    The network shape is intentionally fixed: ``61 x 6 -> 128 -> 64 -> 2``
    by default.  ``gamma`` and ``horizon`` define the target, while the
    analytical KL weight is warmed up over epochs.
    """

    window_size: int = 61
    horizon: int = 549
    gamma: float = 0.9998

    prior_std: float = 0.05
    rho_init: float = -3.0
    variance_floor: float = 1e-6

    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    # Zero resolves to horizon, so target intervals do not overlap.
    train_stride: int = 0
    evaluation_stride: int = 0
    expected_interval_ns: int = 0
    gap_tolerance: float = 0.01

    batch_size: int = 256
    epochs: int = 100
    patience: int = 20
    min_epochs: int = 1
    learning_rate: float = 3e-3
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    kl_weight: float = 0.01
    kl_warmup_epochs: int = 10

    seed: int = 0
    num_threads: int = 1
    device: str = "auto"

    fee_bps: float = 0.0
    trade_threshold: float = 0.0
    threshold_sweep: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.window_size <= 0 or self.horizon <= 0:
            raise ValueError("window_size and horizon must be positive")
        if not math.isfinite(self.gamma) or not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        for name, value in (
            ("prior_std", self.prior_std),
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
        if self.resolved_train_stride < self.horizon:
            raise ValueError(
                "train_stride must be at least horizon; overlapping targets "
                "are not supported"
            )
        if self.resolved_evaluation_stride < self.horizon:
            raise ValueError(
                "evaluation_stride must be at least horizon; overlapping targets "
                "are not supported"
            )
        for name, value in (
            ("batch_size", self.batch_size),
            ("epochs", self.epochs),
            ("patience", self.patience),
            ("min_epochs", self.min_epochs),
            ("num_threads", self.num_threads),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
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

    @property
    def resolved_train_stride(self) -> int:
        return self.train_stride or self.horizon

    @property
    def resolved_evaluation_stride(self) -> int:
        return self.evaluation_stride or self.horizon

    @property
    def hidden_sizes(self) -> tuple[int, int]:
        return (128, 64)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["threshold_sweep"] = list(self.threshold_sweep)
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
        return cls(**data)


def override_config(config: RunConfig, **overrides: Any) -> RunConfig:
    """Return a validated copy with explicitly supplied values replaced."""
    value = config.to_dict()
    value.update({key: item for key, item in overrides.items() if item is not None})
    return RunConfig.from_dict(value)
