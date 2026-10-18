"""Validated configuration for the volatility diagonal Gaussian BNN.

The CLI loads the 15-minute volatility config; dataclass defaults retain the
legacy delayed-return setup for research reproduction.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

_DEVICES = ("auto", "cpu", "cuda")
_TARGET_MODES = ("delayed_return", "log_realized_volatility")
# Must equal len(FEATURE_NAMES) in bayesian_neural.data; a test guards the
# equality because importing data.py here would create a circular import.
_DEFAULT_INPUT_FEATURES = 6


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for the one supported training path.

    The network shape is intentionally fixed: ``61 x 6 -> 128 -> 64 -> 2``
    by default.  ``target_mode`` selects the target: ``delayed_return``
    builds the discounted future-close sum from ``gamma`` and ``horizon``,
    while ``log_realized_volatility`` builds the log mean squared future raw
    close return over ``horizon`` bars and ignores ``gamma`` for target
    construction (``gamma`` stays validated either way).  The analytical KL
    weight is warmed up over epochs.
    """

    window_size: int = 61
    horizon: int = 549
    gamma: float = 0.9998
    target_mode: str = "delayed_return"
    # Zero resolves to len(FEATURE_NAMES); nonzero enables extended input
    # windows (e.g. HAR-RV seeded features) without changing the default path.
    input_features: int = 0
    # Two hidden-layer widths. The historical hardcoded architecture is
    # (128, 64); the default is unchanged and bit-identical to it.
    hidden_sizes: tuple[int, int] = (128, 64)
    # Input-channel indices (zero-based, within one bar's feature row) whose
    # bar-0 values feed a deterministic zero-init linear skip into the
    # log-variance output (phase 10).  Empty tuple (default) disables the
    # skip: the path, the state_dict schema, and the config identity are all
    # bit-identical to the historical model.  Typical use: the per-anchor
    # trailing log-RV columns appended by the multi-scale recipes (channels
    # 6..9 for the f10 feature set), giving the variance head a direct read
    # of the volatility scale that does not pass through the hidden stack.
    variance_skip_channels: tuple[int, ...] = ()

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
    min_epochs: int = 5
    learning_rate: float = 3e-3
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    kl_weight: float = 0.01
    kl_warmup_epochs: int = 10

    seed: int = 0
    num_threads: int = 1
    device: str = "cpu"

    fee_bps: float = 0.0
    trade_threshold: float = 0.0
    threshold_sweep: tuple[float, ...] = ()

    # Fraction of the validation split (chronological tail: the LAST
    # ceil(f * N_val) examples) used for the per-epoch best-epoch selection
    # metric inside ``train_model``.  The default 1.0 keeps selection
    # bitwise identical to the historical full-validation Gaussian NLL
    # path; values below 1.0 select on the validation tail only, which
    # sits in a volatility regime closer to the test split (phase 12).
    # Reported final validation metrics always cover the full split
    # regardless of this fraction.
    selection_val_tail_fraction: float = 1.0

    def __post_init__(self) -> None:
        if self.window_size <= 0 or self.horizon <= 0:
            raise ValueError("window_size and horizon must be positive")
        if self.input_features < 0:
            raise ValueError("input_features must be non-negative")
        if (
            len(self.hidden_sizes) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in self.hidden_sizes
            )
        ):
            raise ValueError("hidden_sizes must be two positive integers")
        skip_channels = self.variance_skip_channels
        if any(
            isinstance(value, bool) or not isinstance(value, int) for value in skip_channels
        ):
            raise ValueError("variance_skip_channels must contain integers")
        if len(set(skip_channels)) != len(skip_channels):
            raise ValueError("variance_skip_channels must be unique")
        if any(
            value < 0 or value >= self.resolved_input_features for value in skip_channels
        ):
            raise ValueError(
                "variance_skip_channels entries must index the input features "
                f"(0..{self.resolved_input_features - 1})"
            )
        if self.target_mode not in _TARGET_MODES:
            raise ValueError("target_mode must be one of: " + ", ".join(_TARGET_MODES))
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
        return self.input_features or _DEFAULT_INPUT_FEATURES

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
        if "hidden_sizes" in data:
            data["hidden_sizes"] = tuple(int(x) for x in data["hidden_sizes"])
        if "variance_skip_channels" in data:
            data["variance_skip_channels"] = tuple(
                int(x) for x in data["variance_skip_channels"]
            )
        return cls(**data)


def override_config(config: RunConfig, **overrides: Any) -> RunConfig:
    """Return a validated copy with explicitly supplied values replaced."""
    value = config.to_dict()
    value.update({key: item for key, item in overrides.items() if item is not None})
    return RunConfig.from_dict(value)
