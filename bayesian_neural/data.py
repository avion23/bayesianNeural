"""Causal market-data preparation with non-overlapping return targets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import RunConfig

FEATURE_NAMES = (
    "close_return",
    "open_gap",
    "intrabar_return",
    "log_range",
    "volume_change",
)


@dataclass(frozen=True, slots=True)
class MarketSeries:
    timestamp_ns: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __post_init__(self) -> None:
        values = {
            "timestamp_ns": np.asarray(self.timestamp_ns, dtype=np.int64),
            "open": np.asarray(self.open, dtype=np.float64),
            "high": np.asarray(self.high, dtype=np.float64),
            "low": np.asarray(self.low, dtype=np.float64),
            "close": np.asarray(self.close, dtype=np.float64),
            "volume": np.asarray(self.volume, dtype=np.float64),
        }
        lengths = {len(value) for value in values.values()}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) < 3:
            raise ValueError("market columns must have one equal length >= 3")
        for name, value in values.items():
            if value.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")
            object.__setattr__(self, name, np.ascontiguousarray(value))
        if not np.all(np.diff(self.timestamp_ns) > 0):
            raise ValueError("timestamps must be strictly increasing and unique")
        for name in ("open", "high", "low", "close", "volume"):
            value = getattr(self, name)
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")
        for name in ("open", "high", "low", "close"):
            if np.any(getattr(self, name) <= 0.0):
                raise ValueError(f"{name} must be strictly positive")
        if np.any(self.volume < 0.0):
            raise ValueError("volume must be non-negative")
        if np.any(self.high < np.maximum(self.open, self.close)):
            raise ValueError("high is below open or close")
        if np.any(self.low > np.minimum(self.open, self.close)):
            raise ValueError("low is above open or close")

    @property
    def bars(self) -> int:
        return len(self.close)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MarketSeries":
        key = next(
            (name for name in ("timestamp_ns", "timestamp", "time", "open_time") if name in value),
            None,
        )
        if key is None:
            raise ValueError("market data requires a timestamp column")
        return cls(
            _coerce_timestamp_ns(value[key]),
            value["open"],
            value["high"],
            value["low"],
            value["close"],
            value["volume"],
        )


@dataclass(frozen=True, slots=True)
class ExampleSplit:
    inputs: np.ndarray
    targets: np.ndarray
    start_bar: np.ndarray
    end_bar: np.ndarray
    target_end_bar: np.ndarray
    end_time_ns: np.ndarray
    transition_steps: np.ndarray

    def __post_init__(self) -> None:
        inputs = np.asarray(self.inputs, dtype=np.float32)
        targets = np.asarray(self.targets, dtype=np.float32).reshape(-1)
        start = np.asarray(self.start_bar, dtype=np.int64).reshape(-1)
        end = np.asarray(self.end_bar, dtype=np.int64).reshape(-1)
        target_end = np.asarray(self.target_end_bar, dtype=np.int64).reshape(-1)
        end_time = np.asarray(self.end_time_ns, dtype=np.int64).reshape(-1)
        transition = np.asarray(self.transition_steps, dtype=np.float64).reshape(-1)
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape [examples, window, features]")
        count = len(targets)
        if any(
            len(value) != count
            for value in (inputs, start, end, target_end, end_time, transition)
        ):
            raise ValueError("example arrays must have equal length")
        if count > 1 and not np.all(np.diff(end_time) > 0):
            raise ValueError("example end timestamps must be strictly increasing")
        if not np.isfinite(transition).all() or np.any(transition <= 0.0):
            raise ValueError("transition_steps must be finite and positive")
        for name, value in (
            ("inputs", inputs),
            ("targets", targets),
            ("start_bar", start),
            ("end_bar", end),
            ("target_end_bar", target_end),
            ("end_time_ns", end_time),
            ("transition_steps", transition),
        ):
            object.__setattr__(self, name, np.ascontiguousarray(value))

    def __len__(self) -> int:
        return len(self.targets)

    def take_stride(self, stride: int) -> "ExampleSplit":
        if stride <= 0:
            raise ValueError("stride must be positive")
        selection = slice(None, None, stride)
        return ExampleSplit(
            self.inputs[selection],
            self.targets[selection],
            self.start_bar[selection],
            self.end_bar[selection],
            self.target_end_bar[selection],
            self.end_time_ns[selection],
            self.transition_steps[selection],
        )

    def with_transition_steps(
        self,
        *,
        previous_end_time_ns: int | None,
        horizon_ns: int,
    ) -> "ExampleSplit":
        """Attach elapsed real-time horizon units for the dynamic state.

        Using bar indices underestimates state evolution across missing source
        bars.  Wall-clock timestamps preserve the intended process variance
        even when a gap lies between two otherwise valid examples.
        """
        if horizon_ns <= 0 or len(self) == 0:
            raise ValueError("horizon_ns and split length must be positive")
        previous = np.empty(len(self), dtype=np.float64)
        previous[0] = (
            self.end_time_ns[0] - horizon_ns
            if previous_end_time_ns is None
            else previous_end_time_ns
        )
        previous[1:] = self.end_time_ns[:-1]
        transition = (
            self.end_time_ns.astype(np.float64) - previous
        ) / float(horizon_ns)
        if np.any(transition < 1.0 - 1e-12):
            raise ValueError("dynamic observations overlap in time")
        return ExampleSplit(
            self.inputs,
            self.targets,
            self.start_bar,
            self.end_bar,
            self.target_end_bar,
            self.end_time_ns,
            transition,
        )


@dataclass(frozen=True, slots=True)
class Normalizer:
    feature_center: np.ndarray
    feature_scale: np.ndarray
    target_scale: float

    def __post_init__(self) -> None:
        center = np.asarray(self.feature_center, dtype=np.float32)
        scale = np.asarray(self.feature_scale, dtype=np.float32)
        if center.ndim != 1 or scale.shape != center.shape:
            raise ValueError("feature normalization arrays must have equal 1D shapes")
        if not np.isfinite(center).all() or not np.isfinite(scale).all():
            raise ValueError("feature normalization contains non-finite values")
        if np.any(scale <= 0.0):
            raise ValueError("feature scales must be positive")
        if not np.isfinite(self.target_scale) or self.target_scale <= 0.0:
            raise ValueError("target_scale must be positive and finite")
        object.__setattr__(self, "feature_center", np.ascontiguousarray(center))
        object.__setattr__(self, "feature_scale", np.ascontiguousarray(scale))
        object.__setattr__(self, "target_scale", float(self.target_scale))

    @classmethod
    def fit(cls, inputs: np.ndarray, targets: np.ndarray) -> "Normalizer":
        if len(inputs) == 0:
            raise ValueError("cannot fit normalization on empty inputs")
        flattened = np.asarray(inputs, dtype=np.float64).reshape(-1, inputs.shape[-1])
        center = np.median(flattened, axis=0)
        iqr = np.percentile(flattened, 75.0, axis=0) - np.percentile(
            flattened, 25.0, axis=0
        )
        standard = np.std(flattened, axis=0)
        scale = np.maximum(np.where(iqr > 1e-8, iqr, standard), 1e-6)

        target = np.asarray(targets, dtype=np.float64)
        target_iqr = float(np.percentile(target, 75.0) - np.percentile(target, 25.0))
        robust_sigma = target_iqr / 1.3489795003921634
        zero_centered_sigma = float(np.median(np.abs(target))) / 0.6744897501960817
        standard_sigma = float(np.std(target))
        target_scale = max(robust_sigma, zero_centered_sigma, standard_sigma, 1e-8)
        return cls(center, scale, target_scale)

    def normalize_inputs(self, inputs: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(inputs, dtype=np.float32) - self.feature_center)
            / self.feature_scale
        ).astype(np.float32, copy=False)

    def normalize_targets(self, targets: np.ndarray) -> np.ndarray:
        return (
            np.asarray(targets, dtype=np.float32) / self.target_scale
        ).astype(np.float32, copy=False)

    def denormalize_targets(self, targets: np.ndarray) -> np.ndarray:
        return np.asarray(targets) * self.target_scale

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_center": self.feature_center.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "target_scale": self.target_scale,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Normalizer":
        if set(value) != {"feature_center", "feature_scale", "target_scale"}:
            raise ValueError("invalid normalizer keys")
        return cls(
            np.asarray(value["feature_center"], dtype=np.float32),
            np.asarray(value["feature_scale"], dtype=np.float32),
            float(value["target_scale"]),
        )


@dataclass(frozen=True, slots=True)
class PreparedData:
    train: ExampleSplit
    validation: ExampleSplit
    test: ExampleSplit
    normalizer: Normalizer
    expected_interval_ns: int


def _coerce_timestamp_ns(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.datetime64):
        return array.astype("datetime64[ns]").astype(np.int64)
    if np.issubdtype(array.dtype, np.integer):
        integer = array.astype(np.int64)
        magnitude = float(np.median(np.abs(integer)))
        multiplier = (
            1_000_000_000
            if magnitude < 1e11
            else 1_000_000
            if magnitude < 1e14
            else 1_000
            if magnitude < 1e17
            else 1
        )
        return integer * multiplier
    try:
        return array.astype("datetime64[ns]").astype(np.int64)
    except (TypeError, ValueError) as error:
        raise ValueError("timestamps must be datetime-like or integer epochs") from error


def read_parquet(
    path: str | Path,
    *,
    exchange: str | None = None,
    symbol: str | None = None,
) -> MarketSeries:
    try:
        import polars as pl
    except ImportError as error:
        raise RuntimeError("Parquet input requires 'polars'") from error

    frame = pl.read_parquet(path)
    if exchange is not None:
        if "exchange" not in frame.columns:
            raise ValueError("exchange filter requested but column is absent")
        frame = frame.filter(pl.col("exchange") == exchange)
    if symbol is not None:
        if "symbol" not in frame.columns:
            raise ValueError("symbol filter requested but column is absent")
        frame = frame.filter(pl.col("symbol") == symbol)
    if frame.height == 0:
        raise ValueError("market filter produced no rows")
    for identity in ("exchange", "symbol", "timeframe"):
        if identity in frame.columns and frame[identity].n_unique() != 1:
            raise ValueError(f"Parquet contains multiple {identity} values")
    timestamp = next(
        (name for name in ("timestamp", "time", "open_time") if name in frame.columns),
        None,
    )
    if timestamp is None:
        raise ValueError("Parquet requires timestamp, time, or open_time")
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError("missing OHLCV columns: " + ", ".join(missing))
    frame = frame.sort(timestamp)
    return MarketSeries.from_mapping(
        {
            "timestamp": frame[timestamp].to_numpy(),
            **{name: frame[name].to_numpy() for name in required},
        }
    )


def infer_interval_ns(timestamp_ns: np.ndarray) -> int:
    differences = np.diff(np.asarray(timestamp_ns, dtype=np.int64))
    if len(differences) == 0 or np.any(differences <= 0):
        raise ValueError("cannot infer interval from invalid timestamps")
    interval = int(np.median(differences))
    if interval <= 0:
        raise ValueError("inferred interval is not positive")
    return interval


def compute_features(market: MarketSeries) -> np.ndarray:
    previous_close = market.close[:-1]
    current_open = market.open[1:]
    current_high = market.high[1:]
    current_low = market.low[1:]
    current_close = market.close[1:]
    features = np.column_stack(
        (
            np.log(current_close / previous_close),
            np.log(current_open / previous_close),
            np.log(current_close / current_open),
            np.log(current_high / current_low),
            np.diff(np.log1p(market.volume)),
        )
    )
    if not np.isfinite(features).all():
        raise ValueError("feature construction produced non-finite values")
    return features.astype(np.float32)


def build_examples(market: MarketSeries, config: RunConfig) -> tuple[ExampleSplit, int]:
    if market.bars <= config.window_size + config.horizon:
        raise ValueError("not enough bars for one complete example")
    interval = config.expected_interval_ns or infer_interval_ns(market.timestamp_ns)
    differences = np.diff(market.timestamp_ns)
    contiguous = (
        np.abs(differences - interval) / float(interval) <= config.gap_tolerance
    )
    bad_prefix = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(~contiguous, dtype=np.int64))
    )

    features = compute_features(market)
    all_windows = np.lib.stride_tricks.sliding_window_view(
        features, config.window_size, axis=0
    ).transpose(0, 2, 1)
    count = market.bars - config.window_size - config.horizon
    windows = all_windows[:count]
    end_bar = np.arange(
        config.window_size, market.bars - config.horizon, dtype=np.int64
    )
    start_bar = end_bar - config.window_size + 1
    target_end_bar = end_bar + config.horizon
    target = np.log(
        market.close[target_end_bar] / market.close[end_bar]
    ).astype(np.float32)
    valid = (bad_prefix[target_end_bar] - bad_prefix[start_bar - 1]) == 0
    examples = ExampleSplit(
        windows[valid],
        target[valid],
        start_bar[valid],
        end_bar[valid],
        target_end_bar[valid],
        market.timestamp_ns[end_bar[valid]],
        np.ones(int(np.sum(valid)), dtype=np.float64),
    )
    if len(examples) == 0:
        raise ValueError("no gap-free examples remain")
    return examples, interval


def split_examples(
    examples: ExampleSplit,
    bars: int,
    config: RunConfig,
    expected_interval_ns: int,
) -> tuple[ExampleSplit, ExampleSplit, ExampleSplit]:
    train_boundary = int(bars * config.train_fraction)
    validation_boundary = int(
        bars * (config.train_fraction + config.validation_fraction)
    )
    if not 0 < train_boundary < validation_boundary < bars:
        raise ValueError("split boundaries are invalid")
    train_mask = examples.target_end_bar < train_boundary
    validation_mask = (
        (examples.start_bar >= train_boundary)
        & (examples.target_end_bar < validation_boundary)
    )
    test_mask = examples.start_bar >= validation_boundary

    def select(mask: np.ndarray) -> ExampleSplit:
        return ExampleSplit(
            examples.inputs[mask],
            examples.targets[mask],
            examples.start_bar[mask],
            examples.end_bar[mask],
            examples.target_end_bar[mask],
            examples.end_time_ns[mask],
            np.ones(int(np.sum(mask)), dtype=np.float64),
        )

    train = select(train_mask).take_stride(config.resolved_train_stride)
    validation = select(validation_mask).take_stride(
        config.resolved_evaluation_stride
    )
    test = select(test_mask).take_stride(config.resolved_evaluation_stride)
    for name, split in (("training", train), ("validation", validation), ("test", test)):
        if len(split) == 0:
            raise ValueError(f"{name} split has no examples")

    horizon_ns = expected_interval_ns * config.horizon
    train = train.with_transition_steps(
        previous_end_time_ns=None,
        horizon_ns=horizon_ns,
    )
    validation = validation.with_transition_steps(
        previous_end_time_ns=int(train.end_time_ns[-1]),
        horizon_ns=horizon_ns,
    )
    test = test.with_transition_steps(
        previous_end_time_ns=int(validation.end_time_ns[-1]),
        horizon_ns=horizon_ns,
    )

    for split in (train, validation, test):
        if len(split) > 1 and np.any(split.end_bar[1:] < split.target_end_bar[:-1]):
            raise ValueError("target intervals overlap after striding")
    return train, validation, test


def prepare_data(market: MarketSeries, config: RunConfig) -> PreparedData:
    examples, interval = build_examples(market, config)
    train, validation, test = split_examples(
        examples,
        market.bars,
        config,
        interval,
    )
    normalizer = Normalizer.fit(train.inputs, train.targets)
    return PreparedData(train, validation, test, normalizer, interval)


def latest_window(
    market: MarketSeries,
    config: RunConfig,
    expected_interval_ns: int,
) -> np.ndarray:
    if market.bars < config.window_size + 1:
        raise ValueError("not enough bars for one inference window")
    differences = np.diff(market.timestamp_ns[-(config.window_size + 1) :])
    invalid = (
        np.abs(differences - expected_interval_ns) / float(expected_interval_ns)
        > config.gap_tolerance
    )
    if np.any(invalid):
        raise ValueError("latest inference window crosses a timestamp gap")
    return compute_features(market)[-config.window_size :]
