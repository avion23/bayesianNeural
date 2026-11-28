"""Causal market validation, multi-scale feature builders, and purged splits."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import RunConfig

FEATURE_NAMES = (
    "open_log_return",
    "high_log_return",
    "low_log_return",
    "close_log_return",
    "volume_log_return",
    "lag1_close_log_return",
)
_VOLUME_FLOOR = 1e-12
_NORMAL_IQR_FACTOR = 1.3489795003921634
_GK_CLOSE_OPEN_COEFF = 2.0 * math.log(2.0) - 1.0
RV_VARIANCE_FLOOR = 1e-24


@dataclass(frozen=True, slots=True)
class MarketSeries:
    """One validated, chronologically ordered market stream."""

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
            if not np.isfinite(getattr(self, name)).all():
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
        timestamp_name = next(
            (
                name
                for name in ("timestamp_ns", "timestamp", "time", "open_time")
                if name in value
            ),
            None,
        )
        if timestamp_name is None:
            raise ValueError("market data requires a timestamp column")
        required = ("open", "high", "low", "close", "volume")
        missing = [name for name in required if name not in value]
        if missing:
            raise ValueError("missing OHLCV columns: " + ", ".join(missing))
        return cls(
            _coerce_timestamp_ns(value[timestamp_name]),
            *(value[name] for name in required),
        )


@dataclass(frozen=True, slots=True)
class ExampleSplit:
    """Materialized examples for one chronological partition."""

    inputs: np.ndarray
    targets: np.ndarray
    start_bar: np.ndarray
    end_bar: np.ndarray
    target_end_bar: np.ndarray
    end_time_ns: np.ndarray

    def __post_init__(self) -> None:
        inputs = np.asarray(self.inputs, dtype=np.float32)
        targets = np.asarray(self.targets, dtype=np.float32).reshape(-1)
        start = np.asarray(self.start_bar, dtype=np.int64).reshape(-1)
        end = np.asarray(self.end_bar, dtype=np.int64).reshape(-1)
        target_end = np.asarray(self.target_end_bar, dtype=np.int64).reshape(-1)
        end_time = np.asarray(self.end_time_ns, dtype=np.int64).reshape(-1)
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape [examples, window, features]")
        count = len(targets)
        if any(
            len(value) != count for value in (inputs, start, end, target_end, end_time)
        ):
            raise ValueError("example arrays must have equal length")
        if count == 0:
            raise ValueError("example splits must not be empty")
        if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
            raise ValueError("example inputs and targets must be finite")
        if np.any(start > end) or np.any(end >= target_end):
            raise ValueError("example bar intervals are invalid")
        if count > 1 and not np.all(np.diff(end_time) > 0):
            raise ValueError("example end timestamps must be strictly increasing")
        for name, value in (
            ("inputs", inputs),
            ("targets", targets),
            ("start_bar", start),
            ("end_bar", end),
            ("target_end_bar", target_end),
            ("end_time_ns", end_time),
        ):
            object.__setattr__(self, name, np.ascontiguousarray(value))

    def __len__(self) -> int:
        return len(self.targets)


@dataclass(frozen=True, slots=True)
class Normalizer:
    """Train-only robust feature scaling and target center/scale."""

    feature_center: np.ndarray
    feature_scale: np.ndarray
    target_scale: float
    target_center: float = 0.0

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
        if not np.isfinite(self.target_center):
            raise ValueError("target_center must be finite")
        object.__setattr__(self, "feature_center", np.ascontiguousarray(center))
        object.__setattr__(self, "feature_scale", np.ascontiguousarray(scale))
        object.__setattr__(self, "target_scale", float(self.target_scale))
        object.__setattr__(self, "target_center", float(self.target_center))

    @classmethod
    def fit(
        cls,
        inputs: np.ndarray,
        targets: np.ndarray,
        *,
        center_targets: bool | None = None,
    ) -> "Normalizer":
        if len(inputs) == 0 or len(targets) == 0:
            raise ValueError("cannot fit normalization on empty data")
        arr = np.asarray(inputs, dtype=np.float32)
        num_features = arr.shape[-1]
        centers = np.empty(num_features, dtype=np.float64)
        scales = np.empty(num_features, dtype=np.float64)
        for col_idx in range(num_features):
            col_slice = arr[..., col_idx]
            # Static anchor-level features broadcast across window_size have
            # identical empirical CDFs on bar 0, saving 61x sort memory & time.
            if (
                col_slice.ndim == 2
                and col_slice.shape[1] > 1
                and np.array_equal(col_slice[:, 0], col_slice[:, -1])
                and np.array_equal(col_slice[:, 0], col_slice[:, col_slice.shape[1] // 2])
            ):
                sample_1d = col_slice[:, 0]
            else:
                sample_1d = col_slice.reshape(-1)
            q25, med, q75 = np.quantile(sample_1d, (0.25, 0.50, 0.75))
            std_val = float(np.std(sample_1d, dtype=np.float64))
            iqr_val = float(q75 - q25)
            centers[col_idx] = float(med)
            scales[col_idx] = max(iqr_val / _NORMAL_IQR_FACTOR, std_val, 1e-6)

        target = np.asarray(targets, dtype=np.float64).reshape(-1)
        if center_targets is None:
            center_targets = bool(np.all(target < 0.0) or np.all(target > 0.0))
        target_center = float(np.mean(target)) if center_targets else 0.0
        centered_target = target - target_center
        tq25, tq75 = np.quantile(centered_target, (0.25, 0.75))
        target_iqr = float(tq75 - tq25)
        target_sigma = float(np.std(centered_target))
        target_scale = max(target_iqr / _NORMAL_IQR_FACTOR, target_sigma, 1e-8)
        return cls(centers, scales, target_scale, target_center)

    def normalize_inputs(self, inputs: np.ndarray) -> np.ndarray:
        arr = np.asarray(inputs, dtype=np.float32)
        out = np.empty_like(arr, dtype=np.float32)
        np.subtract(arr, self.feature_center, out=out)
        np.divide(out, self.feature_scale, out=out)
        return out

    def normalize_targets(self, targets: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(targets, dtype=np.float32) - np.float32(self.target_center))
            / np.float32(self.target_scale)
        ).astype(np.float32, copy=False)

    def denormalize_targets(self, targets: np.ndarray) -> np.ndarray:
        return np.asarray(targets) * self.target_scale + self.target_center

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_center": self.feature_center.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "target_scale": self.target_scale,
            "target_center": self.target_center,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Normalizer":
        if not isinstance(value, Mapping):
            raise ValueError("invalid normalizer object")
        required = {"feature_center", "feature_scale", "target_scale"}
        allowed = required | {"target_center"}
        if not required.issubset(value) or not set(value).issubset(allowed):
            raise ValueError("invalid normalizer keys")
        return cls(
            np.asarray(value["feature_center"], dtype=np.float32),
            np.asarray(value["feature_scale"], dtype=np.float32),
            float(value["target_scale"]),
            float(value.get("target_center", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class PreparedData:
    train: ExampleSplit
    validation: ExampleSplit
    test: ExampleSplit
    normalizer: Normalizer
    expected_interval_ns: int
    gap_dropped_examples: Mapping[str, int] = field(
        default_factory=lambda: {"train": 0, "validation": 0, "test": 0}
    )

    def __post_init__(self) -> None:
        if self.expected_interval_ns <= 0:
            raise ValueError("expected_interval_ns must be positive")
        if self.normalizer.feature_center.shape != (self.train.inputs.shape[-1],):
            raise ValueError("normalizer does not match the input feature width")
        if not isinstance(self.gap_dropped_examples, Mapping):
            raise ValueError("gap_dropped_examples must map split names to counts")
        counts = {
            name: int(self.gap_dropped_examples.get(name, 0))
            for name in ("train", "validation", "test")
        }
        if any(value < 0 for value in counts.values()):
            raise ValueError("gap_dropped_examples counts must be non-negative")
        object.__setattr__(self, "gap_dropped_examples", counts)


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
        raise ValueError(
            "timestamps must be datetime-like or integer epochs"
        ) from error


def read_parquet(
    path: str | Path,
    *,
    exchange: str | None = None,
    symbol: str | None = None,
) -> MarketSeries:
    """Read one filtered OHLCV stream from Parquet."""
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
        (
            name
            for name in ("timestamp_ns", "timestamp", "time", "open_time")
            if name in frame.columns
        ),
        None,
    )
    if timestamp is None:
        raise ValueError("Parquet requires timestamp, time, or open_time")
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError("missing OHLCV columns: " + ", ".join(missing))
    if not frame[timestamp].is_sorted():
        frame = frame.sort(timestamp)
    return MarketSeries.from_mapping(
        {
            timestamp: frame[timestamp].to_numpy(),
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
    """Compute the six causal OHLCV-return features."""
    ohlc = np.column_stack((market.open, market.high, market.low, market.close))
    log_values = np.column_stack((ohlc, np.maximum(market.volume, _VOLUME_FLOOR)))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        returns = np.diff(np.log(log_values), axis=0).astype(np.float32)
    close_return = returns[:, 3]
    lag1 = np.zeros_like(close_return)
    lag1[1:] = close_return[:-1]
    features = np.column_stack((returns, lag1))
    if not np.isfinite(features).all():
        raise ValueError("feature construction produced non-finite values")
    return np.ascontiguousarray(features.astype(np.float32, copy=False))


def _multiscale_volatility_columns(
    market: MarketSeries,
    *,
    rv_horizons: Sequence[int],
    gk_horizons: Sequence[int],
    semivariance_horizons: Sequence[int],
    anchors: np.ndarray,
    interval_ns: int,
) -> np.ndarray:
    """Causal gap-rate-normalized close RV, Garman-Klass range RV, and downside semivariance."""
    rows = np.asarray(anchors, dtype=np.int64).reshape(-1)
    dt_bars = np.maximum(
        np.diff(market.timestamp_ns) / float(max(interval_ns, 1)), 1.0
    )
    with np.errstate(divide="raise", invalid="raise"):
        returns = np.diff(np.log(market.close))
    sq_rate = (returns * returns) / dt_bars
    columns: list[np.ndarray] = []

    if rv_horizons:
        prefix_rv = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(sq_rate)))
        for horizon in rv_horizons:
            start = np.maximum(rows - int(horizon), 0)
            counts = np.maximum(rows - start, 1)
            mean_var = (prefix_rv[rows] - prefix_rv[start]) / counts
            columns.append(np.log(np.maximum(mean_var, RV_VARIANCE_FLOOR)))

    if gk_horizons:
        with np.errstate(divide="raise", invalid="raise"):
            log_hl = np.log(market.high[1:] / market.low[1:])
            log_co = np.log(market.close[1:] / market.open[1:])
            log_oc = np.log(market.open[1:] / market.close[:-1])
        gk_var = (
            np.maximum(
                log_oc * log_oc
                + 0.5 * log_hl * log_hl
                - _GK_CLOSE_OPEN_COEFF * log_co * log_co,
                RV_VARIANCE_FLOOR,
            )
            / dt_bars
        )
        prefix_gk = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(gk_var)))
        for horizon in gk_horizons:
            start = np.maximum(rows - int(horizon), 0)
            counts = np.maximum(rows - start, 1)
            mean_gk = (prefix_gk[rows] - prefix_gk[start]) / counts
            columns.append(np.log(np.maximum(mean_gk, RV_VARIANCE_FLOOR)))

    if semivariance_horizons:
        neg_sq_rate = np.where(returns < 0.0, sq_rate, 0.0)
        prefix_neg = np.concatenate(
            (np.zeros(1, dtype=np.float64), np.cumsum(neg_sq_rate))
        )
        for horizon in semivariance_horizons:
            start = np.maximum(rows - int(horizon), 0)
            counts = np.maximum(rows - start, 1)
            mean_neg = (prefix_neg[rows] - prefix_neg[start]) / counts
            columns.append(np.log(np.maximum(mean_neg, RV_VARIANCE_FLOOR)))

    return np.column_stack(columns).astype(np.float32, copy=False)


def feature_names_for_config(config: RunConfig) -> list[str]:
    """Canonical feature-name vector matching ``config.resolved_input_features``."""
    names = list(FEATURE_NAMES)
    if config.rv_horizons or config.gk_horizons or config.semivariance_horizons:
        names.extend(f"log_rv_{horizon}" for horizon in config.rv_horizons)
        names.extend(f"log_gk_{horizon}" for horizon in config.gk_horizons)
        names.extend(f"log_semivar_{horizon}" for horizon in config.semivariance_horizons)
    elif config.resolved_input_features > len(names):
        names.extend(
            f"extra_feature_{idx}"
            for idx in range(len(names), config.resolved_input_features)
        )
    return names


def _discounted_targets_at(
    close: np.ndarray,
    anchors: np.ndarray,
    *,
    horizon: int,
    gamma: float,
) -> np.ndarray:
    """Evaluate discounted close log-return sums only at requested anchor indices."""
    with np.errstate(divide="raise", invalid="raise"):
        returns = np.diff(np.log(np.asarray(close, dtype=np.float64).reshape(-1)))
    if gamma == 1.0:
        prefix = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(returns)))
        return np.asarray(prefix[anchors + horizon] - prefix[anchors], dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(returns, horizon)[anchors]
    weights = np.power(float(gamma), np.arange(horizon, dtype=np.float64))
    return np.asarray(windows @ weights, dtype=np.float32)


def discounted_close_targets(
    close: np.ndarray,
    *,
    horizon: int,
    gamma: float,
) -> np.ndarray:
    """Return every discounted sum of future raw close log returns."""
    if horizon <= 0 or not 0.0 < gamma <= 1.0:
        raise ValueError("horizon must be positive and gamma must be in (0, 1]")
    prices = np.asarray(close, dtype=np.float64).reshape(-1)
    if len(prices) <= horizon or np.any(prices <= 0.0) or not np.isfinite(prices).all():
        raise ValueError("close prices must be finite, positive, and span the horizon")
    with np.errstate(divide="raise", invalid="raise"):
        returns = np.diff(np.log(prices))
    if gamma == 1.0:
        prefix = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(returns)))
        return np.asarray(prefix[horizon:] - prefix[:-horizon], dtype=np.float32)
    weights = np.power(float(gamma), np.arange(horizon, dtype=np.float64))
    if horizon >= 64 and len(returns) >= 4 * horizon:
        from scipy.signal import oaconvolve

        conv = oaconvolve(returns, weights[::-1], mode="valid")
        return np.asarray(conv, dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(returns, horizon)
    return np.asarray(windows @ weights, dtype=np.float32)


def realized_vol_targets(close: np.ndarray, *, horizon: int) -> np.ndarray:
    """Return log realized variance over the next ``horizon`` close returns in O(N)."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    prices = np.asarray(close, dtype=np.float64).reshape(-1)
    if len(prices) <= horizon or np.any(prices <= 0.0) or not np.isfinite(prices).all():
        raise ValueError("close prices must be finite, positive, and span the horizon")
    with np.errstate(divide="raise", invalid="raise"):
        returns = np.diff(np.log(prices))
    prefix = np.concatenate(
        (np.zeros(1, dtype=np.float64), np.cumsum(returns * returns))
    )
    window_sums = prefix[horizon:] - prefix[:-horizon]
    mean_variance = np.maximum(window_sums / float(horizon), RV_VARIANCE_FLOOR)
    return np.asarray(np.log(mean_variance), dtype=np.float32)


def prepare_data(market: MarketSeries, config: RunConfig) -> PreparedData:
    """Build causal windows, mode-selected targets, purged splits, and scaling."""
    if market.bars <= config.window_size + config.horizon:
        raise ValueError("not enough bars for one complete example")
    interval = config.expected_interval_ns or infer_interval_ns(market.timestamp_ns)
    differences = np.diff(market.timestamp_ns)
    contiguous = (
        np.abs(differences - interval) / float(interval) <= config.gap_tolerance
    )
    gap_prefix = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(~contiguous, dtype=np.int64))
    )

    features = compute_features(market)
    count = market.bars - config.window_size - config.horizon
    windows = np.lib.stride_tricks.sliding_window_view(
        features, config.window_size, axis=0
    ).transpose(0, 2, 1)[:count]
    anchors = np.arange(
        config.window_size, market.bars - config.horizon, dtype=np.int64
    )
    start_bar = anchors - config.window_size
    target_end_bar = anchors + config.horizon
    end_time_ns = market.timestamp_ns[anchors]

    valid = (gap_prefix[target_end_bar] - gap_prefix[start_bar]) == 0
    if not np.any(valid):
        raise ValueError("no gap-free examples remain")

    train_boundary = int(market.bars * config.train_fraction)
    validation_boundary = int(
        market.bars * (config.train_fraction + config.validation_fraction)
    )
    if not 0 < train_boundary < validation_boundary < market.bars:
        raise ValueError("split boundaries are invalid")

    gap_dropped_examples = {
        "train": int(np.sum(~valid & (target_end_bar < train_boundary))),
        "validation": int(
            np.sum(
                ~valid
                & (start_bar >= train_boundary)
                & (target_end_bar < validation_boundary)
            )
        ),
        "test": int(np.sum(~valid & (start_bar >= validation_boundary))),
    }
    has_multiscale = bool(
        config.rv_horizons or config.gk_horizons or config.semivariance_horizons
    )
    vol_targets = (
        realized_vol_targets(market.close, horizon=config.horizon)
        if config.target_mode == "log_realized_volatility"
        else None
    )

    def gather(rows: np.ndarray) -> ExampleSplit:
        row_anchors = anchors[rows]
        split_targets = (
            vol_targets[row_anchors]
            if vol_targets is not None
            else _discounted_targets_at(
                market.close,
                row_anchors,
                horizon=config.horizon,
                gamma=config.gamma,
            )
        )
        if has_multiscale:
            extra_cols = _multiscale_volatility_columns(
                market,
                rv_horizons=config.rv_horizons,
                gk_horizons=config.gk_horizons,
                semivariance_horizons=config.semivariance_horizons,
                anchors=row_anchors,
                interval_ns=int(interval),
            )
            total_feat = windows.shape[2] + extra_cols.shape[1]
            split_inputs = np.empty(
                (len(rows), config.window_size, total_feat), dtype=np.float32
            )
            split_inputs[:, :, : windows.shape[2]] = windows[rows]
            split_inputs[:, :, windows.shape[2] :] = extra_cols[:, None, :]
        else:
            split_inputs = np.ascontiguousarray(windows[rows], dtype=np.float32)
        return ExampleSplit(
            split_inputs,
            split_targets,
            start_bar[rows],
            row_anchors,
            target_end_bar[rows],
            end_time_ns[rows],
        )

    train_rows = np.flatnonzero(valid & (target_end_bar < train_boundary))[
        :: config.resolved_train_stride
    ]
    validation_rows = np.flatnonzero(
        valid & (start_bar >= train_boundary) & (target_end_bar < validation_boundary)
    )[:: config.resolved_evaluation_stride]
    test_rows = np.flatnonzero(valid & (start_bar >= validation_boundary))[
        :: config.resolved_evaluation_stride
    ]
    for name, rows in (
        ("training", train_rows),
        ("validation", validation_rows),
        ("test", test_rows),
    ):
        if len(rows) == 0:
            raise ValueError(f"{name} split has no examples")

    splits = (gather(train_rows), gather(validation_rows), gather(test_rows))
    eval_splits = (
        splits
        if config.resolved_train_stride >= config.horizon
        else (splits[1], splits[2])
    )
    for split in eval_splits:
        if len(split) > 1 and np.any(split.end_bar[1:] < split.target_end_bar[:-1]):
            raise ValueError("target intervals overlap after striding")
    normalizer = Normalizer.fit(
        splits[0].inputs,
        splits[0].targets,
        center_targets=(config.target_mode == "log_realized_volatility"),
    )
    return PreparedData(*splits, normalizer, int(interval), gap_dropped_examples)


def latest_window(
    market: MarketSeries,
    config: RunConfig,
    expected_interval_ns: int,
) -> np.ndarray:
    """Return the latest unnormalized feature window after gap validation."""
    if expected_interval_ns <= 0:
        raise ValueError("expected_interval_ns must be positive")
    if market.bars < config.window_size + 1:
        raise ValueError("not enough bars for one inference window")
    # Include the extra transition feeding lag1_close_log_return when present.
    gap_span = min(market.bars, config.window_size + 2)
    differences = np.diff(market.timestamp_ns[-gap_span:])
    invalid = (
        np.abs(differences - expected_interval_ns) / float(expected_interval_ns)
        > config.gap_tolerance
    )
    if np.any(invalid):
        raise ValueError("latest inference window crosses a timestamp gap")

    all_horizons = (
        *config.rv_horizons,
        *config.gk_horizons,
        *config.semivariance_horizons,
    )
    max_lookback = max((config.window_size + 2, *(h + 2 for h in all_horizons)))
    if market.bars > max_lookback:
        tail = MarketSeries(
            market.timestamp_ns[-max_lookback:],
            market.open[-max_lookback:],
            market.high[-max_lookback:],
            market.low[-max_lookback:],
            market.close[-max_lookback:],
            market.volume[-max_lookback:],
        )
    else:
        tail = market

    window = compute_features(tail)[-config.window_size :]
    if all_horizons:
        extra_cols = _multiscale_volatility_columns(
            tail,
            rv_horizons=config.rv_horizons,
            gk_horizons=config.gk_horizons,
            semivariance_horizons=config.semivariance_horizons,
            anchors=np.array([tail.bars - 1], dtype=np.int64),
            interval_ns=expected_interval_ns,
        )
        broadcast_cols = np.broadcast_to(
            extra_cols[0, None, :],
            (config.window_size, extra_cols.shape[1]),
        )
        window = np.concatenate((window, broadcast_cols), axis=1).astype(
            np.float32, copy=False
        )
    return window
