"""Causal market validation, multi-scale feature builders, and purged splits."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core import DYNAMIC_FEATURES, FEATURE_NAMES, RunConfig

_VOLUME_FLOOR = 1e-12
_EXOG_RV_FLOOR = 1e-12
_NORMAL_IQR_FACTOR = 1.3489795003921634
_GK_CLOSE_OPEN_COEFF = 2.0 * math.log(2.0) - 1.0
_PARALLEL_BARS_THRESHOLD = 100_000
_PARALLEL_ELEMS_THRESHOLD = 250_000
_MAX_POOL_WORKERS = min(6, os.cpu_count() or 4)
_HALF_PI = 0.5 * math.pi
_PREFIX_BLOCK_SIZE = 4096
RV_VARIANCE_FLOOR = 1e-24
_RQ_FLOOR = RV_VARIANCE_FLOOR * RV_VARIANCE_FLOOR

_SHARED_POOL: ThreadPoolExecutor | None = None


def _reset_shared_pool_after_fork() -> None:
    global _SHARED_POOL
    _SHARED_POOL = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_shared_pool_after_fork)


def _get_shared_pool() -> ThreadPoolExecutor:
    global _SHARED_POOL
    if _SHARED_POOL is None:
        _SHARED_POOL = ThreadPoolExecutor(
            max_workers=_MAX_POOL_WORKERS, thread_name_prefix="bnn-data"
        )
    return _SHARED_POOL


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
    def from_mapping(cls, value: Mapping[str, Any]) -> MarketSeries:
        timestamp_name = next(
            (name for name in ("timestamp_ns", "timestamp", "time", "open_time") if name in value),
            None,
        )
        if timestamp_name is None:
            raise ValueError("market data requires a timestamp column")
        required = ("open", "high", "low", "close", "volume")
        missing = [name for name in required if name not in value]
        if missing:
            raise ValueError("missing OHLCV columns: " + ", ".join(missing))
        return cls(
            _coerce_timestamp_ns(
                value[timestamp_name],
                assume_ns=(timestamp_name == "timestamp_ns"),
            ),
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
    static_inputs: np.ndarray | None = None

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
        if self.static_inputs is None:
            static = np.empty((count, 0), dtype=np.float32)
        else:
            static = np.asarray(self.static_inputs, dtype=np.float32)
        if static.ndim != 2:
            raise ValueError("static_inputs must have shape [examples, static_features]")
        if any(len(value) != count for value in (inputs, static, start, end, target_end, end_time)):
            raise ValueError("example arrays must have equal length")
        if count == 0:
            raise ValueError("example splits must not be empty")
        if (
            not np.isfinite(inputs).all()
            or not np.isfinite(static).all()
            or not np.isfinite(targets).all()
        ):
            raise ValueError("example inputs and targets must be finite")
        if np.any(start > end) or np.any(end >= target_end):
            raise ValueError("example bar intervals are invalid")
        if count > 1 and not np.all(np.diff(end_time) > 0):
            raise ValueError("example end timestamps must be strictly increasing")
        for name, value in (
            ("inputs", inputs),
            ("static_inputs", static),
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
class InferenceWindow:
    """Latest unnormalized inference features split into dynamic window and static anchor."""

    inputs: np.ndarray
    static_inputs: np.ndarray

    def __post_init__(self) -> None:
        inputs = np.asarray(self.inputs, dtype=np.float32)
        static = np.asarray(self.static_inputs, dtype=np.float32)
        if inputs.ndim != 2:
            raise ValueError("InferenceWindow.inputs must be 2D [window, features]")
        if static.ndim != 1:
            raise ValueError("InferenceWindow.static_inputs must be 1D [static_features]")
        if not np.isfinite(inputs).all() or not np.isfinite(static).all():
            raise ValueError("InferenceWindow arrays must be finite")
        object.__setattr__(self, "inputs", np.ascontiguousarray(inputs))
        object.__setattr__(self, "static_inputs", np.ascontiguousarray(static))


def _quantiles_from_buffer(buf: np.ndarray, probs: tuple[float, ...]) -> tuple[float, ...]:
    """Compute exact linear-interpolated quantiles in-place on a contiguous 1D buffer."""
    n = len(buf)
    if n == 0:
        raise ValueError("cannot compute quantiles of an empty array")
    kths: set[int] = set()
    specs: list[tuple[int, int, float]] = []
    for prob in probs:
        virtual_idx = prob * (n - 1)
        lo = math.floor(virtual_idx)
        hi = math.ceil(virtual_idx)
        kths.add(lo)
        kths.add(hi)
        specs.append((lo, hi, virtual_idx - lo))
    buf.partition(sorted(kths))
    return tuple(
        float(buf[lo]) if lo == hi else float(buf[lo]) + gamma * (float(buf[hi]) - float(buf[lo]))
        for lo, hi, gamma in specs
    )


def _fit_views_in_pool(
    views: Sequence[np.ndarray],
    pool: ThreadPoolExecutor,
    *,
    max_in_flight: int,
) -> list[tuple[float, float]]:
    stats: list[tuple[float, float]] = []
    for start in range(0, len(views), max_in_flight):
        futures = [
            pool.submit(_fit_column_stats, view) for view in views[start : start + max_in_flight]
        ]
        for fut in futures:
            stats.append(fut.result())
    return stats


def _fit_column_stats(sample_1d: np.ndarray) -> tuple[float, float]:
    buf = np.array(sample_1d, copy=True)
    std_val = float(np.std(buf, dtype=np.float64))
    if np.isnan(std_val):
        return float("nan"), float("nan")
    q25, med, q75 = _quantiles_from_buffer(buf, (0.25, 0.50, 0.75))
    iqr_val = q75 - q25
    return med, max(iqr_val / _NORMAL_IQR_FACTOR, std_val, 1e-6)


def _apply_affine_norm(
    arr: np.ndarray,
    center: np.ndarray,
    scale_inv: np.ndarray,
    out: np.ndarray,
) -> None:
    """Apply ``(arr - center) * scale_inv`` into ``out``, parallelizing large 2D+ arrays."""
    if arr.size >= _PARALLEL_ELEMS_THRESHOLD and arr.ndim >= 2 and len(arr) >= 8:
        workers = min(8, os.cpu_count() or 4, len(arr))
        chunk = (len(arr) + workers - 1) // workers

        def _norm_chunk(start: int, end: int) -> None:
            np.subtract(arr[start:end], center, out=out[start:end])
            np.multiply(out[start:end], scale_inv, out=out[start:end])

        pool = _get_shared_pool()
        futures = [
            pool.submit(_norm_chunk, idx * chunk, min((idx + 1) * chunk, len(arr)))
            for idx in range(workers)
            if idx * chunk < len(arr)
        ]
        for fut in futures:
            fut.result()
        return

    np.subtract(arr, center, out=out)
    np.multiply(out, scale_inv, out=out)


@dataclass(frozen=True, slots=True)
class Normalizer:
    """Train-only robust feature scaling and target center/scale."""

    feature_center: np.ndarray
    feature_scale: np.ndarray
    target_scale: float
    target_center: float = 0.0
    static_center: np.ndarray | None = None
    static_scale: np.ndarray | None = None

    def __post_init__(self) -> None:
        center = np.asarray(self.feature_center, dtype=np.float32)
        scale = np.asarray(self.feature_scale, dtype=np.float32)
        if center.ndim != 1 or scale.shape != center.shape:
            raise ValueError("feature normalization arrays must have equal 1D shapes")
        if not np.isfinite(center).all() or not np.isfinite(scale).all():
            raise ValueError("feature normalization contains non-finite values")
        if np.any(scale <= 0.0):
            raise ValueError("feature scales must be positive")
        if (self.static_center is None) != (self.static_scale is None):
            raise ValueError("static_center and static_scale must both be set or None")
        if self.static_center is None:
            s_center = np.empty(0, dtype=np.float32)
            s_scale = np.empty(0, dtype=np.float32)
        else:
            s_center = np.asarray(self.static_center, dtype=np.float32)
            s_scale = np.asarray(self.static_scale, dtype=np.float32)
            if s_center.ndim != 1 or s_scale.shape != s_center.shape:
                raise ValueError("static normalization arrays must have equal 1D shapes")
            if not np.isfinite(s_center).all() or not np.isfinite(s_scale).all():
                raise ValueError("static normalization contains non-finite values")
            if np.any(s_scale <= 0.0):
                raise ValueError("static scales must be positive")
        if not np.isfinite(self.target_scale) or self.target_scale <= 0.0:
            raise ValueError("target_scale must be positive and finite")
        if not np.isfinite(self.target_center):
            raise ValueError("target_center must be finite")
        object.__setattr__(self, "feature_center", np.ascontiguousarray(center))
        object.__setattr__(self, "feature_scale", np.ascontiguousarray(scale))
        object.__setattr__(self, "static_center", np.ascontiguousarray(s_center))
        object.__setattr__(self, "static_scale", np.ascontiguousarray(s_scale))
        object.__setattr__(self, "target_scale", float(self.target_scale))
        object.__setattr__(self, "target_center", float(self.target_center))

    @classmethod
    def fit(
        cls,
        inputs: np.ndarray,
        targets: np.ndarray,
        *,
        static_inputs: np.ndarray | None = None,
        center_targets: bool | None = None,
    ) -> Normalizer:
        if len(inputs) == 0 or len(targets) == 0:
            raise ValueError("cannot fit normalization on empty data")
        arr = np.asarray(inputs, dtype=np.float32)
        num_features = arr.shape[-1]
        dyn_views = [arr[..., col_idx].reshape(-1) for col_idx in range(num_features)]

        if static_inputs is not None:
            s_arr = np.asarray(static_inputs, dtype=np.float32)
            if s_arr.ndim != 2 or len(s_arr) != len(arr):
                raise ValueError("static_inputs must be 2D with the same example count as inputs")
            num_static = s_arr.shape[1]
            static_views = [s_arr[:, col_idx] for col_idx in range(num_static)]
        else:
            num_static = 0
            static_views = []

        total_cols = num_features + num_static
        if arr.size >= _PARALLEL_ELEMS_THRESHOLD and total_cols > 1:
            pool = _get_shared_pool()
            dyn_stats = _fit_views_in_pool(dyn_views, pool, max_in_flight=2)
            static_stats = _fit_views_in_pool(static_views, pool, max_in_flight=4)
        else:
            dyn_stats = [_fit_column_stats(view) for view in dyn_views]
            static_stats = [_fit_column_stats(view) for view in static_views]

        centers = np.array([item[0] for item in dyn_stats], dtype=np.float64)
        scales = np.array([item[1] for item in dyn_stats], dtype=np.float64)
        if static_inputs is not None:
            s_centers = np.array([item[0] for item in static_stats], dtype=np.float64)
            s_scales = np.array([item[1] for item in static_stats], dtype=np.float64)
        else:
            s_centers = np.empty(0, dtype=np.float32)
            s_scales = np.empty(0, dtype=np.float32)

        target = np.asarray(targets, dtype=np.float64).reshape(-1)
        if center_targets is None:
            center_targets = bool(np.all(target < 0.0) or np.all(target > 0.0))
        target_center = float(np.mean(target)) if center_targets else 0.0
        centered_target = target - target_center
        target_sigma = float(np.std(centered_target))
        if np.isnan(target_sigma):
            target_scale = float("nan")
        else:
            tq25, tq75 = _quantiles_from_buffer(centered_target, (0.25, 0.75))
            target_scale = max((tq75 - tq25) / _NORMAL_IQR_FACTOR, target_sigma, 1e-8)
        return cls(
            centers,
            scales,
            target_scale,
            target_center,
            static_center=s_centers,
            static_scale=s_scales,
        )

    def normalize_inputs(self, inputs: np.ndarray, *, out: np.ndarray | None = None) -> np.ndarray:
        arr = np.asarray(inputs, dtype=np.float32)
        if out is None:
            dst = np.empty_like(arr, dtype=np.float32)
        else:
            if out.shape != arr.shape or out.dtype != np.float32:
                raise ValueError(
                    f"out must have shape {arr.shape} and dtype float32, "
                    f"got shape {out.shape} and dtype {out.dtype}"
                )
            dst = out
        scale_inv = (1.0 / self.feature_scale.astype(np.float64)).astype(np.float32)
        _apply_affine_norm(arr, self.feature_center, scale_inv, dst)
        return dst

    def normalize_static(
        self, static_inputs: np.ndarray, *, out: np.ndarray | None = None
    ) -> np.ndarray:
        arr = np.asarray(static_inputs, dtype=np.float32)
        assert self.static_center is not None and self.static_scale is not None
        if arr.ndim == 1:
            if len(arr) != len(self.static_center):
                raise ValueError(
                    f"expected {len(self.static_center)} static features, got {len(arr)}"
                )
        elif arr.ndim == 2:
            if arr.shape[1] != len(self.static_center):
                raise ValueError(
                    f"expected {len(self.static_center)} static features, got {arr.shape[1]}"
                )
        else:
            raise ValueError("static_inputs must be 1D or 2D")
        if out is not None and (out.shape != arr.shape or out.dtype != np.float32):
            raise ValueError(
                f"out must have shape {arr.shape} and dtype float32, "
                f"got shape {out.shape} and dtype {out.dtype}"
            )
        if len(self.static_center) == 0:
            if out is not None:
                if out is not arr:
                    np.copyto(out, arr)
                return out
            return np.ascontiguousarray(arr, dtype=np.float32)
        dst = np.empty_like(arr, dtype=np.float32) if out is None else out
        scale_inv = (1.0 / self.static_scale.astype(np.float64)).astype(np.float32)
        _apply_affine_norm(arr, self.static_center, scale_inv, dst)
        return dst

    def normalize_targets(self, targets: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(targets, dtype=np.float32) - np.float32(self.target_center))
            / np.float32(self.target_scale)
        ).astype(np.float32, copy=False)

    def denormalize_targets(self, targets: np.ndarray) -> np.ndarray:
        return np.asarray(targets) * self.target_scale + self.target_center

    def to_dict(self) -> dict[str, Any]:
        assert self.static_center is not None and self.static_scale is not None
        return {
            "feature_center": self.feature_center.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "static_center": self.static_center.tolist(),
            "static_scale": self.static_scale.tolist(),
            "target_scale": self.target_scale,
            "target_center": self.target_center,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Normalizer:
        if not isinstance(value, Mapping):
            raise ValueError("invalid normalizer object")
        required = {"feature_center", "feature_scale", "target_scale"}
        allowed = required | {"target_center", "static_center", "static_scale"}
        if not required.issubset(value) or not set(value).issubset(allowed):
            raise ValueError("invalid normalizer keys")
        has_sc = "static_center" in value
        has_ss = "static_scale" in value
        if has_sc != has_ss:
            raise ValueError("static_center and static_scale must both be present")
        return cls(
            np.asarray(value["feature_center"], dtype=np.float32),
            np.asarray(value["feature_scale"], dtype=np.float32),
            float(value["target_scale"]),
            float(value.get("target_center", 0.0)),
            static_center=(
                np.asarray(value["static_center"], dtype=np.float32) if has_sc else None
            ),
            static_scale=(np.asarray(value["static_scale"], dtype=np.float32) if has_ss else None),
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
    static_feature_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.expected_interval_ns <= 0:
            raise ValueError("expected_interval_ns must be positive")
        if self.normalizer.feature_center.shape != (self.train.inputs.shape[-1],):
            raise ValueError("normalizer does not match the input feature width")
        assert self.normalizer.static_center is not None
        assert self.train.static_inputs is not None
        if self.normalizer.static_center.shape != (self.train.static_inputs.shape[-1],):
            raise ValueError("normalizer does not match the static feature width")
        expected_win_shape = self.train.inputs.shape[1:]
        expected_static_width = self.train.static_inputs.shape[1]
        for split_name, split in (
            ("validation", self.validation),
            ("test", self.test),
        ):
            if split.inputs.shape[1:] != expected_win_shape:
                raise ValueError(
                    f"{split_name} dynamic shape {split.inputs.shape[1:]} "
                    f"does not match train {expected_win_shape}"
                )
            assert split.static_inputs is not None
            if split.static_inputs.shape[1] != expected_static_width:
                raise ValueError(
                    f"{split_name} static width {split.static_inputs.shape[1]} "
                    f"does not match train {expected_static_width}"
                )
        if not isinstance(self.gap_dropped_examples, Mapping):
            raise ValueError("gap_dropped_examples must map split names to counts")
        counts = {
            name: int(self.gap_dropped_examples.get(name, 0))
            for name in ("train", "validation", "test")
        }
        if any(value < 0 for value in counts.values()):
            raise ValueError("gap_dropped_examples counts must be non-negative")
        object.__setattr__(self, "gap_dropped_examples", counts)
        if isinstance(self.static_feature_names, (str, bytes)):
            raise ValueError("static_feature_names must be a sequence of feature names, not str")
        static_names = tuple(self.static_feature_names)
        if any(not isinstance(name, str) or not name.strip() for name in static_names):
            raise ValueError("static_feature_names must contain non-empty strings")
        if len(set(static_names)) != len(static_names):
            raise ValueError("static_feature_names must be unique")
        if static_names and len(static_names) != expected_static_width:
            raise ValueError(
                f"static_feature_names width {len(static_names)} "
                f"does not match static_inputs width {expected_static_width}"
            )
        object.__setattr__(self, "static_feature_names", static_names)


def _coerce_timestamp_ns(values: Any, *, assume_ns: bool = False) -> np.ndarray:
    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.datetime64):
        return array.astype("datetime64[ns]").astype(np.int64)
    if np.issubdtype(array.dtype, np.integer):
        integer = array.astype(np.int64)
        if assume_ns:
            return integer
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
    """Read one filtered OHLCV stream from Parquet."""
    try:
        import polars as pl
    except ImportError as error:
        raise RuntimeError("Parquet input requires 'polars'") from error

    lf = pl.scan_parquet(path)
    schema_names = set(lf.collect_schema().names())
    if exchange is not None and "exchange" not in schema_names:
        raise ValueError("exchange filter requested but column is absent")
    if symbol is not None and "symbol" not in schema_names:
        raise ValueError("symbol filter requested but column is absent")
    timestamp = next(
        (
            name
            for name in ("timestamp_ns", "timestamp", "time", "open_time")
            if name in schema_names
        ),
        None,
    )
    if timestamp is None:
        raise ValueError("Parquet requires timestamp, time, or open_time")
    required = ("open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in schema_names]
    if missing:
        raise ValueError("missing OHLCV columns: " + ", ".join(missing))

    if exchange is not None:
        lf = lf.filter(pl.col("exchange") == exchange)
    if symbol is not None:
        lf = lf.filter(pl.col("symbol") == symbol)

    identities = tuple(
        identity for identity in ("exchange", "symbol", "timeframe") if identity in schema_names
    )
    frame = lf.select([timestamp, *required, *identities]).collect()
    if frame.height == 0:
        raise ValueError("market filter produced no rows")
    for identity in identities:
        if frame[identity].n_unique() != 1:
            raise ValueError(f"Parquet contains multiple {identity} values")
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


def _compute_features_with_logs(
    market: MarketSeries,
    *,
    keep_logs: bool = False,
    _extra_task: Any | None = None,
) -> tuple[np.ndarray, np.ndarray | None, Any]:
    """Compute six causal OHLCV-return features using a contiguous float64 log buffer."""
    n = market.bars
    log_buf = np.empty((5, n), dtype=np.float64)
    out = np.empty((n - 1, 6), dtype=np.float32)

    def _compute_col(col_idx: int, diff_scratch: np.ndarray | None) -> None:
        src = (market.open, market.high, market.low, market.close, market.volume)[col_idx]
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            if col_idx == 4:
                np.maximum(src, _VOLUME_FLOOR, out=log_buf[4])
                np.log(log_buf[4], out=log_buf[4])
            else:
                np.log(src, out=log_buf[col_idx])
            if diff_scratch is None:
                out[:, col_idx] = np.subtract(log_buf[col_idx, 1:], log_buf[col_idx, :-1])
            else:
                np.subtract(log_buf[col_idx, 1:], log_buf[col_idx, :-1], out=diff_scratch)
                out[:, col_idx] = diff_scratch

    extra_result = None
    if n >= _PARALLEL_BARS_THRESHOLD:
        pool = _get_shared_pool()
        extra_fut = pool.submit(_extra_task) if _extra_task is not None else None
        futures = [pool.submit(_compute_col, col_idx, None) for col_idx in range(5)]
        for fut in futures:
            fut.result()
        if extra_fut is not None:
            extra_result = extra_fut.result()
    else:
        if _extra_task is not None:
            extra_result = _extra_task()
        diff_scratch = np.empty(n - 1, dtype=np.float64)
        for col_idx in range(5):
            _compute_col(col_idx, diff_scratch)

    out[0, 5] = 0.0
    out[1:, 5] = out[:-1, 3]
    if not np.isfinite(out).all():
        raise ValueError("feature construction produced non-finite values")
    return out, (log_buf[:4] if keep_logs else None), extra_result


def compute_features(market: MarketSeries) -> np.ndarray:
    """Compute the six causal OHLCV-return features."""
    return _compute_features_with_logs(market, keep_logs=False)[0]


@dataclass(frozen=True, slots=True)
class _BlockPrefixSum:
    """Block-local prefix/suffix sums avoiding global cumsum cancellation across regimes."""

    values: np.ndarray
    forward_prefix: np.ndarray
    backward_suffix: np.ndarray
    block_totals: np.ndarray
    block_size: int = _PREFIX_BLOCK_SIZE

    @classmethod
    def from_array(
        cls, values: np.ndarray, *, block_size: int = _PREFIX_BLOCK_SIZE
    ) -> _BlockPrefixSum:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        arr = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
        length = len(arr)
        if length == 0:
            empty_2d = np.zeros((0, block_size + 1), dtype=np.float64)
            return cls(
                values=arr,
                forward_prefix=empty_2d,
                backward_suffix=empty_2d,
                block_totals=np.empty(0, dtype=np.float64),
                block_size=block_size,
            )
        n_full, rem = divmod(length, block_size)
        n_blocks = n_full + (1 if rem > 0 else 0)
        forward = np.zeros((n_blocks, block_size + 1), dtype=np.float64)
        backward = np.zeros((n_blocks, block_size + 1), dtype=np.float64)
        if n_full > 0:
            full_blocks = arr[: n_full * block_size].reshape(n_full, block_size)
            np.cumsum(full_blocks, axis=1, out=forward[:n_full, 1:])
            backward[:n_full, :block_size] = np.cumsum(full_blocks[:, ::-1], axis=1)[:, ::-1]
        if rem > 0:
            tail = arr[n_full * block_size :]
            np.cumsum(tail, out=forward[-1, 1 : 1 + rem])
            forward[-1, 1 + rem :] = forward[-1, rem]
            backward[-1, :rem] = np.cumsum(tail[::-1])[::-1]
        block_totals = np.ascontiguousarray(forward[:, block_size], dtype=np.float64)
        return cls(
            values=arr,
            forward_prefix=forward,
            backward_suffix=backward,
            block_totals=block_totals,
            block_size=block_size,
        )

    @property
    def length(self) -> int:
        return len(self.values)

    def range_sums(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Return float64 sums over half-open intervals ``[start[i], end[i])``."""
        s_arr = np.asarray(start, dtype=np.int64)
        e_arr = np.asarray(end, dtype=np.int64)
        if s_arr.shape != e_arr.shape:
            raise ValueError("start and end must have identical shapes")
        if s_arr.size == 0:
            return np.empty(s_arr.shape, dtype=np.float64)
        s_flat = s_arr.reshape(-1)
        e_flat = e_arr.reshape(-1)
        if int(s_flat.min()) < 0 or int(e_flat.max()) > self.length:
            raise IndexError("range_sums indices out of bounds")
        out = np.zeros(len(s_flat), dtype=np.float64)
        active = e_flat > s_flat
        if not np.any(active):
            return out.reshape(s_arr.shape)

        s = s_flat[active]
        e = e_flat[active]
        bs = s // self.block_size
        os_ = s % self.block_size
        e_last = e - 1
        be = e_last // self.block_size
        oe = (e_last % self.block_size) + 1

        same = bs == be
        res = np.empty(len(s), dtype=np.float64)
        if np.any(same):
            p_end = self.forward_prefix[bs[same], oe[same]]
            same_sum = p_end - self.forward_prefix[bs[same], os_[same]]
            cancelled = (same_sum * 1e3) < p_end
            if np.any(cancelled):
                s_bad = s[same][cancelled]
                e_bad = e[same][cancelled]
                same_sum[cancelled] = [
                    float(self.values[int(si) : int(ei)].sum())
                    for si, ei in zip(s_bad, e_bad, strict=True)
                ]
            res[same] = same_sum

        cross = ~same
        if np.any(cross):
            bs_c = bs[cross]
            be_c = be[cross]
            cross_sum = (
                self.backward_suffix[bs_c, os_[cross]] + self.forward_prefix[be_c, oe[cross]]
            )
            span = be_c - bs_c
            max_span = int(span.max())
            for k in range(1, max_span):
                has_k = span > k
                cross_sum[has_k] += self.block_totals[bs_c[has_k] + k]
            res[cross] = cross_sum

        out[active] = res
        return out.reshape(s_arr.shape)


def _rolling_window_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Return exact block-local rolling sums over ``values[i : i + window]``."""
    w = int(window)
    if w <= 0:
        raise ValueError("window must be positive")
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(arr) < w:
        return np.empty(0, dtype=np.float64)
    if w == 1:
        return arr.copy()
    prefix = _BlockPrefixSum.from_array(arr)
    start = np.arange(len(arr) - w + 1, dtype=np.int64)
    return prefix.range_sums(start, start + w)


@dataclass(frozen=True, slots=True)
class _MultiscalePrefixes:
    prefix_rv: _BlockPrefixSum | None
    prefix_gk: _BlockPrefixSum | None
    prefix_neg: _BlockPrefixSum | None
    prefix_bv: _BlockPrefixSum | None = None
    prefix_rq: _BlockPrefixSum | None = None


def _cumsum_int_with_zero(values: np.ndarray) -> np.ndarray:
    prefix = np.empty(len(values) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(values, out=prefix[1:])
    return prefix


def _build_multiscale_prefixes(
    market: MarketSeries,
    *,
    interval_ns: int,
    need_rv: bool,
    need_gk: bool,
    need_sv: bool,
    need_bv: bool = False,
    need_rq: bool = False,
    _log_ohlc: np.ndarray | None = None,
    _timestamp_diffs: np.ndarray | None = None,
    _close_returns: np.ndarray | None = None,
    _sq_close_returns: np.ndarray | None = None,
) -> _MultiscalePrefixes:
    diffs = _timestamp_diffs if _timestamp_diffs is not None else np.diff(market.timestamp_ns)
    dt_bars = np.maximum(diffs / float(max(interval_ns, 1)), 1.0)
    need_return_stream = need_rv or need_sv or need_bv or need_rq

    def _build_return_prefixes() -> tuple[
        _BlockPrefixSum | None,
        _BlockPrefixSum | None,
        _BlockPrefixSum | None,
        _BlockPrefixSum | None,
    ]:
        if not need_return_stream:
            return None, None, None, None
        if _close_returns is not None:
            returns = _close_returns
        elif _log_ohlc is not None:
            returns = np.subtract(_log_ohlc[3, 1:], _log_ohlc[3, :-1])
        else:
            with np.errstate(divide="raise", invalid="raise"):
                returns = np.diff(np.log(market.close))
        sq_ret = _sq_close_returns if _sq_close_returns is not None else (returns * returns)
        sq_rate = sq_ret / dt_bars
        p_rv = _BlockPrefixSum.from_array(sq_rate) if (need_rv or need_bv or need_rq) else None
        p_neg = (
            _BlockPrefixSum.from_array(np.where(returns < 0.0, sq_rate, 0.0)) if need_sv else None
        )
        p_bv: _BlockPrefixSum | None = None
        if need_bv:
            abs_std_ret = np.abs(returns) / np.sqrt(dt_bars)
            bv_rate = np.zeros_like(sq_rate)
            if len(abs_std_ret) > 1:
                bv_rate[1:] = _HALF_PI * abs_std_ret[1:] * abs_std_ret[:-1]
            p_bv = _BlockPrefixSum.from_array(bv_rate)
        p_rq: _BlockPrefixSum | None = None
        if need_rq:
            rq_rate = (sq_rate * sq_rate) / 3.0
            p_rq = _BlockPrefixSum.from_array(rq_rate)
        return p_rv, p_neg, p_bv, p_rq

    def _build_gk() -> _BlockPrefixSum | None:
        if not need_gk:
            return None
        if _log_ohlc is not None:
            log_o, log_h, log_l, log_c = _log_ohlc
            log_hl = log_h[1:] - log_l[1:]
            log_co = log_c[1:] - log_o[1:]
            log_oc = log_o[1:] - log_c[:-1]
        else:
            with np.errstate(divide="raise", invalid="raise"):
                log_hl = np.log(market.high[1:] / market.low[1:])
                log_co = np.log(market.close[1:] / market.open[1:])
                log_oc = np.log(market.open[1:] / market.close[:-1])
        gk_var = (
            np.maximum(
                log_oc * log_oc + 0.5 * log_hl * log_hl - _GK_CLOSE_OPEN_COEFF * log_co * log_co,
                RV_VARIANCE_FLOOR,
            )
            / dt_bars
        )
        return _BlockPrefixSum.from_array(gk_var)

    if market.bars >= _PARALLEL_BARS_THRESHOLD and need_return_stream and need_gk:
        pool = _get_shared_pool()
        f_ret = pool.submit(_build_return_prefixes)
        f_gk = pool.submit(_build_gk)
        prefix_rv, prefix_neg, prefix_bv, prefix_rq = f_ret.result()
        prefix_gk = f_gk.result()
    else:
        prefix_rv, prefix_neg, prefix_bv, prefix_rq = _build_return_prefixes()
        prefix_gk = _build_gk()

    return _MultiscalePrefixes(
        prefix_rv=prefix_rv,
        prefix_gk=prefix_gk,
        prefix_neg=prefix_neg,
        prefix_bv=prefix_bv,
        prefix_rq=prefix_rq,
    )


def _gather_horizon_columns(
    prefix: _BlockPrefixSum,
    rows: np.ndarray,
    horizons: Sequence[int],
    out: np.ndarray,
    start_col: int,
) -> int:
    col = start_col
    for horizon in horizons:
        start = np.maximum(rows - int(horizon), 0)
        counts = np.maximum(rows - start, 1)
        mean_var = prefix.range_sums(start, rows) / counts
        np.maximum(mean_var, RV_VARIANCE_FLOOR, out=mean_var)
        np.log(mean_var, out=mean_var)
        out[:, col] = mean_var
        col += 1
    return col


def _gather_harq_bv_jump_columns(
    prefixes: _MultiscalePrefixes,
    rows: np.ndarray,
    *,
    bv_horizons: Sequence[int],
    harq_horizons: Sequence[int],
    out: np.ndarray,
    start_col: int,
    include_log_rv: bool = False,
) -> int:
    assert prefixes.prefix_rv is not None
    prefix_rv = prefixes.prefix_rv
    mean_rv_cache: dict[int, np.ndarray] = {}

    def _window_mean_rv(h: int) -> np.ndarray:
        cached = mean_rv_cache.get(h)
        if cached is not None:
            return cached
        start = np.maximum(rows - h, 0)
        counts = np.maximum(rows - start, 1)
        mean_rv = prefix_rv.range_sums(start, rows) / counts
        mean_rv_cache[h] = mean_rv
        return mean_rv

    col = start_col
    if include_log_rv:
        for raw_h in bv_horizons:
            mean_rv = _window_mean_rv(int(raw_h))
            out[:, col] = np.log(np.maximum(mean_rv, RV_VARIANCE_FLOOR))
            col += 1

    if bv_horizons:
        assert prefixes.prefix_bv is not None
        prefix_bv = prefixes.prefix_bv
        for raw_h in bv_horizons:
            h = int(raw_h)
            mean_rv = _window_mean_rv(h)
            # Window [rows - h, rows) holds returns [max(rows - h, 0), rows);
            # internal adjacent products start at max(rows - h + 1, 1) -> h - 1 pairs.
            start_prod = np.minimum(np.maximum(rows - h + 1, 1), rows)
            bv_counts = np.maximum(rows - start_prod, 1)
            mean_bv = prefix_bv.range_sums(start_prod, rows) / bv_counts
            bv_safe = np.maximum(mean_bv, RV_VARIANCE_FLOOR)
            jv_excess = np.maximum(mean_rv - mean_bv, 0.0)
            out[:, col] = np.log(bv_safe)
            out[:, col + 1] = np.log(np.maximum(mean_rv - mean_bv, RV_VARIANCE_FLOOR))
            out[:, col + 2] = np.log1p(jv_excess / bv_safe)
            col += 3

    if harq_horizons:
        assert prefixes.prefix_rq is not None
        prefix_rq = prefixes.prefix_rq
        for raw_h in harq_horizons:
            h = int(raw_h)
            start = np.maximum(rows - h, 0)
            counts = np.maximum(rows - start, 1)
            log_rv = np.log(np.maximum(_window_mean_rv(h), RV_VARIANCE_FLOOR))
            mean_rq = np.maximum(prefix_rq.range_sums(start, rows) / counts, 0.0)
            out[:, col] = np.log(np.maximum(mean_rq, _RQ_FLOOR))
            out[:, col + 1] = log_rv * np.sqrt(mean_rq)
            col += 2

    return col


def harq_bv_jump_features_causal(
    market: MarketSeries,
    *,
    bv_horizons: Sequence[int],
    harq_horizons: Sequence[int],
    anchors: np.ndarray,
    interval_ns: int,
    include_log_rv: bool = False,
    _prefixes: _MultiscalePrefixes | None = None,
    _dtype: type[np.floating[Any]] = np.float64,
) -> np.ndarray:
    """Shared causal O(N) prefix-sum BV, JV, and HARQ quarticity feature builder."""
    rows = np.asarray(anchors, dtype=np.int64).reshape(-1)
    total_cols = (
        (len(bv_horizons) if include_log_rv else 0) + 3 * len(bv_horizons) + 2 * len(harq_horizons)
    )
    if total_cols == 0:
        return np.empty((len(rows), 0), dtype=_dtype)
    prefixes = _prefixes or _build_multiscale_prefixes(
        market,
        interval_ns=interval_ns,
        need_rv=bool(bv_horizons or harq_horizons),
        need_gk=False,
        need_sv=False,
        need_bv=bool(bv_horizons),
        need_rq=bool(harq_horizons),
    )
    out = np.empty((len(rows), total_cols), dtype=_dtype)
    _gather_harq_bv_jump_columns(
        prefixes,
        rows,
        bv_horizons=bv_horizons,
        harq_horizons=harq_horizons,
        out=out,
        start_col=0,
        include_log_rv=include_log_rv,
    )
    return out


def multiscale_volatility_features(
    market: MarketSeries,
    *,
    rv_horizons: Sequence[int] = (),
    gk_horizons: Sequence[int] = (),
    semivariance_horizons: Sequence[int] = (),
    bv_horizons: Sequence[int] = (),
    harq_horizons: Sequence[int] = (),
    anchors: np.ndarray,
    interval_ns: int,
    _prefixes: _MultiscalePrefixes | None = None,
    _dtype: type[np.floating[Any]] = np.float64,
) -> np.ndarray:
    """Causal dt_bars-normalized RV, GK, semivariance, BV/JV, and HARQ quarticity features."""
    rows = np.asarray(anchors, dtype=np.int64).reshape(-1)
    total_cols = (
        len(rv_horizons)
        + len(gk_horizons)
        + len(semivariance_horizons)
        + 3 * len(bv_horizons)
        + 2 * len(harq_horizons)
    )
    if total_cols == 0:
        return np.empty((len(rows), 0), dtype=_dtype)
    prefixes = _prefixes or _build_multiscale_prefixes(
        market,
        interval_ns=interval_ns,
        need_rv=bool(rv_horizons or bv_horizons or harq_horizons),
        need_gk=bool(gk_horizons),
        need_sv=bool(semivariance_horizons),
        need_bv=bool(bv_horizons),
        need_rq=bool(harq_horizons),
    )
    out = np.empty((len(rows), total_cols), dtype=_dtype)
    col = 0
    if rv_horizons:
        assert prefixes.prefix_rv is not None
        col = _gather_horizon_columns(prefixes.prefix_rv, rows, rv_horizons, out, col)
    if gk_horizons:
        assert prefixes.prefix_gk is not None
        col = _gather_horizon_columns(prefixes.prefix_gk, rows, gk_horizons, out, col)
    if semivariance_horizons:
        assert prefixes.prefix_neg is not None
        col = _gather_horizon_columns(prefixes.prefix_neg, rows, semivariance_horizons, out, col)
    if bv_horizons or harq_horizons:
        col = _gather_harq_bv_jump_columns(
            prefixes,
            rows,
            bv_horizons=bv_horizons,
            harq_horizons=harq_horizons,
            out=out,
            start_col=col,
            include_log_rv=False,
        )
    return out


def window_feature_names_for_config(config: RunConfig) -> list[str]:
    """Dynamic per-bar window feature names matching ``config.resolved_dynamic_features``."""
    names = list(FEATURE_NAMES)
    if config.resolved_dynamic_features > len(names):
        names.extend(
            f"extra_feature_{idx}" for idx in range(len(names), config.resolved_dynamic_features)
        )
    return names[: config.resolved_dynamic_features]


def static_feature_names_for_config(config: RunConfig) -> list[str]:
    """Static anchor-level feature names matching ``config.resolved_static_features``."""
    names = [
        *(f"log_rv_{horizon}" for horizon in config.rv_horizons),
        *(f"log_gk_{horizon}" for horizon in config.gk_horizons),
        *(f"log_semivar_{horizon}" for horizon in config.semivariance_horizons),
    ]
    for horizon in config.bv_horizons:
        names.extend((f"log_bv_{horizon}", f"log_jv_{horizon}", f"jump_ratio_{horizon}"))
    for horizon in config.harq_horizons:
        names.extend((f"log_rq_{horizon}", f"harq_interact_{horizon}"))
    return names


def feature_names_for_config(config: RunConfig) -> list[str]:
    """Combined dynamic + static feature names matching ``config.resolved_input_features``."""
    return window_feature_names_for_config(config) + static_feature_names_for_config(config)


def horizon_return_targets(close: np.ndarray, *, horizon: int) -> np.ndarray:
    """Return exact O(N) forward horizon close log returns ``log(close[t+H]/close[t])``."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    prices = np.asarray(close, dtype=np.float64).reshape(-1)
    if len(prices) <= horizon or np.any(prices <= 0.0) or not np.isfinite(prices).all():
        raise ValueError("close prices must be finite, positive, and span the horizon")
    with np.errstate(divide="raise", invalid="raise"):
        log_prices = np.log(prices)
    return np.asarray(log_prices[horizon:] - log_prices[:-horizon], dtype=np.float32)


def _realized_vol_targets_from_sq(sq_returns: np.ndarray, *, horizon: int) -> np.ndarray:
    window_sums = _rolling_window_sum(sq_returns, horizon)
    np.divide(window_sums, float(horizon), out=window_sums)
    np.maximum(window_sums, RV_VARIANCE_FLOOR, out=window_sums)
    np.log(window_sums, out=window_sums)
    return window_sums.astype(np.float32)


def realized_vol_targets(close: np.ndarray, *, horizon: int) -> np.ndarray:
    """Return log realized variance over the next ``horizon`` close returns in O(N)."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    prices = np.asarray(close, dtype=np.float64).reshape(-1)
    if len(prices) <= horizon or np.any(prices <= 0.0) or not np.isfinite(prices).all():
        raise ValueError("close prices must be finite, positive, and span the horizon")
    with np.errstate(divide="raise", invalid="raise"):
        returns = np.diff(np.log(prices))
    return _realized_vol_targets_from_sq(returns * returns, horizon=horizon)


@dataclass(frozen=True, slots=True)
class ExogenousSeries:
    """Validated, chronologically ordered causal exogenous feature series."""

    timestamp_ns: np.ndarray
    values: np.ndarray
    feature_names: tuple[str, ...]
    max_staleness_ns: int | None = None

    def __post_init__(self) -> None:
        ts = np.asarray(self.timestamp_ns, dtype=np.int64)
        if ts.ndim != 1:
            raise ValueError("timestamp_ns must be one-dimensional")
        if len(ts) < 1:
            raise ValueError("ExogenousSeries must not be empty")
        if not np.all(np.diff(ts) > 0):
            raise ValueError("exogenous timestamps must be strictly increasing and unique")

        vals = np.asarray(self.values, dtype=np.float32)
        if vals.ndim != 2:
            raise ValueError("values must be 2D [rows, features]")
        if vals.shape[0] != len(ts):
            raise ValueError("timestamp_ns and values must have equal row count")
        if vals.shape[1] < 1:
            raise ValueError("values must have at least one feature column")
        if not np.isfinite(vals).all():
            raise ValueError("exogenous values contain non-finite entries")

        if isinstance(self.feature_names, str):
            raise ValueError("feature_names must be a sequence of feature names, not str")
        names = tuple(self.feature_names)
        if len(names) != vals.shape[1]:
            raise ValueError("feature_names length must match values column count")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("feature_names must contain non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("feature_names must be unique")
        staleness = _validate_optional_non_negative_ns(
            self.max_staleness_ns, name="max_staleness_ns"
        )

        object.__setattr__(self, "timestamp_ns", np.ascontiguousarray(ts, dtype=np.int64))
        object.__setattr__(self, "values", np.ascontiguousarray(vals, dtype=np.float32))
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "max_staleness_ns", staleness)


def _validate_optional_non_negative_ns(value: int | None, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer or None")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be non-negative")
    return ival


def _sanitize_asset_prefix(asset_name: str) -> str:
    if not isinstance(asset_name, str) or not asset_name.strip():
        raise ValueError("asset_name must be a non-empty string")
    prefix = re.sub(r"[^a-z0-9]+", "_", asset_name.strip().lower()).strip("_")
    if not prefix:
        raise ValueError("asset_name must contain alphanumeric characters")
    return prefix


def _validate_horizons(horizons: Sequence[int], *, name: str) -> tuple[int, ...]:
    if isinstance(horizons, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of positive integers")
    parsed: list[int] = []
    for raw in horizons:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"{name} entries must be integers")
        val = int(raw)
        if val <= 0:
            raise ValueError(f"{name} entries must be positive")
        parsed.append(val)
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name} must not contain duplicates")
    return tuple(parsed)


def _validate_optional_bar_series(
    values: np.ndarray | None,
    *,
    expected_len: int,
    name: str,
) -> np.ndarray | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != expected_len:
        raise ValueError(f"{name} must be 1D with length {expected_len}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return np.ascontiguousarray(arr)


def _resolve_exog_interval_ns(
    market: MarketSeries,
    *,
    expected_interval_ns: int | None,
    calibration_end_ns: int | None,
) -> int:
    if expected_interval_ns is not None:
        if isinstance(expected_interval_ns, bool) or not isinstance(
            expected_interval_ns, (int, np.integer)
        ):
            raise ValueError("expected_interval_ns must be an integer")
        interval_ns = int(expected_interval_ns)
        if interval_ns <= 0:
            raise ValueError("expected_interval_ns must be positive")
        return interval_ns
    if calibration_end_ns is not None:
        if isinstance(calibration_end_ns, bool) or not isinstance(
            calibration_end_ns, (int, np.integer)
        ):
            raise ValueError("calibration_end_ns must be an integer")
        cal_end = int(calibration_end_ns)
        cal_timestamps = market.timestamp_ns[market.timestamp_ns <= cal_end]
        if len(cal_timestamps) < 2:
            raise ValueError(
                "calibration_end_ns must cover at least 2 timestamps to infer interval"
            )
        return infer_interval_ns(cal_timestamps)
    raise ValueError(
        "explicit expected_interval_ns or calibration_end_ns is required "
        "to avoid future-timestamp lookahead"
    )


def build_market_exogenous_series(
    asset_name: str,
    market: MarketSeries,
    *,
    rv_horizons: Sequence[int] = (15, 60, 240, 1440),
    return_horizons: Sequence[int] = (15, 60),
    taker_buy_volume: np.ndarray | None = None,
    num_trades: np.ndarray | None = None,
    order_flow_horizons: Sequence[int] = (15, 60),
    expected_interval_ns: int | None = None,
    calibration_end_ns: int | None = None,
    max_staleness_ns: int | None = None,
) -> ExogenousSeries:
    """Build causal O(N) spillover & order-flow features from a secondary ``MarketSeries``.

    Emits rows for bars ``t = 1 .. N - 1`` with zero lookahead; callers must supply either an
    explicit ``expected_interval_ns > 0`` or ``calibration_end_ns`` so bar spacing is never
    inferred from future timestamps.
    """
    prefix = _sanitize_asset_prefix(asset_name)
    rv_h = _validate_horizons(rv_horizons, name="rv_horizons")
    ret_h = _validate_horizons(return_horizons, name="return_horizons")
    of_h = _validate_horizons(order_flow_horizons, name="order_flow_horizons")
    tbv = _validate_optional_bar_series(
        taker_buy_volume, expected_len=market.bars, name="taker_buy_volume"
    )
    trades = _validate_optional_bar_series(num_trades, expected_len=market.bars, name="num_trades")
    if (tbv is not None or trades is not None) and not of_h:
        raise ValueError(
            "order_flow_horizons must not be empty when order-flow arrays are provided"
        )
    resolved_staleness = _validate_optional_non_negative_ns(
        max_staleness_ns, name="max_staleness_ns"
    )

    total_cols = (
        len(rv_h)
        + len(ret_h)
        + (len(of_h) if tbv is not None else 0)
        + (len(of_h) if trades is not None else 0)
    )
    if total_cols == 0:
        raise ValueError("at least one exogenous feature must be configured")

    interval_ns = _resolve_exog_interval_ns(
        market,
        expected_interval_ns=expected_interval_ns,
        calibration_end_ns=calibration_end_ns,
    )

    n = market.bars
    rows = np.arange(1, n, dtype=np.int64)
    out = np.empty((n - 1, total_cols), dtype=np.float32)
    feature_names: list[str] = []
    col = 0

    log_close: np.ndarray | None = None
    if rv_h or ret_h:
        with np.errstate(divide="raise", invalid="raise"):
            log_close = np.log(market.close)

    if rv_h:
        assert log_close is not None
        returns = np.subtract(log_close[1:], log_close[:-1])
        dt_bars = np.maximum(np.diff(market.timestamp_ns) / float(interval_ns), 1.0)
        p_rv = _BlockPrefixSum.from_array((returns * returns) / dt_bars)
        for h in rv_h:
            start = np.maximum(rows - h, 0)
            counts = rows - start
            mean_rv = np.maximum(p_rv.range_sums(start, rows) / counts, 0.0)
            out[:, col] = np.log(mean_rv + _EXOG_RV_FLOOR)
            feature_names.append(f"{prefix}_log_rv_{h}")
            col += 1

    if ret_h:
        assert log_close is not None
        log_c_end = log_close[1:]
        for h in ret_h:
            start = np.maximum(rows - h, 0)
            out[:, col] = log_c_end - log_close[start]
            feature_names.append(f"{prefix}_log_ret_{h}")
            col += 1

    if tbv is not None:
        p_vol = _BlockPrefixSum.from_array(market.volume)
        p_tbv = _BlockPrefixSum.from_array(tbv)
        end_idx = rows + 1
        for w in of_h:
            start_idx = np.maximum(rows - w + 1, 0)
            sum_vol = p_vol.range_sums(start_idx, end_idx)
            sum_tbv = np.maximum(p_tbv.range_sums(start_idx, end_idx), 0.0)
            imbalance = np.where(
                sum_vol > 0.0,
                (2.0 * sum_tbv - sum_vol) / np.maximum(sum_vol, _VOLUME_FLOOR),
                0.0,
            )
            np.clip(imbalance, -1.0, 1.0, out=imbalance)
            out[:, col] = imbalance
            feature_names.append(f"{prefix}_taker_imbalance_{w}")
            col += 1

    if trades is not None:
        p_trades = _BlockPrefixSum.from_array(trades)
        end_idx = rows + 1
        for w in of_h:
            start_idx = np.maximum(rows - w + 1, 0)
            counts = end_idx - start_idx
            mean_trades = p_trades.range_sums(start_idx, end_idx) / counts
            out[:, col] = np.log1p(np.maximum(mean_trades, 0.0))
            feature_names.append(f"{prefix}_log_trades_{w}")
            col += 1

    return ExogenousSeries(
        timestamp_ns=market.timestamp_ns[1:],
        values=out,
        feature_names=tuple(feature_names),
        max_staleness_ns=resolved_staleness,
    )


def merge_exogenous_series(
    target_timestamps_ns: np.ndarray,
    series_list: Sequence[ExogenousSeries],
    *,
    max_staleness_ns: int | None = None,
    fill_value: float = 0.0,
) -> ExogenousSeries:
    """Backward-align and concatenate multiple ``ExogenousSeries`` onto ``target_timestamps_ns``."""
    target_ts = np.asarray(target_timestamps_ns, dtype=np.int64)
    if target_ts.ndim != 1 or len(target_ts) == 0:
        raise ValueError("target_timestamps_ns must be a non-empty 1D array")
    if not np.all(np.diff(target_ts) > 0):
        raise ValueError("target_timestamps_ns must be strictly increasing and unique")
    if not series_list:
        raise ValueError("series_list must not be empty")
    resolved_staleness = _validate_optional_non_negative_ns(
        max_staleness_ns, name="max_staleness_ns"
    )

    merged_names: list[str] = []
    seen_names: set[str] = set()
    for series in series_list:
        if not isinstance(series, ExogenousSeries):
            raise TypeError("series_list must contain ExogenousSeries instances")
        for name in series.feature_names:
            if name in seen_names:
                raise ValueError(f"duplicate exogenous feature name across series: {name}")
            seen_names.add(name)
            merged_names.append(name)

    aligned_blocks = [
        align_exogenous_asof(
            target_ts,
            series,
            max_staleness_ns=(
                series.max_staleness_ns if resolved_staleness is None else resolved_staleness
            ),
            fill_value=fill_value,
        )
        for series in series_list
    ]
    merged_values = aligned_blocks[0] if len(aligned_blocks) == 1 else np.hstack(aligned_blocks)
    return ExogenousSeries(
        timestamp_ns=target_ts,
        values=merged_values,
        feature_names=tuple(merged_names),
        max_staleness_ns=resolved_staleness,
    )


def build_cross_asset_exogenous(
    target_timestamps_ns: np.ndarray,
    secondary_markets: Mapping[str, MarketSeries],
    *,
    rv_horizons: Sequence[int] = (15, 60, 240, 1440),
    return_horizons: Sequence[int] = (15, 60),
    order_flow: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    order_flow_horizons: Sequence[int] = (15, 60),
    expected_interval_ns: int | None = None,
    calibration_end_ns: int | None = None,
    max_staleness_ns: int | None = None,
) -> ExogenousSeries:
    """Build and backward-align causal cross-asset spillover & order-flow features."""
    if not isinstance(secondary_markets, Mapping) or not secondary_markets:
        raise ValueError("secondary_markets must be a non-empty mapping")
    if order_flow is not None:
        if not isinstance(order_flow, Mapping):
            raise TypeError("order_flow must be a mapping or None")
        unknown_assets = set(order_flow) - set(secondary_markets)
        if unknown_assets:
            raise ValueError(
                "order_flow references unknown secondary assets: "
                + ", ".join(sorted(unknown_assets))
            )
        allowed_of_keys = frozenset({"taker_buy_volume", "num_trades"})
        for asset_key, fields in order_flow.items():
            if not isinstance(fields, Mapping):
                raise TypeError(f"order_flow[{asset_key!r}] must be a mapping")
            unknown_fields = set(fields) - allowed_of_keys
            if unknown_fields:
                raise ValueError(
                    f"order_flow[{asset_key!r}] contains unsupported fields: "
                    + ", ".join(sorted(unknown_fields))
                )

    series_list: list[ExogenousSeries] = []
    for asset_name, market in secondary_markets.items():
        asset_of = order_flow.get(asset_name) if order_flow is not None else None
        series_list.append(
            build_market_exogenous_series(
                asset_name,
                market,
                rv_horizons=rv_horizons,
                return_horizons=return_horizons,
                taker_buy_volume=(
                    asset_of.get("taker_buy_volume") if asset_of is not None else None
                ),
                num_trades=asset_of.get("num_trades") if asset_of is not None else None,
                order_flow_horizons=order_flow_horizons,
                expected_interval_ns=expected_interval_ns,
                calibration_end_ns=calibration_end_ns,
                max_staleness_ns=max_staleness_ns,
            )
        )
    return merge_exogenous_series(
        target_timestamps_ns,
        series_list,
        max_staleness_ns=max_staleness_ns,
    )


def align_exogenous_asof(
    market_timestamp_ns: np.ndarray,
    exogenous: ExogenousSeries,
    *,
    max_staleness_ns: int | None = None,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Backward-only causal as-of join (t_exog <= t_market) onto market timestamps."""
    ts = np.asarray(market_timestamp_ns, dtype=np.int64)
    if ts.ndim != 1:
        raise ValueError("market_timestamp_ns must be one-dimensional")
    resolved_staleness = (
        exogenous.max_staleness_ns
        if max_staleness_ns is None
        else _validate_optional_non_negative_ns(max_staleness_ns, name="max_staleness_ns")
    )
    fill_f32 = np.float32(fill_value)
    if not math.isfinite(fill_value) or not np.isfinite(fill_f32):
        raise ValueError("fill_value must be finite")

    num_features = exogenous.values.shape[1]
    if len(ts) == 0:
        return np.empty((0, num_features), dtype=np.float32)

    idx = np.searchsorted(exogenous.timestamp_ns, ts, side="right") - 1
    valid = idx >= 0
    safe_idx = np.maximum(idx, 0)
    if resolved_staleness is not None:
        valid &= (ts - exogenous.timestamp_ns[safe_idx]) <= resolved_staleness

    out = np.full((len(ts), num_features), fill_f32, dtype=np.float32)
    if np.any(valid):
        out[valid] = exogenous.values[safe_idx[valid]]
    return out


def _gather_example_split(
    market: MarketSeries,
    config: RunConfig,
    *,
    rows: np.ndarray,
    windows: np.ndarray,
    all_targets: np.ndarray,
    prefixes: _MultiscalePrefixes | None,
    has_multiscale: bool,
    interval_ns: int,
    exogenous: ExogenousSeries | None,
    exogenous_max_staleness_ns: int | None,
) -> ExampleSplit:
    wh = config.window_size + config.horizon
    row_anchors = rows + config.window_size
    split_targets = all_targets[row_anchors]
    split_inputs = np.ascontiguousarray(windows[rows], dtype=np.float32)
    if has_multiscale:
        split_static = multiscale_volatility_features(
            market,
            rv_horizons=config.rv_horizons,
            gk_horizons=config.gk_horizons,
            semivariance_horizons=config.semivariance_horizons,
            bv_horizons=config.bv_horizons,
            harq_horizons=config.harq_horizons,
            anchors=row_anchors,
            interval_ns=interval_ns,
            _prefixes=prefixes,
            _dtype=np.float32,
        )
    else:
        split_static = np.empty((len(rows), 0), dtype=np.float32)
    if exogenous is not None:
        exog_static = align_exogenous_asof(
            market.timestamp_ns[row_anchors],
            exogenous,
            max_staleness_ns=exogenous_max_staleness_ns,
        )
        split_static = (
            exog_static if split_static.shape[1] == 0 else np.hstack((split_static, exog_static))
        )
    return ExampleSplit(
        split_inputs,
        split_targets,
        rows,
        row_anchors,
        rows + wh,
        market.timestamp_ns[row_anchors],
        static_inputs=split_static,
    )


def _build_prepared_splits(
    market: MarketSeries,
    config: RunConfig,
    *,
    exogenous: ExogenousSeries | None,
    exogenous_max_staleness_ns: int | None,
) -> tuple[tuple[ExampleSplit, ExampleSplit, ExampleSplit], int, dict[str, int]]:
    """Compute features, prefixes, targets, and sequential splits so buffers free before Normalizer.fit."""
    if market.bars <= config.window_size + config.horizon:
        raise ValueError("not enough bars for one complete example")

    train_boundary = int(market.bars * config.train_fraction)
    validation_boundary = int(market.bars * (config.train_fraction + config.validation_fraction))
    if not 0 < train_boundary < validation_boundary < market.bars:
        raise ValueError("split boundaries are invalid")
    if config.expected_interval_ns == 0 and train_boundary < 2:
        raise ValueError("training partition needs at least two bars to infer interval")
    interval = config.expected_interval_ns or infer_interval_ns(
        market.timestamp_ns[:train_boundary]
    )

    def _compute_gaps() -> tuple[np.ndarray, np.ndarray]:
        diffs = np.diff(market.timestamp_ns)
        contiguous = np.abs(diffs - interval) / float(interval) <= config.gap_tolerance
        g_prefix = _cumsum_int_with_zero((~contiguous).astype(np.int64))
        return diffs, g_prefix

    features, log_ohlc, (differences, gap_prefix) = _compute_features_with_logs(
        market, keep_logs=True, _extra_task=_compute_gaps
    )

    assert log_ohlc is not None
    wh = config.window_size + config.horizon
    count = market.bars - wh
    valid = np.empty(count, dtype=bool)
    valid[0] = gap_prefix[wh] == gap_prefix[0]
    if count > 1:
        np.equal(gap_prefix[wh + 1 : wh + count], gap_prefix[: count - 1], out=valid[1:])
    if not np.any(valid):
        raise ValueError("no gap-free examples remain")

    tr_end = max(0, min(count, train_boundary - wh))
    va_start = max(0, min(count, train_boundary))
    va_end = max(va_start, min(count, validation_boundary - wh))
    te_start = max(0, min(count, validation_boundary))

    gap_dropped_examples = {
        "train": int(tr_end - np.count_nonzero(valid[:tr_end])),
        "validation": int((va_end - va_start) - np.count_nonzero(valid[va_start:va_end])),
        "test": int((count - te_start) - np.count_nonzero(valid[te_start:])),
    }

    train_rows = np.flatnonzero(valid[:tr_end])[:: config.resolved_train_stride]
    validation_rows = (
        np.flatnonzero(valid[va_start:va_end])[:: config.resolved_evaluation_stride] + va_start
    )
    test_rows = np.flatnonzero(valid[te_start:])[:: config.resolved_evaluation_stride] + te_start
    for name, rows in (
        ("training", train_rows),
        ("validation", validation_rows),
        ("test", test_rows),
    ):
        if len(rows) == 0:
            raise ValueError(f"{name} split has no examples")

    has_multiscale = bool(
        config.rv_horizons
        or config.gk_horizons
        or config.semivariance_horizons
        or config.bv_horizons
        or config.harq_horizons
    )
    need_return_prefixes = bool(
        config.rv_horizons
        or config.semivariance_horizons
        or config.bv_horizons
        or config.harq_horizons
    )
    log_close = log_ohlc[3]
    close_returns: np.ndarray | None = None
    sq_close_returns: np.ndarray | None = None
    if need_return_prefixes or config.target_mode == "log_realized_volatility":
        close_returns = np.subtract(log_close[1:], log_close[:-1])
        sq_close_returns = close_returns * close_returns

    def _build_targets() -> np.ndarray:
        if config.target_mode == "log_realized_volatility":
            assert sq_close_returns is not None
            return _realized_vol_targets_from_sq(sq_close_returns, horizon=config.horizon)
        return np.asarray(
            log_close[config.horizon :] - log_close[: -config.horizon], dtype=np.float32
        )

    def _build_prefixes() -> _MultiscalePrefixes | None:
        if not has_multiscale:
            return None
        return _build_multiscale_prefixes(
            market,
            interval_ns=int(interval),
            need_rv=bool(config.rv_horizons or config.bv_horizons or config.harq_horizons),
            need_gk=bool(config.gk_horizons),
            need_sv=bool(config.semivariance_horizons),
            need_bv=bool(config.bv_horizons),
            need_rq=bool(config.harq_horizons),
            _log_ohlc=log_ohlc,
            _timestamp_diffs=differences,
            _close_returns=close_returns,
            _sq_close_returns=sq_close_returns,
        )

    if market.bars >= _PARALLEL_BARS_THRESHOLD and has_multiscale:
        pool = _get_shared_pool()
        f_targets = pool.submit(_build_targets)
        prefixes = _build_prefixes()
        all_targets = f_targets.result()
    else:
        prefixes = _build_prefixes()
        all_targets = _build_targets()

    windows = np.lib.stride_tricks.sliding_window_view(
        features, config.window_size, axis=0
    ).transpose(0, 2, 1)[:count]

    splits = (
        _gather_example_split(
            market,
            config,
            rows=train_rows,
            windows=windows,
            all_targets=all_targets,
            prefixes=prefixes,
            has_multiscale=has_multiscale,
            interval_ns=int(interval),
            exogenous=exogenous,
            exogenous_max_staleness_ns=exogenous_max_staleness_ns,
        ),
        _gather_example_split(
            market,
            config,
            rows=validation_rows,
            windows=windows,
            all_targets=all_targets,
            prefixes=prefixes,
            has_multiscale=has_multiscale,
            interval_ns=int(interval),
            exogenous=exogenous,
            exogenous_max_staleness_ns=exogenous_max_staleness_ns,
        ),
        _gather_example_split(
            market,
            config,
            rows=test_rows,
            windows=windows,
            all_targets=all_targets,
            prefixes=prefixes,
            has_multiscale=has_multiscale,
            interval_ns=int(interval),
            exogenous=exogenous,
            exogenous_max_staleness_ns=exogenous_max_staleness_ns,
        ),
    )
    return splits, int(interval), gap_dropped_examples


def prepare_data(
    market: MarketSeries,
    config: RunConfig,
    *,
    exogenous: ExogenousSeries | None = None,
    exogenous_max_staleness_ns: int | None = None,
) -> PreparedData:
    """Build causal windows, mode-selected targets, purged splits, and scaling."""
    splits, interval_ns, gap_dropped_examples = _build_prepared_splits(
        market,
        config,
        exogenous=exogenous,
        exogenous_max_staleness_ns=exogenous_max_staleness_ns,
    )

    eval_splits = (
        splits if config.resolved_train_stride >= config.horizon else (splits[1], splits[2])
    )
    for split in eval_splits:
        if len(split) > 1 and np.any(split.end_bar[1:] < split.target_end_bar[:-1]):
            raise ValueError("target intervals overlap after striding")
    normalizer = Normalizer.fit(
        splits[0].inputs,
        splits[0].targets,
        static_inputs=splits[0].static_inputs,
        center_targets=(config.target_mode == "log_realized_volatility"),
    )
    static_names = tuple(static_feature_names_for_config(config)) + (
        tuple(exogenous.feature_names) if exogenous is not None else ()
    )
    return PreparedData(
        *splits,
        normalizer,
        interval_ns,
        gap_dropped_examples,
        static_feature_names=static_names,
    )


def latest_window(
    market: MarketSeries,
    config: RunConfig,
    expected_interval_ns: int,
    *,
    exogenous: ExogenousSeries | None = None,
    exogenous_max_staleness_ns: int | None = None,
) -> InferenceWindow:
    """Return the latest unnormalized dynamic window and static features after gap validation."""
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
        *config.bv_horizons,
        *config.harq_horizons,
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
        static = multiscale_volatility_features(
            tail,
            rv_horizons=config.rv_horizons,
            gk_horizons=config.gk_horizons,
            semivariance_horizons=config.semivariance_horizons,
            bv_horizons=config.bv_horizons,
            harq_horizons=config.harq_horizons,
            anchors=np.array([tail.bars - 1], dtype=np.int64),
            interval_ns=expected_interval_ns,
        )[0].astype(np.float32, copy=False)
    else:
        static = np.empty(0, dtype=np.float32)
    if exogenous is not None:
        exog_static = align_exogenous_asof(
            market.timestamp_ns[-1:],
            exogenous,
            max_staleness_ns=exogenous_max_staleness_ns,
        )[0]
        static = exog_static if len(static) == 0 else np.hstack((static, exog_static))
    return InferenceWindow(inputs=window, static_inputs=static)


__all__ = [
    "DYNAMIC_FEATURES",
    "ExampleSplit",
    "ExogenousSeries",
    "FEATURE_NAMES",
    "InferenceWindow",
    "MarketSeries",
    "Normalizer",
    "PreparedData",
    "RV_VARIANCE_FLOOR",
    "align_exogenous_asof",
    "build_cross_asset_exogenous",
    "build_market_exogenous_series",
    "compute_features",
    "feature_names_for_config",
    "horizon_return_targets",
    "infer_interval_ns",
    "latest_window",
    "merge_exogenous_series",
    "multiscale_volatility_features",
    "prepare_data",
    "read_parquet",
    "realized_vol_targets",
    "static_feature_names_for_config",
    "window_feature_names_for_config",
]
