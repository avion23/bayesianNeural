"""Causal market-data validation and chronological splitting utilities."""

from __future__ import annotations

import numpy as np
import polars as pl


MARKET_COLUMNS = ("exchange", "symbol", "timeframe")


def read_parquet_market_data(
    path, *, tail_rows: int | None = None,
    exchange: str | None = None, symbol: str | None = None,
) -> pl.DataFrame:
    """Read canonical market data with a validated bounded tail.

    Eagerly reading the complete Parquet before taking a bounded CMA subset
    needlessly materializes every OHLCV row. Identity columns are scanned first
    to prove the filtered plan contains one market; the tail is then applied
    before OHLCV materialization.
    """
    path = str(path)
    if not path.lower().endswith(".parquet"):
        raise ValueError(f"Production market data must be Parquet, got: {path}")
    if tail_rows is not None and tail_rows <= 0:
        raise ValueError("tail_rows must be positive or None")
    scan = pl.scan_parquet(path)
    schema = scan.collect_schema()
    for column, value in (("exchange", exchange), ("symbol", symbol)):
        if value is not None:
            if column not in schema:
                raise ValueError(f"{column} filter requested but column is absent")
            scan = scan.filter(pl.col(column) == value)
    if tail_rows is not None:
        market_columns = [column for column in MARKET_COLUMNS if column in schema]
        if market_columns:
            counts = scan.select(
                *(pl.col(column).n_unique().alias(column) for column in market_columns)
            ).collect(engine="streaming").row(0)
            if any(count != 1 for count in counts):
                raise ValueError(
                    "Bounded tail selection requires one market stream; "
                    "filter exchange/symbol before applying tail_rows"
                )
        scan = scan.tail(tail_rows)
    return scan.collect()


def timestamp_column(df: pl.DataFrame) -> str:
    for name in ("timestamp", "time", "open_time"):
        if name in df.columns:
            return name
    raise ValueError("Market data must contain timestamp, time, or open_time")


def canonicalize_market_data(
    df: pl.DataFrame,
    *,
    exchange: str | None = None,
    symbol: str | None = None,
    require_single_market: bool = True,
) -> pl.DataFrame:
    """Validate OHLCV bars and return one strictly ordered market stream.

    Naive timestamp strings are treated as UTC by convention; source files do
    not carry enough metadata to prove whether they denote bar open or close.
    The convention must therefore be recorded by the data producer.
    """
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Market data missing columns: {sorted(missing)}")

    ts_col = timestamp_column(df)
    if exchange is not None:
        if "exchange" not in df.columns:
            raise ValueError("exchange filter requested but column is absent")
        df = df.filter(pl.col("exchange") == exchange)
    if symbol is not None:
        if "symbol" not in df.columns:
            raise ValueError("symbol filter requested but column is absent")
        df = df.filter(pl.col("symbol") == symbol)
    if len(df) == 0:
        raise ValueError("Market filters selected no rows")

    if df.schema[ts_col] == pl.String:
        df = df.with_columns(
            pl.col(ts_col).str.to_datetime(strict=True, time_zone="UTC").alias(ts_col)
        )
    elif not isinstance(df.schema[ts_col], pl.datatypes.Datetime):
        if df.schema[ts_col].is_integer():
            unit = "ms" if abs(int(df[ts_col][0])) >= 10**11 else "s"
            df = df.with_columns(pl.from_epoch(pl.col(ts_col), time_unit=unit).alias(ts_col))
        else:
            raise ValueError(f"Unsupported timestamp dtype: {df.schema[ts_col]}")

    market_cols = [c for c in MARKET_COLUMNS if c in df.columns]
    if require_single_market and market_cols:
        n_markets = df.select(pl.struct(market_cols).n_unique()).item()
        if n_markets != 1:
            raise ValueError(
                f"Found {n_markets} market streams; filter exchange/symbol before training"
            )

    numeric = ["open", "high", "low", "close", "volume"]
    bad = df.select(
        (~pl.all_horizontal(*(pl.col(c).is_finite() for c in numeric))).any().alias("nonfinite"),
        (pl.min_horizontal("open", "high", "low", "close") <= 0).any().alias("nonpositive"),
        (pl.col("volume") < 0).any().alias("negative_volume"),
        (pl.col("high") < pl.max_horizontal("open", "close", "low")).any().alias("bad_high"),
        (pl.col("low") > pl.min_horizontal("open", "close", "high")).any().alias("bad_low"),
    ).row(0)
    if any(bad):
        raise ValueError("Market data contains non-finite, non-positive, negative-volume, or invalid OHLC bars")

    key = market_cols + [ts_col]
    duplicates = len(df) - df.select(pl.struct(key).n_unique()).item()
    if duplicates:
        raise ValueError(f"Market data contains {duplicates} duplicate market timestamps")
    return df.sort(key)


def purged_chronological_split(
    df: pl.DataFrame,
    *,
    train_fraction: float,
    lookback: int,
    horizon: int,
    embargo: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split on unique timestamps with a full lookback+horizon purge."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between zero and one")
    if min(lookback, horizon, embargo) < 0:
        raise ValueError("lookback, horizon, and embargo must be non-negative")
    ts_col = timestamp_column(df)
    times = df[ts_col].unique(maintain_order=True).sort()
    split = int(len(times) * train_fraction)
    purge = lookback + horizon + embargo
    train_end = split - purge
    if train_end <= 0 or split >= len(times):
        raise ValueError("Not enough unique timestamps for requested split and purge")
    train_cutoff = times[train_end]
    val_cutoff = times[split]
    train = df.filter(pl.col(ts_col) < train_cutoff)
    validation = df.filter(pl.col(ts_col) >= val_cutoff)
    if len(train) == 0 or len(validation) == 0:
        raise ValueError("Chronological split produced an empty partition")
    return train, validation


def contiguous_target_mask(
    df: pl.DataFrame,
    *,
    lookback: int,
    horizon: int,
    target_count: int,
    expected_interval_seconds: int = 60,
) -> np.ndarray:
    """Mark targets whose complete feature and future-return span has no gap."""
    ts = df[timestamp_column(df)].to_numpy().astype("datetime64[s]").astype(np.int64)
    width = lookback + horizon
    if width <= 0 or target_count <= 0:
        return np.zeros(max(target_count, 0), dtype=bool)
    bad = np.diff(ts) != expected_interval_seconds
    if len(bad) < width:
        return np.zeros(target_count, dtype=bool)
    # Prefix sums preserve the convolution result while making the operation
    # O(n), rather than O(n * (lookback + horizon)).
    prefix = np.empty(len(bad) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(bad, dtype=np.int64, out=prefix[1:])
    counts = prefix[width:] - prefix[:-width]
    valid = counts == 0
    if len(valid) < target_count:
        raise ValueError("Target count is inconsistent with timestamps/lookback/horizon")
    return valid[:target_count]
