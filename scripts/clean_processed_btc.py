#!/usr/bin/env python3
"""Atomically canonicalize the canonical BTC Parquet dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

KEY = ["exchange", "symbol", "timeframe", "timestamp"]
OHLCV = ["open", "high", "low", "close", "volume"]
API = "https://api.binance.com/api/v3/klines"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_parquet_path(path: Path) -> Path:
    """Reject legacy CSV inputs rather than silently creating two data truths."""
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"BTC production data must be Parquet, got: {path}")
    return path


def normalize(df: pl.DataFrame) -> pl.DataFrame:
    missing = set(KEY + OHLCV) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = df.select(KEY + OHLCV)
    dtype = df.schema["timestamp"]
    if dtype == pl.String:
        df = df.with_columns(
            pl.col("timestamp").str.to_datetime(strict=True, time_zone="UTC")
        )
    dtype = df.schema["timestamp"]
    if dtype.time_zone is None:
        df = df.with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))
    else:
        df = df.with_columns(pl.col("timestamp").dt.convert_time_zone("UTC"))
    invalid = df.filter(
        ~pl.all_horizontal(*(pl.col(c).is_finite() for c in OHLCV))
        | (pl.min_horizontal("open", "high", "low", "close") <= 0)
        | (pl.col("volume") < 0)
        | (pl.col("high") < pl.max_horizontal("open", "close", "low"))
        | (pl.col("low") > pl.min_horizontal("open", "close", "high"))
    )
    if len(invalid):
        raise ValueError(f"{len(invalid)} invalid OHLCV rows")
    return df


def split_duplicates(df: pl.DataFrame):
    groups = df.group_by(KEY).agg(
        pl.len().alias("_rows"), pl.struct(OHLCV).n_unique().alias("_values")
    )
    conflict_keys = groups.filter(pl.col("_values") > 1).select(KEY)
    conflicts = df.join(conflict_keys, on=KEY, how="inner")
    safe = df.join(conflict_keys, on=KEY, how="anti")
    exact_removed = len(safe) - safe.unique(subset=KEY, keep="first").height
    return safe.unique(subset=KEY, keep="first"), conflicts, exact_removed


def gap_ranges(df: pl.DataFrame):
    times = df["timestamp"].sort()
    millis = times.dt.epoch("ms").to_list()
    return [
        (a + 60_000, b - 60_000)
        for a, b in zip(millis, millis[1:]) if b - a > 60_000
    ]


def format_ranges(ranges):
    return [
        {
            "start": datetime.fromtimestamp(a / 1000, timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(b / 1000, timezone.utc).isoformat(),
            "minutes": (b - a) // 60_000 + 1,
        }
        for a, b in ranges
    ]


def fetch_binance(start_ms: int, end_ms: int, sleep_seconds: float = 0.03):
    rows = []
    cursor = start_ms
    while cursor <= end_ms:
        query = urllib.parse.urlencode({
            "symbol": "BTCUSDT", "interval": "1m", "startTime": cursor,
            "endTime": end_ms, "limit": 1000,
        })
        with urllib.request.urlopen(f"{API}?{query}", timeout=30) as response:
            batch = json.load(response)
        if not batch:
            cursor += 1000 * 60_000
            continue
        rows.extend(batch)
        cursor = int(batch[-1][0]) + 60_000
        time.sleep(sleep_seconds)
    if not rows:
        return pl.DataFrame(schema={c: pl.Float64 for c in OHLCV} | {"timestamp": pl.Datetime("ms", "UTC")})
    return pl.DataFrame({
        "timestamp": [datetime.fromtimestamp(int(r[0]) / 1000, timezone.utc) for r in rows],
        "open": [float(r[1]) for r in rows], "high": [float(r[2]) for r in rows],
        "low": [float(r[3]) for r in rows], "close": [float(r[4]) for r in rows],
        "volume": [float(r[5]) for r in rows],
    }).with_columns(
        pl.lit("binance").alias("exchange"), pl.lit("BTC_USDT").alias("symbol"),
        pl.lit("1m").alias("timeframe"),
    ).select(KEY + OHLCV)


def report_frame(df: pl.DataFrame) -> dict:
    duplicate_rows = len(df) - df.select(pl.struct(KEY).n_unique()).item()
    markets = []
    for key, stream in df.partition_by(KEY[:3], as_dict=True).items():
        gaps = gap_ranges(stream.sort("timestamp"))
        markets.append({
            "exchange": key[0], "symbol": key[1], "timeframe": key[2],
            "rows": len(stream), "start": str(stream["timestamp"].min()),
            "end": str(stream["timestamp"].max()), "gap_ranges": len(gaps),
            "missing_minutes": sum((b - a) // 60_000 + 1 for a, b in gaps),
        })
    return {"rows": len(df), "duplicate_rows": duplicate_rows, "markets": markets}


def atomic_write(df: pl.DataFrame, path: Path):
    """Atomically replace one file and fsync its containing directory."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        require_parquet_path(path)
        df.write_parquet(tmp)
        os.chmod(tmp, 0o644)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # Some filesystems reject directory fsync. The rename is still
            # atomic; durability across sudden power loss is then OS-specific.
            pass
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--input", type=Path, help="canonical Parquet path (defaults under --data-dir)")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    parquet = require_parquet_path(args.input or args.data_dir / "btc_training.parquet")
    manifest_path = args.data_dir / "btc_training.audit.json"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    before_hash = sha256(parquet)
    raw = normalize(pl.read_parquet(parquet))
    before = report_frame(raw)
    clean, conflicts, exact_removed = split_duplicates(raw)
    if len(conflicts):
        raise ValueError(
            f"{len(conflicts)} conflicting duplicate rows; refusing replacement "
            "because production cleaning does not retain a quarantine copy"
        )
    unexpected = clean.filter(
        (pl.col("exchange") != "binance") | (pl.col("symbol") != "BTC_USDT")
        | (pl.col("timeframe") != "1m")
    )
    if len(unexpected):
        raise ValueError("canonical BTC Parquet contains an unexpected market")
    binance = clean
    requested = gap_ranges(binance.sort("timestamp"))
    fetched = [fetch_binance(a, b) for a, b in requested]
    fetched = pl.concat([x for x in fetched if len(x)], how="vertical") if any(len(x) for x in fetched) else binance.head(0)
    repaired, api_conflicts, _ = split_duplicates(pl.concat([binance, fetched]))
    if len(api_conflicts):
        raise ValueError("Existing Binance rows conflict with authoritative API")
    repaired = repaired.sort("timestamp")
    remaining = gap_ranges(repaired)

    output = repaired.select(KEY + OHLCV)
    after = report_frame(output)
    manifest = {
        "created_utc": stamp,
        "timestamp_semantics": (
            "timezone encoded as UTC; Binance API rows are bar-open times; "
            "original-source bar-boundary semantics remain unverified"
        ),
        "reward_policy": "removed: derived from future returns and prohibited as a causal input",
        "dataset": str(parquet),
        "before_sha256": before_hash, "before": before,
        "exact_duplicate_rows_removed": exact_removed,
        "binance_source": API,
        "binance_gap_ranges_requested": len(requested), "binance_rows_fetched": len(fetched),
        "binance_requested_ranges": format_ranges(requested),
        "binance_remaining_source_gaps": len(remaining),
        "binance_remaining_missing_minutes": sum((b-a)//60_000+1 for a,b in remaining),
        "binance_source_unavailable_ranges": format_ranges(remaining),
        "after": after,
    }
    if not args.apply:
        print(json.dumps(manifest, indent=2))
        return
    atomic_write(output, parquet)
    manifest["after_sha256"] = sha256(parquet)
    # The Parquet rename is atomic. The compact manifest is deliberately a
    # separate audit record, not a claim of two-file transactional atomicity.
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest_path)


if __name__ == "__main__":
    main()
