#!/usr/bin/env python3
"""Atomically canonicalize processed BTC datasets and repair Binance gaps."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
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
        if path.suffix == ".parquet":
            df.write_parquet(tmp)
        else:
            df.write_csv(tmp, datetime_format="%Y-%m-%dT%H:%M:%SZ")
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
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    parquet = args.data_dir / "btc_training.parquet"
    csv = args.data_dir / "btc_training.csv"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = args.data_dir / "backups" / f"btc_clean_{stamp}"

    before_hashes = {p.name: sha256(p) for p in (parquet, csv)}
    p_raw, c_raw = pl.read_parquet(parquet), pl.read_csv(csv)
    before = {"parquet": report_frame(normalize(p_raw)), "csv": report_frame(normalize(c_raw))}
    p, p_conflicts, p_exact = split_duplicates(normalize(p_raw))
    c, c_conflicts, c_exact = split_duplicates(normalize(c_raw))
    conflicts = pl.concat([p_conflicts, c_conflicts]).unique()

    p_binance = p.filter((pl.col("exchange") == "binance") & (pl.col("symbol") == "BTC_USDT"))
    c_binance = c.filter((pl.col("exchange") == "binance") & (pl.col("symbol") == "BTC_USDT"))
    binance, cross_conflicts, _ = split_duplicates(pl.concat([p_binance, c_binance]))
    if len(cross_conflicts):
        raise ValueError("Parquet/CSV Binance rows conflict; refusing automatic repair")
    requested = gap_ranges(binance.sort("timestamp"))
    fetched = [fetch_binance(a, b) for a, b in requested]
    fetched = pl.concat([x for x in fetched if len(x)], how="vertical") if any(len(x) for x in fetched) else binance.head(0)
    repaired, api_conflicts, _ = split_duplicates(pl.concat([binance, fetched]))
    if len(api_conflicts):
        raise ValueError("Existing Binance rows conflict with authoritative API")
    repaired = repaired.sort("timestamp")
    remaining = gap_ranges(repaired)

    other = c.filter(~((pl.col("exchange") == "binance") & (pl.col("symbol") == "BTC_USDT")))
    out_p = repaired.select(KEY + OHLCV)
    out_c = pl.concat([repaired, other]).sort(KEY).select(KEY + OHLCV)
    after = {"parquet": report_frame(out_p), "csv": report_frame(out_c)}
    manifest = {
        "created_utc": stamp,
        "timestamp_semantics": (
            "timezone encoded as UTC; Binance API rows are bar-open times; "
            "original-source bar-boundary semantics remain unverified"
        ),
        "reward_policy": "removed: derived from future returns and prohibited as a causal input",
        "before_sha256": before_hashes, "before": before,
        "exact_duplicate_rows_removed": {"parquet": p_exact, "csv": c_exact},
        "conflicting_rows_quarantined": len(conflicts),
        "conflicting_keys_quarantined": conflicts.select(pl.struct(KEY).n_unique()).item(),
        "conflicts_by_market": conflicts.group_by(KEY[:3]).agg(
            pl.len().alias("rows"), pl.struct(KEY).n_unique().alias("keys")
        ).sort(KEY[:3]).to_dicts(),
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
    backup.mkdir(parents=True)
    for path in (parquet, csv):
        os.link(path, backup / path.name)
    backup_hashes = {
        path.name: sha256(backup / path.name) for path in (parquet, csv)
    }
    if backup_hashes != before_hashes:
        raise RuntimeError("backup hashes differ from originals; refusing replacement")
    manifest["backup_sha256"] = backup_hashes
    if len(conflicts):
        quarantine = backup / "conflicting_duplicates.parquet"
        conflicts.sort(KEY).write_parquet(quarantine)
        manifest["quarantine_sha256"] = sha256(quarantine)
    atomic_write(out_p, parquet)
    atomic_write(out_c, csv)
    manifest["after_sha256"] = {p.name: sha256(p) for p in (parquet, csv)}
    manifest["backup_dir"] = str(backup)
    (backup / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(backup / "manifest.json")


if __name__ == "__main__":
    main()
