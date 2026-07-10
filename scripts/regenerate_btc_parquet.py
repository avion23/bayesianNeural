#!/usr/bin/env python3
"""Regenerate the canonical BTC OHLCV Parquet from a raw Binance CSV.

The output intentionally excludes all derived targets. Training constructs the
causal forward-return target from OHLCV after chronological splitting.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.clean_processed_btc import KEY, OHLCV, atomic_write, normalize, split_duplicates


DEFAULT_RAW_CSV = ROOT / "data" / "raw" / "btc_minute_data" / "binance_BTC_USDT_1m.csv"
OUT_PARQUET = ROOT / "data" / "processed" / "btc_training.parquet"


def regenerate(raw_csv: Path, output: Path) -> pl.DataFrame:
    if raw_csv.suffix.lower() != ".csv":
        raise ValueError("raw Binance source must be CSV")
    frame = pl.read_csv(raw_csv)
    missing = {"timestamp", *OHLCV} - set(frame.columns)
    if missing:
        raise ValueError(f"raw CSV missing columns: {sorted(missing)}")
    frame = frame.with_columns(
        pl.lit("binance").alias("exchange"),
        pl.lit("BTC_USDT").alias("symbol"),
        pl.lit("1m").alias("timeframe"),
    )
    frame = normalize(frame).sort("timestamp")
    frame, conflicts, _ = split_duplicates(frame)
    if len(conflicts):
        raise ValueError("raw CSV contains conflicting duplicate BTC bars")
    frame = frame.sort("timestamp").select(KEY + OHLCV)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(frame, output)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate canonical BTC OHLCV Parquet")
    parser.add_argument(
        "--raw-csv", type=Path,
        help="raw Binance CSV (default: $RAW_CSV_PATH or project raw sample)",
    )
    parser.add_argument("--output", type=Path, default=OUT_PARQUET)
    args = parser.parse_args()
    raw_csv = args.raw_csv or Path(os.environ.get("RAW_CSV_PATH", str(DEFAULT_RAW_CSV)))
    if not raw_csv.exists():
        parser.error(f"raw CSV not found: {raw_csv}")
    frame = regenerate(raw_csv, args.output)
    print(f"Wrote {args.output} rows={len(frame)} schema={frame.schema}")


if __name__ == "__main__":
    main()
