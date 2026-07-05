#!/usr/bin/env python3
"""Regenerate data/processed/btc_training.parquet from the full raw 1m CSV.

The parquet schema is the raw OHLCV rows plus exchange/symbol/timeframe
metadata and a (currently unused by training) `reward` column computed via
BitcoinPreprocessor.compute_delayed_rewards. Training pipelines recompute
returns/targets from OHLCV directly, so the reward column is informational.

Usage:
    python scripts/regenerate_btc_parquet.py --raw-csv /path/to/binance_BTC_USDT_1m.csv
    RAW_CSV_PATH=/path/to/binance_BTC_USDT_1m.csv python scripts/regenerate_btc_parquet.py
"""
import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import BitcoinPreprocessor

DEFAULT_RAW_CSV = ROOT / "data" / "raw" / "btc_minute_data" / "binance_BTC_USDT_1m.csv"
OUT_PARQUET = ROOT / "data" / "processed" / "btc_training.parquet"

# Match process_raw_data.py data-generation defaults.
GAMMA = 0.9998
HORIZON = 549
WINDOW_SIZE = 61


def main():
    parser = argparse.ArgumentParser(description="Regenerate BTC training parquet from raw 1m CSV")
    parser.add_argument("--raw-csv", type=Path,
                        help="Path to raw Binance 1m CSV (default: $RAW_CSV_PATH or data/raw/btc_minute_data/binance_BTC_USDT_1m.csv)")
    args = parser.parse_args()

    raw_csv = args.raw_csv or Path(os.environ.get("RAW_CSV_PATH", str(DEFAULT_RAW_CSV)))
    if not raw_csv.exists():
        print(f"Error: raw CSV not found: {raw_csv}")
        print("Provide via --raw-csv or RAW_CSV_PATH env variable")
        sys.exit(1)

    print(f"Reading {raw_csv} ...")
    df = pl.read_csv(raw_csv)
    print(f"Raw rows: {len(df)}")

    expected_cols = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Raw CSV missing columns: {missing}")

    # Drop rows with non-positive OHLC (log returns require > 0); interpolate
    # zeros so compute_log_returns_ohlcv does not raise.
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    df = df.with_columns(
        [
            pl.col(c)
            .map_elements(lambda x: None if x == 0.0 else x, return_dtype=pl.Float64)
            .interpolate()
            for c in ohlcv_cols
        ]
    ).drop_nulls(subset=ohlcv_cols)
    df = df.sort("timestamp")
    print(f"After zero/null cleanup: {len(df)} rows")

    preprocessor = BitcoinPreprocessor(gamma=GAMMA, horizon=HORIZON)
    features = df.select(ohlcv_cols).to_numpy()
    returns = preprocessor.compute_log_returns_ohlcv(features)
    rewards = preprocessor.compute_delayed_rewards(returns[:, 0], WINDOW_SIZE)
    print(f"Computed rewards: {len(rewards)} (need >= {WINDOW_SIZE + HORIZON} raw rows)")

    if len(rewards) == 0:
        raise ValueError("No rewards produced; raw data too short for horizon")

    # Align: first (WINDOW_SIZE + HORIZON) rows have no valid reward; pad with 0.
    # output rows = len(rewards) + WINDOW_SIZE + HORIZON - 1  (matches raw count)
    n_out = len(rewards) + WINDOW_SIZE + HORIZON - 1
    if n_out > len(df):
        n_out = len(df)
    output_df = df.head(n_out)

    # Pad the leading WINDOW_SIZE+HORIZON-1 rows with 0.0 reward.
    pad_len = len(output_df) - len(rewards)
    reward_padded = np.concatenate([np.zeros(max(pad_len, 0), dtype=np.float64), rewards])
    reward_padded = reward_padded[: len(output_df)]

    output_df = output_df.with_columns(
        pl.Series("reward", reward_padded).cast(pl.Float64),
        pl.lit("binance").alias("exchange"),
        pl.lit("BTC_USDT").alias("symbol"),
        pl.lit("1m").alias("timeframe"),
    )

    # Match existing column order.
    output_df = output_df.select(
        ["timestamp", "open", "high", "low", "close", "volume",
         "exchange", "symbol", "timeframe", "reward"]
    )

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    output_df.write_parquet(OUT_PARQUET)
    print(f"Wrote {OUT_PARQUET} rows={len(output_df)}")
    print("Schema:", output_df.schema)


if __name__ == "__main__":
    main()
