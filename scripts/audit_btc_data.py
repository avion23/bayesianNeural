#!/usr/bin/env python3
"""Reproducible BTC data audit and bounded causal walk-forward baselines."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl


def quality(path: Path) -> dict:
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"BTC audit requires Parquet input, got: {path}")
    lf = pl.scan_parquet(path)
    schema = {k: str(v) for k, v in lf.collect_schema().items()}
    keys = [c for c in ("exchange", "symbol", "timeframe", "timestamp") if c in schema]
    row = lf.select(
        pl.len().alias("rows"),
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        (pl.len() - pl.struct(keys).n_unique()).alias("duplicate_market_bars"),
        (pl.min_horizontal("open", "high", "low", "close") <= 0).sum().alias("nonpositive_prices"),
        (pl.col("volume") < 0).sum().alias("negative_volume"),
        (pl.col("high") < pl.max_horizontal("open", "close", "low")).sum().alias("invalid_high"),
        (pl.col("low") > pl.min_horizontal("open", "close", "high")).sum().alias("invalid_low"),
        (~pl.all_horizontal(*(pl.col(c).is_finite() for c in ("open", "high", "low", "close", "volume")))).sum().alias("nonfinite_ohlcv"),
        (pl.col("volume") == 0).sum().alias("zero_volume"),
    ).collect().to_dicts()[0]
    markets = lf.group_by([c for c in ("exchange", "symbol") if c in schema]).agg(
        pl.len().alias("rows"), pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
    ).sort([c for c in ("exchange", "symbol") if c in schema]).collect().to_dicts()
    groups = [c for c in ("exchange", "symbol", "timeframe") if c in schema]
    timestamp_dtype = lf.collect_schema()["timestamp"]
    timestamp = (
        pl.col("timestamp").str.to_datetime(strict=True, time_zone="UTC")
        if timestamp_dtype == pl.String else pl.col("timestamp")
    )
    temporal = lf.with_columns(timestamp.alias("_timestamp"))
    order_violations = temporal.select(
        (pl.col("_timestamp").diff().over(groups).dt.total_seconds() < 0).sum()
    ).collect().item()
    intervals = (temporal.unique(subset=groups + ["timestamp"])
                 .sort(groups + ["_timestamp"])
                 .with_columns(pl.col("_timestamp").diff().over(groups).dt.total_seconds().alias("_dt")))
    gap = intervals.select(
        (pl.col("_dt") > 60).sum().alias("missing_intervals"),
        pl.col("_dt").max().alias("max_gap_seconds"),
    ).collect().to_dicts()[0]
    returns = (temporal.sort(groups + ["_timestamp"])
               .with_columns(pl.col("close").log().diff().over(groups).alias("_return")))
    extremes = returns.select(
        pl.col("_return").abs().max().alias("max_abs_log_return"),
        pl.col("_return").abs().quantile(.9999).alias("p9999_abs_log_return"),
    ).collect().to_dicts()[0]
    return {"path": str(path), "schema": schema, **row, "markets": markets,
            "out_of_order_within_market": order_violations, **gap, **extremes}


def _features(df: pl.DataFrame, horizon: int):
    close = df["close"].to_numpy()
    op = df["open"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    vol = df["volume"].to_numpy()
    r = np.diff(np.log(close))
    vr = np.diff(np.log(np.maximum(vol, 1e-12)))
    end = len(r) - horizon + 1
    starts = np.arange(60, end)
    x = np.column_stack([
        r[starts - 1],
        [r[i - 5:i].sum() for i in starts],
        [r[i - 15:i].sum() for i in starts],
        [r[i - 60:i].sum() for i in starts],
        (close[starts] - op[starts]) / op[starts],
        (high[starts] - np.maximum(close[starts], op[starts])) / op[starts],
        (np.minimum(close[starts], op[starts]) - low[starts]) / op[starts],
        vr[starts - 1],
    ])
    y = np.array([r[i:i + horizon].sum() > 0 for i in starts], dtype=np.float64)
    return x, y


def _fit_logistic(x, y, ridge=1.0, iterations=30):
    x = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(x.shape[1])
    penalty = np.diag([0.0] + [ridge] * (x.shape[1] - 1))
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = x.T @ (x * (p * (1 - p))[:, None]) + penalty
        g = x.T @ (p - y) + penalty @ w
        w -= np.linalg.solve(h + np.eye(len(w)) * 1e-8, g)
    return w


def _metrics(y, p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(
        (bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean())
        for b in range(10) if np.any(bins == b)
    )
    return {"n": len(y), "accuracy": float(((p >= .5) == y).mean()),
            "log_loss": float(-(y*np.log(p)+(1-y)*np.log(1-p)).mean()),
            "brier": float(np.mean((p-y)**2)), "ece_10": float(ece)}


def baselines(path: Path, exchange: str, symbol: str, rows: int, horizon: int, seed: int):
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"BTC baselines require Parquet input, got: {path}")
    df = pl.read_parquet(path).filter((pl.col("exchange") == exchange) & (pl.col("symbol") == symbol)).tail(rows)
    df = df.sort("timestamp").unique(subset=["exchange", "symbol", "timeframe", "timestamp"], keep="none")
    x, y = _features(df, horizon)
    folds = []
    n = len(y)
    block = n // 5
    for i in range(3):
        train_end = block * (i + 1)
        val_start = train_end + 60 + horizon
        val_end = min(val_start + block, n)
        if val_end <= val_start:
            continue
        mu, sd = x[:train_end].mean(0), x[:train_end].std(0) + 1e-8
        tx, vx = (x[:train_end]-mu)/sd, (x[val_start:val_end]-mu)/sd
        prior = float(y[:train_end].mean())
        w = _fit_logistic(tx, y[:train_end])
        lp = 1/(1+np.exp(-np.clip(np.column_stack([np.ones(len(vx)), vx])@w, -30, 30)))
        folds.append({"fold": i + 1, "constant_prior": _metrics(y[val_start:val_end], np.full(len(vx), prior)),
                      "lag_sign": _metrics(y[val_start:val_end], (vx[:, 0] >= 0)*.98+.01),
                      "ridge_logistic": _metrics(y[val_start:val_end], lp)})
    return {"selection": {"exchange": exchange, "symbol": symbol, "tail_rows": len(df),
                          "horizon_minutes": horizon, "max_lookback_minutes": 60,
                          "purge_minutes": 60+horizon, "seed": seed}, "folds": folds}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--exchange", default="binance")
    p.add_argument("--symbol", default="BTC_USDT")
    p.add_argument("--rows", type=int, default=50000)
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = {"quality": [quality(a.primary)], "reward_policy":
              "Prohibited: generated from future returns and not a causal input."}
    result["bounded_walk_forward"] = baselines(
        a.primary, a.exchange, a.symbol, a.rows, a.horizon, a.seed
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(a.output)


if __name__ == "__main__":
    main()
