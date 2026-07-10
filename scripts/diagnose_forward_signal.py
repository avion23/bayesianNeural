#!/usr/bin/env python3.12
"""Deterministic causal signed-feature diagnostics for forward returns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from scipy.stats import rankdata


FEATURE_NAMES = [
    "r1", "r5", "r15", "r60", "body", "upper_wick", "lower_wick",
    "ma20", "ma60", "volume_price",
]


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p)))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if not n1 or not n0:
        return float("nan")
    ranks = rankdata(p)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    group = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    result = 0.0
    for index in range(bins):
        mask = group == index
        if mask.any():
            result += mask.mean() * abs(float(y[mask].mean() - p[mask].mean()))
    return float(result)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    predicted = p >= 0.5
    positive = y == 1
    negative = ~positive
    tpr = float(predicted[positive].mean()) if positive.any() else float("nan")
    tnr = float((~predicted[negative]).mean()) if negative.any() else float("nan")
    tp = int((predicted & positive).sum())
    tn = int((~predicted & negative).sum())
    fp = int((predicted & negative).sum())
    fn = int((~predicted & positive).sum())
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": len(y),
        "balance": float(y.mean()),
        "accuracy": float(np.mean(y == predicted)),
        "balanced_accuracy": (tpr + tnr) / 2,
        "mcc": float((tp * tn - fp * fn) / denominator) if denominator else 0.0,
        "log_loss": log_loss(y, p),
        "brier": float(np.mean((y - p) ** 2)),
        "auc": roc_auc(y, p),
        "ece_10": expected_calibration_error(y, p),
    }


def discrete_mi(x: np.ndarray, y: np.ndarray, bins: int = 20) -> float:
    quantiles = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    x_bin = np.digitize(x, quantiles[1:-1])
    joint = np.zeros((len(quantiles) - 1, 2))
    for i, j in zip(x_bin, y):
        joint[i, j] += 1
    joint /= joint.sum()
    px = joint.sum(1, keepdims=True)
    py = joint.sum(0, keepdims=True)
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log(joint[mask] / (px @ py)[mask])))


def circular_block_mean_ci(
    differences: np.ndarray,
    block_size: int = 240,
    reps: int = 1000,
    seed: int = 2304,
) -> dict:
    """Fixed-length circular block bootstrap for a paired mean difference."""
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 1 or not len(differences):
        raise ValueError("differences must be a non-empty vector")
    if block_size <= 0 or reps <= 0:
        raise ValueError("block_size and reps must be positive")
    rng = np.random.default_rng(seed)
    offsets = np.arange(block_size)
    blocks = int(np.ceil(len(differences) / block_size))
    bootstrap = np.empty(reps)
    for repetition in range(reps):
        starts = rng.integers(0, len(differences), size=blocks)
        indexes = ((starts[:, None] + offsets) % len(differences)).ravel()
        bootstrap[repetition] = differences[indexes[: len(differences)]].mean()
    return {
        "mean": float(differences.mean()),
        "ci95": [float(x) for x in np.quantile(bootstrap, [0.025, 0.975])],
        "block_minutes": block_size,
        "reps": reps,
        "method": "fixed-length circular moving-block bootstrap",
    }


def build_examples(frame: pl.DataFrame, horizon: int = 10, lookback: int = 60):
    frame = frame.sort("timestamp")
    o, h, l, c, v = [
        frame[column].to_numpy().astype(float)
        for column in ["open", "high", "low", "close", "volume"]
    ]
    returns = np.r_[np.nan, np.diff(np.log(c))]
    log_volume = np.log1p(v)

    def lag_sum(k: int) -> np.ndarray:
        return np.convolve(np.nan_to_num(returns), np.ones(k), "full")[: len(c)]

    ma20 = np.convolve(c, np.ones(20) / 20, "full")[: len(c)]
    ma60 = np.convolve(c, np.ones(60) / 60, "full")[: len(c)]
    features = np.c_[
        returns, lag_sum(5), lag_sum(15), lag_sum(60), (c - o) / o,
        (h - np.maximum(o, c)) / o, (np.minimum(o, c) - l) / o,
        c / ma20 - 1, c / ma60 - 1,
        np.r_[np.nan, np.diff(log_volume)] * returns,
    ]
    future_return = np.r_[np.log(c[horizon:] / c[:-horizon]), np.full(horizon, np.nan)]

    timestamp_ns = frame["timestamp"].dt.epoch("ns").to_numpy()
    discontinuity = np.r_[False, np.diff(timestamp_ns) != 60_000_000_000]
    bad_prefix = np.r_[0, np.cumsum(discontinuity)]
    candidates = np.arange(lookback, len(c) - horizon)
    # Every close transition used by the lookback and target must be one minute.
    continuous = np.array([
        bad_prefix[i + horizon + 1] == bad_prefix[i - lookback + 1]
        for i in candidates
    ])
    valid = candidates[continuous]
    return features[valid], future_return[valid], valid


def fit_logistic(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    design = np.c_[np.ones(len(x)), x]

    def objective(weights):
        logits = design @ weights
        return np.mean(np.logaddexp(0, logits) - y * logits) + penalty * np.sum(weights[1:] ** 2)

    result = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"logistic optimization failed: {result.message}")
    return result.x


def run_diagnostic(frame: pl.DataFrame, horizon: int = 10, lookback: int = 60) -> dict:
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"market data missing columns: {sorted(missing)}")
    frame = frame.sort("timestamp")
    if frame["timestamp"].n_unique() != len(frame):
        raise ValueError("signal diagnostic requires unique market timestamps")
    invalid = frame.filter(
        ~pl.all_horizontal(*(pl.col(column).is_finite() for column in ["open", "high", "low", "close", "volume"]))
        | (pl.min_horizontal("open", "high", "low", "close") <= 0)
        | (pl.col("volume") < 0)
    )
    if len(invalid):
        raise ValueError(f"signal diagnostic found {len(invalid)} invalid OHLCV rows")
    x, future_return, raw_indexes = build_examples(frame, horizon, lookback)
    y = (future_return > 0).astype(int)
    n = len(y)
    first_boundary = int(0.70 * n)
    second_boundary = int(0.85 * n)
    purge = lookback + horizon
    train = np.arange(0, first_boundary - purge)
    validation = np.arange(first_boundary, second_boundary - purge)
    test = np.arange(second_boundary, n)
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("not enough continuous examples for purged chronological splits")

    mean = x[train].mean(0)
    std = x[train].std(0) + 1e-12
    z = (x - mean) / std
    train_balance = float(y[train].mean())
    prior = np.full(len(test), train_balance)

    logistic_candidates = {}
    for penalty in [0.001, 0.01, 0.05, 0.2, 1.0]:
        weights = fit_logistic(z[train], y[train], penalty)
        probability = expit(np.c_[np.ones(len(validation)), z[validation]] @ weights)
        logistic_candidates[penalty] = (log_loss(y[validation], probability), weights)
    logistic_penalty, (_, logistic_weights) = min(logistic_candidates.items(), key=lambda item: item[1][0])
    logistic_probability = expit(np.c_[np.ones(len(test)), z[test]] @ logistic_weights)

    ridge_candidates = {}
    train_design = np.c_[np.ones(len(train)), z[train]]
    validation_design = np.c_[np.ones(len(validation)), z[validation]]
    test_design = np.c_[np.ones(len(test)), z[test]]
    for penalty in [0.1, 1.0, 10.0, 100.0]:
        matrix = train_design.T @ train_design + penalty * np.diag([0] + [1] * z.shape[1])
        weights = np.linalg.solve(matrix, train_design.T @ future_return[train])
        scale = float(np.std(future_return[train] - train_design @ weights))
        probability = ndtr((validation_design @ weights) / scale)
        ridge_candidates[penalty] = (log_loss(y[validation], probability), weights, scale)
    ridge_penalty, (_, ridge_weights, ridge_scale) = min(ridge_candidates.items(), key=lambda item: item[1][0])
    ridge_probability = ndtr((test_design @ ridge_weights) / ridge_scale)

    clipped_logistic = np.clip(logistic_probability, 1e-12, 1 - 1e-12)
    clipped_prior = np.clip(prior, 1e-12, 1 - 1e-12)
    paired_loss = (
        -y[test] * np.log(clipped_logistic) - (1 - y[test]) * np.log(1 - clipped_logistic)
        + y[test] * np.log(clipped_prior) + (1 - y[test]) * np.log(1 - clipped_prior)
    )
    timestamps = frame["timestamp"].to_list()
    selected_timestamps = [str(timestamps[index]) for index in raw_indexes]
    return {
        "selection": {
            "rows": len(frame), "start": str(frame["timestamp"][0]),
            "end": str(frame["timestamp"][-1]), "horizon": horizon,
            "lookback": lookback, "purge": purge,
            "gap_crossing_examples_removed": len(frame) - horizon - lookback - len(y),
            "train": [selected_timestamps[train[0]], selected_timestamps[train[-1]]],
            "validation": [selected_timestamps[validation[0]], selected_timestamps[validation[-1]]],
            "test": [selected_timestamps[test[0]], selected_timestamps[test[-1]]],
        },
        "class_balance": {
            "train": train_balance, "validation": float(y[validation].mean()),
            "test": float(y[test].mean()),
        },
        "selected_hyperparameters": {
            "logistic_l2": logistic_penalty, "ridge_l2": ridge_penalty,
        },
        "feature_point_biserial": {
            name: float(np.corrcoef(z[train, i], y[train])[0, 1])
            for i, name in enumerate(FEATURE_NAMES)
        },
        "mutual_information": {
            name: discrete_mi(z[train, i], y[train])
            for i, name in enumerate(FEATURE_NAMES)
        },
        "constant": metrics(y[test], prior),
        "logistic": metrics(y[test], logistic_probability),
        "ridge_gaussian_direction": metrics(y[test], ridge_probability),
        "logloss_logistic_minus_constant_block_ci": circular_block_mean_ci(paired_loss),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--symbol", default="BTC_USDT")
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--output", type=Path, default=Path("docs/audits/forward_signal_diagnostic.json"))
    args = parser.parse_args()
    if args.parquet.suffix.lower() != ".parquet":
        raise ValueError("the production signal diagnostic accepts Parquet only")
    frame = (
        pl.read_parquet(args.parquet)
        .filter((pl.col("exchange") == args.exchange) & (pl.col("symbol") == args.symbol))
        .tail(args.rows)
        .sort("timestamp")
    )
    output = run_diagnostic(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
