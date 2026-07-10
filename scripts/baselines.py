#!/usr/bin/env python3
"""Baseline trading strategies for comparison with BNN model.

Includes:
1. Always-long (buy-and-hold)
2. Momentum strategies
3. Mean reversion
4. Random strategy
5. HAR-RV (Corsi 2009) volatility forecast
"""

import sys
import os
import json
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_data(path):
    """Load BTC data and compute forward returns."""
    if not str(path).lower().endswith(".parquet"):
        raise ValueError(f"BTC baselines require Parquet input, got: {path}")
    df = pl.read_parquet(path)
    prices = df["close"].to_numpy().astype(np.float32)
    returns = np.diff(np.log(prices))
    return prices, returns


def always_long(returns, fee_bps=0.0):
    """Always go long. Baseline: buy and hold."""
    fee = fee_bps / 10000
    gross = np.sum(returns)
    net = gross - fee  # one trade
    return {"strategy": "always_long", "gross_return": float(gross), "net_return": float(net), "turnover": 1.0}


def momentum(returns, window=60, fee_bps=0.0):
    """Go long if rolling momentum is positive, else cash."""
    fee = fee_bps / 10000
    cumret = np.cumsum(returns)
    momentum_signal = np.zeros(len(returns), dtype=bool)
    for i in range(window, len(returns)):
        momentum_signal[i] = cumret[i] - cumret[i - window] > 0

    trades = np.diff(momentum_signal.astype(int))
    n_trades = np.sum(np.abs(trades) > 0)

    active_returns = returns[momentum_signal]
    gross = np.sum(active_returns)
    net = gross - fee * n_trades
    coverage = np.mean(momentum_signal)

    correct = np.sum((returns[momentum_signal] > 0).astype(float))
    total_active = np.sum(momentum_signal)
    dir_acc = correct / total_active if total_active > 0 else 0.5

    return {
        "strategy": f"momentum_{window}",
        "gross_return": float(gross),
        "net_return": float(net),
        "turnover": float(n_trades),
        "coverage": float(coverage),
        "directional_accuracy": float(dir_acc),
    }


def random_strategy(returns, n_trades=100, fee_bps=0.0, seed=42):
    """Random long/short positions."""
    rng = np.random.RandomState(seed)
    fee = fee_bps / 10000
    signal = rng.choice([-1, 0, 1], size=len(returns), p=[0.25, 0.5, 0.25])
    active_returns = returns[signal != 0]
    trades = np.sum(np.abs(np.diff(signal.astype(int))) > 0)

    gross = np.sum(active_returns * np.sign(signal[signal != 0]))
    net = gross - fee * trades
    coverage = np.mean(signal != 0)

    return {
        "strategy": "random",
        "gross_return": float(gross),
        "net_return": float(net),
        "turnover": float(trades),
        "coverage": float(coverage),
    }


def mean_reversion(returns, window=20, fee_bps=0.0):
    """Go short when price is above rolling mean, long when below."""
    fee = fee_bps / 10000
    cumret = np.cumsum(returns)
    signal = np.zeros(len(returns), dtype=int)
    for i in range(window, len(returns)):
        mean_price = cumret[i] - cumret[i - window] / window
        signal[i] = -1 if returns[i] > mean_price else 1

    active_returns = returns[signal != 0]
    trades = np.sum(np.abs(np.diff(signal.astype(int))) > 0)
    gross = np.sum(active_returns * signal[signal != 0])
    net = gross - fee * trades
    coverage = np.mean(signal != 0)

    return {
        "strategy": "mean_reversion",
        "gross_return": float(gross),
        "net_return": float(net),
        "turnover": float(trades),
        "coverage": float(coverage),
    }


def compute_qlike(targets, predictions):
    """Compute quasi-likelihood loss: log(pred) + true/pred.

    Standard volatility forecast loss (Corsi 2009).
    """
    pred = np.clip(predictions, 1e-20, None)
    true = np.clip(targets, 1e-20, None)
    return float(np.mean(np.log(pred) + true / pred))


def compute_har_rv_features(rv_series, min_obs=22):
    """Build HAR-RV features from a daily RV time series.

    Returns DataFrame with columns: RV_d, RV_w, RV_m and target RV_next.
    """
    df = pd.DataFrame({"rv": rv_series})
    df["RV_d"] = df["rv"]
    df["RV_w"] = df["rv"].rolling(5, min_periods=1).mean()
    df["RV_m"] = df["rv"].rolling(22, min_periods=1).mean()
    df["RV_next"] = df["rv"].shift(-1)
    df = df.dropna().reset_index(drop=True)
    df = df.iloc[min_obs:].reset_index(drop=True)
    return df


def har_rv_baseline(parquet_path="data/processed/btc_training.parquet"):
    """HAR-RV baseline (Corsi 2009).

    Reads 1-minute OHLCV from parquet, computes realized volatility,
    builds HAR features, and fits Ridge regression.
    Returns metrics dict.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    print(f"\n--- HAR-RV Baseline (Corsi 2009) ---")
    print(f"Loading: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"  Loaded {len(df)} rows")

    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()

    close = df["close"].astype(np.float64)
    log_returns = np.log(close / close.shift(1)).dropna()

    daily_date = log_returns.index.floor("D")
    rv_daily = (log_returns ** 2).groupby(daily_date).sum()

    print(f"  Daily RV series: {len(rv_daily)} days")

    har_df = compute_har_rv_features(rv_daily)
    print(f"  HAR dataset: {len(har_df)} samples")

    feature_cols = ["RV_d", "RV_w", "RV_m"]
    X = har_df[feature_cols].values
    y = har_df["RV_next"].values

    n = len(X)
    split = int(n * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"  Train: {split} days, Test: {n - split} days")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_s, y_train)
    predictions = ridge.predict(X_test_s)
    predictions = np.clip(predictions, 0, None)

    print(f"  Ridge coefficients:")
    for name, coef in zip(feature_cols, ridge.coef_):
        print(f"    {name}: {coef:.8f}")

    # Metrics
    corr = float(np.corrcoef(y_test, predictions)[0, 1]) if np.std(y_test) > 1e-10 else 0.0

    mean_rv = np.mean(y_train)
    true_dir = np.sign(y_test - mean_rv)
    pred_dir = np.sign(predictions - mean_rv)
    valid = (true_dir != 0) & (pred_dir != 0)
    dir_acc = float(np.mean(true_dir[valid] == pred_dir[valid])) if valid.sum() > 0 else 0.5

    qlike = compute_qlike(y_test, predictions)
    mse = float(np.mean((y_test - predictions) ** 2))
    ss_res = np.sum((y_test - predictions) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_train)) ** 2)
    r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    metrics = {
        "model": "HAR-RV",
        "correlation": corr,
        "directional_accuracy": dir_acc,
        "qlike": qlike,
        "mse": mse,
        "r_squared": r_squared,
        "n_train": split,
        "n_test": n - split,
        "coefficients": {name: float(coef) for name, coef in zip(feature_cols, ridge.coef_)},
    }

    print(f"\n  HAR-RV Results:")
    print(f"    Correlation:    {corr:.4f}")
    print(f"    Dir Accuracy:   {dir_acc:.4f}")
    print(f"    QLIKE:          {qlike:.4f}")
    print(f"    R-squared:      {r_squared:.4f}")
    print(f"    MSE:            {mse:.2e}")

    return metrics


def run_baselines(data_path, fee_bps=4.0):
    """Run all baselines and print results."""
    prices, returns = load_data(data_path)
    print(f"Data: {len(returns)} returns, price range: ${prices.min():.0f} - ${prices.max():.0f}")
    print(f"Fee: {fee_bps} bps\n")

    strategies = [
        always_long(returns, fee_bps),
        momentum(returns, window=30, fee_bps=fee_bps),
        momentum(returns, window=60, fee_bps=fee_bps),
        momentum(returns, window=120, fee_bps=fee_bps),
        mean_reversion(returns, window=20, fee_bps=fee_bps),
        random_strategy(returns, fee_bps=fee_bps),
    ]

    print(f"{'Strategy':<20} {'Gross':>10} {'Net':>10} {'Coverage':>10} {'Dir Acc':>10}")
    print("-" * 65)
    for s in strategies:
        print(f"{s['strategy']:<20} {s['gross_return']:>10.4f} {s['net_return']:>10.4f} "
              f"{s.get('coverage', 1.0):>10.1%} {s.get('directional_accuracy', 0.5):>10.1%}")

    return strategies


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/btc_training.parquet")
    parser.add_argument("--fee-bps", type=float, default=4.0)
    args = parser.parse_args()

    # Run trading baselines
    run_baselines(args.data, args.fee_bps)

    # Run HAR-RV volatility baseline
    har_metrics = har_rv_baseline()

    # Save HAR-RV results
    os.makedirs("results", exist_ok=True)
    with open("results/har_rv_baseline.json", "w") as f:
        json.dump(har_metrics, f, indent=2)
    print(f"\nHAR-RV results saved to results/har_rv_baseline.json")
