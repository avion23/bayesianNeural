#!/usr/bin/env python3
"""Baseline trading strategies for comparison with BNN model."""

import sys
import os
import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_data(path):
    """Load BTC data and compute forward returns."""
    df = pl.read_csv(path)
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
    parser.add_argument("--data", default="data/processed/btc_training.csv")
    parser.add_argument("--fee-bps", type=float, default=4.0)
    args = parser.parse_args()
    run_baselines(args.data, args.fee_bps)
