#!/usr/bin/env python3
"""Test mean-reversion signal across time periods and volatility regimes.

Uses walk-forward analysis to check if the signal is concentrated
in specific periods or conditions.
"""
import sys
import numpy as np
import polars as pl
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
os.environ["OMP_NUM_THREADS"] = "1"


def main():
    print("Loading BTC data...")
    df = pl.read_parquet('data/processed/btc_training.parquet')

    close = df['close'].to_numpy().astype(np.float64)
    timestamp = df['timestamp'].to_numpy()

    # Log returns
    returns = np.diff(np.log(close + 1e-10))

    # Clip extreme returns
    p01, p99 = np.percentile(returns, [0.5, 99.5])
    returns = np.clip(returns, p01, p99)

    T = len(returns)
    print(f"Total returns: {T}")

    # Check timestamp range
    if hasattr(timestamp[0], 'astype'):
        ts = timestamp
    else:
        ts = np.array([str(t) for t in timestamp])

    print(f"Timestamp range: {ts[0]} to {ts[-1]}")

    # 1. Time-period analysis: split into non-overlapping chunks
    print(f"\n{'='*70}")
    print("TIME-PERIOD ANALYSIS")
    print(f"{'='*70}")

    n_chunks = 20
    chunk_size = T // n_chunks

    print(f"{'Chunk':>6} {'Period':>25} {'Reversal Rate':>14} {'Large Move Rev':>14} {'N':>8} {'N_large':>8}")
    print("-" * 80)

    for i in range(n_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, T)
        chunk = returns[start:end]

        # Timestamp
        period = f"{ts[start][:10]}-{ts[min(end-1, T-1)][:10]}"

        # Reversal rate
        if len(chunk) < 2:
            continue
        current = chunk[:-1]
        next_r = chunk[1:]
        reversal = (np.sign(current) * np.sign(next_r) < 0).mean()

        # Large move reversal
        sigma = np.std(current)
        large_mask = np.abs(current) > 2 * sigma
        if large_mask.sum() > 10:
            large_rev = (np.sign(current[large_mask]) * np.sign(next_r[large_mask]) < 0).mean()
            n_large = large_mask.sum()
        else:
            large_rev = 0.0
            n_large = 0

        print(f"{i+1:>6} {period:>25} {reversal:>14.4f} {large_rev:>14.4f} {len(chunk):>8} {n_large:>8}")

    # 2. Volatility regime analysis
    print(f"\n{'='*70}")
    print("VOLATILITY REGIME ANALYSIS")
    print(f"{'='*70}")

    # Compute rolling realized vol
    rv_window = 60
    rv = np.array([np.std(returns[max(0,i-rv_window):i+1]) for i in range(T)])

    # Split into quintiles by vol
    vol_quintiles = np.percentile(rv[rv > 0], [20, 40, 60, 80])

    print(f"{'Vol Regime':>15} {'Reversal Rate':>14} {'Large Rev (>2s)':>16} {'N':>8} {'N_large':>8} {'Mean RV':>10}")
    print("-" * 75)

    labels = ["Low", "Low-Med", "Med", "Med-High", "High"]
    thresholds = [0] + list(vol_quintiles) + [np.inf]

    for i in range(5):
        mask = (rv >= thresholds[i]) & (rv < thresholds[i+1])
        chunk = returns[mask]

        if len(chunk) < 2:
            continue

        current = chunk[:-1]
        next_r = chunk[1:]
        reversal = (np.sign(current) * np.sign(next_r) < 0).mean()

        sigma = np.std(current)
        large_mask = np.abs(current) > 2 * sigma
        if large_mask.sum() > 10:
            large_rev = (np.sign(current[large_mask]) * np.sign(next_r[large_mask]) < 0).mean()
            n_large = large_mask.sum()
        else:
            large_rev = 0.0
            n_large = 0

        mean_rv = rv[mask].mean()
        print(f"{labels[i]:>15} {reversal:>14.4f} {large_rev:>16.4f} {len(chunk):>8} {n_large:>8} {mean_rv:>10.8f}")

    # 3. Autocorrelation by vol regime
    print(f"\n{'='*70}")
    print("AUTOCORRELATION BY VOL REGIME")
    print(f"{'='*70}")

    for i in range(5):
        mask = (rv >= thresholds[i]) & (rv < thresholds[i+1])
        chunk = returns[mask]

        if len(chunk) < 10:
            continue

        ac1 = np.corrcoef(chunk[1:], chunk[:-1])[0, 1]
        ac5 = np.corrcoef(chunk[5:], chunk[:-5])[0, 1] if len(chunk) > 5 else 0
        ac10 = np.corrcoef(chunk[10:], chunk[:-10])[0, 1] if len(chunk) > 10 else 0

        print(f"{labels[i]:>15}: lag1={ac1:+.6f}, lag5={ac5:+.6f}, lag10={ac10:+.6f}, n={len(chunk)}")

    # 4. Rolling window autocorrelation
    print(f"\n{'='*70}")
    print("ROLLING LAG-1 AUTOCORRELATION (60-bar windows)")
    print(f"{'='*70}")

    window = 60
    step = 1000
    rolling_ac = []
    for i in range(window, T - window, step):
        w = returns[i:i+window]
        ac = np.corrcoef(w[1:], w[:-1])[0, 1]
        rolling_ac.append((i, ac))

    rolling_ac = np.array(rolling_ac)
    print(f"Mean lag-1 AC: {rolling_ac[:, 1].mean():.6f}")
    print(f"Std lag-1 AC: {rolling_ac[:, 1].std():.6f}")
    print(f"Min lag-1 AC: {rolling_ac[:, 1].min():.6f} at index {rolling_ac[:, 0][rolling_ac[:, 1].argmin()]:.0f}")
    print(f"Max lag-1 AC: {rolling_ac[:, 1].max():.6f} at index {rolling_ac[:, 0][rolling_ac[:, 1].argmax()]:.0f}")

    # Most negative AC periods
    most_neg_idx = np.argsort(rolling_ac[:, 1])[:5]
    print(f"\nMost negative AC periods:")
    for idx in most_neg_idx:
        i = int(rolling_ac[idx, 0])
        ac = rolling_ac[idx, 1]
        period = f"{ts[i][:10]} to {ts[min(i+window, T-1)][:10]}"
        print(f"  AC={ac:+.6f}, period={period}, idx={i}")

    # 5. Day-of-week analysis
    print(f"\n{'='*70}")
    print("DAY-OF-WEEK ANALYSIS")
    print(f"{'='*70}")

    try:
        # Try to extract day of week from timestamps
        ts_str = [str(t)[:10] for t in timestamp[:T]]
        from datetime import datetime
        days = [datetime.strptime(t, "%Y-%m-%d").weekday() if len(t) == 10 else -1 for t in ts_str]
        days = np.array(days)

        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

        print(f"{'Day':>12} {'Reversal Rate':>14} {'Large Rev':>14} {'N':>8}")
        print("-" * 50)

        for d in range(7):
            mask = days == d
            if mask.sum() < 100:
                continue
            chunk = returns[mask]
            current = chunk[:-1]
            next_r = chunk[1:]
            reversal = (np.sign(current) * np.sign(next_r) < 0).mean()

            sigma = np.std(current)
            large_mask = np.abs(current) > 2 * sigma
            if large_mask.sum() > 10:
                large_rev = (np.sign(current[large_mask]) * np.sign(next_r[large_mask]) < 0).mean()
            else:
                large_rev = 0.0

            print(f"{day_names[d]:>12} {reversal:>14.4f} {large_rev:>14.4f} {mask.sum():>8}")
    except Exception as e:
        print(f"Day-of-week analysis failed: {e}")


if __name__ == "__main__":
    main()
