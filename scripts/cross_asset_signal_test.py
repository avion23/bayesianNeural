#!/usr/bin/env python3
"""Test cross-asset features for mean reversion prediction.

Hypothesis: Cross-asset signals (BTC-ETH ratio, lead-lag,
correlation regime) may contain predictive information not
present in single-asset OHLCV.
"""
import sys
import numpy as np
import polars as pl
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
os.environ["OMP_NUM_THREADS"] = "1"


def load_all_assets():
    """Load BTC and ETH data, inner-join on timestamp."""
    btc = pl.read_parquet('data/processed/btc_training.parquet')
    eth = pl.read_csv('data/processed/ethusdt_training.csv')

    # Normalize timestamp columns to comparable strings
    # BTC: "2018-01-01 00:00:00"  -> "2018-01-01T00:00:00"
    btc = btc.with_columns(
        pl.col("timestamp").str.replace_all(" ", "T").alias("ts")
    )
    # ETH: "2017-12-31T23:00:00.000000" -> "2017-12-31T23:00:00"
    eth = eth.with_columns(
        pl.col("open_time").str.slice(0, 19).alias("ts")
    )

    # Inner join on aligned timestamps
    joined = btc.select(["ts", "close"]).join(
        eth.select(["ts", "close"]),
        on="ts", how="inner", suffix="_eth",
    )

    print(f"BTC raw: {len(btc)} rows, ETH raw: {len(eth)} rows")
    print(f"Joined: {len(joined)} rows")
    print(f"BTC close range: {btc['close'].min():.2f} - {btc['close'].max():.2f}")
    print(f"ETH close range: {eth['close'].min():.2f} - {eth['close'].max():.2f}")

    return joined


def compute_cross_asset_features(btc_ret, eth_ret, window=60):
    """Compute cross-asset features.

    Features:
    0: btc_return
    1: eth_return
    2: btc_eth_ratio_change
    3: btc_eth_corr_20
    4: btc_eth_corr_60
    5: eth_lead_1 (ETH return lagged by 1 bar)
    6: eth_lead_5 (ETH return lagged by 5 bars)
    7: btc_vol_20
    8: eth_vol_20
    9: vol_ratio (BTC vol / ETH vol)
    10: btc_eth_dispersion
    11: btc_eth_spread_change
    """
    T = len(btc_ret)
    eps = 1e-10

    features = np.zeros((T, 12), dtype=np.float32)

    features[:, 0] = btc_ret
    features[:, 1] = eth_ret

    # BTC/ETH ratio change
    btc_price = np.exp(np.cumsum(btc_ret))
    eth_price = np.exp(np.cumsum(eth_ret))
    ratio = btc_price / (eth_price + eps)
    ratio_change = np.diff(ratio, prepend=ratio[0]) / (ratio + eps)
    features[:, 2] = ratio_change

    # Rolling correlation (20-bar)
    for i in range(window, T):
        w_btc = btc_ret[i - window:i]
        w_eth = eth_ret[i - window:i]
        if np.std(w_btc) > eps and np.std(w_eth) > eps:
            features[i, 3] = np.corrcoef(w_btc, w_eth)[0, 1]

    # Rolling correlation (60-bar)
    for i in range(60, T):
        w_btc = btc_ret[i - 60:i]
        w_eth = eth_ret[i - 60:i]
        if np.std(w_btc) > eps and np.std(w_eth) > eps:
            features[i, 4] = np.corrcoef(w_btc, w_eth)[0, 1]

    # ETH lead (lagged ETH returns)
    features[1:, 5] = eth_ret[:-1]    # ETH t-1
    features[5:, 6] = eth_ret[:-5]    # ETH t-5

    # Realized vol (20-bar)
    for i in range(20, T):
        features[i, 7] = np.std(btc_ret[i - 20:i])
        features[i, 8] = np.std(eth_ret[i - 20:i])

    features[:, 9] = features[:, 7] / (features[:, 8] + eps)

    # Dispersion: |BTC return - ETH return|
    features[:, 10] = np.abs(btc_ret - eth_ret)

    # Spread change: diff of (BTC - ETH)
    spread = btc_ret - eth_ret
    features[1:, 11] = np.diff(spread)

    return features


def run_logistic_test(features, targets, current_returns, name=""):
    """Run logistic regression and report results."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    valid = (
        np.isfinite(features).all(axis=1)
        & np.isfinite(targets)
        & np.isfinite(current_returns)
    )
    features = features[valid]
    targets = targets[valid]
    current_returns = current_returns[valid]

    split = int(0.8 * len(features))
    X_train, X_test = features[:split], features[split:]
    y_train, y_test = targets[:split], targets[split:]
    r_test = current_returns[split:]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-10
    X_train_s = (X_train - mean) / std
    X_test_s = (X_test - mean) / std

    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(X_train_s, y_train)
    preds = lr.predict(X_test_s)

    overall = accuracy_score(y_test, preds)
    base = y_test.mean()

    print(f"\n{name}")
    print(f"  Overall: accuracy={overall:.4f}, base={base:.4f}, lift={overall - base:+.4f}")

    sigma = np.std(r_test)
    for label, low, high in [("large >1σ", 1, 2), ("large >2σ", 2, 3), ("extreme >3σ", 3, 999)]:
        mask = (np.abs(r_test) >= low * sigma) & (np.abs(r_test) < high * sigma)
        if mask.sum() > 10:
            acc = accuracy_score(y_test[mask], preds[mask])
            print(f"  {label}: accuracy={acc:.4f}, n={mask.sum()}")

    # Feature importance
    coefs = lr.coef_[0]
    feature_names_12 = [
        "btc_return", "eth_return", "ratio_change", "corr_20", "corr_60",
        "eth_lead_1", "eth_lead_5", "btc_vol_20", "eth_vol_20", "vol_ratio",
        "dispersion", "spread_change"
    ]
    if len(coefs) == 12:
        feature_names = feature_names_12
    elif len(coefs) == 6:
        feature_names = [
            "btc_ret", "btc_ret_t1", "btc_ret_t5", "btc_ret_t10",
            "btc_vol20", "btc_vol60",
        ]
    else:
        feature_names = [f"f{i}" for i in range(len(coefs))]
        # Use the 12 cross-asset names for the cross-asset portion
        for i, n in enumerate(feature_names_12):
            if i < len(coefs):
                feature_names[i] = n
    print(f"  Top features by |coef|:")
    sorted_idx = np.argsort(np.abs(coefs))[::-1]
    for i in sorted_idx[:5]:
        name = feature_names[i] if i < len(feature_names) else f"f{i}"
        print(f"    {name}: {coefs[i]:+.4f}")

    return overall


def main():
    print("Loading data...")
    joined = load_all_assets()

    btc_close = joined['close'].to_numpy().astype(np.float64)
    eth_close = joined['close_eth'].to_numpy().astype(np.float64)

    # Log returns
    btc_ret = np.diff(np.log(btc_close + 1e-10))
    eth_ret = np.diff(np.log(eth_close + 1e-10))

    # Clip extreme returns (0.5% / 99.5%)
    for arr in [btc_ret, eth_ret]:
        p01, p99 = np.percentile(arr, [0.5, 99.5])
        arr[:] = np.clip(arr, p01, p99)

    T = min(len(btc_ret), len(eth_ret))
    btc_ret = btc_ret[:T]
    eth_ret = eth_ret[:T]

    print(f"Aligned returns: {T}")
    print(f"BTC return stats: mean={btc_ret.mean():.6f}, std={btc_ret.std():.6f}")
    print(f"ETH return stats: mean={eth_ret.mean():.6f}, std={eth_ret.std():.6f}")
    print(f"BTC-ETH correlation: {np.corrcoef(btc_ret, eth_ret)[0, 1]:.4f}")

    # Target: next-bar reversal of BTC
    targets = (np.sign(btc_ret[:-1]) * np.sign(btc_ret[1:]) < 0).astype(np.float32)
    current = btc_ret[:-1]
    btc_ret = btc_ret[1:]
    eth_ret = eth_ret[1:]
    T -= 1

    print(f"Target reversal rate: {targets.mean():.4f}")

    # Test 1: BTC-only features (baseline)
    btc_vol20 = np.array([np.std(btc_ret[max(0, i - 20):i + 1]) for i in range(T)])
    btc_vol60 = np.array([np.std(btc_ret[max(0, i - 60):i + 1]) for i in range(T)])
    btc_features = np.column_stack([
        btc_ret,
        np.roll(btc_ret, 1), np.roll(btc_ret, 5), np.roll(btc_ret, 10),
        btc_vol20, btc_vol60,
    ])
    btc_features = btc_features[60:]
    targets_btc = targets[60:]
    current_btc = current[60:]
    run_logistic_test(btc_features, targets_btc, current_btc, "BTC-only features (baseline)")

    # Test 2: Cross-asset features
    cross_features = compute_cross_asset_features(btc_ret, eth_ret, window=60)
    cross_features = cross_features[60:]
    targets_cross = targets[60:]
    current_cross = current[60:]
    run_logistic_test(cross_features, targets_cross, current_cross, "Cross-asset features (12)")

    # Test 3: Combined (BTC + cross-asset)
    combined = np.column_stack([btc_features, cross_features])
    run_logistic_test(combined, targets_cross, current_cross, "Combined features (18)")

    # Test 4: Simple direction prediction (not reversal)
    direction = (btc_ret > 0).astype(np.float32)
    print("\n--- DIRECTION PREDICTION (not reversal) ---")
    run_logistic_test(cross_features, direction[60:], current_cross, "Cross-asset → direction")


if __name__ == "__main__":
    main()
