"""Baseline comparison for BNN crypto prediction.

Compares BNN against:
1. Predict-zero (always predict 0)
2. AR(1) (predict last return)
3. Linear regression
4. Persistence (predict current price)

Also creates a held-out test split for final evaluation.
"""
import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def load_and_preprocess(csv_path: str):
    """Load CSV and compute log returns."""
    df = pd.read_csv(csv_path)
    prices = df[["open", "high", "low", "close", "volume"]].values.astype(np.float64)
    
    # Compute log returns (same as BitcoinPreprocessor)
    log_prices = np.log(prices + 1e-10)
    returns = np.diff(log_prices, axis=0)
    
    # Volume zero handling: forward-fill then compute returns
    vol = prices[:, 4]
    vol_returns = returns[:, 4]
    # Replace -inf (from log(0)) with 0
    vol_returns = np.where(np.isfinite(vol_returns), vol_returns, 0.0)
    returns[:, 4] = vol_returns
    
    return returns, prices


def compute_targets(returns, window_size, horizon, gamma=0.9999):
    """Compute delayed reward targets (open-to-open)."""
    open_returns = returns[:, 0]  # open-to-open log returns
    
    n_samples = len(open_returns) - window_size - horizon
    if n_samples <= 0:
        raise ValueError(f"Not enough data: {len(open_returns)} samples, need {window_size + horizon + 1}")
    
    # Compute discounted future returns
    gamma_powers = np.array([gamma ** h for h in range(horizon)])
    
    targets = np.zeros(n_samples)
    for i in range(n_samples):
        future_returns = open_returns[i + window_size + 1: i + window_size + 1 + horizon]
        targets[i] = np.sum(future_returns * gamma_powers[:len(future_returns)])
    
    return targets


def compute_features(returns, window_size):
    """Create rolling window features."""
    n_samples = len(returns) - window_size
    features = np.zeros((n_samples, window_size, returns.shape[1]))
    
    for i in range(n_samples):
        features[i] = returns[i:i + window_size]
    
    return features


def baseline_predict_zero(targets: np.ndarray) -> np.ndarray:
    """Always predict zero."""
    return np.zeros_like(targets)


def baseline_ar1(returns, window_size, n_samples):
    """Predict last observed return (AR(1))."""
    # Each sample's "last return" is returns[window_size + i]
    # But we need to align with targets which start at window_size + 1
    predictions = np.zeros(n_samples)
    for i in range(n_samples):
        predictions[i] = returns[window_size + i, 0]  # last return
    return predictions


def baseline_linear(features_flat, targets):
    """Linear regression baseline with train/test split."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    
    # Use last value of each window as features (simpler, more interpretable)
    # features_flat shape: (n_samples, window_size * n_features)
    
    n = len(targets)
    split = int(n * 0.8)
    
    X_train, X_test = features_flat[:split], features_flat[split:]
    y_train, y_test = targets[:split], targets[split:]
    
    # Standardize
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    model = LinearRegression()
    model.fit(X_train_s, y_train)
    
    predictions = model.predict(X_test_s)
    return predictions, y_test, model, scaler


def compute_metrics(targets: np.ndarray, predictions: np.ndarray, 
                     name: str, fee_bps: float = 0.0) -> dict:
    """Compute prediction and strategy metrics."""
    # Correlation
    if np.std(targets) < 1e-10 or np.std(predictions) < 1e-10:
        corr = 0.0
    else:
        corr = np.corrcoef(targets, predictions)[0, 1]
    
    # Directional accuracy
    target_dir = np.sign(targets)
    pred_dir = np.sign(predictions)
    valid = (target_dir != 0) & (pred_dir != 0)
    if valid.sum() > 0:
        dir_acc = np.mean(target_dir[valid] == pred_dir[valid])
    else:
        dir_acc = 0.5
    
    # Strategy return (simple: long if pred > 0, short if pred < 0)
    fee = fee_bps / 10000
    positions = np.sign(predictions)
    # Position changes = trades
    trades = np.abs(np.diff(positions, prepend=0))
    strategy_returns = positions * targets - trades * fee
    
    gross_return = np.sum(targets[positions != 0] * positions[positions != 0])
    total_fees = np.sum(trades) * fee
    net_return = np.sum(strategy_returns)
    
    # Sharpe ratio (annualized, assuming 1-minute bars)
    if np.std(strategy_returns) > 0:
        sharpe = np.mean(strategy_returns) / np.std(strategy_returns) * np.sqrt(525600)
    else:
        sharpe = 0.0
    
    # Coverage
    coverage = np.mean(positions != 0)
    
    return {
        "name": name,
        "correlation": corr,
        "directional_accuracy": dir_acc,
        "gross_return": gross_return,
        "net_return": net_return,
        "total_fees": total_fees,
        "sharpe": sharpe,
        "coverage": coverage,
        "n_samples": len(targets),
    }


def main():
    csv_path = "data/processed/btc_training.csv"
    
    # Config (matching best CMA result)
    window_size = 23
    horizon = 152
    gamma = 0.6176
    
    print(f"Loading {csv_path}...")
    returns, prices = load_and_preprocess(csv_path)
    print(f"Returns shape: {returns.shape}")
    
    print(f"Computing targets (window={window_size}, horizon={horizon}, gamma={gamma:.4f})...")
    targets = compute_targets(returns, window_size, horizon, gamma)
    print(f"Targets shape: {targets.shape}")
    
    # Compute features (aligned with targets)
    print("Computing features...")
    # features start at index 0, targets start at index 0
    # Both have the same number of samples: len(returns) - window_size - horizon
    n_samples = len(targets)
    features = np.zeros((n_samples, window_size, returns.shape[1]))
    for i in range(n_samples):
        features[i] = returns[i:i + window_size]
    print(f"Features shape: {features.shape}")
    
    # Flatten features for linear regression
    features_flat = features.reshape(n_samples, -1)
    
    # Train/test split (80/20, temporal)
    split = int(n_samples * 0.8)
    
    print(f"\nTrain: {split} samples, Test: {n_samples - split} samples")
    print(f"Target stats: mean={np.mean(targets):.6f}, std={np.std(targets):.6f}")
    
    # === Baselines ===
    results = []
    
    # 1. Predict-zero
    pred_zero = baseline_predict_zero(targets)
    results.append(compute_metrics(targets, pred_zero, "Predict-Zero"))
    
    # 2. AR(1)
    # AR(1) predicts the last observed return
    pred_ar1 = np.zeros(n_samples)
    for i in range(n_samples):
        pred_ar1[i] = returns[window_size + i, 0]
    results.append(compute_metrics(targets, pred_ar1, "AR(1)"))
    
    # 3. Linear regression (using last bar only)
    last_bar = features[:, -1, :]  # (n_samples, n_feat)
    X_train, X_test = last_bar[:split], last_bar[split:]
    y_train, y_test = targets[:split], targets[split:]
    
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    pred_lr = lr.predict(X_test_s)
    results.append(compute_metrics(y_test, pred_lr, "Linear-LastBar"))
    
    # 4. Linear regression (using full window)
    X_train_w, X_test_w = features_flat[:split], features_flat[split:]
    scaler_w = StandardScaler()
    X_train_ws = scaler_w.fit_transform(X_train_w)
    X_test_ws = scaler_w.transform(X_test_w)
    
    lr_w = LinearRegression()
    lr_w.fit(X_train_ws, y_train)
    pred_lr_w = lr_w.predict(X_test_ws)
    results.append(compute_metrics(y_test, pred_lr_w, "Linear-FullWindow"))
    
    # 5. AR(1) on test set only
    pred_ar1_test = pred_ar1[split:]
    y_test_actual = targets[split:]
    results.append(compute_metrics(y_test_actual, pred_ar1_test, "AR(1)-TestOnly"))
    
    # === Print Results ===
    print("\n" + "=" * 80)
    print("BASELINE COMPARISON")
    print("=" * 80)
    print(f"{'Model':<20} {'Corr':>8} {'DirAcc':>8} {'Sharpe':>8} {'NetRet':>12} {'Coverage':>8}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['name']:<20} {r['correlation']:>8.4f} {r['directional_accuracy']:>8.4f} "
              f"{r['sharpe']:>8.2f} {r['net_return']:>12.6f} {r['coverage']:>8.4f}")
    
    print("-" * 80)
    print(f"\nNote: BNN best = corr=0.073, dir_acc=0.529 (from CMA)")
    
    # === Fee Sensitivity ===
    print("\n" + "=" * 80)
    print("FEE SENSITIVITY (Linear-LastBar)")
    print("=" * 80)
    
    for fee_bps in [0, 1, 2, 4, 5, 10]:
        r = compute_metrics(targets[split:], pred_lr, f"fee={fee_bps}bps", fee_bps=fee_bps)
        print(f"  fee={fee_bps:>2}bps: sharpe={r['sharpe']:>7.2f}, net_return={r['net_return']:>12.6f}, gross={r['gross_return']:>12.6f}, fees={r['total_fees']:>12.6f}")
    
    # === Held-out Test Split ===
    print("\n" + "=" * 80)
    print("HELD-OUT TEST SPLIT")
    print("=" * 80)
    
    # Reserve last 6 months as held-out (never touched by CMA)
    heldout_months = 6
    heldout_bars = heldout_months * 30 * 24 * 60  # ~6 months of 1-min data
    
    # We need to go back further to account for window_size + horizon
    heldout_start = len(returns) - heldout_bars - window_size - horizon - 100
    print(f"Held-out starts at bar {heldout_start} (last {heldout_bars} bars)")
    print(f"Total bars: {len(returns)}, Train: {heldout_start}, Held-out: {len(returns) - heldout_start}")
    
    # Compute targets for held-out
    targets_heldout = compute_targets(returns[heldout_start:], window_size, horizon, gamma)
    n_heldout = len(targets_heldout)
    print(f"Held-out targets: {n_heldout} samples")
    print(f"Held-out target stats: mean={np.mean(targets_heldout):.6f}, std={np.std(targets_heldout):.6f}")
    
    # Compute features for held-out (aligned with targets)
    features_heldout = np.zeros((n_heldout, window_size, returns.shape[1]))
    for i in range(n_heldout):
        features_heldout[i] = returns[heldout_start + i: heldout_start + i + window_size]
    features_heldout_flat = features_heldout.reshape(n_heldout, -1)
    
    # Train on data before held-out
    train_end = heldout_start - window_size - horizon
    if train_end > window_size + 100:
        targets_train_ho = compute_targets(returns[:train_end], window_size, horizon, gamma)
        n_train_ho = len(targets_train_ho)
        features_train_ho = np.zeros((n_train_ho, window_size, returns.shape[1]))
        for i in range(n_train_ho):
            features_train_ho[i] = returns[i:i + window_size]
        features_train_ho_flat = features_train_ho.reshape(n_train_ho, -1)
        
        scaler_ho = StandardScaler()
        X_train_ho = scaler_ho.fit_transform(features_train_ho_flat)
        X_test_ho = scaler_ho.transform(features_heldout_flat)
        
        lr_ho = LinearRegression()
        lr_ho.fit(X_train_ho, targets_train_ho)
        pred_ho = lr_ho.predict(X_test_ho)
        
        ho_results = compute_metrics(targets_heldout, pred_ho, "Linear-HeldOut", fee_bps=4.0)
        
        print(f"\nHeld-out Linear Regression Results (fee_bps=4):")
        print(f"  Correlation: {ho_results['correlation']:.4f}")
        print(f"  Directional Accuracy: {ho_results['directional_accuracy']:.4f}")
        print(f"  Sharpe Ratio: {ho_results['sharpe']:.2f}")
        print(f"  Net Return: {ho_results['net_return']:.6f}")
        print(f"  Coverage: {ho_results['coverage']:.4f}")
    else:
        print("Not enough data for held-out split")
    
    # === Sensitivity to gamma ===
    print("\n" + "=" * 80)
    print("SENSITIVITY TO GAMMA")
    print("=" * 80)
    
    gammas = [0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.999, 1.0]
    
    for g in gammas:
        t = compute_targets(returns, window_size, horizon, g)
        n_t = len(t)
        p = np.zeros(n_t)
        for i in range(n_t):
            p[i] = returns[window_size + i, 0]
        m = compute_metrics(t, p, f"AR(1)_gamma={g}")
        print(f"  gamma={g:.3f}: corr={m['correlation']:.4f}, dir_acc={m['directional_accuracy']:.4f}, sharpe={m['sharpe']:.2f}")


if __name__ == "__main__":
    main()
