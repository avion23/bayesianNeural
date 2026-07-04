#!/usr/bin/env python3
"""Test simple models for mean-reversion prediction.

Compares: logistic regression, tiny MLP, decision tree, random forest,
and a trivial rule-based strategy.
"""
import sys
import numpy as np
import polars as pl
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
os.environ["OMP_NUM_THREADS"] = "1"


def _rolling_mean(x, w):
    """Vectorized rolling mean."""
    out = np.empty(len(x))
    out[:w-1] = np.nan
    s = np.cumsum(x)
    s = np.insert(s, 0, 0)
    out[w-1:] = (s[w:] - s[:-w]) / w
    return out

def _rolling_std(x, w):
    """Vectorized rolling std."""
    out = np.empty(len(x))
    out[:w-1] = np.nan
    s1 = np.cumsum(x)
    s2 = np.cumsum(x**2)
    s1 = np.insert(s1, 0, 0)
    s2 = np.insert(s2, 0, 0)
    m = (s1[w:] - s1[:-w]) / w
    v = (s2[w:] - s2[:-w]) / w - m**2
    v = np.maximum(v, 0)
    out[w-1:] = np.sqrt(v)
    return out

def _rolling_sum(x, w):
    out = np.empty(len(x))
    out[:w-1] = np.nan
    s = np.cumsum(x)
    s = np.insert(s, 0, 0)
    out[w-1:] = s[w:] - s[:-w]
    return out

def _rolling_max(x, w):
    """Vectorized rolling max using scipy."""
    from scipy.ndimage import maximum_filter1d
    out = maximum_filter1d(np.nan_to_num(x, nan=0.0), size=w, mode='constant', cval=0.0)
    out[:w-1] = np.nan
    return out

def _rolling_min(x, w):
    """Vectorized rolling min using scipy."""
    from scipy.ndimage import minimum_filter1d
    out = minimum_filter1d(np.nan_to_num(x, nan=0.0), size=w, mode='constant', cval=0.0)
    out[:w-1] = np.nan
    return out


def build_features(returns, window=60):
    """Vectorized feature building from returns."""
    T = len(returns)

    current = returns

    # Precompute rolling stats at different windows
    mean60 = _rolling_mean(returns, 60)
    std60 = _rolling_std(returns, 60)
    mean5 = _rolling_mean(returns, 5)
    std5 = _rolling_std(returns, 5)
    mean10 = _rolling_mean(returns, 10)
    std10 = _rolling_std(returns, 10)
    mean20 = _rolling_mean(returns, 20)
    std20 = _rolling_std(returns, 20)
    sum5 = _rolling_sum(returns, 5)
    sum10 = _rolling_sum(returns, 10)
    sum20 = _rolling_sum(returns, 20)
    abs_sum5 = _rolling_sum(np.abs(returns), 5)
    abs_sum20 = _rolling_sum(np.abs(returns), 20)
    rv5 = _rolling_sum(returns**2, 5)
    rv20 = _rolling_sum(returns**2, 20)
    range20 = _rolling_max(returns, 20) - _rolling_min(returns, 20)

    # Z-scores
    zscore = np.abs(current) / (std60 + 1e-10)
    local_zscore = np.abs(current) / (std5 + 1e-10)
    signed_zscore = np.sign(current) * zscore

    # Lagged features
    lag1 = np.roll(returns, 1); lag1[0] = 0
    lag5 = np.roll(returns, 5); lag5[:5] = 0
    lag10 = np.roll(returns, 10); lag10[:10] = 0

    # Consecutive same sign (vectorized via cumsum trick)
    sign_same = (np.sign(returns[:-1]) == np.sign(returns[1:])).astype(float)
    sign_same = np.concatenate([[0], sign_same])  # pad start
    # Rolling count of True in last 10 positions
    consec_sign = _rolling_sum(sign_same, 10)

    features = np.column_stack([
        current, mean60, std60, mean5, std5, mean10, std10,
        mean20, std20, sum5, sum10, sum20, zscore, local_zscore,
        range20, abs_sum5, abs_sum20, rv5, rv20, signed_zscore,
        lag1, lag5, lag10, consec_sign
    ]).astype(np.float32)

    return features[window:]  # skip first `window` rows (NaN windows)


def evaluate(predictions, targets, current_returns, threshold=0.5, name=""):
    """Evaluate predictions."""
    from sklearn.metrics import accuracy_score

    preds_binary = (predictions > threshold).astype(int)
    acc = accuracy_score(targets, preds_binary)
    base = targets.mean()

    sigma = np.std(current_returns)

    result = {"name": name, "acc": acc, "base": base, "lift": acc - base}

    # Conditioned
    for label, low, high in [("all", 0, 999), (">1σ", 1, 2), (">2σ", 2, 3), (">3σ", 3, 999)]:
        mask = (np.abs(current_returns) >= low * sigma) & (np.abs(current_returns) < high * sigma)
        if mask.sum() > 10:
            masked_acc = accuracy_score(targets[mask], preds_binary[mask])
            result[f"acc_{label}"] = masked_acc
            result[f"n_{label}"] = int(mask.sum())

    return result


def main():
    print("Loading data...")
    df = pl.read_parquet('data/processed/btc_training.parquet')
    close = df['close'].to_numpy().astype(np.float64)
    returns = np.diff(np.log(close + 1e-10))

    # Clip
    p01, p99 = np.percentile(returns, [0.5, 99.5])
    returns = np.clip(returns, p01, p99)

    print(f"Returns: {len(returns)}")

    # Build features
    window = 60
    features = build_features(returns, window)

    # Target: next-bar reversal
    targets = (np.sign(returns[window:-1]) * np.sign(returns[window+1:]) < 0).astype(float)
    current_returns = returns[window:-1]

    # Align
    n = min(len(features), len(targets), len(current_returns))
    features = features[:n]
    targets = targets[:n]
    current_returns = current_returns[:n]

    print(f"Features: {features.shape}, Target rate: {targets.mean():.4f}")

    # Remove NaN/Inf
    valid = np.isfinite(features).all(axis=1) & np.isfinite(targets) & np.isfinite(current_returns)
    features = features[valid]
    targets = targets[valid]
    current_returns = current_returns[valid]

    # Split
    split = int(0.8 * len(features))
    X_train_full, X_test = features[:split], features[split:]
    y_train_full, y_test = targets[:split], targets[split:]
    r_test = current_returns[split:]

    # For tree models: subsample training to 200k for speed
    MAX_TRAIN = 200_000
    if len(X_train_full) > MAX_TRAIN:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_train_full), MAX_TRAIN, replace=False)
        idx.sort()
        X_train_sub = X_train_full[idx]
        y_train_sub = y_train_full[idx]
    else:
        X_train_sub = X_train_full
        y_train_sub = y_train_full

    X_train, y_train = X_train_full, y_train_full

    # Standardize
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-10
    X_train_s = (X_train - mean) / std
    X_test_s = (X_test - mean) / std

    results = []

    # 1. Logistic Regression
    print("\n" + "="*60)
    print("1. LOGISTIC REGRESSION")
    print("="*60)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(X_train_s, y_train)
    lr_pred = lr.predict_proba(X_test_s)[:, 1]
    r = evaluate(lr_pred, y_test, r_test, threshold=0.5, name="LogisticRegression")
    results.append(r)
    print(f"  Accuracy: {r['acc']:.4f} (base: {r['base']:.4f}, lift: {r['lift']:+.4f})")
    for k in ["acc_>1σ", "acc_>2σ", "acc_>3σ"]:
        if k in r:
            print(f"  {k}: {r[k]:.4f} (n={r[f'n_{k[4:]}']})")

    # 2. Decision Tree
    print("\n" + "="*60)
    print("2. DECISION TREE (max_depth=5)")
    print("="*60)
    from sklearn.tree import DecisionTreeClassifier
    dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=100)
    dt.fit(X_train_sub, y_train_sub)
    dt_pred = dt.predict_proba(X_test)[:, 1]
    r = evaluate(dt_pred, y_test, r_test, threshold=0.5, name="DecisionTree")
    results.append(r)
    print(f"  Accuracy: {r['acc']:.4f} (base: {r['base']:.4f}, lift: {r['lift']:+.4f})")
    for k in ["acc_>1σ", "acc_>2σ", "acc_>3σ"]:
        if k in r:
            print(f"  {k}: {r[k]:.4f} (n={r[f'n_{k[4:]}']})")

    # Feature importance
    importances = dt.feature_importances_
    feature_names = [
        "current", "mean_60", "std_60", "mean_5", "std_5", "mean_10", "std_10",
        "mean_20", "std_20", "sum_5", "sum_10", "sum_20", "zscore", "local_zscore",
        "range_20", "abs_sum_5", "abs_sum_20", "rv_5", "rv_20", "signed_zscore",
        "lag1", "lag5", "lag10", "consec_sign"
    ]
    sorted_idx = np.argsort(importances)[::-1]
    print("  Top features:")
    for i in sorted_idx[:5]:
        print(f"    {feature_names[i]}: {importances[i]:.4f}")

    # 3. Random Forest
    print("\n" + "="*60)
    print("3. RANDOM FOREST (n=100, depth=8)")
    print("="*60)
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=50, n_jobs=-1)
    rf.fit(X_train_sub, y_train_sub)
    rf_pred = rf.predict_proba(X_test)[:, 1]
    r = evaluate(rf_pred, y_test, r_test, threshold=0.5, name="RandomForest")
    results.append(r)
    print(f"  Accuracy: {r['acc']:.4f} (base: {r['base']:.4f}, lift: {r['lift']:+.4f})")
    for k in ["acc_>1σ", "acc_>2σ", "acc_>3σ"]:
        if k in r:
            print(f"  {k}: {r[k]:.4f} (n={r[f'n_{k[4:]}']})")

    # Feature importance
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    print("  Top features:")
    for i in sorted_idx[:5]:
        print(f"    {feature_names[i]}: {importances[i]:.4f}")

    # 4. Gradient Boosting
    print("\n" + "="*60)
    print("4. GRADIENT BOOSTING (n=100, depth=3)")
    print("="*60)
    from sklearn.ensemble import GradientBoostingClassifier
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, min_samples_leaf=50)
    gb.fit(X_train_sub, y_train_sub)
    gb_pred = gb.predict_proba(X_test)[:, 1]
    r = evaluate(gb_pred, y_test, r_test, threshold=0.5, name="GradientBoosting")
    results.append(r)
    print(f"  Accuracy: {r['acc']:.4f} (base: {r['base']:.4f}, lift: {r['lift']:+.4f})")
    for k in ["acc_>1σ", "acc_>2σ", "acc_>3σ"]:
        if k in r:
            print(f"  {k}: {r[k]:.4f} (n={r[f'n_{k[4:]}']})")

    # 5. Tiny MLP (PyTorch)
    print("\n" + "="*60)
    print("5. TINY MLP (16→8→1)")
    print("="*60)
    import torch
    import torch.nn as nn

    class TinyMLP(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 16),
                nn.ReLU(),
                nn.Linear(16, 8),
                nn.ReLU(),
                nn.Linear(8, 1),
                nn.Sigmoid()
            )
        def forward(self, x):
            return self.net(x)

    model = TinyMLP(X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    X_t = torch.from_numpy(X_train_s).float()
    y_t = torch.from_numpy(y_train).float().unsqueeze(1)
    X_v = torch.from_numpy(X_test_s).float()
    y_v = torch.from_numpy(y_test).float().unsqueeze(1)

    best_acc = 0
    for epoch in range(200):
        model.train()
        # Mini-batch
        idx = torch.randperm(len(X_t))[:512]
        out = model(X_t[idx])
        loss = criterion(out, y_t[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(X_v).squeeze()
                acc = ((pred > 0.5).float() == y_v.squeeze()).float().mean().item()
                if acc > best_acc:
                    best_acc = acc
                print(f"  Epoch {epoch+1}: loss={loss.item():.4f}, acc={acc:.4f}")

    model.eval()
    with torch.no_grad():
        mlp_pred = model(X_v).squeeze().numpy()
    r = evaluate(mlp_pred, y_test, r_test, threshold=0.5, name="TinyMLP")
    results.append(r)
    print(f"  Accuracy: {r['acc']:.4f} (base: {r['base']:.4f}, lift: {r['lift']:+.4f})")
    for k in ["acc_>1σ", "acc_>2σ", "acc_>3σ"]:
        if k in r:
            print(f"  {k}: {r[k]:.4f} (n={r[f'n_{k[4:]}']})")

    # 6. Rule-based baseline
    print("\n" + "="*60)
    print("6. RULE-BASED: predict reversal if |z-score| > 2")
    print("="*60)
    zscore_idx = 12  # z-score feature
    rule_pred = (np.abs(X_test[:, zscore_idx]) > 2).astype(float)
    # When rule fires, predict reversal (1); otherwise predict no reversal (0)
    r = evaluate(rule_pred, y_test, r_test, threshold=0.5, name="RuleBased")
    results.append(r)
    print(f"  Accuracy: {r['acc']:.4f} (base: {r['base']:.4f}, lift: {r['lift']:+.4f})")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Model':<25} {'Acc':>8} {'Base':>8} {'Lift':>8} {'>2σ':>8} {'>3σ':>8}")
    print("-" * 65)
    for r in results:
        acc_2s = r.get("acc_>2σ", 0)
        acc_3s = r.get("acc_>3σ", 0)
        print(f"{r['name']:<25} {r['acc']:>8.4f} {r['base']:>8.4f} {r['lift']:>+8.4f} {acc_2s:>8.4f} {acc_3s:>8.4f}")


if __name__ == "__main__":
    main()
