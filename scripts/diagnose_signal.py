#!/usr/bin/env python3
"""Focused diagnostic: can we extract the mean-reversion signal?

Tests:
1. Naive baseline (always predict reversal after large move)
2. Simple logistic regression on recent features
3. BNN trained ONLY on large moves (|r| > 2σ)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import sys
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import polars as pl
import torch
import time
from src.preprocessing import BitcoinPreprocessor


def load_and_build_features(max_rows=500_000):
    """Load BTC data and build features (vectorized)."""
    df = pl.read_parquet('data/processed/btc_training.parquet')
    if len(df) > max_rows:
        df = df.tail(max_rows)
    ohlcv = df[['open','high','low','close','volume']].to_numpy().astype(np.float64)
    del df

    preprocessor = BitcoinPreprocessor(target_mode='reversal', horizon=1)
    returns = preprocessor.compute_log_returns_ohlcv(ohlcv)
    del ohlcv

    close = returns[:, 3]
    volume = returns[:, 4]
    T = len(close)
    eps = 1e-10
    ws = 60

    idx = np.arange(ws, T - 1)
    current_close = close[idx]

    cs = np.cumsum(np.concatenate([[0], close]))
    cs2 = np.cumsum(np.concatenate([[0], close ** 2]))
    cs_vol = np.cumsum(np.concatenate([[0], volume]))

    win_mean = (cs[idx] - cs[idx - ws]) / ws
    win_sq = cs2[idx] - cs2[idx - ws]
    win_var = np.maximum(win_sq / ws - win_mean ** 2, 0)
    win_std = np.sqrt(win_var) + eps

    r5 = cs[idx] - cs[idx - 5]
    r10 = cs[idx] - cs[idx - 10]
    r20 = cs[idx] - cs[idx - 20]

    wm20 = r20 / 20.0
    wv20 = np.maximum((cs2[idx] - cs2[idx - 20]) / 20.0 - wm20 ** 2, 0)
    ws20 = np.sqrt(wv20) + eps

    vm = (cs_vol[idx] - cs_vol[idx - ws]) / ws

    features = np.column_stack([
        current_close, win_mean, win_std - eps,
        np.abs(current_close) / win_std,
        r5, r10, r20,
        r5 / win_std, vm,
        np.abs(current_close) / ws20,
    ]).astype(np.float32)

    target_close = close[idx + 1]
    reversal = (np.sign(current_close) * np.sign(target_close) < 0).astype(np.float32)

    return features, reversal, current_close


def test_naive_baseline(reversal, current_returns):
    """Test: naive baseline — always predict reversal for large moves."""
    print(f"\n{'='*60}")
    print("TEST 1: Naive baseline (always predict reversal)")
    print(f"{'='*60}")

    sigma = np.std(current_returns)
    print(f"Overall base rate (reversal): {reversal.mean():.4f}")

    for label, low, high in [("all", 0, 999), ("large >1σ", 1, 2), ("large >2σ", 2, 3), ("extreme >3σ", 3, 999)]:
        mask = (np.abs(current_returns) >= low * sigma) & (np.abs(current_returns) < high * sigma)
        if mask.sum() > 10:
            rate = reversal[mask].mean()
            print(f"  {label}: reversal rate={rate:.4f}, n={mask.sum()}")


def test_logistic_regression(features, reversal, current_returns):
    """Test: logistic regression on recent features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    split = int(0.8 * len(features))
    X_train, X_test = features[:split], features[split:]
    y_train, y_test = reversal[:split], reversal[split:]
    r_test = current_returns[split:]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-10
    X_train_s = (X_train - mean) / std
    X_test_s = (X_test - mean) / std

    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(X_train_s, y_train)
    preds = lr.predict(X_test_s)

    overall_acc = accuracy_score(y_test, preds)

    print(f"\n{'='*60}")
    print("TEST 2: Logistic Regression")
    print(f"{'='*60}")
    print(f"Overall accuracy: {overall_acc:.4f} (base rate: {y_test.mean():.4f})")

    sigma_te = np.std(r_test)
    for label, low, high in [("all", 0, 999), ("large >1σ", 1, 2), ("large >2σ", 2, 3), ("extreme >3σ", 3, 999)]:
        mask = (np.abs(r_test) >= low * sigma_te) & (np.abs(r_test) < high * sigma_te)
        if mask.sum() > 10:
            acc = accuracy_score(y_test[mask], preds[mask])
            print(f"  {label}: accuracy={acc:.4f}, n={mask.sum()}")

    return overall_acc


def test_bnn_large_moves(features, reversal, current_returns):
    """Test: BNN trained only on large moves (|r| > 2σ)."""
    from src.models import BNN

    sigma = np.std(current_returns)
    large_mask = np.abs(current_returns) > 2 * sigma

    print(f"\n{'='*60}")
    print("TEST 3: BNN trained on large moves only (|r| > 2σ)")
    print(f"{'='*60}")
    print(f"Large move samples: {large_mask.sum()} / {len(large_mask)} ({large_mask.mean():.1%})")

    if large_mask.sum() < 100:
        print("Not enough large-move samples!")
        return 0.0

    X_large = features[large_mask]
    y_large = reversal[large_mask]

    split = int(0.8 * len(X_large))
    mean = X_large[:split].mean(axis=0)
    std = X_large[:split].std(axis=0) + 1e-10

    X_train = torch.from_numpy(((X_large[:split] - mean) / std).astype(np.float32))
    y_train = torch.from_numpy(y_large[:split].astype(np.float32))
    X_test = torch.from_numpy(((X_large[split:] - mean) / std).astype(np.float32))
    y_test = torch.from_numpy(y_large[split:].astype(np.float32))

    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"Base rate: {y_test.mean().item():.4f}")

    model = BNN(window_size=1, bnn_sizes=[64, 32, 1], prior_std=1.0,
                likelihood='mse', num_features=X_train.shape[1], rho_init=-3.0)
    model.window_size = 1
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    best_acc = 0.0
    t_start = time.time()
    for epoch in range(100):
        model.train()
        idx_t = torch.randperm(len(X_train))[:256]
        xb = X_train[idx_t].unsqueeze(1)
        yb = y_train[idx_t]

        out = model(xb, sample=True)
        loss = torch.nn.functional.mse_loss(out['mean'].squeeze(-1), yb)
        kl = model.kl_divergence()
        total_loss = loss + 0.001 * kl / len(X_train)

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                out_t = model(X_test.unsqueeze(1), sample=True)
                preds = (out_t['mean'].squeeze() > 0.5).float()
                acc = (preds == y_test).float().mean().item()
                if acc > best_acc:
                    best_acc = acc
            elapsed = time.time() - t_start
            print(f"  Epoch {epoch+1}: loss={loss.item():.4f}, acc={acc:.4f}, best={best_acc:.4f}, time={elapsed:.1f}s")

    # Final evaluation
    model.eval()
    with torch.no_grad():
        out_t = model(X_test.unsqueeze(1), sample=True)
        preds = (out_t['mean'].squeeze() > 0.5).float()
        final_acc = (preds == y_test).float().mean().item()

    print(f"\nFinal accuracy: {final_acc:.4f}")
    print(f"Best accuracy:  {best_acc:.4f}")
    print(f"Base rate:      {y_test.mean().item():.4f}")

    return best_acc


def main():
    print("Loading data and building features...", flush=True)
    t0 = time.time()
    features, reversal, current_returns = load_and_build_features(max_rows=500_000)
    print(f"Done in {time.time()-t0:.1f}s. Features: {features.shape}, Reversal rate: {reversal.mean():.4f}", flush=True)

    test_naive_baseline(reversal, current_returns)
    test_logistic_regression(features, reversal, current_returns)
    test_bnn_large_moves(features, reversal, current_returns)

    print(f"\n{'='*60}")
    print("DIAGNOSTIC COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
