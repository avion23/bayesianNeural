#!/usr/bin/env python3.13
"""Phase-0 target probe: is the BNN training target predictable at all?

Adapted from the deleted ``scripts/diagnose_forward_signal.py`` (recovered at
commit 10024a7 and archived in ``scripts/archive/``).  The original established
the repo's "martingale" conclusion -- forward returns on 1-min BTC/USDT are
unpredictable -- for an H=10 undiscounted log-return target.  The current
``bayesian_neural`` pipeline trains on a *different* estimand
(``discounted_close_targets`` with horizon=549, gamma=0.9998, i.e. an ~9.15-hour
discounted sum of future 1-min close log returns) that has never been probed.
This script closes that gap.

Methodology
-----------
* Data/targets/splits come from the repo's own machinery: ``read_parquet`` and
  ``prepare_data`` with ``RunConfig`` (defaults window_size=61, stride resolves
  to horizon, so every split holds non-overlapping target intervals, and split
  membership is purged at bar level: earlier splits end before
  ``train_boundary`` and later splits start at/after it, so no target interval
  crosses a split boundary and no feature window of a later split reaches back
  into an earlier split's target interval).
* Features are exactly ``bayesian_neural.data.compute_features``: the causal
  61x6 window (open/high/low/close/volume log returns + lag-1 close return),
  flattened to 366 columns per example, standardized with train-only mean/std.
* Probes, both compared to their constant/mean baselines on identical splits:
  1. Logistic regression on sign(y) with L2 penalty (intercept unpenalized),
     analytic gradient, L-BFGS-B.  The penalty strength is chosen by 5-fold
     *contiguous blocked* cross-validation inside the train split, purging one
     example on each side of each validation block (with stride=horizon, one
     skipped example removes the 61-bar feature/target overlap between
     adjacent examples).  CV-train folds are deterministically stride-subsampled
     to at most ``--cv-max-rows`` rows to keep large-horizon runs cheap.
  2. Ridge regression on the continuous target (closed form), alpha chosen by
     validation-split Pearson correlation, fit on train only.
* Uncertainty: circular block bootstrap over test examples (>=1000 resamples,
  fixed seed).  Block length is ``max(2, ceil((horizon + window_size) /
  horizon))`` examples, i.e. approximately ``horizon + window_size`` bars
  (2 examples / ~1098 bars at H=549; 8 examples / ~80 bars at H=10).  For
  non-overlapping stride=horizon targets, adjacent examples already share at
  most the 61-bar feature window, so such blocks conservatively cover the
  serial dependence (block length in *bars* is on the order of the horizon or
  longer, as required; using 549 *examples* would exceed the test set).
  Resampled statistics: logistic-minus-constant log loss delta, logistic AUC,
  and ridge test correlation.  95% CIs are the 2.5/97.5 percentiles.
* Effective sample size: because stride = horizon, ``n_examples`` per split
  already equals the number of independent target intervals; ``n_independent``
  is reported as ``bars / horizon`` for cross-checking.

Determinism: single-threaded BLAS-free solve paths, fixed RNG seed 2304, no
wall-clock or hashing inputs.  Re-running the script reproduces the JSON.

Usage::

    KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase0_target_probe.py \
        [--data data/processed/btc_training.parquet] [--output results/phase0/target_probe.json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import FEATURE_NAMES, prepare_data, read_parquet  # noqa: E402

SEED = 2304
BOOTSTRAP_SEED = 2304
EPS = 1e-12


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p)))


def log_loss_elements(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)
    return -y * np.log(p) - (1 - y) * np.log(1 - p)


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2))


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p >= 0.5) == (y == 1)))


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    ranks = rankdata(p)
    n1 = float(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a @ a) * (b @ b)))
    if denom <= 0.0:
        return float("nan")
    return float((a @ b) / denom)


def ci95(samples: np.ndarray) -> list[float]:
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return [float(lo), float(hi)]


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #
def fit_logistic(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """L2-penalized logistic regression; intercept (w[0]) unpenalized."""
    design = np.empty((len(x), x.shape[1] + 1), dtype=np.float64)
    design[:, 0] = 1.0
    design[:, 1:] = x

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = design @ w
        grad_z = expit(z) - y
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
        grad = design.T @ grad_z / len(y)
        grad[1:] += 2.0 * lam * w[1:] / len(y)
        loss += lam * float(w[1:] @ w[1:]) / len(y)
        return loss, grad

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 300},
    )
    return result.x


def predict_logistic(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return expit(w[0] + x @ w[1:])


def blocked_cv_lambda(
    x: np.ndarray,
    y: np.ndarray,
    lam_grid: np.ndarray,
    n_blocks: int = 5,
    purge: int = 1,
    max_rows: int = 80_000,
) -> tuple[float, dict]:
    """Pick the L2 strength by contiguous blocked CV inside the train split.

    Each fold's validation block is a contiguous chunk; train rows within
    ``purge`` examples of the block edges are dropped (one example removes the
    61-bar window/target overlap between adjacent stride=horizon examples).
    CV-train folds are stride-subsampled to ``max_rows`` for tractability.
    """
    edges = np.linspace(0, len(y), n_blocks + 1).astype(int)
    folds = []
    for block in range(n_blocks):
        lo, hi = edges[block], edges[block + 1]
        val = np.arange(lo, hi)
        keep = np.ones(len(y), dtype=bool)
        keep[max(0, lo - purge) : min(len(y), hi + purge)] = False
        train = np.flatnonzero(keep)
        if len(train) > max_rows:  # deterministic stride subsample
            train = train[:: int(np.ceil(len(train) / max_rows))]
        folds.append((train, val))

    losses = np.empty((len(lam_grid), n_blocks))
    for i, lam in enumerate(lam_grid):
        for j, (train, val) in enumerate(folds):
            w = fit_logistic(x[train], y[train], lam)
            losses[i, j] = log_loss(y[val], predict_logistic(w, x[val]))
    mean_losses = losses.mean(axis=1)
    best = int(np.argmin(mean_losses))
    detail = {
        "lambda_grid": [float(v) for v in lam_grid],
        "cv_mean_log_loss": [float(v) for v in mean_losses],
        "n_blocks": n_blocks,
        "purge_examples_each_side": purge,
        "cv_train_row_cap": max_rows,
        "grid_edge_selected": best in (0, len(lam_grid) - 1),
    }
    return float(lam_grid[best]), detail


def ridge_scan_alpha(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    alpha_grid: np.ndarray,
) -> tuple[float, dict]:
    """Closed-form ridge; alpha selected by validation Pearson correlation."""
    y_mean = float(y_train.mean())
    y_centered = y_train - y_mean
    gram = x_train.T @ x_train
    moment = x_train.T @ y_centered
    val_centered = y_val - y_mean
    scores = []
    for alpha in alpha_grid:
        w = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), moment)
        scores.append(pearson(x_val @ w, val_centered))
    best = int(np.nanargmax(scores))
    detail = {
        "alpha_grid": [float(a) for a in alpha_grid],
        "validation_correlation": [float(s) for s in scores],
        "y_train_mean": y_mean,
        "grid_edge_selected": best in (0, len(alpha_grid) - 1),
    }
    return float(alpha_grid[best]), detail


# --------------------------------------------------------------------------- #
# circular block bootstrap
# --------------------------------------------------------------------------- #
def block_length_examples(horizon: int, window_size: int) -> int:
    return max(2, int(np.ceil((horizon + window_size) / horizon)))


def circular_block_bootstrap(
    n_test: int,
    block: int,
    reps: int,
    seed: int,
    stat_fns: dict[str, callable],
    chunk: int = 64,
) -> dict[str, np.ndarray]:
    """Circular block bootstrap of test indices; returns per-stat sample arrays."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_test / block))
    offsets = np.arange(block)
    out = {name: np.empty(reps) for name in stat_fns}
    done = 0
    while done < reps:
        take = min(chunk, reps - done)
        starts = rng.integers(0, n_test, size=(take, n_blocks))
        for row in range(take):
            idx = ((starts[row][:, None] + offsets) % n_test).ravel()[:n_test]
            for name, fn in stat_fns.items():
                out[name][done + row] = fn(idx)
        done += take
    return out


# --------------------------------------------------------------------------- #
# one probe run
# --------------------------------------------------------------------------- #
def flatten(split) -> np.ndarray:
    return np.ascontiguousarray(split.inputs.reshape(len(split), -1)).astype(
        np.float64
    )


def iso(ns: np.ndarray) -> str:
    return str(np.datetime64(int(ns), "ns"))


def run_probe(
    tag: str,
    horizon: int,
    gamma: float,
    market,
    args: argparse.Namespace,
) -> dict:
    started = time.time()
    config = RunConfig(horizon=horizon, gamma=gamma)
    prep = prepare_data(market, config)
    train, validation, test = prep.train, prep.validation, prep.test

    x_train, x_val, x_test = flatten(train), flatten(validation), flatten(test)
    y_train = train.targets.astype(np.float64)
    y_val = validation.targets.astype(np.float64)
    y_test = test.targets.astype(np.float64)
    labels = (y_train > 0).astype(np.float64)
    labels_val = (y_val > 0).astype(np.float64)
    labels_test = (y_test > 0).astype(np.float64)

    # train-only standardization
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0) + EPS
    x_train = (x_train - mu) / sd
    x_val = (x_val - mu) / sd
    x_test = (x_test - mu) / sd

    n_features = x_train.shape[1]
    run: dict = {
        "tag": tag,
        "estimand": {
            "horizon_bars": horizon,
            "gamma": gamma,
            "definition": (
                "discounted_close_targets: sum_{k=0..H-1} gamma^k * "
                "(log close[t+k+1] - log close[t+k]), anchored at bar t; "
                "undiscounted when gamma=1"
            ),
            "horizon_hours": round(horizon / 60.0, 3),
        },
        "config": {
            "window_size": config.window_size,
            "train_stride": config.resolved_train_stride,
            "evaluation_stride": config.resolved_evaluation_stride,
            "train_fraction": config.train_fraction,
            "validation_fraction": config.validation_fraction,
            "features": list(FEATURE_NAMES),
            "flattened_features": n_features,
            "standardization": "train-only mean/std",
        },
        "split_bars": {
            "train_boundary": int(round(market.bars * config.train_fraction)),
            "validation_boundary": int(
                round(market.bars * (config.train_fraction + config.validation_fraction))
            ),
        },
    }

    def split_summary(split) -> dict:
        return {
            "n_examples": len(split),
            "n_independent_intervals": len(split),
            "first_target_end": iso(split.end_time_ns[0]),
            "last_target_end": iso(split.end_time_ns[-1]),
            "class_balance_sign_positive": float((split.targets > 0).mean()),
            "target_mean": float(split.targets.mean()),
            "target_std": float(split.targets.std()),
        }

    run["splits"] = {
        "train": split_summary(train),
        "validation": split_summary(validation),
        "test": split_summary(test),
    }
    run["effective_sample_size"] = {
        "n_examples_total": len(train) + len(validation) + len(test),
        "n_independent_total_bars_over_horizon": market.bars / horizon,
        "n_independent_test": len(test),
        "note": "stride=horizon so example counts already equal independent target intervals",
    }

    # ---------------- logistic probe ---------------- #
    lam_grid = np.logspace(-5, 4, 19)
    lam, cv_detail = blocked_cv_lambda(x_train, labels, lam_grid)
    w_log = fit_logistic(x_train, labels, lam)
    p_test = predict_logistic(w_log, x_test)
    prior = float(labels.mean())
    p_const = np.full(len(x_test), prior)

    ll_log = log_loss(labels_test, p_test)
    ll_const = log_loss(labels_test, p_const)
    delta_elements = log_loss_elements(labels_test, p_test) - log_loss_elements(
        labels_test, p_const
    )

    # ---------------- ridge probe ---------------- #
    alpha_grid = np.logspace(-2, 9, 23)
    alpha, ridge_detail = ridge_scan_alpha(
        x_train, y_train, x_val, y_val, alpha_grid
    )
    y_mean = ridge_detail.pop("y_train_mean")
    gram = x_train.T @ x_train
    w_ridge = np.linalg.solve(
        gram + alpha * np.eye(n_features), x_train.T @ (y_train - y_mean)
    )
    yhat_test = y_mean + x_test @ w_ridge
    corr_test = pearson(yhat_test, y_test)
    resid = y_test - yhat_test
    rmse_ridge = float(np.sqrt(np.mean(resid**2)))
    rmse_const = float(np.sqrt(np.mean((y_test - y_mean) ** 2)))

    # ---------------- bootstrap ---------------- #
    block = block_length_examples(horizon, config.window_size)

    def _auc(idx: np.ndarray) -> float:
        value = auc_score(labels_test[idx], p_test[idx])
        return 0.5 if np.isnan(value) else value

    def _corr(idx: np.ndarray) -> float:
        value = pearson(yhat_test[idx], y_test[idx])
        return 0.0 if np.isnan(value) else value

    boot = circular_block_bootstrap(
        len(y_test),
        block,
        args.reps,
        BOOTSTRAP_SEED,
        {
            "delta_log_loss": lambda idx: float(delta_elements[idx].mean()),
            "auc": _auc,
            "ridge_correlation": _corr,
        },
    )

    run["logistic"] = {
        "chosen_lambda_l2": lam,
        "selection": cv_detail,
        "train_prior": prior,
        "test": {
            "log_loss": ll_log,
            "accuracy": accuracy(labels_test, p_test),
            "brier": brier_score(labels_test, p_test),
            "auc": auc_score(labels_test, p_test),
        },
        "constant_baseline_test": {
            "log_loss": ll_const,
            "accuracy": accuracy(labels_test, p_const),
            "brier": brier_score(labels_test, p_const),
            "auc": 0.5,
        },
        "delta_log_loss_vs_constant": {
            "point": ll_log - ll_const,
            "bootstrap_mean": float(boot["delta_log_loss"].mean()),
            "ci95": ci95(boot["delta_log_loss"]),
            "prob_improvement": float((boot["delta_log_loss"] < 0).mean()),
        },
        "auc_vs_0.5": {
            "point": auc_score(labels_test, p_test) - 0.5,
            "bootstrap_mean": float(boot["auc"].mean() - 0.5),
            "ci95_auc": ci95(boot["auc"]),
            "ci95_delta": [v - 0.5 for v in ci95(boot["auc"])],
        },
    }
    run["ridge"] = {
        "chosen_alpha_l2": alpha,
        "selection": ridge_detail,
        "test": {
            "correlation": corr_test,
            "rmse": rmse_ridge,
            "rmse_constant_mean_baseline": rmse_const,
        },
        "correlation_vs_zero": {
            "point": corr_test,
            "bootstrap_mean": float(boot["ridge_correlation"].mean()),
            "ci95": ci95(boot["ridge_correlation"]),
            "prob_positive": float((boot["ridge_correlation"] > 0).mean()),
        },
    }
    run["bootstrap"] = {
        "method": "circular block bootstrap over test examples, wrap-around",
        "reps": args.reps,
        "block_length_examples": block,
        "block_length_bars_approx": block * horizon,
        "seed": BOOTSTRAP_SEED,
    }
    run["runtime_seconds"] = round(time.time() - started, 1)
    return run


# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/btc_training.parquet")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--symbol", default="BTC_USDT")
    parser.add_argument("--output", default="results/phase0/target_probe.json")
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument(
        "--tail-rows",
        type=int,
        default=0,
        help="debug only: use only the last N bars; 0 = full series",
    )
    args = parser.parse_args()

    market = read_parquet(args.data, exchange=args.exchange, symbol=args.symbol)
    if args.tail_rows:
        market = market.__class__(
            *(getattr(market, name)[-args.tail_rows :] for name in
              ("timestamp_ns", "open", "high", "low", "close", "volume"))
        )

    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        head = "unknown"

    runs = [
        run_probe("primary_H549_gamma0.9998", 549, 0.9998, market, args),
        run_probe("context_H10_gamma1.0", 10, 1.0, market, args),
        run_probe("context_H549_gamma1.0", 549, 1.0, market, args),
    ]

    # cross-check: how close is the discounted 9-hour estimand to the raw one?
    from bayesian_neural.data import discounted_close_targets

    close = market.close.astype(np.float64)
    y_disc = discounted_close_targets(close, horizon=549, gamma=0.9998)
    y_raw = discounted_close_targets(close, horizon=549, gamma=1.0)
    cross = {
        "corr_discounted_vs_undiscounted_H549": pearson(y_disc, y_raw),
        "note": (
            "computed over all identical anchors; gamma=0.9998 half-life is "
            "~3466 bars >> 549, so within-window weights span 1.0 to ~0.896"
        ),
    }

    output = {
        "generated_by": "scripts/phase0_target_probe.py",
        "git_head": head,
        "data": {
            "path": args.data,
            "exchange": args.exchange,
            "symbol": args.symbol,
            "bars": market.bars,
            "first_bar": iso(market.timestamp_ns[0]),
            "last_bar": iso(market.timestamp_ns[-1]),
        },
        "cross_checks": cross,
        "runs": {run["tag"]: run for run in runs},
    }
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
