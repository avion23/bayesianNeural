#!/usr/bin/env python3
"""Phase 0 ground truth: matched linear-control experiment for the delayed-return BNN.

Question
--------
Does a simple linear model (ridge) beat the Bayesian NN on *identical* data?
The historical finding (git commit bab023e, ".opencode/ralph-loop.local.md") was
that a plain sklearn linear fit reached corr ~= 0.31 while the BNN sat at
corr ~= 0.073 (results/btc_delayed_bnn/summary.json reports test corr = 0.0165
on 1080 test examples).  That gap was never diagnosed.  This script settles it
by reusing the repo's own pipeline end to end.

Protocol (matched to the BNN path)
----------------------------------
1. ``bayesian_neural.data.read_parquet(path, exchange="binance",
   symbol="BTC_USDT")`` -- exactly what ``bayesian_neural.cli`` does.
2. ``bayesian_neural.data.prepare_data(market, RunConfig())`` with defaults:
   window_size=61, horizon=549, gamma=0.9998, splits 0.70/0.15/0.15,
   train/eval stride = horizon (non-overlapping targets), gap_tolerance=0.01,
   train-only robust normalization (median/IQR features, IQR/std target).
3. Linear features: each prepared [61, 6] window flattened to 366 dims,
   normalized with the same train-only ``Normalizer`` the BNN sees.
   Targets: normalized (raw / target_scale), metrics reported on the raw
   return scale by multiplying with ``normalizer.target_scale`` (the
   ``evaluation.py`` convention).
4. Models: (a) constant baseline = train-mean predictor with train-variance
   Gaussian (== ``UnconditionalGaussian`` on normalized train targets);
   (b) ridge regression, intercept unpenalized, closed-form via
   ``np.linalg.solve`` on the 367x367 augmented Gram matrix.  Alpha is
   selected on the VALIDATION split by Gaussian NLL with the residual
   variance fitted on train residuals -- the same selection metric the BNN
   uses for early stopping (``training.py`` tracks ``validation_nll``).
5. Metrics on TEST, matching ``evaluation.py`` conventions: Pearson
   correlation (``np.corrcoef`` with the zero-variance guard), directional
   accuracy ``mean(location * target > 0)``, MSE/MAE on raw returns,
   normalized Gaussian NLL, raw-scale Gaussian CRPS.  Plus Spearman
   correlation and the test-target sign balance ``P(target > 0)``.
6. Uncertainty: circular block bootstrap over test examples (block length 10;
   targets are non-overlapping by construction so near-independent), 10,000
   replicates, seeded -- 95% percentile CIs for correlation, directional
   accuracy, and NLL.

Deterministic and re-runnable: fixed seed, closed-form solve, no torch.
Run:  KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase0_linear_control.py
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import FEATURE_NAMES, prepare_data, read_parquet  # noqa: E402

DATA_PATH = REPO_ROOT / "data" / "processed" / "btc_training.parquet"
RESULTS_PATH = REPO_ROOT / "results" / "phase0" / "linear_control.json"
BNN_SUMMARY_PATH = REPO_ROOT / "results" / "btc_delayed_bnn" / "summary.json"

EXCHANGE = "binance"  # CLI defaults (bayesian_neural/cli.py: args.exchange)
SYMBOL = "BTC_USDT"  # CLI defaults (bayesian_neural/cli.py: args.symbol)

RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_BLOCK_LENGTH = 10  # examples per block; targets are non-overlapping
SEED = 0


# --------------------------------------------------------------------------- #
# Metrics (evaluation.py conventions)
# --------------------------------------------------------------------------- #
def pearson(location: np.ndarray, target: np.ndarray) -> float:
    """Pearson correlation with evaluation.py's zero-variance guard."""
    if np.std(location) <= 1e-12 or np.std(target) <= 1e-12:
        return 0.0
    return float(np.nan_to_num(np.corrcoef(location, target)[0, 1]))


def spearman(location: np.ndarray, target: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if np.std(location) <= 1e-12 or np.std(target) <= 1e-12:
        return 0.0
    return float(np.nan_to_num(float(spearmanr(location, target).statistic)))


def gaussian_nll_constant_variance(
    location: np.ndarray, target: np.ndarray, variance: float
) -> float:
    """Mean Gaussian NLL, probability.py convention (normalized scale)."""
    return float(
        0.5 * (math.log(2.0 * math.pi * variance) + np.mean((target - location) ** 2) / variance)
    )


def metric_bundle(
    location_norm: np.ndarray,
    target_norm: np.ndarray,
    target_scale: float,
    variance_norm: float,
) -> dict:
    """All reported metrics; NLL/CRPS follow evaluation.py (normalized / raw)."""
    location = location_norm * target_scale  # raw log-return scale
    target = target_norm * target_scale
    error = target - location
    std_raw = math.sqrt(variance_norm) * target_scale
    return {
        "sample_count": int(len(target)),
        "correlation": pearson(location_norm, target_norm),
        "spearman_correlation": spearman(location_norm, target_norm),
        "directional_accuracy": float(np.mean(location * target > 0.0)),
        "mse_raw_return": float(np.mean(error**2)),
        "rmse_raw_return": float(np.sqrt(np.mean(error**2))),
        "mae_raw_return": float(np.mean(np.abs(error))),
        "gaussian_nll_normalized": gaussian_nll_constant_variance(
            location_norm, target_norm, variance_norm
        ),
        "gaussian_crps_raw_return": float(
            _crps(location, std_raw, target).mean()
        ),
        "mean_pred_std_raw": std_raw,
        "target_positive_rate": float(np.mean(target > 0.0)),
    }


def _crps(mean: np.ndarray, std: float, target: np.ndarray) -> np.ndarray:
    """Analytical Gaussian CRPS (mirrors probability.gaussian_crps_numpy)."""
    from scipy.special import erf

    z = (target - mean) / std
    pdf = np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    return std * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))


# --------------------------------------------------------------------------- #
# Ridge (closed form, intercept unpenalized)
# --------------------------------------------------------------------------- #
def ridge_solve(
    x_train: np.ndarray, y_train: np.ndarray, alpha: float
) -> tuple[np.ndarray, float, float]:
    """Ridge with an unpenalized intercept via the augmented Gram matrix.

    Returns (weights incl. intercept, train residual variance MLE, R^2 on train).
    """
    n, d = x_train.shape
    design = np.concatenate((x_train, np.ones((n, 1))), axis=1)
    penalty = np.eye(d + 1) * alpha
    penalty[d, d] = 0.0  # intercept unpenalized
    gram = design.T @ design + penalty
    rhs = design.T @ y_train
    weights = np.linalg.solve(gram, rhs)
    residual = y_train - design @ weights
    residual_variance = float(np.mean(residual**2))  # MLE, matched to NLL fitting
    ss_tot = float(np.sum((y_train - y_train.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual**2)) / ss_tot if ss_tot > 0 else 0.0
    return weights, residual_variance, r2


def design_matrix(split_inputs: np.ndarray, normalizer) -> np.ndarray:
    """Flatten [examples, 61, 6] windows and apply the train-only normalizer."""
    normalized = normalizer.normalize_inputs(split_inputs)
    return np.asarray(normalized, dtype=np.float64).reshape(len(normalized), -1)


# --------------------------------------------------------------------------- #
# Circular block bootstrap
# --------------------------------------------------------------------------- #
def block_bootstrap_cis(
    location_norm: np.ndarray,
    target_norm: np.ndarray,
    target_scale: float,
    variance_norm: float,
) -> dict:
    """95% percentile CIs via circular block bootstrap over test examples."""
    rng = np.random.default_rng(SEED)
    n = len(target_norm)
    n_blocks = int(math.ceil(n / BOOTSTRAP_BLOCK_LENGTH))
    correlations = np.empty(BOOTSTRAP_REPLICATES)
    dir_acc = np.empty(BOOTSTRAP_REPLICATES)
    nlls = np.empty(BOOTSTRAP_REPLICATES)
    constant = 0.5 * math.log(2.0 * math.pi * variance_norm)
    for replicate in range(BOOTSTRAP_REPLICATES):
        starts = rng.integers(0, n, size=n_blocks)
        offsets = np.arange(BOOTSTRAP_BLOCK_LENGTH)
        index = ((starts[:, None] + offsets[None, :]) % n).reshape(-1)[:n]
        loc = location_norm[index]
        tgt = target_norm[index]
        correlations[replicate] = pearson(loc, tgt)
        dir_acc[replicate] = float(np.mean(loc * tgt > 0.0))
        nlls[replicate] = constant + 0.5 * np.mean((tgt - loc) ** 2) / variance_norm

    def interval(values: np.ndarray, point: float) -> dict:
        return {
            "point": float(point),
            "ci_low": float(np.percentile(values, 2.5)),
            "ci_high": float(np.percentile(values, 97.5)),
            "mean": float(np.mean(values)),
        }

    correlation_interval = interval(
        correlations, pearson(location_norm, target_norm)
    )
    dir_interval = interval(
        dir_acc, float(np.mean(location_norm * target_norm > 0.0))
    )
    nll_interval = interval(
        nlls,
        gaussian_nll_constant_variance(location_norm, target_norm, variance_norm),
    )
    return {
        "method": "circular_block_bootstrap",
        "replicates": BOOTSTRAP_REPLICATES,
        "block_length_examples": BOOTSTRAP_BLOCK_LENGTH,
        "seed": SEED,
        "correlation": correlation_interval,
        "directional_accuracy": dir_interval,
        "gaussian_nll_normalized": nll_interval,
        "target_scale_used_for_metrics": target_scale,
    }


# --------------------------------------------------------------------------- #
# Data diagnostics
# --------------------------------------------------------------------------- #
def data_diagnostics(market, config: RunConfig) -> dict:
    from bayesian_neural.data import infer_interval_ns

    differences = np.diff(market.timestamp_ns)
    interval = infer_interval_ns(market.timestamp_ns)
    contiguous = np.abs(differences - interval) / float(interval) <= config.gap_tolerance
    gaps = int(np.sum(~contiguous))
    seconds = float(interval) / 1e9
    return {
        "parquet_path": str(DATA_PATH),
        "exchange": EXCHANGE,
        "symbol": SYMBOL,
        "bars": int(market.bars),
        "first_timestamp_ns": int(market.timestamp_ns[0]),
        "last_timestamp_ns": int(market.timestamp_ns[-1]),
        "inferred_interval_ns": int(interval),
        "inferred_interval_minutes": seconds / 60.0,
        "gap_tolerance": config.gap_tolerance,
        "timestamp_gaps_beyond_tolerance": gaps,
        "coverage_days": float(
            (market.timestamp_ns[-1] - market.timestamp_ns[0]) / 86_400e9
        ),
        "feature_names": list(FEATURE_NAMES),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    started = time.perf_counter()
    config = RunConfig()  # defaults: window 61, horizon 549, gamma 0.9998

    market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
    diagnostics = data_diagnostics(market, config)

    prepared = prepare_data(market, config)
    normalizer = prepared.normalizer
    target_scale = normalizer.target_scale

    split_counts = {
        "train": int(len(prepared.train)),
        "validation": int(len(prepared.validation)),
        "test": int(len(prepared.test)),
    }

    # Flattened normalized design matrices and normalized targets.
    x = {
        name: design_matrix(split.inputs, normalizer)
        for name, split in (
            ("train", prepared.train),
            ("validation", prepared.validation),
            ("test", prepared.test),
        )
    }
    y = {
        name: np.asarray(normalizer.normalize_targets(split.targets), dtype=np.float64)
        for name, split in (
            ("train", prepared.train),
            ("validation", prepared.validation),
            ("test", prepared.test),
        )
    }

    # ---- (a) constant baseline: train-mean predictor, train-variance Gaussian
    baseline_mean = float(np.mean(y["train"]))
    baseline_variance = max(float(np.var(y["train"])), np.finfo(np.float64).tiny)
    baseline_loc = np.full_like(y["test"], baseline_mean)
    baseline_metrics = {
        name: metric_bundle(
            np.full_like(y[name], baseline_mean), y[name], target_scale, baseline_variance
        )
        for name in ("train", "validation", "test")
    }

    # ---- (b) ridge over the alpha grid; alpha chosen on VALIDATION NLL
    per_alpha = []
    fitted: dict[float, tuple[np.ndarray, float]] = {}
    for alpha in RIDGE_ALPHAS:
        weights, residual_variance, train_r2 = ridge_solve(
            x["train"], y["train"], alpha
        )
        fitted[alpha] = (weights, residual_variance)
        row = {"alpha": alpha, "train_residual_variance_mle": residual_variance, "train_r2": train_r2}
        for name in ("train", "validation", "test"):
            location = x[name] @ weights[:-1] + weights[-1]
            bundle = metric_bundle(location, y[name], target_scale, residual_variance)
            row[name] = bundle
        per_alpha.append(row)

    best = min(per_alpha, key=lambda row: row["validation"]["gaussian_nll_normalized"])
    selected_alpha = best["alpha"]
    best_by_val_corr = max(per_alpha, key=lambda row: row["validation"]["correlation"])

    weights, residual_variance = fitted[selected_alpha]
    ridge_location = {
        name: x[name] @ weights[:-1] + weights[-1] for name in ("train", "validation", "test")
    }
    ridge_metrics = {
        name: metric_bundle(ridge_location[name], y[name], target_scale, residual_variance)
        for name in ("train", "validation", "test")
    }

    bootstrap = block_bootstrap_cis(
        ridge_location["test"], y["test"], target_scale, residual_variance
    )

    bnn_reference = None
    if BNN_SUMMARY_PATH.exists():
        with open(BNN_SUMMARY_PATH) as handle:
            summary = json.load(handle)
        test_metrics = summary.get("test", {})
        bnn_reference = {
            "source": str(BNN_SUMMARY_PATH.relative_to(REPO_ROOT)),
            "test_correlation": test_metrics.get("correlation"),
            "test_gaussian_nll_normalized": test_metrics.get("gaussian_nll_normalized"),
            "test_directional_accuracy": test_metrics.get("directional_accuracy"),
            "test_sample_count": test_metrics.get("sample_count"),
            "historical_note": (
                "commit bab023e documented BNN corr 0.073 (iter 3) and a claimed "
                "0.303-0.305 after standardization; a plain sklearn linear fit was "
                "reported at corr ~0.31 on the same target"
            ),
        }

    runtime = time.perf_counter() - started
    result = {
        "experiment": "phase0_linear_control",
        "description": (
            "Matched linear-control: ridge regression vs constant baseline vs "
            "historical BNN on identical prepared data (repo pipeline reused)."
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "config": config.to_dict(),
        "data_diagnostics": diagnostics,
        "sample_counts": split_counts,
        "normalizer": {
            "target_scale_raw": target_scale,
            "feature_center": normalizer.feature_center.tolist(),
            "feature_scale": normalizer.feature_scale.tolist(),
        },
        "model": {
            "ridge": {
                "features": int(x["train"].shape[1]),
                "design": "flattened 61x6 window, train-only robust normalization, unpenalized intercept",
                "solver": "closed-form augmented Gram via numpy.linalg.solve",
                "alphas": list(RIDGE_ALPHAS),
                "selection": "validation Gaussian NLL with train-fitted residual variance (matched to BNN early stopping)",
                "selected_alpha": selected_alpha,
                "selected_alpha_by_validation_correlation": best_by_val_corr["alpha"],
            },
            "constant_baseline": {
                "train_mean_normalized": baseline_mean,
                "train_variance_normalized_mle": baseline_variance,
            },
        },
        "ridge_per_alpha": per_alpha,
        "ridge_test": {**ridge_metrics["test"], "alpha": selected_alpha},
        "ridge_all_splits": ridge_metrics,
        "constant_baseline_all_splits": baseline_metrics,
        "bootstrap_test": bootstrap,
        "bnn_reference": bnn_reference,
        "deviations": [],
        "runtime_seconds": runtime,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as handle:
        json.dump(result, handle, indent=2)

    # ---- console summary
    ridge_test = ridge_metrics["test"]
    base_test = baseline_metrics["test"]
    print(f"bars={diagnostics['bars']} gaps={diagnostics['timestamp_gaps_beyond_tolerance']} "
          f"interval={diagnostics['inferred_interval_minutes']:.0f}min")
    print(f"splits train/val/test = {split_counts['train']}/{split_counts['validation']}/{split_counts['test']}")
    print(f"selected alpha={selected_alpha} (val NLL); "
          f"val-corr-selected alpha={best_by_val_corr['alpha']}")
    print("ridge  test: corr={correlation:.4f} spearman={spearman_correlation:.4f} "
          "dir_acc={directional_accuracy:.4f} mse_raw={mse_raw_return:.6f} "
          "mae_raw={mae_raw_return:.6f} nll_norm={gaussian_nll_normalized:.4f}".format(**ridge_test))
    print("const  test: corr={correlation:.4f} dir_acc={directional_accuracy:.4f} "
          "mse_raw={mse_raw_return:.6f} nll_norm={gaussian_nll_normalized:.4f}".format(**base_test))
    corr_ci = bootstrap["correlation"]
    print(f"ridge test corr 95% CI = [{corr_ci['ci_low']:.4f}, {corr_ci['ci_high']:.4f}] "
          f"(block bootstrap, B={BOOTSTRAP_REPLICATES}, L={BOOTSTRAP_BLOCK_LENGTH})")
    print(f"test P(target>0) = {ridge_test['target_positive_rate']:.4f}")
    if bnn_reference:
        print(f"BNN reference corr = {bnn_reference['test_correlation']}")
    print(f"results -> {RESULTS_PATH} ({runtime:.1f}s)")


if __name__ == "__main__":
    main()
