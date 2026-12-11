#!/usr/bin/env python3
"""Pre-registered OOS BTC return predictability, PnL, and calibration probe."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from bayesian_neural.core import RunConfig  # noqa: E402
from bayesian_neural.engine import (  # noqa: E402
    EvalDecisionPolicy,
    PositionPredictions,
    evaluate_position_forecaster,
    predict_split,
    train_model,
)
from bayesian_neural.engine.training import _normalized_tensors  # noqa: E402
from bayesian_neural.market import (  # noqa: E402
    ExampleSplit,
    MarketSeries,
    PreparedData,
    prepare_data,
    read_parquet,
)
from bayesian_neural.pricing.position import (  # noqa: E402
    _GH_WEIGHTS,
    _GH_Z_NODES,
    DecisionPolicy,
    PositionSide,
    PositionSpec,
    ReturnForecast,
    assess_position,
)

_RIDGE_ALPHAS: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5)
_CONFORMAL_LEVELS: tuple[float, ...] = (0.50, 0.80, 0.95)
_MINUTES_PER_YEAR: float = 365.25 * 24.0 * 60.0
_FEE_REGIMES_BPS: tuple[tuple[str, float], ...] = (
    ("gross_0bps", 0.0),
    ("maker_4bps", 4.0),
    ("taker_10bps", 10.0),
)


@dataclass(frozen=True, slots=True)
class ReturnModelPredictions:
    """Denormalized return-space predictive moments for one split."""

    mean: np.ndarray
    aleatoric_variance: np.ndarray
    epistemic_variance: np.ndarray
    log_sigma_std: np.ndarray

    @property
    def total_variance(self) -> np.ndarray:
        if np.any(self.log_sigma_std > 0.0):
            expected_ale = self.aleatoric_variance * np.exp(
                2.0 * self.log_sigma_std * self.log_sigma_std
            )
            return expected_ale + self.epistemic_variance
        return self.aleatoric_variance + self.epistemic_variance


@dataclass(frozen=True, slots=True)
class RidgeReturnModel:
    """Causal OHLCV + multiscale volatility Ridge return predictor."""

    weights: np.ndarray
    intercept: float
    alpha: float
    residual_variance: float
    feature_names: tuple[str, ...]

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.intercept + features @ self.weights


def _slice_split(split: ExampleSplit, sl: slice) -> ExampleSplit:
    return ExampleSplit(
        inputs=np.ascontiguousarray(split.inputs[sl]),
        targets=np.ascontiguousarray(split.targets[sl]),
        start_bar=np.ascontiguousarray(split.start_bar[sl]),
        end_bar=np.ascontiguousarray(split.end_bar[sl]),
        target_end_bar=np.ascontiguousarray(split.target_end_bar[sl]),
        end_time_ns=np.ascontiguousarray(split.end_time_ns[sl]),
        static_inputs=(
            None
            if split.static_inputs is None
            else np.ascontiguousarray(split.static_inputs[sl])
        ),
    )


def _extract_ridge_features(
    split: ExampleSplit, data: PreparedData
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build compact causal OHLCV + multiscale features from normalized splits."""
    win = data.normalizer.normalize_inputs(split.inputs).astype(np.float64, copy=False)
    assert split.static_inputs is not None
    static = (
        data.normalizer.normalize_static(split.static_inputs).astype(
            np.float64, copy=False
        )
        if split.static_inputs.shape[1] > 0
        else np.empty((len(split), 0), dtype=np.float64)
    )
    close_ret = win[:, :, 3]
    high_ret = win[:, :, 1]
    low_ret = win[:, :, 2]
    vol_ret = win[:, :, 4]
    hl_range = high_ret - low_ret

    cols: list[np.ndarray] = [win[:, -1, :]]
    names: list[str] = [
        "last_open_ret",
        "last_high_ret",
        "last_low_ret",
        "last_close_ret",
        "last_vol_ret",
        "last_lag1_close_ret",
    ]

    w_len = win.shape[1]
    for lb in (3, 5, 15, 30, 61):
        k = min(lb, w_len)
        cols.append(np.mean(close_ret[:, -k:], axis=1, keepdims=True))
        names.append(f"close_ret_mean_{k}")

    for lb in (5, 15, 61):
        k = min(lb, w_len)
        cols.append(np.mean(vol_ret[:, -k:], axis=1, keepdims=True))
        names.append(f"vol_ret_mean_{k}")

    for lb in (15, 61):
        k = min(lb, w_len)
        cols.append(np.std(close_ret[:, -k:], axis=1, keepdims=True))
        names.append(f"close_ret_std_{k}")

    for lb in (5, 15, 61):
        k = min(lb, w_len)
        cols.append(np.mean(hl_range[:, -k:], axis=1, keepdims=True))
        names.append(f"hl_range_mean_{k}")

    if static.shape[1] > 0:
        cols.append(static)
        names.extend(f"static_{i}" for i in range(static.shape[1]))

    return np.ascontiguousarray(np.hstack(cols), dtype=np.float64), tuple(names)


def _fit_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: tuple[str, ...],
) -> RidgeReturnModel:
    """Fit Ridge with unpenalized intercept on train and pick alpha on validation MSE."""
    x_mean = np.mean(x_train, axis=0)
    y_mean = float(np.mean(y_train))
    xc = x_train - x_mean
    yc = y_train - y_mean
    xtx = xc.T @ xc
    xty = xc.T @ yc
    n_feat = xc.shape[1]
    eye = np.eye(n_feat, dtype=np.float64)

    best_alpha = _RIDGE_ALPHAS[0]
    best_mse = float("inf")
    best_w: np.ndarray | None = None
    best_b = y_mean

    for alpha in _RIDGE_ALPHAS:
        w = np.linalg.solve(xtx + float(alpha) * eye, xty)
        b = y_mean - float(x_mean @ w)
        val_pred = b + x_val @ w
        mse = float(np.mean((y_val - val_pred) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_w = w
            best_b = b

    assert best_w is not None
    train_resid = y_train - (best_b + x_train @ best_w)
    dof = max(len(y_train) - n_feat - 1, 1)
    resid_var = max(float(np.sum(train_resid * train_resid) / dof), 1e-16)
    return RidgeReturnModel(
        weights=best_w,
        intercept=float(best_b),
        alpha=best_alpha,
        residual_variance=resid_var,
        feature_names=feature_names,
    )


def _predict_bnn_split(
    model: torch.nn.Module,
    split: ExampleSplit,
    data: PreparedData,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict denormalized (mean, aleatoric_var, epistemic_var, total_var)."""
    win, static, target = _normalized_tensors(split, data)
    preds = predict_split(
        model,  # type: ignore[arg-type]
        win,
        target,
        batch_size,
        device,
        static_inputs=static,
    )
    scale = float(data.normalizer.target_scale)
    scale_sq = scale * scale
    mean = np.asarray(data.normalizer.denormalize_targets(preds.location), dtype=np.float64)
    ale = np.asarray(preds.aleatoric_variance, dtype=np.float64) * scale_sq
    epi = np.asarray(preds.epistemic_variance, dtype=np.float64) * scale_sq
    tot = np.asarray(preds.total_variance, dtype=np.float64) * scale_sq
    return mean, ale, epi, tot


def _return_point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_mean: float,
) -> dict[str, Any]:
    """Compute OOS point-forecast accuracy, correlation, hit rate, and R^2_OOS."""
    y = np.asarray(y_true, dtype=np.float64)
    mu = np.asarray(y_pred, dtype=np.float64)
    err = y - mu
    mse = float(np.mean(err * err))
    rmse = math.sqrt(mse)

    nonzero = mu != 0.0
    n_active = int(np.sum(nonzero))
    if np.std(mu) > 1e-15 and np.std(y) > 1e-15:
        pearson_r = float(np.nan_to_num(np.corrcoef(mu, y)[0, 1], nan=0.0))
        spearman_rho = float(np.nan_to_num(spearmanr(mu, y)[0], nan=0.0))
    else:
        pearson_r = 0.0
        spearman_rho = 0.0

    hit_rate_all = float(np.mean(mu * y > 0.0))
    hit_rate_active = (
        float(np.mean(mu[nonzero] * y[nonzero] > 0.0)) if n_active > 0 else None
    )

    denom_train = float(np.sum((y - train_mean) ** 2))
    denom_zero = float(np.sum(y * y))
    sse = float(np.sum(err * err))
    r2_oos_vs_train_mean = (1.0 - sse / denom_train) if denom_train > 1e-24 else 0.0
    r2_oos_vs_zero = (1.0 - sse / denom_zero) if denom_zero > 1e-24 else 0.0

    return {
        "n": int(len(y)),
        "active_signal_count": n_active,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "mse": mse,
        "rmse": rmse,
        "hit_rate_all": hit_rate_all,
        "hit_rate_active": hit_rate_active,
        "r2_oos": r2_oos_vs_train_mean,
        "r2_oos_vs_zero": r2_oos_vs_zero,
    }


def _vectorized_pnl_moments(
    pred: ReturnModelPredictions,
    realized_log_return: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized LTV + GH16 log-normal PnL moments matching ``assess_position`` at 0 fee."""
    mu = np.asarray(pred.mean, dtype=np.float64)
    ale = np.maximum(np.asarray(pred.aleatoric_variance, dtype=np.float64), 1e-24)
    epi = np.maximum(np.asarray(pred.epistemic_variance, dtype=np.float64), 0.0)
    lss = np.maximum(np.asarray(pred.log_sigma_std, dtype=np.float64), 0.0)
    r = np.asarray(realized_log_return, dtype=np.float64)

    has_lss = np.any(lss > 0.0)
    if has_lss:
        ale_nodes = ale[:, None] * np.exp(2.0 * lss[:, None] * _GH_Z_NODES[None, :])
        weights = _GH_WEIGHTS
    else:
        ale_nodes = ale[:, None]
        weights = np.array([1.0], dtype=np.float64)

    exp_mu_nodes = np.exp(mu[:, None] + 0.5 * (ale_nodes + epi[:, None]))
    mean_y = exp_mu_nodes @ weights
    ale_var_y = (
        np.exp(2.0 * mu[:, None] + 2.0 * epi[:, None] + ale_nodes)
        * np.expm1(ale_nodes)
    ) @ weights
    epi_m_terms = (
        np.exp(2.0 * mu[:, None] + ale_nodes + epi[:, None])
        * np.expm1(epi[:, None])
    )
    epi_var_y = (epi_m_terms @ weights) + (
        (exp_mu_nodes - mean_y[:, None]) ** 2
    ) @ weights
    tot_var_y = np.maximum(ale_var_y + epi_var_y, 1e-24)

    direction = np.where(mu > 0.0, 1.0, np.where(mu < 0.0, -1.0, 0.0))
    raw_simple = np.expm1(r)
    mean_gross = np.where(
        direction > 0.0,
        mean_y - 1.0,
        np.where(direction < 0.0, 1.0 - mean_y, 0.0),
    )
    # For direction == 0 (M0), keep realized_gross = expm1(r) for return-level calibration/PIT;
    # trading policies skip weight when mean == 0.
    realized_gross = np.where(direction < 0.0, -raw_simple, raw_simple)
    return direction, mean_gross, ale_var_y, epi_var_y, tot_var_y, realized_gross


def _verify_assess_position_parity(
    pred: ReturnModelPredictions,
    horizon: int,
    mean_gross: np.ndarray,
    ale_var_y: np.ndarray,
    epi_var_y: np.ndarray,
    tot_var_y: np.ndarray,
) -> float:
    """Assert vectorized GH16 moments match ``assess_position`` on sampled rows."""
    n = len(pred.mean)
    idx = np.unique(np.linspace(0, n - 1, min(n, 128), dtype=int))
    max_diff = 0.0
    pos = PositionSpec(
        side=PositionSide.FLAT,
        size=1.0,
        entry_price=1.0,
        current_price=1.0,
        fee_bps=0.0,
        horizon=horizon,
    )
    policy = DecisionPolicy(
        min_edge_prob=0.50,
        max_epistemic_share=0.50,
        min_expected_net_pnl=0.0,
        kelly_multiplier=0.25,
        max_kelly_fraction=1.0,
    )
    for i in idx:
        fc = ReturnForecast(
            mean=float(pred.mean[i]),
            aleatoric_variance=float(max(pred.aleatoric_variance[i], 1e-24)),
            epistemic_variance=float(max(pred.epistemic_variance[i], 0.0)),
            horizon=horizon,
            log_sigma_std=float(max(pred.log_sigma_std[i], 0.0)),
        )
        res = assess_position(pos, fc, policy)
        if pred.mean[i] != 0.0:
            max_diff = max(
                max_diff,
                abs(res.expected_net_pnl - float(mean_gross[i])),
                abs(res.aleatoric_pnl_variance - float(ale_var_y[i])),
                abs(res.epistemic_pnl_variance - float(epi_var_y[i])),
                abs(res.total_pnl_variance - float(tot_var_y[i])),
            )
    if max_diff > 1e-10:
        raise RuntimeError(
            f"Vectorized moments diverged from assess_position: max_diff={max_diff}"
        )
    return float(max_diff)


def _assess_position_summary(
    pred: ReturnModelPredictions,
    horizon: int,
    fee_rt_bps: float,
    realized_log_return: np.ndarray,
    max_samples: int = 2000,
) -> dict[str, Any]:
    """Run ``assess_position`` directly on evenly spaced test points for auditability."""
    n = len(pred.mean)
    idx = np.unique(np.linspace(0, n - 1, min(n, max_samples), dtype=int))
    pos = PositionSpec(
        side=PositionSide.FLAT,
        size=1.0,
        entry_price=1.0,
        current_price=1.0,
        fee_bps=fee_rt_bps / 2.0,
        horizon=horizon,
    )
    policy = DecisionPolicy(
        min_edge_prob=0.50,
        max_epistemic_share=0.50,
        min_expected_net_pnl=0.0,
        kelly_multiplier=0.25,
        max_kelly_fraction=1.0,
    )
    counts = {"TRADE_LONG": 0, "TRADE_SHORT": 0, "ABSTAIN": 0}
    prob_prof = np.empty(len(idx), dtype=np.float64)
    y_prof = np.empty(len(idx), dtype=np.float64)
    net_pnls = np.empty(len(idx), dtype=np.float64)
    fee_rate = (fee_rt_bps / 2.0) / 10_000.0
    for j, i in enumerate(idx):
        fc = ReturnForecast(
            mean=float(pred.mean[i]),
            aleatoric_variance=float(max(pred.aleatoric_variance[i], 1e-24)),
            epistemic_variance=float(max(pred.epistemic_variance[i], 0.0)),
            horizon=horizon,
            log_sigma_std=float(max(pred.log_sigma_std[i], 0.0)),
        )
        res = assess_position(pos, fc, policy)
        counts[res.signal.value] = counts.get(res.signal.value, 0) + 1
        prob_prof[j] = res.probability_profitable
        exp_r = math.exp(float(realized_log_return[i]))
        if pred.mean[i] > 0.0:
            y_prof[j] = 1.0 if ((1.0 - fee_rate) * exp_r - (1.0 + fee_rate)) > 0.0 else 0.0
        elif pred.mean[i] < 0.0:
            y_prof[j] = 1.0 if ((1.0 - fee_rate) - (1.0 + fee_rate) * exp_r) > 0.0 else 0.0
        else:
            y_prof[j] = 0.0

        if res.kelly_fraction > 0.0:
            net_pnls[j] = res.kelly_fraction * (
                (1.0 - fee_rate) * exp_r - (1.0 + fee_rate)
            )
        elif res.kelly_fraction < 0.0:
            net_pnls[j] = (-res.kelly_fraction) * (
                (1.0 - fee_rate) - (1.0 + fee_rate) * exp_r
            )
        else:
            net_pnls[j] = 0.0

    brier = float(np.mean((prob_prof - y_prof) ** 2))
    p_bar = float(np.mean(y_prof))
    ref = p_bar * (1.0 - p_bar)
    bss = float(1.0 - brier / ref) if ref > 1e-12 else None
    return {
        "audited_count": int(len(idx)),
        "signal_counts": counts,
        "gh16_prob_profitable_brier": brier,
        "gh16_prob_profitable_bss": bss,
        "audited_mean_net_pnl": float(np.mean(net_pnls)),
    }


def _circular_block_bootstrap(
    returns: np.ndarray,
    *,
    periods_per_year: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Circular block bootstrap CIs and centered-null p-values for mean PnL & Sharpe."""
    x = np.asarray(returns, dtype=np.float64)
    n = len(x)
    obs_mean = float(np.mean(x))
    obs_std = float(np.std(x, ddof=1)) if n > 1 else 0.0
    sqrt_ppy = math.sqrt(periods_per_year)
    obs_sharpe = (obs_mean / obs_std) * sqrt_ppy if obs_std > 1e-15 else 0.0

    if n < 4 or obs_std <= 1e-15:
        return {
            "n": int(n),
            "block_length": 0,
            "n_boot": int(n_boot),
            "obs_mean_net_pnl": obs_mean,
            "obs_sharpe_annualized": obs_sharpe,
            "mean_net_pnl_ci95": [obs_mean, obs_mean],
            "sharpe_annualized_ci95": [obs_sharpe, obs_sharpe],
            "mean_p_one_sided": 1.0,
            "mean_p_two_sided": 1.0,
            "sharpe_p_one_sided": 1.0,
            "sharpe_p_two_sided": 1.0,
        }

    block_len = max(10, int(round(n ** (1.0 / 3.0))))
    block_len = min(block_len, n)
    num_blocks = math.ceil(n / block_len)
    rng = np.random.default_rng(seed)

    x_ext = np.concatenate((x, x[: block_len - 1]))
    xc = x - obs_mean
    xc_ext = np.concatenate((xc, xc[: block_len - 1]))
    offsets = np.arange(block_len, dtype=np.int64)[None, None, :]

    boot_means = np.empty(n_boot, dtype=np.float64)
    boot_sharpes = np.empty(n_boot, dtype=np.float64)
    null_means = np.empty(n_boot, dtype=np.float64)
    null_sharpes = np.empty(n_boot, dtype=np.float64)

    chunk = 100
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        b = end - start
        starts = rng.integers(0, n, size=(b, num_blocks, 1), dtype=np.int64)
        idx = (starts + offsets).reshape(b, num_blocks * block_len)[:, :n]

        samples = x_ext[idx]
        m = np.mean(samples, axis=1)
        s = np.std(samples, axis=1, ddof=1)
        boot_means[start:end] = m
        boot_sharpes[start:end] = (
            np.divide(m, s, out=np.zeros_like(m), where=s > 1e-15) * sqrt_ppy
        )

        c_samples = xc_ext[idx]
        mc = np.mean(c_samples, axis=1)
        sc = np.std(c_samples, axis=1, ddof=1)
        null_means[start:end] = mc
        null_sharpes[start:end] = (
            np.divide(mc, sc, out=np.zeros_like(mc), where=sc > 1e-15) * sqrt_ppy
        )

    mean_p_one = float((1 + np.sum(null_means >= obs_mean)) / (n_boot + 1))
    mean_p_two = float((1 + np.sum(np.abs(null_means) >= abs(obs_mean))) / (n_boot + 1))
    sharpe_p_one = float((1 + np.sum(null_sharpes >= obs_sharpe)) / (n_boot + 1))
    sharpe_p_two = float(
        (1 + np.sum(np.abs(null_sharpes) >= abs(obs_sharpe))) / (n_boot + 1)
    )

    return {
        "n": int(n),
        "block_length": int(block_len),
        "n_boot": int(n_boot),
        "obs_mean_net_pnl": obs_mean,
        "obs_sharpe_annualized": obs_sharpe,
        "mean_net_pnl_ci95": [
            float(np.quantile(boot_means, 0.025)),
            float(np.quantile(boot_means, 0.975)),
        ],
        "sharpe_annualized_ci95": [
            float(np.quantile(boot_sharpes, 0.025)),
            float(np.quantile(boot_sharpes, 0.975)),
        ],
        "mean_p_one_sided": mean_p_one,
        "mean_p_two_sided": mean_p_two,
        "sharpe_p_one_sided": sharpe_p_one,
        "sharpe_p_two_sided": sharpe_p_two,
    }


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni step-down adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, scaled)
        adjusted[idx] = running_max
    return adjusted


def _compact_conformal(conformal_dict: dict[str, Any] | None) -> dict[str, Any] | None:
    if conformal_dict is None:
        return None
    out: dict[str, Any] = {
        "cal_count": conformal_dict["cal_count"],
        "active_count": conformal_dict["active_count"],
    }
    for pct in ("50", "80", "95"):
        out[f"sym_coverage_{pct}"] = conformal_dict.get(f"sym_coverage_{pct}")
        out[f"sym_mean_width_{pct}"] = conformal_dict.get(f"sym_mean_width_{pct}")
        out[f"asym_coverage_{pct}"] = conformal_dict.get(f"asym_coverage_{pct}")
        out[f"lcb_miss_rate_{pct}"] = conformal_dict.get(f"lcb_miss_rate_{pct}")
    return out


def _evaluate_model_pnl_and_calibration(
    *,
    model_name: str,
    horizon: int,
    test_pred: ReturnModelPredictions,
    cal_pred: ReturnModelPredictions,
    test_realized_r: np.ndarray,
    cal_realized_r: np.ndarray,
    periods_per_year: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one model across fee regimes and gating/sizing policies."""
    (
        te_dir,
        te_mean_gross,
        te_ale_y,
        te_epi_y,
        te_tot_y,
        te_real_gross,
    ) = _vectorized_pnl_moments(test_pred, test_realized_r)
    (
        _,
        cal_mean_gross,
        cal_ale_y,
        cal_epi_y,
        cal_tot_y,
        cal_real_gross,
    ) = _vectorized_pnl_moments(cal_pred, cal_realized_r)

    max_parity_diff = _verify_assess_position_parity(
        test_pred, horizon, te_mean_gross, te_ale_y, te_epi_y, te_tot_y
    )

    # Zero-signal models (M0) must never trade under unit_always.
    unit_max_weight = 0.0 if np.all(te_dir == 0.0) else 1.0
    policies: dict[str, EvalDecisionPolicy] = {
        "kelly_gated": EvalDecisionPolicy(
            mode="kelly",
            kelly_fraction=0.25,
            max_weight=1.0,
            min_expected_net_pnl=0.0,
            min_prob_profitable=0.50,
            max_epistemic_share=0.50,
        ),
        "unit_always": EvalDecisionPolicy(
            mode="unit",
            max_weight=unit_max_weight,
            min_expected_net_pnl=-1e9,
            min_prob_profitable=0.0,
            min_snr=-1e9,
            max_epistemic_share=1.0,
        ),
    }

    regimes: dict[str, Any] = {}
    for fee_idx, (fee_tag, fee_bps) in enumerate(_FEE_REGIMES_BPS):
        cost = fee_bps / 10_000.0
        preds_test = PositionPredictions(
            mean_gross=te_mean_gross,
            aleatoric_variance=te_ale_y,
            epistemic_variance=te_epi_y,
            total_variance=te_tot_y,
            realized_gross=te_real_gross,
            round_trip_cost=cost,
        )
        preds_cal = PositionPredictions(
            mean_gross=cal_mean_gross,
            aleatoric_variance=cal_ale_y,
            epistemic_variance=cal_epi_y,
            total_variance=cal_tot_y,
            realized_gross=cal_real_gross,
            round_trip_cost=cost,
        )

        policy_out: dict[str, Any] = {}
        for pol_idx, (pol_name, policy) in enumerate(policies.items()):
            ev = evaluate_position_forecaster(
                preds_test,
                policy=policy,
                periods_per_year=periods_per_year,
                cal_preds=preds_cal,
                levels=_CONFORMAL_LEVELS,
            )
            m = dict(ev.metrics)
            conformal_all = _compact_conformal(m.pop("conformal", None))
            conformal_active = _compact_conformal(m.pop("conformal_active", None))
            m.pop("pit_histogram", None)
            boot = _circular_block_bootstrap(
                ev.net_returns,
                periods_per_year=periods_per_year,
                n_boot=n_boot,
                seed=seed + 100 * fee_idx + 17 * pol_idx,
            )
            policy_out[pol_name] = {
                "metrics": m,
                "conformal": conformal_all,
                "conformal_active": conformal_active,
                "bootstrap": boot,
            }

        audit_assess = (
            _assess_position_summary(test_pred, horizon, fee_bps, test_realized_r)
            if model_name == "BNN_Return_Vol" and fee_bps > 0.0
            else None
        )
        regimes[fee_tag] = {
            "fee_round_trip_bps": fee_bps,
            "policies": policy_out,
            "assess_position_audit": audit_assess,
        }

    return {
        "assess_position_parity_max_diff": max_parity_diff,
        "regimes": regimes,
    }


def _resolve_train_stride(bars: int, train_fraction: float, horizon: int, max_train_samples: int) -> int:
    approx_train_bars = int(bars * train_fraction)
    if max_train_samples <= 0 or (approx_train_bars // horizon) <= max_train_samples:
        return horizon
    mult = math.ceil((approx_train_bars / float(horizon)) / float(max_train_samples))
    return int(horizon * max(1, mult))


def _run_horizon(
    market: MarketSeries,
    horizon: int,
    *,
    epochs: int,
    max_train_samples: int,
    n_boot: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    train_stride = _resolve_train_stride(market.bars, 0.70, horizon, max_train_samples)

    common_cfg = dict(
        window_size=61,
        horizon=horizon,
        rv_horizons=(5, 15, 60, 240, 1440, 7200, 21600),
        gk_horizons=(5, 15, 60, 240, 1440),
        semivariance_horizons=(15, 60),
        hidden_sizes=(64, 32),
        use_summary_skip=True,
        prior_std=0.1,
        rho_init=-4.0,
        std_floor=1e-4,
        variance_floor=1e-6,
        eb_enabled=True,
        loss_mode="elbo_gaussian",
        train_fraction=0.70,
        validation_fraction=0.15,
        train_stride=train_stride,
        evaluation_stride=horizon,
        batch_size=512,
        epochs=epochs,
        patience=max(4, min(8, epochs)),
        min_epochs=min(4, epochs),
        learning_rate=0.002,
        gradient_clip=10.0,
        kl_weight=0.5,
        kl_warmup_epochs=min(3, epochs),
        seed=seed,
        device=device,
    )
    ret_cfg = RunConfig(target_mode="horizon_return", **common_cfg)
    vol_cfg = RunConfig(target_mode="log_realized_volatility", **common_cfg)

    ret_data = prepare_data(market, ret_cfg)
    vol_data = prepare_data(market, vol_cfg)
    if not (
        np.array_equal(ret_data.train.end_bar, vol_data.train.end_bar)
        and np.array_equal(ret_data.validation.end_bar, vol_data.validation.end_bar)
        and np.array_equal(ret_data.test.end_bar, vol_data.test.end_bar)
    ):
        raise RuntimeError("Return and volatility splits have mismatched anchors")

    n_val = len(ret_data.validation)
    if n_val < 40:
        raise RuntimeError(f"Validation split too small ({n_val}) for val_sel/val_cal split")
    val_mid = n_val // 2
    val_sel_ret = _slice_split(ret_data.validation, slice(0, val_mid))
    val_cal_ret = _slice_split(ret_data.validation, slice(val_mid, n_val))
    val_sel_vol = _slice_split(vol_data.validation, slice(0, val_mid))
    val_cal_vol = _slice_split(vol_data.validation, slice(val_mid, n_val))

    ret_data_train = replace(ret_data, validation=val_sel_ret)
    vol_data_train = replace(vol_data, validation=val_sel_vol)

    # Realized log-returns: close[t] -> close[t+H] AND 1-bar delayed open[t+1] -> close[t+H].
    test_close_r = ret_data.test.targets.astype(np.float64, copy=False)
    cal_close_r = val_cal_ret.targets.astype(np.float64, copy=False)

    test_open_r = np.log(
        market.close[ret_data.test.target_end_bar] / market.open[ret_data.test.end_bar + 1]
    ).astype(np.float64, copy=False)
    cal_open_r = np.log(
        market.close[val_cal_ret.target_end_bar] / market.open[val_cal_ret.end_bar + 1]
    ).astype(np.float64, copy=False)

    interval_minutes = (ret_data.expected_interval_ns / 1e9) / 60.0
    periods_per_year = _MINUTES_PER_YEAR / (interval_minutes * float(horizon))

    # --- M0 & M1 ---
    y_train = ret_data.train.targets.astype(np.float64, copy=False)
    train_mean = float(np.mean(y_train))
    train_var = max(float(np.var(y_train)), 1e-16)

    preds_by_model: dict[str, dict[str, ReturnModelPredictions]] = {}
    preds_by_model["M0"] = {
        "val_cal": ReturnModelPredictions(
            mean=np.zeros(len(val_cal_ret), dtype=np.float64),
            aleatoric_variance=np.full(len(val_cal_ret), train_var, dtype=np.float64),
            epistemic_variance=np.zeros(len(val_cal_ret), dtype=np.float64),
            log_sigma_std=np.zeros(len(val_cal_ret), dtype=np.float64),
        ),
        "test": ReturnModelPredictions(
            mean=np.zeros(len(ret_data.test), dtype=np.float64),
            aleatoric_variance=np.full(len(ret_data.test), train_var, dtype=np.float64),
            epistemic_variance=np.zeros(len(ret_data.test), dtype=np.float64),
            log_sigma_std=np.zeros(len(ret_data.test), dtype=np.float64),
        ),
    }
    preds_by_model["M1"] = {
        "val_cal": ReturnModelPredictions(
            mean=np.full(len(val_cal_ret), train_mean, dtype=np.float64),
            aleatoric_variance=np.full(len(val_cal_ret), train_var, dtype=np.float64),
            epistemic_variance=np.zeros(len(val_cal_ret), dtype=np.float64),
            log_sigma_std=np.zeros(len(val_cal_ret), dtype=np.float64),
        ),
        "test": ReturnModelPredictions(
            mean=np.full(len(ret_data.test), train_mean, dtype=np.float64),
            aleatoric_variance=np.full(len(ret_data.test), train_var, dtype=np.float64),
            epistemic_variance=np.zeros(len(ret_data.test), dtype=np.float64),
            log_sigma_std=np.zeros(len(ret_data.test), dtype=np.float64),
        ),
    }

    # --- M2: Compact causal OHLCV Ridge ---
    x_tr, ridge_feat_names = _extract_ridge_features(ret_data.train, ret_data)
    x_vs, _ = _extract_ridge_features(val_sel_ret, ret_data)
    x_vc, _ = _extract_ridge_features(val_cal_ret, ret_data)
    x_te, _ = _extract_ridge_features(ret_data.test, ret_data)
    ridge = _fit_ridge(
        x_tr,
        y_train,
        x_vs,
        val_sel_ret.targets.astype(np.float64, copy=False),
        ridge_feat_names,
    )
    preds_by_model["M2"] = {
        "val_cal": ReturnModelPredictions(
            mean=ridge.predict(x_vc),
            aleatoric_variance=np.full(len(val_cal_ret), ridge.residual_variance, dtype=np.float64),
            epistemic_variance=np.zeros(len(val_cal_ret), dtype=np.float64),
            log_sigma_std=np.zeros(len(val_cal_ret), dtype=np.float64),
        ),
        "test": ReturnModelPredictions(
            mean=ridge.predict(x_te),
            aleatoric_variance=np.full(len(ret_data.test), ridge.residual_variance, dtype=np.float64),
            epistemic_variance=np.zeros(len(ret_data.test), dtype=np.float64),
            log_sigma_std=np.zeros(len(ret_data.test), dtype=np.float64),
        ),
    }

    # --- BNN_Return_Vol: Return BNN + Volatility BNN ---
    ret_res = train_model(ret_cfg, ret_data_train)
    vol_res = train_model(vol_cfg, vol_data_train, close=market.close)
    ret_dev = next(ret_res.model.parameters()).device
    vol_dev = next(vol_res.model.parameters()).device

    ret_vc_mean, _, ret_vc_epi, _ = _predict_bnn_split(
        ret_res.model, val_cal_ret, ret_data, ret_cfg.batch_size, ret_dev
    )
    ret_te_mean, ret_te_ale, ret_te_epi, ret_te_tot = _predict_bnn_split(
        ret_res.model, ret_data.test, ret_data, ret_cfg.batch_size, ret_dev
    )
    vol_vc_mean, _, _, vol_vc_tot = _predict_bnn_split(
        vol_res.model, val_cal_vol, vol_data, vol_cfg.batch_size, vol_dev
    )
    vol_te_mean, _, _, vol_te_tot = _predict_bnn_split(
        vol_res.model, vol_data.test, vol_data, vol_cfg.batch_size, vol_dev
    )

    max_gh_z = float(np.max(_GH_Z_NODES))

    def _safe_bnn_return_vol(
        r_mean: np.ndarray,
        r_epi: np.ndarray,
        v_mean: np.ndarray,
        v_tot: np.ndarray,
    ) -> ReturnModelPredictions:
        ale = float(horizon) * np.exp(np.clip(v_mean, -50.0, 20.0))
        raw_lss = 0.5 * np.sqrt(np.maximum(v_tot, 0.0))
        # Bound outer GH16 quadrature node variance <= 0.5 (sigma_H <= 70.7% at +6.6 sigma)
        # so exp(ale_nodes)*expm1(ale_nodes) remains numerically well-conditioned.
        lss_cap = np.maximum(
            0.0, np.log(np.maximum(0.5 / np.maximum(ale, 1e-24), 1.0)) / (2.0 * max_gh_z)
        )
        return ReturnModelPredictions(
            mean=r_mean,
            aleatoric_variance=ale,
            epistemic_variance=r_epi,
            log_sigma_std=np.minimum(raw_lss, lss_cap),
        )

    preds_by_model["BNN_Return_Vol"] = {
        "val_cal": _safe_bnn_return_vol(
            ret_vc_mean, ret_vc_epi, vol_vc_mean, vol_vc_tot
        ),
        "test": _safe_bnn_return_vol(
            ret_te_mean, ret_te_epi, vol_te_mean, vol_te_tot
        ),
    }

    # Evaluate each model on frozen test split.
    models_out: dict[str, Any] = {}
    for m_idx, (model_name, split_preds) in enumerate(preds_by_model.items()):
        te_p = split_preds["test"]
        cal_p = split_preds["val_cal"]
        point_close_t = _return_point_metrics(test_close_r, te_p.mean, train_mean)
        point_open_t1 = _return_point_metrics(test_open_r, te_p.mean, train_mean)

        exec_close_t = _evaluate_model_pnl_and_calibration(
            model_name=model_name,
            horizon=horizon,
            test_pred=te_p,
            cal_pred=cal_p,
            test_realized_r=test_close_r,
            cal_realized_r=cal_close_r,
            periods_per_year=periods_per_year,
            n_boot=n_boot,
            seed=seed + 10_000 * horizon + 1000 * m_idx,
        )
        exec_open_t1 = _evaluate_model_pnl_and_calibration(
            model_name=model_name,
            horizon=horizon,
            test_pred=te_p,
            cal_pred=cal_p,
            test_realized_r=test_open_r,
            cal_realized_r=cal_open_r,
            periods_per_year=periods_per_year,
            n_boot=n_boot,
            seed=seed + 10_000 * horizon + 1000 * m_idx + 500,
        )
        models_out[model_name] = {
            "point_metrics_close_t": point_close_t,
            "point_metrics_open_t1": point_open_t1,
            "execution_close_t": exec_close_t,
            "execution_open_t1": exec_open_t1,
        }

    # Extra diagnostics on underlying BNNs & baselines
    return {
        "horizon_bars": int(horizon),
        "train_stride_bars": int(train_stride),
        "evaluation_stride_bars": int(horizon),
        "purge_gap_min_bars": int(ret_cfg.window_size + horizon),
        "periods_per_year": float(periods_per_year),
        "split_counts": {
            "train": int(len(ret_data.train)),
            "val_selection": int(len(val_sel_ret)),
            "val_calibration": int(len(val_cal_ret)),
            "test": int(len(ret_data.test)),
            "gap_dropped": dict(ret_data.gap_dropped_examples),
        },
        "split_spans_end_bar": {
            "train": [int(ret_data.train.end_bar[0]), int(ret_data.train.end_bar[-1])],
            "val_selection": [int(val_sel_ret.end_bar[0]), int(val_sel_ret.end_bar[-1])],
            "val_calibration": [int(val_cal_ret.end_bar[0]), int(val_cal_ret.end_bar[-1])],
            "test": [int(ret_data.test.end_bar[0]), int(ret_data.test.end_bar[-1])],
        },
        "diagnostics": {
            "train_return_mean": train_mean,
            "train_return_std": math.sqrt(train_var),
            "ridge_alpha": float(ridge.alpha),
            "ridge_feature_count": int(len(ridge.feature_names)),
            "ridge_residual_std": math.sqrt(ridge.residual_variance),
            "ret_bnn": {
                "best_epoch": int(ret_res.best_epoch),
                "duration_seconds": float(ret_res.duration_seconds),
                "test_nll_normalized": float(
                    ret_res.test.metrics["predictive_nll_normalized"]
                ),
                "test_nll_vs_uncond": float(
                    ret_res.test.metrics["nll_improvement_vs_unconditional"]
                ),
                "test_mean_aleatoric_std": float(np.mean(np.sqrt(ret_te_ale))),
                "test_mean_epistemic_std": float(np.mean(np.sqrt(ret_te_epi))),
                "test_mean_total_std": float(np.mean(np.sqrt(ret_te_tot))),
                "model_diagnostics": ret_res.model.diagnostics(),
            },
            "vol_bnn": {
                "best_epoch": int(vol_res.best_epoch),
                "duration_seconds": float(vol_res.duration_seconds),
                "test_correlation": float(vol_res.test.metrics["correlation"]),
                "test_nll_normalized": float(
                    vol_res.test.metrics["predictive_nll_normalized"]
                ),
                "har_test_correlation": (
                    None
                    if vol_res.har_baseline is None
                    else float(vol_res.har_baseline.metrics["correlation"])
                ),
                "test_mean_log_sigma_std": float(
                    np.mean(0.5 * np.sqrt(np.maximum(vol_te_tot, 0.0)))
                ),
            },
        },
        "models": models_out,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def _apply_holm_bonferroni(horizon_results: list[dict[str, Any]]) -> None:
    """Attach Holm-Bonferroni adjusted p-values across horizons for each family."""
    if not horizon_results:
        return
    model_names = list(horizon_results[0]["models"].keys())
    exec_modes = ("execution_close_t", "execution_open_t1")
    fee_tags = tuple(tag for tag, _ in _FEE_REGIMES_BPS)
    policies = ("kelly_gated", "unit_always")
    p_keys = (
        "mean_p_one_sided",
        "mean_p_two_sided",
        "sharpe_p_one_sided",
        "sharpe_p_two_sided",
    )

    for model_name in model_names:
        for exec_mode in exec_modes:
            for fee_tag in fee_tags:
                for pol_name in policies:
                    for p_key in p_keys:
                        raw_ps = [
                            float(
                                hr["models"][model_name][exec_mode]["regimes"][fee_tag][
                                    "policies"
                                ][pol_name]["bootstrap"][p_key]
                            )
                            for hr in horizon_results
                        ]
                        adj_ps = _holm_bonferroni(raw_ps)
                        for hr, adj in zip(horizon_results, adj_ps):
                            boot = hr["models"][model_name][exec_mode]["regimes"][
                                fee_tag
                            ]["policies"][pol_name]["bootstrap"]
                            boot[f"{p_key}_holm"] = float(adj)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Input OHLCV parquet path.")
    parser.add_argument(
        "--horizons",
        type=str,
        required=True,
        help="Comma-separated bar horizons, e.g. 5,15 or 5,15,60,240,1440.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--epochs", type=int, default=15, help="Max training epochs.")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=60_000,
        help="Target cap for non-overlapping training examples via integer H-multiple stride.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=1000,
        help="Circular block-bootstrap replicates per series.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="Compute device.",
    )
    args = parser.parse_args(argv)

    horizons = [int(part.strip()) for part in args.horizons.split(",") if part.strip()]
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError("--horizons must contain positive integers")

    t_start = time.perf_counter()
    market = read_parquet(args.data)

    horizon_results: list[dict[str, Any]] = []
    for horizon in horizons:
        print(f"[probe] Running horizon H={horizon} ...", flush=True)
        res = _run_horizon(
            market,
            horizon,
            epochs=args.epochs,
            max_train_samples=args.max_train_samples,
            n_boot=args.bootstrap_samples,
            seed=args.seed,
            device=args.device,
        )
        horizon_results.append(res)
        print(
            f"[probe] Finished H={horizon} in {res['elapsed_seconds']:.1f}s "
            f"(train={res['split_counts']['train']}, "
            f"val_sel={res['split_counts']['val_selection']}, "
            f"val_cal={res['split_counts']['val_calibration']}, "
            f"test={res['split_counts']['test']})",
            flush=True,
        )

    _apply_holm_bonferroni(horizon_results)

    payload = {
        "protocol": {
            "data_path": str(args.data),
            "market_bars": int(market.bars),
            "horizons": horizons,
            "epochs": int(args.epochs),
            "max_train_samples": int(args.max_train_samples),
            "bootstrap_samples": int(args.bootstrap_samples),
            "seed": int(args.seed),
            "dropout_used": False,
            "monte_carlo_sampling_used": False,
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "val_selection_vs_conformal_split": "50% chronological prefix selection / 50% chronological suffix conformal calibration",
        },
        "total_elapsed_seconds": float(time.perf_counter() - t_start),
        "horizons": {str(r["horizon_bars"]): r for r in horizon_results},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[probe] Saved results to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
