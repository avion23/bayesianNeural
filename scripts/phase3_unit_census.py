#!/usr/bin/env python3
"""Phase 3: first unit-level census of the trained volatility BNN.

Question
--------
Every prior artifact in this repo is an end metric (NLL, CRPS, correlation).
This is the first study that opens the checkpoint and looks at individual
hidden units, applying Nick Cammarata's "Neural Networks Are Already Clean"
methodology: are the units legible coarse detectors, arbitrary tangles, or
dead weight?

Model under study
-----------------
``BayesianReturnModel`` (bayesian_neural/model.py): 61x6 -> 128 -> 64 -> 2,
factorized Gaussian weights, analytical ADF moment propagation.  There is no
hidden state to hook: the forward pass IS the moment recursion, so this
script replicates it manually (``moment_forward``) and asserts elementwise
equality with ``model.predict`` on every batch it studies.

Activation semantics (verified against NPNActivation: r=1, q=2, tau=1):
the scalar map is ``a(z) = 1 - 2*exp(-z^2/2)``, an EVEN function with
minimum -1 at z=0 and asymptote +1.  Hidden units are therefore
boundary-distance detectors: they fire for |w.x + b| large in EITHER
direction and die near their own hyperplane.  Thresholds used below:
    a(z) >  0.8  <=>  |z| > 2.146  (saturated toward the +1 asymptote)
    a(z) > -0.2  <=>  |z| > 1.011  (away from own boundary)
    a(z) < -0.8  <=>  |z| < 0.459  (parked AT own boundary, the dead zone)

Experiments
-----------
E1 census     per hidden layer, per model: post-NPN per-unit mean/var over a
              fixed test batch; activation spread, saturation/pinning
              fractions, dead units (spread < 1e-6), near-duplicate pairs
              (|corr| > 0.98 across the batch).
E2 poles      layer 1 only (interpretable input geometry): for the highest-
              spread units, reshape the 366-weight posterior mean into
              (61 lag, 6 channel) [flatten order verified in-script], report
              channel L2 dominance + lag profile, then contrast raw window
              statistics of the top-32 |pre-activation| examples (split by
              the sign of z -- the NPN even-function semantics) against the
              32 examples nearest the unit's boundary (|z| ~ 0).
E3 gates      for the highest-spread layer-2 units: perturb the unit's
              post-NPN mean by +-0.5, re-run the final layer moments, and
              measure delta-mean-head vs delta-logvar-head.  Classify
              mean-gates / variance-gates / mixed; cross-reference each
              gate's pre-activation (z2) pole geometry against raw window
              statistics to ask whether variance-gates are vol-shaped.
E4 growth     retrain once (seed 0, full data) with epochs=25 saving state at
              epochs {0(init),1,2,3,5,8,13,21}; recompute per-unit spread on
              the fixed batch at each checkpoint; classify each unit as
              grew-monotonically / thrashed / stayed-near-prior.  Per-step
              pre-clip gradient norms are recorded to check whether the
              phase-2 finding of heavy gradient-clip binding is visible at
              unit level.  Epoch-1 weights are verified bitwise-identical
              across two independent runs and against ``train_model``.

Protocol
--------
Canonical repo path, unmodified: read_parquet + prepare_data on the full BTC
1-min stream, window 61, horizon 549, strides = horizon, purged chronological
splits, train-only robust normalization.  Training config is the phase-2
ablation winner (results/phase2/ablation_grid.json):
target_mode=log_realized_volatility, kl_weight=0.1, kl_warmup_epochs=0,
epochs=100, patience=40, min_epochs=10, batch 256, AdamW lr 3e-3.
num_threads=1 (instead of phase-2's 8) so the whole script is bitwise
deterministic; this is an execution knob, not a protocol change.  Models are
selected on validation NLL inside ``train_model`` exactly as the repo does.

The HAR-residual recipe (phase 2 winner variant: 9-feature inputs, network
predicts target - HAR_OLS) is retrained for seed 0 by importing the phase-2
helpers read-only (``scripts/phase2_har_seed.py`` is never modified).

Determinism: every training call seeds python/numpy/torch from config.seed
and enables deterministic algorithms; all analysis is closed-form numpy.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase3_unit_census.py
     [--quick] [--seeds 0 1 2] [--skip-residual] [--out results/phase3]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import (  # noqa: E402
    FEATURE_NAMES,
    MarketSeries,
    PreparedData,
    prepare_data,
    read_parquet,
)
from bayesian_neural.model import BayesianReturnModel  # noqa: E402
from bayesian_neural.probability import gaussian_nll  # noqa: E402
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    _ranges,
    build_model,
    kl_weight_for_epoch,
    train_model,
)
import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)

DATA_PATH = REPO_ROOT / "data" / "processed" / "btc_training.parquet"
DEFAULT_OUT = REPO_ROOT / "results" / "phase3"
EXCHANGE = "binance"
SYMBOL = "BTC_USDT"

# Phase-2 ablation winner (validation-NLL selection) and shared protocol.
WINNER = dict(kl_weight=0.1, kl_warmup_epochs=0)
PROTOCOL = dict(epochs=100, patience=40, min_epochs=10)
BATCH_SIZE = 256

# Activation thresholds derived from a(z) = 1 - 2 exp(-z^2 / 2); see docstring.
SATURATED_MEAN = 0.8  # |z| > 2.146
AWAY_BOUNDARY_MEAN = -0.2  # |z| > 1.011
AT_BOUNDARY_MEAN = -0.8  # |z| < 0.459
DEAD_SPREAD = 1e-6
NEAR_DEAD_SPREAD = 1e-4
DUPLICATE_CORR = 0.98

TOP_POLE_UNITS = 8  # E2 units per model (layer 1)
TOP_GATE_UNITS = 16  # E3 units per model (layer 2)
POLE_GROUP_SIZE = 32
GATE_DELTA = 0.5
GROWTH_EPOCHS = 25
GROWTH_CHECKPOINTS = (0, 1, 2, 3, 5, 8, 13, 21)

HAR_CHANNEL_NAMES = ("har_log_rv_1x", "har_log_rv_5x", "har_log_rv_22x")

WINDOW_STAT_KEYS = (
    "window_abs_close_return_mean",
    "window_realized_vol",
    "window_volume_change_mean",
    "window_volume_trend",
    "target_log_rv_raw",
    "target_log_rv_normalized",
)


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def sanitize(value: Any) -> Any:
    """Convert numpy scalars/arrays to plain JSON types, recursively."""
    if isinstance(value, np.ndarray):
        return [sanitize(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float):
        return float(value)
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() <= 0.0 or b.std() <= 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def channel_names(num_features: int) -> tuple[str, ...]:
    if num_features == len(FEATURE_NAMES):
        return tuple(FEATURE_NAMES)
    return tuple(FEATURE_NAMES) + HAR_CHANNEL_NAMES[: num_features - len(FEATURE_NAMES)]


def verify_flattening_order() -> None:
    """Assert flatten(1) on [batch, lag, channel] is row-major lag-major.

    Justifies reshaping a layer-1 weight row into (window_size, num_features)
    as (lag, channel).
    """
    x = torch.arange(61 * 9, dtype=torch.float32).reshape(1, 61, 9)
    flat = x.flatten(1)
    for lag in (0, 1, 17, 60):
        for channel in (0, 3, 5, 8):
            assert float(flat[0, lag * 9 + channel]) == float(x[0, lag, channel])
    assert FEATURE_NAMES[3] == "close_log_return"
    assert FEATURE_NAMES[4] == "volume_log_return"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data() -> tuple[MarketSeries, PreparedData, RunConfig]:
    config = RunConfig(
        target_mode="log_realized_volatility",
        **WINNER,
        **PROTOCOL,
        num_threads=1,
        seed=0,
    )
    market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
    prepared = prepare_data(market, config)
    return market, prepared, config


def fixed_batch(
    prepared: PreparedData,
    max_examples: int | None,
    raw_targets: np.ndarray | None = None,
    target_scale: float | None = None,
) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """Normalized test inputs plus raw per-example window statistics.

    The test split has 1080 examples (< the nominal 2000); the fixed batch is
    the first ``max_examples`` test examples in chronological order (all of
    them when ``max_examples`` is None).  Raw statistics come from the
    unnormalized windows so poles can be described in market units.  For the
    HAR-residual dataset (whose split targets are residuals) pass the
    ORIGINAL raw targets and the original normalizer scale so the target
    statistics still describe future realized volatility.
    """
    inputs, _ = _normalized_tensors(prepared.test, prepared)
    if max_examples is not None:
        inputs = inputs[:max_examples]
    raw = prepared.test.inputs[: len(inputs)]
    end_time_ns = prepared.test.end_time_ns[: len(inputs)]
    if raw_targets is None:
        raw_targets = prepared.test.targets[: len(inputs)]
        target_scale = prepared.normalizer.target_scale
    else:
        raw_targets = raw_targets[: len(inputs)]
    close_return = raw[:, :, 3].astype(np.float64)
    volume_return = raw[:, :, 4].astype(np.float64)
    stats = {
        "window_abs_close_return_mean": np.abs(close_return).mean(axis=1),
        "window_realized_vol": np.sqrt((close_return**2).mean(axis=1)),
        "window_volume_change_mean": volume_return.mean(axis=1),
        "window_volume_trend": volume_return[:, -1] - volume_return[:, 0],
        "hour_of_day_utc": (end_time_ns.astype(np.float64) / 3.6e12) % 24.0,
        "target_log_rv_raw": raw_targets.astype(np.float64),
        "target_log_rv_normalized": (
            raw_targets.astype(np.float64) / target_scale
        ),
    }
    return inputs, stats


# --------------------------------------------------------------------------- #
# Moment forward pass (manual replication of BayesianReturnModel._moments)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def moment_forward(model: BayesianReturnModel, inputs: torch.Tensor) -> list[dict[str, torch.Tensor]]:
    """Replicate the analytical moment recursion, capturing every stage.

    Returns one dict per Bayesian linear layer:
      pre_mean / pre_var  -- moments after the linear layer
      post_mean / post_var -- moments after the NPN activation (hidden layers)
    """
    first = model.bnn_layers[0]
    value = inputs.to(
        device=first.weight_mu.device, dtype=first.weight_mu.dtype
    ).flatten(1)
    variance = torch.zeros_like(value)
    captures: list[dict[str, torch.Tensor]] = []
    for index, module in enumerate(model.bnn_layers):
        value, variance = module.forward_moments(value, variance)
        entry = {"pre_mean": value.clone(), "pre_var": variance.clone()}
        if index < len(model.bnn_layers) - 1:
            value, variance = model.activation.forward_moments(value, variance)
            entry["post_mean"] = value.clone()
            entry["post_var"] = variance.clone()
        captures.append(entry)
    return captures


@torch.no_grad()
def assert_matches_model_forward(model: BayesianReturnModel, inputs: torch.Tensor) -> None:
    """Guard: the manual recursion must reproduce model.predict exactly."""
    captures = moment_forward(model, inputs)
    output = model.predict(inputs)
    final = captures[-1]
    assert torch.allclose(final["pre_mean"][:, 0], output.mean, atol=1e-6, rtol=1e-5)
    expected_log_variance = final["pre_mean"][:, 1] + 0.5 * final["pre_var"][:, 1]
    aleatoric = model.variance_floor + torch.exp(expected_log_variance.clamp(max=30.0))
    assert torch.allclose(aleatoric, output.aleatoric_variance, atol=1e-6, rtol=1e-5)
    epistemic = final["pre_var"][:, 0].clamp_min(0.0)
    assert torch.allclose(epistemic, output.epistemic_variance, atol=1e-6, rtol=1e-5)


# --------------------------------------------------------------------------- #
# E1: census
# --------------------------------------------------------------------------- #
def layer_census(captures: list[dict[str, torch.Tensor]], layer_index: int) -> dict[str, Any]:
    post_mean = captures[layer_index]["post_mean"]
    post_var = captures[layer_index]["post_var"]
    pre_mean = captures[layer_index]["pre_mean"]
    pre_var = captures[layer_index]["pre_var"]
    batch = post_mean.shape[0]
    spread = post_mean.std(dim=0, unbiased=False)

    def frac(predicate: torch.Tensor) -> list[float]:
        return predicate.float().mean(dim=0).tolist()

    saturated = frac(post_mean > SATURATED_MEAN)
    away_boundary = frac(post_mean > AWAY_BOUNDARY_MEAN)
    at_boundary = frac(post_mean < AT_BOUNDARY_MEAN)

    with np.errstate(all="ignore"):
        correlation = np.abs(np.corrcoef(post_mean.numpy(), rowvar=False))
    correlation = np.nan_to_num(correlation, nan=0.0)
    np.fill_diagonal(correlation, 0.0)
    duplicate_i, duplicate_j = np.where(np.triu(correlation) > DUPLICATE_CORR)
    pairs = sorted(
        (
            {"units": [int(i), int(j)], "abs_corr": float(correlation[i, j])}
            for i, j in zip(duplicate_i, duplicate_j)
        ),
        key=lambda item: -item["abs_corr"],
    )
    duplicate_units = sorted(set(int(i) for i in duplicate_i) | set(int(j) for j in duplicate_j))
    centered = post_mean.numpy() - post_mean.numpy().mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / (batch - 1)
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
    participation_ratio = float(
        eigenvalues.sum() ** 2 / max((eigenvalues**2).sum(), 1e-300)
    )

    units = []
    for index in range(post_mean.shape[1]):
        units.append(
            {
                "unit": index,
                "spread": float(spread[index]),
                "alive": bool(spread[index] >= DEAD_SPREAD),
                "post_npn_mean_avg": float(post_mean[:, index].mean()),
                "post_npn_var_avg": float(post_var[:, index].mean()),
                f"frac_mean_gt_{SATURATED_MEAN}": float(saturated[index]),
                f"frac_mean_gt_{AWAY_BOUNDARY_MEAN}": float(away_boundary[index]),
                f"frac_mean_lt_{AT_BOUNDARY_MEAN}": float(at_boundary[index]),
                "preact_abs_mean_avg": float(pre_mean[:, index].abs().mean()),
                "preact_var_avg": float(pre_var[:, index].mean()),
                "preact_frac_abs_gt_2": float((pre_mean[:, index].abs() > 2.0).float().mean()),
            }
        )

    alive = [u for u in units if u["alive"]]
    spreads = np.array([u["spread"] for u in units])
    return {
        "width": int(post_mean.shape[1]),
        "batch_examples": int(batch),
        "n_dead_spread_lt_1e-6": len(units) - len(alive),
        "n_near_dead_spread_lt_1e-4": int((spreads < NEAR_DEAD_SPREAD).sum()),
        "n_alive": len(alive),
        "spread": {
            "min": float(spreads.min()),
            "p25": float(np.percentile(spreads, 25)),
            "median": float(np.median(spreads)),
            "p75": float(np.percentile(spreads, 75)),
            "max": float(spreads.max()),
        },
        "avg_frac_saturated_gt_0.8": float(np.mean(saturated)),
        "avg_frac_away_from_boundary_gt_-0.2": float(np.mean(away_boundary)),
        "avg_frac_at_own_boundary_lt_-0.8": float(np.mean(at_boundary)),
        "near_duplicate_pairs_abs_corr_gt_0.98": pairs[:20],
        "n_near_duplicate_pairs": len(pairs),
        "n_units_in_duplicate_relation": len(duplicate_units),
        "participation_ratio_unit_mean_covariance": participation_ratio,
        "units": units,
    }


# --------------------------------------------------------------------------- #
# E2: pole analysis
# --------------------------------------------------------------------------- #
def group_stats(
    indices: np.ndarray,
    z: np.ndarray,
    stats: dict[str, np.ndarray],
) -> dict[str, Any]:
    histogram, _ = np.histogram(stats["hour_of_day_utc"][indices], bins=24, range=(0.0, 24.0))
    group: dict[str, Any] = {
        "n": int(len(indices)),
        "mean_z": float(z[indices].mean()) if len(indices) else None,
        "mean_abs_z": float(np.abs(z[indices]).mean()) if len(indices) else None,
        "hour_of_day_mean": float(stats["hour_of_day_utc"][indices].mean()) if len(indices) else None,
        "hour_of_day_histogram_24bins": histogram.tolist(),
        "indices": indices.tolist(),
    }
    for key in WINDOW_STAT_KEYS:
        values = stats[key][indices]
        group[key] = {
            "mean": float(values.mean()) if len(values) else None,
            "std": float(values.std()) if len(values) else None,
        }
    return group


def pole_groups(z: np.ndarray, stats: dict[str, np.ndarray], group_size: int) -> dict[str, Any]:
    abs_z = np.abs(z)
    top = np.argsort(-abs_z)[:group_size]
    positive = top[z[top] > 0]
    negative = top[z[top] < 0]
    boundary = np.argsort(abs_z)[:group_size]
    return {
        "pole_group_size_requested": group_size,
        "top_abs_z_indices": top.tolist(),
        "groups": {
            "pole_positive_z": group_stats(positive, z, stats),
            "pole_negative_z": group_stats(negative, z, stats),
            "boundary_z_near_zero": group_stats(boundary, z, stats),
        },
    }


def z_correlations(z: np.ndarray, stats: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "corr_abs_z_window_realized_vol": safe_corr(np.abs(z), stats["window_realized_vol"]),
        "corr_abs_z_window_abs_close_return": safe_corr(
            np.abs(z), stats["window_abs_close_return_mean"]
        ),
        "corr_abs_z_window_volume_change": safe_corr(
            np.abs(z), stats["window_volume_change_mean"]
        ),
        "corr_z_target_normalized": safe_corr(z, stats["target_log_rv_normalized"]),
        "corr_abs_z_target_normalized": safe_corr(
            np.abs(z), stats["target_log_rv_normalized"]
        ),
    }


def unit_weight_geometry(
    model: BayesianReturnModel,
    unit: int,
    window_size: int,
    num_features: int,
) -> dict[str, Any]:
    layer = model.bnn_layers[0]
    weights = layer.weight_mu[unit].detach().numpy().reshape(window_size, num_features)
    channel_norm = np.linalg.norm(weights, axis=0)
    total = float(channel_norm.sum())
    lag_norm = np.linalg.norm(weights, axis=1)
    names = channel_names(num_features)
    buckets = {"lag_0_14": (0, 15), "lag_15_29": (15, 30), "lag_30_44": (30, 45), "lag_45_60": (45, 61)}
    weight_std, _ = layer.posterior_std()
    return {
        "unit": unit,
        "weight_mu_l2_norm": float(np.linalg.norm(weights)),
        "bias_mu": float(layer.bias_mu[unit].detach()),
        "mean_weight_posterior_std": float(weight_std[unit].mean()),
        "channel_l2_norm": {name: float(value) for name, value in zip(names, channel_norm)},
        "channel_l2_fraction": {
            name: float(value / total) for name, value in zip(names, channel_norm)
        },
        "dominant_channel": names[int(np.argmax(channel_norm))],
        "dominant_channel_fraction": float(channel_norm.max() / total),
        "lag_l2_norm": [float(value) for value in lag_norm],
        "lag_bucket_l2_fraction": {
            name: float(np.linalg.norm(lag_norm[start:stop]) / max(np.linalg.norm(lag_norm), 1e-30))
            for name, (start, stop) in buckets.items()
        },
        "recent_5_lags_l2_fraction": float(
            np.linalg.norm(lag_norm[-5:]) / max(np.linalg.norm(lag_norm), 1e-30)
        ),
    }


# --------------------------------------------------------------------------- #
# E3: gate interventions (layer-2 units)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def gate_analysis(
    model: BayesianReturnModel,
    captures: list[dict[str, torch.Tensor]],
    stats: dict[str, np.ndarray],
    units: list[int],
    delta: float,
) -> list[dict[str, Any]]:
    h2_mean = captures[1]["post_mean"]
    h2_var = captures[1]["post_var"]
    z2 = captures[1]["pre_mean"]  # deterministic part of layer-2 pre-activations
    final_layer = model.bnn_layers[2]
    base_mean, _ = final_layer.forward_moments(h2_mean, h2_var)
    head_std = base_mean.std(dim=0, unbiased=False)
    head_std_mean = float(head_std[0])
    head_std_logvar = float(head_std[1])

    rows = []
    for unit in units:
        per_delta = {}
        for sign in (delta, -delta):
            shifted = h2_mean.clone()
            shifted[:, unit] += sign
            out_mean, _ = final_layer.forward_moments(shifted, h2_var)
            delta_mean = out_mean[:, 0] - base_mean[:, 0]
            delta_logvar = out_mean[:, 1] - base_mean[:, 1]
            per_delta[f"{sign:+.1f}"] = {
                "mean_abs_delta_mean_head": float(delta_mean.abs().mean()),
                "mean_abs_delta_logvar_head": float(delta_logvar.abs().mean()),
                "signed_mean_delta_mean_head": float(delta_mean.mean()),
                "signed_mean_delta_logvar_head": float(delta_logvar.mean()),
                "max_abs_delta_mean_head": float(delta_mean.abs().max()),
                "max_abs_delta_logvar_head": float(delta_logvar.abs().max()),
            }
        effect_mean = float(
            np.mean([per_delta[key]["mean_abs_delta_mean_head"] for key in per_delta])
        ) / head_std_mean
        effect_logvar = float(
            np.mean([per_delta[key]["mean_abs_delta_logvar_head"] for key in per_delta])
        ) / head_std_logvar
        if max(effect_mean, effect_logvar) < 0.01:
            role = "inert"
        elif effect_logvar > 3.0 * effect_mean:
            role = "variance_gate"
        elif effect_mean > 3.0 * effect_logvar:
            role = "mean_gate"
        else:
            role = "mixed"

        z_col = z2[:, unit].numpy()
        post_col = h2_mean[:, unit].numpy()
        row = {
            "unit": unit,
            "unit_spread": float(post_col.std()),
            "delta": delta,
            "head_std_mean_head": head_std_mean,
            "head_std_logvar_head": head_std_logvar,
            "effect_size_mean_head_std_units": effect_mean,
            "effect_size_logvar_head_std_units": effect_logvar,
            "role": role,
            "deltas": per_delta,
            "z2_correlations": z_correlations(z_col, stats),
            "post_npn_mean_correlations": {
                "corr_mean_window_realized_vol": safe_corr(post_col, stats["window_realized_vol"]),
                "corr_mean_target_normalized": safe_corr(post_col, stats["target_log_rv_normalized"]),
                "corr_mean_window_abs_close_return": safe_corr(
                    post_col, stats["window_abs_close_return_mean"]
                ),
            },
            "z2_poles": pole_groups(z_col, stats, POLE_GROUP_SIZE),
        }
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# E4: growth over training
# --------------------------------------------------------------------------- #
def train_with_checkpoints(
    config: RunConfig,
    data: PreparedData,
    close: np.ndarray,
    save_epochs: tuple[int, ...],
) -> tuple[dict[int, dict[str, torch.Tensor]], list[dict[str, float]]]:
    """Deterministic last-epoch training driver replicating train_model.

    ``train_model`` returns the best-validation state, but growth analysis
    needs the state AFTER each epoch, so the epoch loop (identical batching,
    objective, clipping, optimizer) is replicated here with per-step pre-clip
    gradient norms recorded.  ``verify_epoch1_matches_train_model`` checks
    bitwise equality against ``train_model``.
    """
    device = torch.device(config.device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    if previous_threads != config.num_threads:
        torch.set_num_threads(config.num_threads)
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        model = build_model(config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        states: dict[int, dict[str, torch.Tensor]] = {}
        if 0 in save_epochs:
            states[0] = {name: value.detach().clone() for name, value in model.state_dict().items()}
        gradient_stats: list[dict[str, float]] = []
        total = len(train_target)
        for epoch in range(1, config.epochs + 1):
            model.train()
            beta = kl_weight_for_epoch(config, epoch)
            norms: list[float] = []
            for start, end in _ranges(total, config.batch_size):
                optimizer.zero_grad(set_to_none=True)
                output = model(train_inputs[start:end].to(device))
                batch_target = train_target[start:end].to(device)
                batch_nll = gaussian_nll(output.mean, output.total_variance, batch_target)
                likelihood_weight = (end - start) / total
                kl = model.kl_divergence()
                loss = batch_nll + beta * kl / total
                loss.backward()
                if config.gradient_clip > 0.0:
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.gradient_clip, error_if_nonfinite=True
                    )
                else:
                    norm = torch.tensor(0.0)
                norms.append(float(norm))
                optimizer.step()
            if epoch in save_epochs:
                states[epoch] = {
                    name: value.detach().clone() for name, value in model.state_dict().items()
                }
            gradient_stats.append(
                {
                    "epoch": float(epoch),
                    "mean_grad_norm": float(np.mean(norms)),
                    "max_grad_norm": float(np.max(norms)),
                    "clip_binding_fraction": float(np.mean([n > config.gradient_clip for n in norms])),
                }
            )
        return states, gradient_stats
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)


def states_bitwise_equal(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> bool:
    if set(left) != set(right):
        return False
    return all(torch.equal(left[key], right[key]) for key in left)


def classify_growth(trajectories: dict[int, np.ndarray]) -> dict[int, str]:
    """Classify unit spread trajectories over checkpoints.

    Empirical shape (see growth.json): units START loud -- xavier init on 366
    inputs gives |z| spread ~1.2 before any training -- so the dominant
    dynamic is damping of random init spread, after which real structure
    either consolidates, keeps growing, decays, or the unit goes quiet.
    Checkpoints are epochs [0, 1, 2, 3, 5, 8, 13, 21]: index 0 is init,
    indices 1-3 "early", indices 4-7 "late".

    Granular labels:
      dead_always     every spread < 1e-6.
      silenced        final spread < 40% of the layer-median final spread
                      (ended far quieter than a typical unit).
      thrashed        peaked during training, then collapsed below 40% of
                      its own post-init peak.
      late_grower     grew >=2.5x over its early minimum and kept >=70% of
                      its late peak into epoch 21 with >=2 of 3 late
                      transitions up (structure emerged AFTER damping).
      decaying        monotone-ish late decline (>=2 of 3 transitions down)
                      ending below 70% of init spread.
      stable_detector damped, then flat and alive: late CV <= 0.2, final
                      keeps >=60% of late peak and >=50% of layer median.
      other           everything else.
    Coarse mapping for the report: grew/settled = {late_grower,
    stable_detector}; thrashed/decayed = {thrashed, decaying};
    stayed near prior = {silenced, dead_always}.
    """
    labels: dict[int, str] = {}
    final_all = np.array([trajectory[-1] for trajectory in trajectories.values()])
    median_final = float(np.median(final_all))
    for unit, s in trajectories.items():
        if np.all(s < DEAD_SPREAD):
            labels[unit] = "dead_always"
            continue
        init = float(s[0])
        early_min = float(s[1:4].min())
        late = s[4:]
        late_max = float(late.max())
        late_min = float(late.min())
        final = float(s[-1])
        up_late = int(np.sum(np.diff(late) > 0))
        if final < 0.4 * median_final:
            labels[unit] = "silenced"
            continue
        training_peak = float(s[1:].max())
        if final < 0.4 * training_peak:
            labels[unit] = "thrashed"
            continue
        if (
            final >= 2.5 * early_min
            and final >= 1.05 * late_min
            and final >= 0.7 * late_max
            and up_late >= 2
        ):
            labels[unit] = "late_grower"
            continue
        if up_late <= 1 and final < 0.7 * init:
            labels[unit] = "decaying"
            continue
        late_cv = float(late.std() / max(late.mean(), 1e-12))
        if late_cv <= 0.2 and final >= 0.6 * late_max and final >= 0.5 * median_final:
            labels[unit] = "stable_detector"
            continue
        labels[unit] = "other"
    return labels


COARSE_GROWTH_LABELS = {
    "late_grower": "grew_into_detector",
    "stable_detector": "grew_into_detector",
    "thrashed": "thrashed_or_decayed",
    "decaying": "thrashed_or_decayed",
    "silenced": "stayed_near_prior",
    "dead_always": "stayed_near_prior",
    "other": "other",
}


def growth_experiment(
    prepared: PreparedData,
    close: np.ndarray,
    batch: torch.Tensor,
) -> dict[str, Any]:
    config = RunConfig(
        target_mode="log_realized_volatility",
        **WINNER,
        epochs=GROWTH_EPOCHS,
        patience=GROWTH_EPOCHS,
        min_epochs=GROWTH_EPOCHS,
        num_threads=1,
        seed=0,
    )
    started = time.perf_counter()
    states, gradient_stats = train_with_checkpoints(
        config, prepared, close, GROWTH_CHECKPOINTS
    )

    # Determinism verification: an independent fresh 1-epoch run must
    # reproduce the epoch-1 state bitwise, as must train_model itself.
    one_epoch_config = RunConfig(
        target_mode="log_realized_volatility",
        **WINNER,
        epochs=1,
        patience=1,
        min_epochs=1,
        num_threads=1,
        seed=0,
    )
    rerun_states, _ = train_with_checkpoints(one_epoch_config, prepared, close, (1,))
    train_model_result = train_model(one_epoch_config, prepared, close=close)
    rerun_match = states_bitwise_equal(states[1], rerun_states[1])
    train_model_match = states_bitwise_equal(
        states[1], train_model_result.model.state_dict()
    )

    model = build_model(config)
    spread_series: dict[str, dict[int, list[float]]] = {"layer_1": {}, "layer_2": {}}
    for epoch in sorted(states):
        model.load_state_dict(states[epoch])
        captures = moment_forward(model, batch)
        spread_series["layer_1"][epoch] = (
            captures[0]["post_mean"].std(dim=0, unbiased=False).tolist()
        )
        spread_series["layer_2"][epoch] = (
            captures[1]["post_mean"].std(dim=0, unbiased=False).tolist()
        )

    payload: dict[str, Any] = {
        "config": {
            "epochs": GROWTH_EPOCHS,
            "checkpoints": list(GROWTH_CHECKPOINTS),
            "kl_weight": config.kl_weight,
            "kl_warmup_epochs": config.kl_warmup_epochs,
            "seed": config.seed,
            "num_threads": config.num_threads,
            "note": (
                "same-seed prefix property: epochs=k training reproduces the "
                "first k epochs of epochs=25 training; verified bitwise below"
            ),
        },
        "determinism_verification": {
            "epoch1_matches_independent_rerun": bool(rerun_match),
            "epoch1_matches_train_model": bool(train_model_match),
        },
        "gradient_clip": {
            "clip_value": config.gradient_clip,
            "per_epoch": gradient_stats,
            "overall_binding_fraction": float(
                np.mean([entry["clip_binding_fraction"] for entry in gradient_stats])
            ),
        },
        "spread_checkpoints_epochs": sorted(states),
    }
    for layer_index, layer_name in ((0, "layer_1"), (1, "layer_2")):
        width = len(spread_series[layer_name][sorted(states)[0]])
        trajectories = {
            unit: np.array([spread_series[layer_name][epoch][unit] for epoch in sorted(states)])
            for unit in range(width)
        }
        labels = classify_growth(trajectories)
        final_spreads = np.array([trajectory[-1] for trajectory in trajectories.values()])
        counts: dict[str, int] = {}
        coarse_counts: dict[str, int] = {}
        for label in labels.values():
            counts[label] = counts.get(label, 0) + 1
            coarse = COARSE_GROWTH_LABELS[label]
            coarse_counts[coarse] = coarse_counts.get(coarse, 0) + 1

        illustrative: dict[str, list[dict[str, Any]]] = {}
        for label in (
            "late_grower",
            "stable_detector",
            "thrashed",
            "decaying",
            "silenced",
            "dead_always",
        ):
            members = [unit for unit, value in labels.items() if value == label]
            if not members:
                continue
            if label == "late_grower":
                members.sort(key=lambda u: -float(trajectories[u][-1]))
            elif label in ("thrashed", "decaying"):
                members.sort(key=lambda u: -float(trajectories[u][1:].max() / max(trajectories[u][-1], 1e-30)))
            else:
                members.sort(key=lambda u: -float(trajectories[u].max()))
            examples = []
            for unit in members[:2]:
                examples.append(
                    {
                        "unit": unit,
                        "label": label,
                        "coarse_label": COARSE_GROWTH_LABELS[label],
                        "spreads_by_checkpoint": {
                            str(epoch): spread_series[layer_name][epoch][unit]
                            for epoch in sorted(states)
                        },
                    }
                )
            illustrative[label] = examples

        payload[layer_name] = {
            "width": width,
            "median_final_spread": float(np.median(final_spreads)),
            "label_counts": counts,
            "coarse_label_counts": coarse_counts,
            "labels": {str(unit): label for unit, label in labels.items()},
            "spreads_by_unit_by_epoch": {
                str(epoch): spread_series[layer_name][epoch] for epoch in sorted(states)
            },
            "illustrative_trajectories": illustrative,
        }
    return payload


# --------------------------------------------------------------------------- #
# Model training + per-model analysis bundle
# --------------------------------------------------------------------------- #
def census_model_experiment(
    name: str,
    model: BayesianReturnModel,
    result: Any,
    batch: torch.Tensor,
    stats: dict[str, np.ndarray],
    window_size: int,
    num_features: int,
    pole_units: int,
    gate_units: int,
    test_metrics_override: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    assert_matches_model_forward(model, batch)
    captures = moment_forward(model, batch)

    if test_metrics_override is None:
        test_metrics = {
            "correlation": float(result.test.metrics["correlation"]),
            "gaussian_nll_normalized": float(result.test.metrics["gaussian_nll_normalized"]),
            "gaussian_crps_raw_return": float(result.test.metrics["gaussian_crps_raw_return"]),
        }
    else:
        test_metrics = dict(test_metrics_override)

    census = {
        "model": name,
        "window_size": window_size,
        "num_features": num_features,
        "test_metrics": test_metrics,
        "best_epoch": int(result.best_epoch),
        "layer_1_width": int(captures[0]["post_mean"].shape[1]),
        "layer_2_width": int(captures[1]["post_mean"].shape[1]),
        "layer_1": layer_census(captures, 0),
        "layer_2": layer_census(captures, 1),
    }

    layer1_spread = np.array(
        [unit["spread"] for unit in census["layer_1"]["units"]]
    )
    pole_unit_ids = np.argsort(-layer1_spread)[:pole_units].tolist()
    poles = {
        "model": name,
        "selection": f"top-{pole_units} layer-1 units by post-NPN mean spread",
        "units": [],
    }
    for unit in pole_unit_ids:
        z = captures[0]["pre_mean"][:, unit].numpy()
        entry = {
            "unit": unit,
            "spread": float(layer1_spread[unit]),
            "weight_geometry": unit_weight_geometry(model, unit, window_size, num_features),
            "z_correlations": z_correlations(z, stats),
            "poles": pole_groups(z, stats, POLE_GROUP_SIZE),
        }
        poles["units"].append(entry)

    layer2_spread = np.array(
        [unit["spread"] for unit in census["layer_2"]["units"]]
    )
    gate_unit_ids = np.argsort(-layer2_spread)[:gate_units].tolist()
    gates = gate_analysis(model, captures, stats, gate_unit_ids, GATE_DELTA)
    return census, poles, gates


def train_census_model(seed: int, data: PreparedData, close: np.ndarray):
    config = RunConfig(
        target_mode="log_realized_volatility",
        **WINNER,
        **PROTOCOL,
        num_threads=1,
        seed=seed,
    )
    started = time.perf_counter()
    result = train_model(config, data, close=close)
    return result, config, time.perf_counter() - started


def train_residual_model(prepared: PreparedData, close: np.ndarray):
    """Rebuild the phase-2 HAR-residual recipe (read-only reuse) for seed 0."""
    horizon = RunConfig(target_mode="log_realized_volatility").horizon
    augmented = phase2.append_har_columns(prepared, close, horizon)
    _, predictions, residual_data = phase2.residual_view(
        prepared, augmented, close, horizon
    )
    config = RunConfig(
        target_mode="log_realized_volatility",
        input_features=9,
        **WINNER,
        **PROTOCOL,
        num_threads=1,
        seed=0,
    )
    started = time.perf_counter()
    result = train_model(config, residual_data, close=close)
    return result, config, augmented, residual_data, predictions, time.perf_counter() - started


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="subsample for fast iteration")
    parser.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2))
    parser.add_argument("--skip-residual", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output directory (default results/phase3)"
    )
    args = parser.parse_args()

    verify_flattening_order()
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    market, prepared, _config = load_data()
    print(
        f"splits: train={len(prepared.train)} validation={len(prepared.validation)} "
        f"test={len(prepared.test)}; target_scale={prepared.normalizer.target_scale:.6g}",
        flush=True,
    )

    batch_examples = 400 if args.quick else None  # None = full test split (1080)
    pole_units = 4 if args.quick else TOP_POLE_UNITS
    gate_units = 8 if args.quick else TOP_GATE_UNITS
    batch, stats = fixed_batch(prepared, batch_examples)
    print(f"fixed census batch: {len(batch)} test examples", flush=True)

    census_payload: dict[str, Any] = {
        "experiment": "phase3_unit_census",
        "protocol": {**WINNER, **PROTOCOL, "num_threads": 1, "batch_size": BATCH_SIZE},
        "activation": {
            "form": "a(z) = 1 - 2*exp(-z^2/2) (r=1, q=2, tau=1)",
            "range": "[-1, 1)",
            "minimum": "-1 at z=0 (own boundary); +1 asymptote as |z|->inf",
            "thresholds": {
                "saturated_mean_gt_0.8": "|z| > 2.146",
                "away_from_boundary_mean_gt_-0.2": "|z| > 1.011",
                "at_own_boundary_mean_lt_-0.8": "|z| < 0.459",
            },
        },
        "flattening_order": "row-major on [batch, lag, channel]: weight index = lag*num_features + channel; layer-1 weights reshape to (61, num_features) as (lag, channel)",
        "batch_examples": int(len(batch)),
        "models": {},
    }
    poles_payload: dict[str, Any] = {"experiment": "phase3_poles", "models": {}}
    gates_payload: dict[str, Any] = {
        "experiment": "phase3_gates",
        "delta": GATE_DELTA,
        "classification": (
            "effect sizes in head-std units; variance_gate if logvar effect > 3x mean "
            "effect, mean_gate if mean effect > 3x logvar effect, inert if both < 0.01, "
            "else mixed"
        ),
        "models": {},
    }

    for seed in args.seeds:
        name = f"vol_full_seed{seed}"
        print(f"training {name} ...", flush=True)
        result, config, seconds = train_census_model(seed, prepared, market.close)
        print(
            f"  done in {seconds:.1f}s: best_epoch={result.best_epoch} "
            f"test_corr={result.test.metrics['correlation']:.4f} "
            f"test_nll={result.test.metrics['gaussian_nll_normalized']:.4f}",
            flush=True,
        )
        census, poles, gates = census_model_experiment(
            name,
            result.model,
            result,
            batch,
            stats,
            config.window_size,
            config.resolved_input_features,
            pole_units,
            gate_units,
        )
        census_payload["models"][name] = census
        poles_payload["models"][name] = poles
        gates_payload["models"][name] = gates

    if not args.skip_residual:
        name = "vol_har_residual_seed0"
        print(f"training {name} (phase-2 residual recipe, read-only reuse) ...", flush=True)
        result, config, augmented, residual_data, predictions, seconds = train_residual_model(
            prepared, market.close
        )
        # Metrics mapped back to the ORIGINAL normalized targets (HAR addback),
        # exactly as phase 2 evaluated the residual variant.
        mapped = phase2.evaluate_residual_model(
            result, prepared, residual_data, predictions, "test"
        )
        print(
            f"  done in {seconds:.1f}s: best_epoch={result.best_epoch} "
            f"residual-target corr={result.test.metrics['correlation']:.4f} "
            f"mapped test_corr={mapped['correlation']:.4f} "
            f"mapped test_nll={mapped['gaussian_nll_normalized']:.4f}",
            flush=True,
        )
        # The residual dataset carries 9-feature windows and residual targets;
        # the census batch must match its input width, while the target
        # statistics stay on the original log-RV scale for interpretability.
        residual_batch, residual_stats = fixed_batch(
            residual_data,
            batch_examples,
            raw_targets=prepared.test.targets,
            target_scale=prepared.normalizer.target_scale,
        )
        census, poles, gates = census_model_experiment(
            name,
            result.model,
            result,
            residual_batch,
            residual_stats,
            config.window_size,
            config.resolved_input_features,
            pole_units,
            gate_units,
            test_metrics_override={
                "correlation": float(mapped["correlation"]),
                "gaussian_nll_normalized": float(mapped["gaussian_nll_normalized"]),
                "gaussian_crps_raw_return": float(mapped["gaussian_crps_raw_return"]),
            },
        )
        census["residual_recipe"] = {            "inputs": "9 features = 6 base + 3 HAR trailing log-RV (1x/5x/22x horizon), broadcast per bar",
            "target": "target - HAR_OLS(target), HAR fitted on train anchors with normalized targets (scripts/phase2_har_seed.py helpers, unmodified)",
            "test_metrics_note": "test_metrics are mapped back to the original normalized targets (HAR addback), matching phase-2 evaluation; model selection inside train_model used residual-target validation NLL",
        }
        census_payload["models"][name] = census
        poles_payload["models"][name] = poles
        gates_payload["models"][name] = gates

    print("E4: growth over training (seed 0, 25 epochs) ...", flush=True)
    growth = growth_experiment(prepared, market.close, batch)
    print(
        "  determinism: rerun_match="
        f"{growth['determinism_verification']['epoch1_matches_independent_rerun']} "
        f"train_model_match={growth['determinism_verification']['epoch1_matches_train_model']}; "
        f"clip binding={growth['gradient_clip']['overall_binding_fraction']:.2f}",
        flush=True,
    )
    for layer_name in ("layer_1", "layer_2"):
        counts = growth[layer_name]["label_counts"]
        print(f"  {layer_name}: {counts}", flush=True)

    census_payload["environment"] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }

    for filename, payload in (
        ("census.json", census_payload),
        ("poles.json", poles_payload),
        ("gates.json", gates_payload),
        ("growth.json", growth),
    ):
        path = out_dir / filename
        path.write_text(json.dumps(sanitize(payload), indent=1))
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
