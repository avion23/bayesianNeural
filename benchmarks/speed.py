"""Deterministic synthetic speed benchmark for the training pipeline.

Modes:
  filter (default) — one epoch of dynamic_objective + backward (~30–60 s)
  full            — end-to-end train_model (~250–350 s)

Paired runs (same conditions) are comparable; absolute numbers are not
meaningful across machines or under CPU contention.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from typing import Any

import numpy as np
import torch

from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.training import (
    _normalized_tensors,
    build_model,
    dynamic_objective,
    train_model,
)

_DEFAULT_FILTER_BARS = 6000
_DEFAULT_FULL_BARS = 20000


def synthetic_market(bars: int) -> MarketSeries:
    rng = np.random.default_rng(0)
    drift = 0.00001
    close = 100.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.002, bars)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.001, bars)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.001, bars)))
    volume = np.exp(rng.normal(7.0, 0.5, bars))
    timestamp = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def bench_config(**overrides) -> RunConfig:
    kw: dict[str, Any] = {
        "window_size": 64,
        "horizon": 5,
        "encoder_channels": 32,
        "encoder_blocks": 6,
        "kernel_size": 3,
        "activation": "silu",
        "prior_precision": 100.0,
        "variance_shape_prior": 2.5,
        "variance_scale_prior": 1.5,
        "process_std_init": 0.02,
        "minimum_process_std": 1e-5,
        "maximum_process_std": 0.5,
        "variance_discount_init": 0.98,
        "minimum_variance_discount": 0.75,
        "maximum_variance_discount": 0.995,
        "relative_noise_log_range": 2.0,
        "covariance_jitter": 1e-10,
        "rich_enabled": True,
        "rich_anchors": 512,
        "rich_anchor_pool_multiplier": 8,
        "rich_ridge": 0.0001,
        "rich_strength": 1.0,
        "rich_jitter": 1e-10,
        "rich_max_condition_number": 1_000_000.0,
        "train_fraction": 0.7,
        "validation_fraction": 0.15,
        "train_stride": 0,
        "evaluation_stride": 0,
        "expected_interval_ns": 0,
        "gap_tolerance": 0.01,
        "evidence_batch_size": 4096,
        "filter_chunk_size": 512,
        "static_epochs": 1,
        "dynamic_epochs": 2,
        "minimum_dynamic_epochs": 2,
        "patience": 10,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "gradient_clip": 1.0,
        "seed": 0,
        "num_threads": 1,
        "device": "cpu",
        "fee_bps": 0.0,
        "trade_threshold": 0.0,
        "threshold_sweep": (),
    }
    kw.update(overrides)
    return RunConfig(**kw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def cmd_filter() -> int:
    """One epoch of dynamic_objective + backward — the main hot loop."""
    bars = _env_int("SPEED_BENCH_BARS", _DEFAULT_FILTER_BARS)
    market = synthetic_market(bars)
    config = bench_config(
        static_epochs=1,
        dynamic_epochs=1,
        minimum_dynamic_epochs=1,
    )
    prepared = prepare_data(market, config)
    device = torch.device("cpu")
    train = _normalized_tensors(prepared.train, prepared)
    model = build_model(config).to(device)
    inputs, target, transition = train

    t0 = time.perf_counter()
    objective, _ = dynamic_objective(model, inputs, target, transition, config, device)
    objective.backward()
    elapsed = time.perf_counter() - t0
    summary = {
        "mode": "filter",
        "epoch_s": round(elapsed, 3),
        "train_examples": len(inputs),
        "rss_peak_gb": round(peak_rss_gb(), 2),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


def cmd_full() -> int:
    """End-to-end train_model with reduced epochs."""
    bars = _env_int("SPEED_BENCH_BARS", _DEFAULT_FULL_BARS)
    market = synthetic_market(bars)
    config = bench_config()
    prepared = prepare_data(market, config)
    t0 = time.perf_counter()
    result = train_model(config, prepared)
    elapsed = time.perf_counter() - t0
    summary = {
        "mode": "full",
        "total_s": round(elapsed, 3),
        "duration_seconds": result.duration_seconds,
        "best_epoch": result.best_epoch,
        "dynamic_epochs": config.dynamic_epochs,
        "static_epochs": config.static_epochs,
        "train_examples": len(prepared.train.inputs),
        "val_examples": len(prepared.validation.inputs),
        "rss_peak_gb": round(peak_rss_gb(), 2),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


HELP = """usage: python3 benchmarks/speed.py [filter|full]

  filter (default) — one epoch of dynamic_objective + backward (~30–60 s)
  full            — end-to-end train_model (~250–350 s)
"""


def main() -> int:
    mode = (sys.argv[1:] or ["filter"])[0]
    if mode == "filter":
        return cmd_filter()
    if mode == "full":
        return cmd_full()
    print(HELP, end="", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
