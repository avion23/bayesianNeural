"""Small synthetic benchmark for the analytical diagonal BNN."""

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
    train_epoch,
    train_model,
)

_DEFAULT_EPOCH_BARS = 6000
_DEFAULT_FULL_BARS = 8000


def synthetic_market(bars: int) -> MarketSeries:
    rng = np.random.default_rng(0)
    close = 100.0 * np.exp(np.cumsum(0.00001 + rng.normal(0.0, 0.002, bars)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.001, bars)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.001, bars)))
    volume = np.exp(rng.normal(7.0, 0.5, bars))
    timestamp = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def bench_config(**overrides: Any) -> RunConfig:
    values: dict[str, Any] = {
        "window_size": 61,
        "horizon": 549,
        "batch_size": 256,
        "epochs": 2,
        "min_epochs": 1,
        "patience": 2,
        "device": "cpu",
        "num_threads": 1,
    }
    values.update(overrides)
    return RunConfig(**values)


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


def cmd_epoch() -> int:
    bars = _env_int("SPEED_BENCH_BARS", _DEFAULT_EPOCH_BARS)
    config = bench_config(epochs=1)
    prepared = prepare_data(synthetic_market(bars), config)
    inputs, target = _normalized_tensors(prepared.train, prepared)
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    start = time.perf_counter()
    train_epoch(model, inputs, target, optimizer, config, 1, torch.device("cpu"))
    print(
        json.dumps(
            {
                "mode": "epoch",
                "epoch_s": round(time.perf_counter() - start, 3),
                "train_examples": len(inputs),
                "rss_peak_gb": round(peak_rss_gb(), 2),
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_full() -> int:
    bars = _env_int("SPEED_BENCH_BARS", _DEFAULT_FULL_BARS)
    config = bench_config()
    prepared = prepare_data(synthetic_market(bars), config)
    start = time.perf_counter()
    result = train_model(config, prepared)
    print(
        json.dumps(
            {
                "mode": "full",
                "total_s": round(time.perf_counter() - start, 3),
                "duration_seconds": result.duration_seconds,
                "best_epoch": result.best_epoch,
                "train_examples": len(prepared.train),
                "validation_examples": len(prepared.validation),
                "rss_peak_gb": round(peak_rss_gb(), 2),
            },
            sort_keys=True,
        )
    )
    return 0


HELP = """usage: python3 benchmarks/speed.py [epoch|full]

  epoch (default) — one analytical BNN training epoch
  full            — short end-to-end training run
"""


def main() -> int:
    mode = (sys.argv[1:] or ["epoch"])[0]
    if mode == "epoch":
        return cmd_epoch()
    if mode == "full":
        return cmd_full()
    print(HELP, end="", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
