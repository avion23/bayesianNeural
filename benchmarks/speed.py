"""Synthetic training and PFP-vs-MC inference benchmark for the analytical BNN."""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import MarketSeries, prepare_data  # noqa: E402
from bayesian_neural.model import (  # noqa: E402
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianLinear,
    BayesianReturnModel,
)
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    _optimizer,
    build_model,
    train_epoch,
    train_model,
)

_DEFAULT_EPOCH_BARS = 150_000
_DEFAULT_FULL_BARS = 150_000
_DEFAULT_INFER_ROWS = 4_096


def synthetic_market(bars: int) -> MarketSeries:
    rng = np.random.default_rng(0)
    vol_regime = 0.001 + 0.002 * (0.5 + 0.5 * np.sin(np.arange(bars) / 500.0))
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol_regime, bars)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.001, bars)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.001, bars)))
    volume = np.exp(rng.normal(7.0, 0.5, bars))
    timestamp = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def bench_config(**overrides: Any) -> RunConfig:
    values: dict[str, Any] = {
        "window_size": 61,
        "horizon": 15,
        "target_mode": "log_realized_volatility",
        "batch_size": 256,
        "epochs": 3,
        "min_epochs": 2,
        "patience": 3,
        "device": "cpu",
        "num_threads": 0,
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
    divisor = 1e9 if sys.platform == "darwin" else 1e6
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


@torch.no_grad()
def _mc_sample_forward(
    model: BayesianReturnModel, inputs: torch.Tensor, samples: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential Monte-Carlo weight-sampling baseline for speed comparison."""
    bounded = 10.0 * torch.tanh(inputs / 10.0)
    flat = bounded.flatten(1)
    summary_x = (
        model._summary_features(bounded) @ model.summary_whiten
        if model.summary_skip is not None
        else None
    )
    vov_x = model._vov_features(bounded) if model.vov_head is not None else None
    means = []
    aleatorics = []
    for _ in range(samples):
        h = flat
        for idx, module in enumerate(model.bnn_layers):
            layer = cast(BayesianLinear, module)
            w_std, b_std = layer.posterior_std()
            w = layer.weight_mu + w_std * torch.randn_like(layer.weight_mu)
            b = layer.bias_mu + b_std * torch.randn_like(layer.bias_mu)
            h = F.linear(h, w, b)
            if idx < len(model.bnn_layers) - 1:
                h = model.activation(h)
        if model.summary_skip is not None and summary_x is not None:
            s_layer = model.summary_skip
            sw_std, sb_std = s_layer.posterior_std()
            sw = s_layer.weight_mu + sw_std * torch.randn_like(s_layer.weight_mu)
            sb = s_layer.bias_mu + sb_std * torch.randn_like(s_layer.bias_mu)
            h = h + F.linear(summary_x, sw, sb)
        var_shift = 0.0
        if model.vov_head is not None and vov_x is not None:
            v_layer = model.vov_head
            vw_std, vb_std = v_layer.posterior_std()
            vw = v_layer.weight_mu + vw_std * torch.randn_like(v_layer.weight_mu)
            vb = v_layer.bias_mu + vb_std * torch.randn_like(v_layer.bias_mu)
            var_shift = F.linear(vov_x, vw, vb).squeeze(-1)
        means.append(h[:, 0])
        log_var = LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * torch.sigmoid(
            h[:, 1] + var_shift
        )
        aleatorics.append(model.variance_floor + torch.exp(log_var))
    stacked_means = torch.stack(means, dim=0)
    stacked_ale = torch.stack(aleatorics, dim=0)
    return stacked_means.mean(dim=0), stacked_ale.mean(dim=0) + stacked_means.var(
        dim=0, unbiased=False
    )


def cmd_epoch() -> int:
    bars = _env_int("SPEED_BENCH_BARS", _DEFAULT_EPOCH_BARS)
    config = bench_config(epochs=1, min_epochs=1)
    prepared = prepare_data(synthetic_market(bars), config)
    inputs, target = _normalized_tensors(prepared.train, prepared)
    model = build_model(config)
    optimizer = _optimizer(model, config)
    start = time.perf_counter()
    train_epoch(
        model, inputs, target, optimizer, config, 1, torch.device("cpu"), shuffle=True
    )
    print(
        json.dumps(
            {
                "mode": "epoch",
                "epoch_s": round(time.perf_counter() - start, 4),
                "train_examples": len(inputs),
                "rss_peak_gb": round(peak_rss_gb(), 3),
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_full() -> int:
    bars = _env_int("SPEED_BENCH_BARS", _DEFAULT_FULL_BARS)
    config = bench_config()
    market = synthetic_market(bars)
    prepared = prepare_data(market, config)
    start = time.perf_counter()
    result = train_model(config, prepared, close=market.close)
    print(
        json.dumps(
            {
                "mode": "full",
                "total_s": round(time.perf_counter() - start, 4),
                "duration_seconds": round(result.duration_seconds, 4),
                "best_epoch": result.best_epoch,
                "train_examples": len(prepared.train),
                "validation_examples": len(prepared.validation),
                "rss_peak_gb": round(peak_rss_gb(), 3),
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_inference() -> int:
    rows = _env_int("SPEED_BENCH_INFER_ROWS", _DEFAULT_INFER_ROWS)
    config = bench_config()
    model = build_model(config).eval()
    inputs = torch.randn(rows, config.window_size, config.resolved_input_features)
    # Warm up kernels.
    with torch.no_grad():
        model.predict(inputs[:64])
        _mc_sample_forward(model, inputs[:64], 5)

    reps = 5
    t0 = time.perf_counter()
    for _ in range(reps):
        model.predict(inputs)
    pfp_s = (time.perf_counter() - t0) / reps

    t1 = time.perf_counter()
    for _ in range(reps):
        _mc_sample_forward(model, inputs, 20)
    mc20_s = (time.perf_counter() - t1) / reps

    t2 = time.perf_counter()
    _mc_sample_forward(model, inputs, 50)
    mc50_s = time.perf_counter() - t2

    print(
        json.dumps(
            {
                "mode": "inference",
                "rows": rows,
                "pfp_seconds": round(pfp_s, 5),
                "mc20_seconds": round(mc20_s, 5),
                "mc50_seconds": round(mc50_s, 5),
                "speedup_vs_mc20": round(mc20_s / max(pfp_s, math.ulp(0.0)), 2),
                "speedup_vs_mc50": round(mc50_s / max(pfp_s, math.ulp(0.0)), 2),
            },
            sort_keys=True,
        )
    )
    return 0


HELP = """usage: python3 benchmarks/speed.py [epoch|full|inference]

  epoch (default) — one analytical BNN training epoch (~7k windows)
  full            — short end-to-end training + HAR-RV baseline evaluation
  inference       — single-pass analytical PFP vs MC(20) and MC(50) speedup
"""


def main() -> int:
    mode = (sys.argv[1:] or ["epoch"])[0]
    if mode == "epoch":
        return cmd_epoch()
    if mode == "full":
        return cmd_full()
    if mode == "inference":
        return cmd_inference()
    print(HELP, end="", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
