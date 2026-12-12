"""Tests for memory-bounded normalization, chunked GH16 batch pricing, CLI backends, and lazy imports."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bayesian_neural.cli.commands import build_parser
from bayesian_neural.cli.commands import main as cli_main
from bayesian_neural.core import RunConfig
from bayesian_neural.market import MarketSeries, Normalizer
from bayesian_neural.market import data as mdata
from bayesian_neural.pricing import (
    DecisionPolicy,
    PositionSide,
    PositionSpec,
    ReturnForecast,
    assess_position,
    assess_positions_batch,
)
from bayesian_neural.pricing.position import _GH16_CHUNK

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_market(count: int = 320, seed: int = 42) -> MarketSeries:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.004, size=count)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.001, size=count)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.001, size=count)))
    volume = rng.lognormal(mean=4.0, sigma=0.3, size=count)
    ts = np.arange(count, dtype=np.int64) * 60_000_000_000
    return MarketSeries(ts, open_, high, low, close, volume)


def test_normalizer_out_buffers_inplace_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    inputs = rng.normal(loc=2.0, scale=0.5, size=(32, 6, 4)).astype(np.float32)
    static = rng.normal(loc=-1.0, scale=0.25, size=(32, 3)).astype(np.float32)
    targets = rng.normal(loc=0.0, scale=0.01, size=32).astype(np.float32)

    norm = Normalizer.fit(inputs, targets, static_inputs=static)
    expected_in = norm.normalize_inputs(inputs)
    expected_st = norm.normalize_static(static)

    # Separate preallocated float32 buffer.
    buf_in = np.empty_like(inputs)
    ret_in = norm.normalize_inputs(inputs, out=buf_in)
    assert ret_in is buf_in
    np.testing.assert_array_equal(ret_in, expected_in)

    buf_st = np.empty_like(static)
    ret_st = norm.normalize_static(static, out=buf_st)
    assert ret_st is buf_st
    np.testing.assert_array_equal(ret_st, expected_st)

    # In-place (out is arr).
    inplace_in = inputs.copy()
    ret_inplace_in = norm.normalize_inputs(inplace_in, out=inplace_in)
    assert ret_inplace_in is inplace_in
    np.testing.assert_array_equal(inplace_in, expected_in)

    inplace_st = static.copy()
    ret_inplace_st = norm.normalize_static(inplace_st, out=inplace_st)
    assert ret_inplace_st is inplace_st
    np.testing.assert_array_equal(inplace_st, expected_st)

    # Parallel _apply_affine_norm path with out=buf and out is arr.
    monkeypatch.setattr(mdata, "_PARALLEL_ELEMS_THRESHOLD", 16)
    par_buf_in = np.empty_like(inputs)
    assert norm.normalize_inputs(inputs, out=par_buf_in) is par_buf_in
    np.testing.assert_array_equal(par_buf_in, expected_in)

    par_inplace_in = inputs.copy()
    assert norm.normalize_inputs(par_inplace_in, out=par_inplace_in) is par_inplace_in
    np.testing.assert_array_equal(par_inplace_in, expected_in)

    # 1D static with out.
    static_1d = static[0].copy()
    expected_1d = norm.normalize_static(static_1d)
    buf_1d = np.empty_like(static_1d)
    assert norm.normalize_static(static_1d, out=buf_1d) is buf_1d
    np.testing.assert_array_equal(buf_1d, expected_1d)

    # Empty static features with and without out.
    norm_no_static = Normalizer.fit(inputs, targets)
    empty_static = np.empty((32, 0), dtype=np.float32)
    expected_empty = norm_no_static.normalize_static(empty_static)
    buf_empty = np.empty((32, 0), dtype=np.float32)
    assert norm_no_static.normalize_static(empty_static, out=buf_empty) is buf_empty
    np.testing.assert_array_equal(buf_empty, expected_empty)
    assert norm_no_static.normalize_static(empty_static, out=empty_static) is empty_static

    # Wrong shape / dtype rejected with ValueError.
    with pytest.raises(ValueError, match="out must have shape"):
        norm.normalize_inputs(inputs, out=np.empty((32, 6, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="dtype float32"):
        norm.normalize_inputs(inputs, out=np.empty_like(inputs, dtype=np.float64))
    with pytest.raises(ValueError, match="out must have shape"):
        norm.normalize_static(static, out=np.empty((32, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="dtype float32"):
        norm.normalize_static(static, out=np.empty_like(static, dtype=np.float64))
    with pytest.raises(ValueError, match="dtype float32"):
        norm_no_static.normalize_static(empty_static, out=np.empty((32, 0), dtype=np.float64))


def test_assess_positions_batch_chunked_gh16_matches_scalar() -> None:
    assert _GH16_CHUNK == 4096
    n = 9000
    rng = np.random.default_rng(123)

    mu = rng.normal(0.0, 0.008, size=n)
    ale = rng.uniform(1e-5, 2e-4, size=n)
    epi = rng.uniform(1e-6, 5e-5, size=n)

    # Chunk 0: all lss=0.0 (scalar-fast); Chunk 1: all lss=0.25 (GH16); Chunk 2: mixed.
    lss = np.zeros(n, dtype=np.float64)
    lss[4096:8192] = 0.25
    lss[8192::2] = 0.25

    sides = rng.choice([-1, 0, 1], size=n).astype(np.int8)
    sizes = rng.uniform(0.5, 3.0, size=n)
    entry_prices = rng.uniform(45_000.0, 55_000.0, size=n)
    current_prices = entry_prices * rng.uniform(0.97, 1.03, size=n)
    fee_bps = rng.uniform(0.0, 10.0, size=n)
    entry_fees = np.where(sides == 0, 0.0, rng.uniform(0.0, 5.0, size=n))
    policy = DecisionPolicy(min_edge_prob=0.53, max_epistemic_share=0.6)

    batch = assess_positions_batch(
        mu,
        ale,
        epi,
        log_sigma_std=lss,
        side=sides,
        size=sizes,
        entry_price=entry_prices,
        current_price=current_prices,
        fee_bps=fee_bps,
        entry_fee_paid=entry_fees,
        horizon=15,
        forecast_horizon=15,
        policy=policy,
    )
    assert len(batch) == n
    np.testing.assert_allclose(
        batch.aleatoric_pnl_variance + batch.epistemic_pnl_variance,
        batch.total_pnl_variance,
        rtol=1e-12,
        atol=1e-12,
    )

    sample_indices = [0, 17, 4095, 4096, 5500, 8191, 8192, 8193, 8999]
    for idx in sample_indices:
        pos = PositionSpec(
            side=PositionSide(int(sides[idx])),
            size=float(sizes[idx]),
            entry_price=float(entry_prices[idx]),
            current_price=float(current_prices[idx]),
            fee_bps=float(fee_bps[idx]),
            horizon=15,
            entry_fee_paid=float(entry_fees[idx]),
        )
        fc = ReturnForecast(
            mean=float(mu[idx]),
            aleatoric_variance=float(ale[idx]),
            epistemic_variance=float(epi[idx]),
            horizon=15,
            log_sigma_std=float(lss[idx]),
        )
        scalar = assess_position(pos, fc, policy)
        assert batch.signal_at(idx) == scalar.signal
        np.testing.assert_allclose(
            batch.expected_net_pnl[idx], scalar.expected_net_pnl, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            batch.expected_incremental_pnl[idx],
            scalar.expected_incremental_pnl,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            batch.aleatoric_pnl_variance[idx],
            scalar.aleatoric_pnl_variance,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            batch.epistemic_pnl_variance[idx],
            scalar.epistemic_pnl_variance,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            batch.total_pnl_variance[idx], scalar.total_pnl_variance, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            batch.epistemic_variance_share[idx],
            scalar.epistemic_variance_share,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            batch.probability_profitable[idx],
            scalar.probability_profitable,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            batch.probability_hold_beats_exit[idx],
            scalar.probability_hold_beats_exit,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            batch.pnl_interval_50[idx], scalar.pnl_interval_50, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            batch.pnl_interval_80[idx], scalar.pnl_interval_80, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            batch.pnl_interval_95[idx], scalar.pnl_interval_95, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            batch.kelly_fraction[idx], scalar.kelly_fraction, rtol=1e-12, atol=1e-12
        )


def test_cli_train_backend_flags_overwrite_guard_and_parquet_e2e(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    default_args = parser.parse_args(["train", "--data", "dummy.parquet"])
    assert default_args.backend == "auto"
    for choice in ("auto", "torch", "mlx"):
        parsed = parser.parse_args(["train", "--data", "dummy.parquet", "--backend", choice])
        assert parsed.backend == choice
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--data", "dummy.parquet", "--backend", "native"])
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--data", "dummy.parquet", "--resume"])

    market = _synthetic_market(320, seed=19)
    parquet_path = tmp_path / "market.parquet"
    pl.DataFrame(
        {
            "timestamp_ns": market.timestamp_ns,
            "open": market.open,
            "high": market.high,
            "low": market.low,
            "close": market.close,
            "volume": market.volume,
        }
    ).write_parquet(parquet_path)

    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=64,
        device="cpu",
    )
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

    out_dir = tmp_path / "train_out"
    rc = cli_main(
        [
            "train",
            "--data",
            str(parquet_path),
            "--config",
            str(cfg_path),
            "--output",
            str(out_dir),
            "--backend",
            "auto",
        ]
    )
    assert rc == 0
    summary_stdout = json.loads(capsys.readouterr().out)
    assert (out_dir / "checkpoint.pt").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "history.json").is_file()
    assert not (out_dir / "progress.json").exists()
    assert json.loads((out_dir / "summary.json").read_text(encoding="utf-8")) == summary_stdout

    with pytest.raises(FileExistsError, match="checkpoint.pt"):
        cli_main(
            [
                "train",
                "--data",
                str(parquet_path),
                "--config",
                str(cfg_path),
                "--output",
                str(out_dir),
            ]
        )


def test_pricing_and_core_config_import_without_torch() -> None:
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONPATH"] = str(REPO_ROOT)
    subprocess.check_call(
        [
            sys.executable,
            "-c",
            "import sys, bayesian_neural.pricing, bayesian_neural.core.config; "
            "assert 'torch' not in sys.modules",
        ],
        cwd=str(REPO_ROOT),
        env=env,
    )
