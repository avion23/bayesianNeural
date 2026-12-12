"""Backend dispatch/fallback tests and native C11 parity tests vs PyTorch."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch

from bayesian_neural.core import BayesianReturnModel
from bayesian_neural.core import backend as backend_mod
from bayesian_neural.core.backend import (
    BackendUnavailableError,
    available_backends,
    is_backend_available,
    resolve_backend,
)
from bayesian_neural.core.native_backend import (
    NativePfpEngine,
    is_native_available,
)


def _rel_err(actual: np.ndarray, expected: np.ndarray, floor: float = 1e-3) -> float:
    scale = max(float(np.max(np.abs(expected))), floor)
    return float(np.max(np.abs(actual - expected) / scale))


def _seeded_model(
    *,
    window_size: int = 12,
    num_features: int = 6,
    num_static: int = 4,
    hidden_sizes: tuple[int, ...] = (32, 16),
    seed: int = 42,
) -> BayesianReturnModel:
    torch.manual_seed(seed)
    model = BayesianReturnModel(
        window_size=window_size,
        num_features=num_features,
        num_static_features=num_static,
        hidden_sizes=hidden_sizes,
        use_summary_skip=True,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    with torch.no_grad():
        if model.summary_skip is not None:
            model.summary_skip.weight_mu.normal_(0.0, 0.05)
            model.summary_skip.bias_mu.normal_(0.0, 0.05)
        if model.vov_head is not None:
            model.vov_head.weight_mu.normal_(0.0, 0.05)
            model.vov_head.bias_mu.normal_(0.0, 0.05)
        w_tmp = torch.randn(128, window_size, num_features)
        s_tmp = torch.randn(128, num_static) if num_static > 0 else None
        model.fit_summary_whitening(w_tmp, s_tmp)
    model.eval()
    return model


def test_backend_lazy_import_and_linux_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Importing backend must not eagerly import mlx or native_backend (nor torch inside backend.py).
    code = (
        "import sys; "
        "import bayesian_neural.core.backend as b; "
        "assert 'mlx' not in sys.modules; "
        "assert 'bayesian_neural.core.native_backend' not in sys.modules; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout

    assert "torch" in available_backends()
    assert resolve_backend("torch") == "torch"
    assert resolve_backend("auto") in ("native", "mlx", "torch")

    # Even with torch/mlx absent or broken, backend.py itself imports and resolves cleanly.
    monkeypatch.setattr(backend_mod, "_probe_native", lambda: False)
    monkeypatch.setattr(backend_mod, "_probe_mlx", lambda: False)
    assert available_backends() == ("torch",)
    assert resolve_backend("auto") == "torch"
    assert is_backend_available("torch") is True
    assert is_backend_available("native") is False
    assert is_backend_available("mlx") is False
    with pytest.raises(BackendUnavailableError):
        resolve_backend("native")
    with pytest.raises(BackendUnavailableError):
        resolve_backend("mlx")
    with pytest.raises(ValueError, match="Unsupported backend"):
        resolve_backend("invalid")

    # Simulate Linux platform probe without BAYESIAN_NEURAL_ENABLE_PORTABLE_C.
    monkeypatch.undo()
    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    monkeypatch.delenv("BAYESIAN_NEURAL_ENABLE_PORTABLE_C", raising=False)
    assert backend_mod._probe_native() is False
    assert backend_mod._probe_mlx() is False
    assert resolve_backend("auto") == "torch"


@pytest.mark.skipif(not is_native_available(), reason="Native C11 backend unavailable")
def test_native_forward_parity_deterministic_uncertain_and_precomputed() -> None:
    rng = np.random.default_rng(123)
    for num_static in (0, 21):
        model = _seeded_model(
            window_size=61 if num_static == 21 else 10,
            num_features=6,
            num_static=num_static,
            hidden_sizes=(64, 32) if num_static == 21 else (24, 12),
            seed=7 + num_static,
        )
        batches = (1, 16, 256, 4096) if num_static == 21 else (1, 16, 256)
        engine = NativePfpEngine.from_pytorch_model(model, initial_batch_cap=max(batches))
        try:
            for b in batches:
                win_np = rng.normal(0.0, 1.5, size=(b, model.window_size, 6)).astype(np.float32)
                stat_np = (
                    rng.normal(0.0, 1.5, size=(b, num_static)).astype(np.float32)
                    if num_static > 0
                    else None
                )
                with torch.no_grad():
                    pt = model(
                        torch.from_numpy(win_np),
                        None if stat_np is None else torch.from_numpy(stat_np),
                    )
                c = engine.predict_numpy(win_np, stat_np)
                fb, sx, vx = engine.precompute_inputs(win_np, stat_np)
                cp = engine.predict_precomputed(fb, sx, vx)
                for field in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
                    pt_arr = getattr(pt, field).numpy()
                    c_arr = getattr(c, field)
                    cp_arr = getattr(cp, field)
                    np.testing.assert_allclose(c_arr, pt_arr, rtol=1e-4, atol=1e-5)
                    np.testing.assert_allclose(cp_arr, pt_arr, rtol=1e-4, atol=1e-5)
                    assert _rel_err(c_arr, pt_arr) < 1e-4

                # Repeat determinism check
                c2 = engine.predict_numpy(win_np, stat_np)
                assert np.array_equal(c.mean, c2.mean)
                assert np.array_equal(c.total_variance, c2.total_variance)

                # Uncertain inputs (both window_variance & static_variance)
                if b in (16, 256):
                    wvar = np.abs(rng.normal(0.0, 0.4, size=win_np.shape)).astype(np.float32)
                    svar = (
                        np.abs(rng.normal(0.0, 0.4, size=stat_np.shape)).astype(np.float32)
                        if stat_np is not None
                        else None
                    )
                    with torch.no_grad():
                        pt_u = model(
                            torch.from_numpy(win_np),
                            None if stat_np is None else torch.from_numpy(stat_np),
                            input_variance=torch.from_numpy(wvar),
                            static_variance=None if svar is None else torch.from_numpy(svar),
                        )
                    c_u = engine.predict_numpy(
                        win_np, stat_np, window_variance=wvar, static_variance=svar
                    )
                    for field in (
                        "mean",
                        "aleatoric_variance",
                        "epistemic_variance",
                        "total_variance",
                    ):
                        np.testing.assert_allclose(
                            getattr(c_u, field),
                            getattr(pt_u, field).numpy(),
                            rtol=1e-4,
                            atol=1e-5,
                        )
        finally:
            engine.close()


def test_speed_benchmark_cli_smoke(tmp_path) -> None:
    from benchmarks import speed as speed_bench

    cfg = speed_bench.bench_config("canonical27")
    assert cfg.resolved_static_features == 21
    assert speed_bench._parse_batch_sizes("1,16,256,4096") == (1, 16, 256, 4096)

    save_a = tmp_path / "base.json"
    save_b = tmp_path / "curr.json"
    rc1 = speed_bench.main(
        [
            "inference",
            "--profile",
            "default",
            "--backend",
            "torch",
            "--batch-sizes",
            "1,8",
            "--save",
            str(save_a),
        ]
    )
    assert rc1 == 0 and save_a.exists()
    rc2 = speed_bench.main(
        [
            "inference",
            "--profile",
            "default",
            "--backend",
            "auto",
            "--batch-sizes",
            "1,8",
            "--save",
            str(save_b),
            "--compare",
            str(save_a),
        ]
    )
    assert rc2 == 0 and save_b.exists()


def test_train_model_backend_dispatch_and_parity() -> None:
    from bayesian_neural.core import RunConfig
    from bayesian_neural.engine import train_model
    from bayesian_neural.market import MarketSeries, prepare_data

    rng = np.random.default_rng(17)
    n_bars = 320
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=n_bars)))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0005, 0.002, size=n_bars))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0005, 0.002, size=n_bars))
    vol = rng.uniform(5.0, 50.0, size=n_bars)
    ts = np.arange(n_bars, dtype=np.int64) * 60_000_000_000
    market = MarketSeries(ts, open_, high, low, close, vol)

    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        hidden_sizes=(16, 8),
        epochs=4,
        min_epochs=2,
        patience=4,
        batch_size=32,
        seed=9,
    )
    data = prepare_data(market, cfg)
    res_torch = train_model(cfg, data, close=market.close, backend="torch")
    assert res_torch.best_epoch >= 2
    assert np.isfinite(res_torch.test.metrics["predictive_nll_normalized"])

    if is_backend_available("mlx"):
        res_mlx = train_model(cfg, data, close=market.close, backend="mlx")
        assert res_mlx.best_epoch >= 1
        assert np.isfinite(res_mlx.test.metrics["predictive_nll_normalized"])
        assert res_mlx.test.metrics["predictive_nll_normalized"] == pytest.approx(
            res_torch.test.metrics["predictive_nll_normalized"], abs=0.05
        )


@pytest.mark.skipif(not is_native_available(), reason="Native C11 backend unavailable")
def test_native_ctypes_boundary_safety() -> None:
    model = _seeded_model(window_size=6, num_features=4, num_static=3, hidden_sizes=(8, 4), seed=5)
    engine = NativePfpEngine.from_pytorch_model(model, initial_batch_cap=8)
    try:
        batch = 4
        rng = np.random.default_rng(71)
        win = rng.normal(size=(batch, 6, 4)).astype(np.float32)
        stat = rng.normal(size=(batch, 3)).astype(np.float32)

        def _fresh_outs(n: int = batch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            return (
                np.empty(n, dtype=np.float32),
                np.empty(n, dtype=np.float32),
                np.empty(n, dtype=np.float32),
                np.empty(n, dtype=np.float32),
            )

        # 1. Undersized output buffer
        om, oa, oe, ot = _fresh_outs()
        with pytest.raises(ValueError, match="shape"):
            engine.predict_into(
                win,
                stat,
                out_mean=np.empty(batch - 1, dtype=np.float32),
                out_aleatoric=oa,
                out_epistemic=oe,
                out_total=ot,
            )

        # 2. Wrong dtype output buffer
        with pytest.raises(ValueError, match="float32"):
            engine.predict_into(
                win,
                stat,
                out_mean=om,
                out_aleatoric=np.empty(batch, dtype=np.float64),
                out_epistemic=oe,
                out_total=ot,
            )

        # 3. Non-contiguous output slice
        non_contig = np.empty(batch * 2, dtype=np.float32)[::2]
        with pytest.raises(ValueError, match="C-contiguous"):
            engine.predict_into(
                win,
                stat,
                out_mean=om,
                out_aleatoric=oa,
                out_epistemic=non_contig,
                out_total=ot,
            )

        # 4. Read-only output buffer
        ro = np.empty(batch, dtype=np.float32)
        ro.setflags(write=False)
        with pytest.raises(ValueError, match="writeable"):
            engine.predict_into(
                win,
                stat,
                out_mean=om,
                out_aleatoric=oa,
                out_epistemic=oe,
                out_total=ro,
            )

        # 5. Aliased and overlapping output buffers
        with pytest.raises(ValueError, match="alias|overlap"):
            engine.predict_into(
                win,
                stat,
                out_mean=om,
                out_aleatoric=om,
                out_epistemic=oe,
                out_total=ot,
            )
        overlap_buf = np.empty(batch + 2, dtype=np.float32)
        with pytest.raises(ValueError, match="alias|overlap"):
            engine.predict_into(
                win,
                stat,
                out_mean=overlap_buf[:batch],
                out_aleatoric=overlap_buf[1 : batch + 1],
                out_epistemic=oe,
                out_total=ot,
            )

        # Non-overlapping slices of one buffer must succeed
        packed = np.empty(batch * 4, dtype=np.float32)
        engine.predict_into(
            win,
            stat,
            out_mean=packed[0:batch],
            out_aleatoric=packed[batch : 2 * batch],
            out_epistemic=packed[2 * batch : 3 * batch],
            out_total=packed[3 * batch : 4 * batch],
        )

        # Same output buffer checks on predict_precomputed_into
        fb, sx, vx = engine.precompute_inputs(win, stat)
        with pytest.raises(ValueError, match="alias|overlap"):
            engine.predict_precomputed_into(
                fb, sx, vx, out_mean=om, out_aleatoric=om, out_epistemic=oe, out_total=ot
            )
        with pytest.raises(ValueError, match="writeable"):
            engine.predict_precomputed_into(
                fb, sx, vx, out_mean=om, out_aleatoric=oa, out_epistemic=oe, out_total=ro
            )
        with pytest.raises(ValueError, match="summary_x"):
            engine.predict_precomputed_into(
                fb,
                np.zeros((batch, 1), dtype=np.float32),
                vx,
                out_mean=om,
                out_aleatoric=oa,
                out_epistemic=oe,
                out_total=ot,
            )
        with pytest.raises(ValueError, match="vov_x"):
            engine.predict_precomputed_into(
                fb,
                sx,
                np.zeros((batch, 1), dtype=np.float32),
                out_mean=om,
                out_aleatoric=oa,
                out_epistemic=oe,
                out_total=ot,
            )

        # 6. Negative, NaN, Inf, and bad-shape window_variance & static_variance
        bad_wvar_neg = np.zeros_like(win)
        bad_wvar_neg[0, 0, 0] = -1e-4
        bad_wvar_nan = np.zeros_like(win)
        bad_wvar_nan[0, 0, 0] = np.nan
        bad_wvar_inf = np.zeros_like(win)
        bad_wvar_inf[0, 0, 0] = np.inf
        for bad_wvar in (bad_wvar_neg, bad_wvar_nan, bad_wvar_inf, np.zeros((batch, 6, 3))):
            with pytest.raises(ValueError):
                engine.predict_numpy(win, stat, window_variance=bad_wvar)
            with pytest.raises(ValueError):
                engine.predict_into(
                    win,
                    stat,
                    out_mean=om,
                    out_aleatoric=oa,
                    out_epistemic=oe,
                    out_total=ot,
                    window_variance=bad_wvar,
                )

        bad_svar_neg = np.zeros_like(stat)
        bad_svar_neg[0, 0] = -0.1
        bad_svar_nan = np.zeros_like(stat)
        bad_svar_nan[0, 0] = np.nan
        for bad_svar in (bad_svar_neg, bad_svar_nan, np.zeros((batch, 2))):
            with pytest.raises(ValueError):
                engine.predict_numpy(win, stat, static_variance=bad_svar)
            with pytest.raises(ValueError):
                engine.predict_into(
                    win,
                    stat,
                    out_mean=om,
                    out_aleatoric=oa,
                    out_epistemic=oe,
                    out_total=ot,
                    static_variance=bad_svar,
                )

        # 7. Bad layer index, bad weight shapes, and non-finite weights
        in0, out0 = engine.layer_widths[0], engine.layer_widths[1]
        with pytest.raises(ValueError, match="layer_idx"):
            engine.set_layer_weights(
                engine.num_layers,
                np.zeros((2, 8), dtype=np.float32),
                np.zeros((2, 8), dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
            )
        with pytest.raises(ValueError, match="shape"):
            engine.set_layer_weights(
                0,
                np.zeros((out0 + 1, in0), dtype=np.float32),
                np.zeros((out0, in0), dtype=np.float32),
                np.zeros(out0, dtype=np.float32),
                np.zeros(out0, dtype=np.float32),
            )
        nan_w = np.zeros((out0, in0), dtype=np.float32)
        nan_w[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            engine.set_layer_weights(
                0,
                nan_w,
                np.zeros((out0, in0), dtype=np.float32),
                np.zeros(out0, dtype=np.float32),
                np.zeros(out0, dtype=np.float32),
            )

        sd = engine.summary_dim
        vd = engine.vov_dim
        with pytest.raises(ValueError, match="shape"):
            engine.set_summary_weights(
                np.zeros(sd + 1, dtype=np.float32),
                np.eye(sd, dtype=np.float32),
                np.zeros((2, sd), dtype=np.float32),
                np.zeros((2, sd), dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.zeros((1, vd), dtype=np.float32),
                np.zeros((1, vd), dtype=np.float32),
                np.zeros(1, dtype=np.float32),
                np.zeros(1, dtype=np.float32),
            )
        with pytest.raises(ValueError, match="shape"):
            engine.set_summary_weights(
                np.zeros(sd, dtype=np.float32),
                np.eye(sd, dtype=np.float32),
                np.zeros((2, sd), dtype=np.float32),
                np.zeros((2, sd), dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.zeros((1, vd + 1), dtype=np.float32),
                np.zeros((1, vd), dtype=np.float32),
                np.zeros(1, dtype=np.float32),
                np.zeros(1, dtype=np.float32),
            )
    finally:
        engine.close()

    # num_static=0 static_variance / static_inputs enforcement
    model_nostat = _seeded_model(window_size=6, num_features=4, num_static=0, hidden_sizes=(8, 4))
    eng_ns = NativePfpEngine.from_pytorch_model(model_nostat, initial_batch_cap=4)
    try:
        win_ns = np.zeros((2, 6, 4), dtype=np.float32)
        empty_stat = np.zeros((2, 0), dtype=np.float32)
        # Empty (B, 0) static_inputs / static_variance allowed
        out_ok = eng_ns.predict_numpy(win_ns, empty_stat, static_variance=empty_stat)
        assert out_ok.mean.shape == (2,)
        # Non-empty static_variance rejected
        with pytest.raises(ValueError):
            eng_ns.predict_numpy(win_ns, static_variance=np.zeros((2, 1), dtype=np.float32))
        with pytest.raises(ValueError):
            eng_ns.predict_numpy(win_ns, np.zeros((2, 1), dtype=np.float32))
    finally:
        eng_ns.close()
