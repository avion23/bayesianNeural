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
