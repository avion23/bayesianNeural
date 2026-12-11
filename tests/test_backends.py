"""Backend dispatch/fallback tests and native C11 parity tests vs PyTorch."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch

from bayesian_neural.core import (
    BayesianReturnModel,
    elbo_gaussian_crps,
    elbo_gaussian_nll,
    elbo_student_t_nll,
)
from bayesian_neural.core import backend as backend_mod
from bayesian_neural.core.backend import (
    BackendUnavailableError,
    available_backends,
    is_backend_available,
    resolve_backend,
)
from bayesian_neural.core.native_backend import (
    NativePfpEngine,
    NativePfpTrainer,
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


@pytest.mark.skipif(not is_native_available(), reason="Native C11 backend unavailable")
@pytest.mark.parametrize("loss_mode", ("elbo_gaussian", "elbo_crps", "elbo_student_t"))
def test_native_loss_kl_and_gradient_parity(loss_mode: str) -> None:
    rng = np.random.default_rng(99)
    model = _seeded_model(
        window_size=61,
        num_features=6,
        num_static=21,
        hidden_sizes=(64, 32),
        seed=123,
    )
    model.train()
    trainer = NativePfpTrainer.from_pytorch_model(model, max_batch=256)
    try:
        win_np = rng.normal(0.0, 1.0, size=(256, 61, 6)).astype(np.float32)
        stat_np = rng.normal(0.0, 1.0, size=(256, 21)).astype(np.float32)
        tgt_np = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)

        pre_pt = model.precompute_inputs(torch.from_numpy(win_np), torch.from_numpy(stat_np))
        fb, sx, vx = trainer.engine.precompute_inputs(win_np, stat_np)
        np.testing.assert_allclose(fb, pre_pt.flat_bounded.numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(sx, pre_pt.summary_x.numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(vx, pre_pt.vov_x.numpy(), rtol=1e-4, atol=1e-5)

        model.zero_grad()
        out_pt = model.forward_precomputed(pre_pt)
        y_t = torch.from_numpy(tgt_np)
        if loss_mode == "elbo_gaussian":
            dl_pt = elbo_gaussian_nll(
                out_pt.mean, out_pt.aleatoric_variance, out_pt.epistemic_variance, y_t
            )
        elif loss_mode == "elbo_crps":
            dl_pt = elbo_gaussian_crps(
                out_pt.mean, out_pt.aleatoric_variance, out_pt.epistemic_variance, y_t
            )
        else:
            dl_pt = elbo_student_t_nll(
                out_pt.mean, out_pt.aleatoric_variance, out_pt.epistemic_variance, y_t, df=4.5
            )
        kl_scale = 1e-3
        kl_pt = model.kl_divergence()
        tl_pt = dl_pt + kl_scale * kl_pt
        tl_pt.backward()

        tot_c, dat_c, kl_c = trainer.train_step(
            fb, sx, vx, tgt_np, loss_mode=loss_mode, kl_scale=kl_scale, apply_step=False
        )
        assert abs(tot_c - float(tl_pt.item())) / max(abs(float(tl_pt.item())), 1e-6) < 1e-4
        assert abs(dat_c - float(dl_pt.item())) / max(abs(float(dl_pt.item())), 1e-6) < 1e-4
        assert abs(kl_c - float(kl_pt.item())) / max(abs(float(kl_pt.item())), 1e-6) < 1e-4

        for idx, layer in enumerate(model.bnn_layers):
            gc = trainer.get_layer_grads(idx, layer.out_features, layer.in_features)
            for pname in ("weight_mu", "weight_rho", "bias_mu", "bias_rho"):
                np.testing.assert_allclose(
                    gc[pname], getattr(layer, pname).grad.numpy(), rtol=1e-4, atol=1e-5
                )
        for idx, layer in ((-1, model.summary_skip), (-2, model.vov_head)):
            gc = trainer.get_layer_grads(idx, layer.out_features, layer.in_features)
            for pname in ("weight_mu", "weight_rho", "bias_mu", "bias_rho"):
                np.testing.assert_allclose(
                    gc[pname], getattr(layer, pname).grad.numpy(), rtol=1e-4, atol=1e-5
                )
    finally:
        trainer.close()


@pytest.mark.skipif(not is_native_available(), reason="Native C11 backend unavailable")
def test_native_multistep_adamw_eb_train_epoch_and_sync_parity() -> None:
    rng = np.random.default_rng(77)
    model = _seeded_model(
        window_size=12,
        num_features=6,
        num_static=6,
        hidden_sizes=(32, 16),
        seed=55,
    )
    model.train()
    trainer = NativePfpTrainer.from_pytorch_model(model, max_batch=128)
    try:
        opt = torch.optim.AdamW(
            [
                {
                    "params": [
                        p
                        for n, p in model.named_parameters()
                        if not (n.startswith("summary_skip.") and n.endswith("_mu"))
                        and not n.endswith("_rho")
                    ],
                    "lr": 1e-3,
                    "weight_decay": 0.0,
                },
                {
                    "params": [
                        p
                        for n, p in model.named_parameters()
                        if n.startswith("summary_skip.") and n.endswith("_mu")
                    ],
                    "lr": 3e-3,
                    "weight_decay": 0.0,
                },
                {
                    "params": [p for n, p in model.named_parameters() if n.endswith("_rho")],
                    "lr": 2e-3,
                    "weight_decay": 0.0,
                },
            ],
            lr=1e-3,
            weight_decay=0.0,
        )

        n_rows = 200
        win_np = rng.normal(0.0, 1.0, size=(n_rows, 12, 6)).astype(np.float32)
        stat_np = rng.normal(0.0, 1.0, size=(n_rows, 6)).astype(np.float32)
        tgt_np = rng.normal(0.0, 1.0, size=(n_rows,)).astype(np.float32)
        pre_pt = model.precompute_inputs(torch.from_numpy(win_np), torch.from_numpy(stat_np))
        fb, sx, vx = trainer.engine.precompute_inputs(win_np, stat_np)
        perm = rng.permutation(n_rows).astype(np.int32)

        # PyTorch epoch over exact _train_ranges(200, 96) -> [(0, 96), (96, 200)]
        for start, end in ((0, 96), (96, 200)):
            idx_t = torch.from_numpy(perm[start:end]).long()
            opt.zero_grad(set_to_none=True)
            om = model.forward_precomputed(pre_pt.slice_batch(idx_t))
            loss = (
                elbo_gaussian_nll(
                    om.mean,
                    om.aleatoric_variance,
                    om.epistemic_variance,
                    torch.from_numpy(tgt_np[perm[start:end]]),
                )
                + 1e-4 * model.kl_divergence()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
        model.eb_update(0.25)

        # Fused C train_epoch + eb_update
        trainer.train_epoch(
            fb,
            sx,
            vx,
            tgt_np,
            batch_size=96,
            permutation=perm,
            loss_mode="elbo_gaussian",
            kl_scale=1e-4,
            lr=1e-3,
            skip_mu_lr_scale=3.0,
            rho_lr_scale=2.0,
            grad_clip=10.0,
        )
        trainer.eb_update(0.25)

        snap = trainer.snapshot_weights()
        trainer.restore_weights(snap, sync_engine=True)
        c_out = trainer.engine.predict_numpy(win_np[:64], stat_np[:64])

        with torch.no_grad():
            pt_out = model(torch.from_numpy(win_np[:64]), torch.from_numpy(stat_np[:64]))
        for field in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
            np.testing.assert_allclose(
                getattr(c_out, field), getattr(pt_out, field).numpy(), rtol=1e-4, atol=1e-5
            )

        # Verify sync_to_pytorch_model preserves EB-updated KL & forward predictions
        cloned = _seeded_model(
            window_size=12, num_features=6, num_static=6, hidden_sizes=(32, 16), seed=1
        )
        trainer.sync_to_pytorch_model(cloned)
        cloned.summary_mean.copy_(model.summary_mean)
        cloned.summary_whiten.copy_(model.summary_whiten)
        torch.testing.assert_close(
            cloned.kl_divergence(), model.kl_divergence(), rtol=1e-4, atol=1e-4
        )
    finally:
        trainer.close()


@pytest.mark.skipif(not is_native_available(), reason="Native C11 backend unavailable")
def test_native_trainer_tail_absorption_and_dynamic_capacity_grow() -> None:
    """Verify train_epoch / train_step succeed when tail absorption exceeds max_batch."""
    rng = np.random.default_rng(11)
    model = _seeded_model(
        window_size=6,
        num_features=6,
        num_static=4,
        hidden_sizes=(16, 8),
        seed=11,
    )
    model.train()
    # max_batch=batch_size=512 with N=1538 -> final batch absorbs 2 rows (B=514 > 512)
    trainer = NativePfpTrainer.from_pytorch_model(model, max_batch=512)
    try:
        n_rows = 1538
        win_np = rng.normal(0.0, 1.0, size=(n_rows, 6, 6)).astype(np.float32)
        stat_np = rng.normal(0.0, 1.0, size=(n_rows, 4)).astype(np.float32)
        tgt_np = rng.normal(0.0, 1.0, size=(n_rows,)).astype(np.float32)
        fb, sx, vx = trainer.engine.precompute_inputs(win_np, stat_np)
        perm = rng.permutation(n_rows).astype(np.int32)

        tot, dat, kl = trainer.train_epoch(
            fb,
            sx,
            vx,
            tgt_np,
            batch_size=512,
            permutation=perm,
            loss_mode="elbo_gaussian",
            kl_scale=1e-4,
            lr=1e-3,
        )
        assert np.isfinite(tot) and np.isfinite(dat) and np.isfinite(kl)
        assert trainer.max_batch >= 514

        # Also verify direct train_step with B > current max_batch grows dynamically
        n_big = 600
        tot2, dat2, kl2 = trainer.train_step(
            fb[:n_big],
            None if sx is None else sx[:n_big],
            None if vx is None else vx[:n_big],
            tgt_np[:n_big],
            apply_step=False,
        )
        assert np.isfinite(tot2) and np.isfinite(dat2) and np.isfinite(kl2)
        assert trainer.max_batch >= n_big
    finally:
        trainer.close()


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
    res_auto = train_model(cfg, data, close=market.close, backend="auto")
    assert res_torch.best_epoch >= 2
    assert np.isfinite(res_torch.test.metrics["predictive_nll_normalized"])
    assert np.isfinite(res_auto.test.metrics["predictive_nll_normalized"])

    if is_native_available():
        res_native = train_model(cfg, data, close=market.close, backend="native")
        assert res_native.best_epoch == res_torch.best_epoch
        assert res_native.test.metrics["predictive_nll_normalized"] == pytest.approx(
            res_torch.test.metrics["predictive_nll_normalized"], abs=2e-3
        )
    else:
        with pytest.raises(BackendUnavailableError):
            train_model(cfg, data, close=market.close, backend="native")

    if is_backend_available("mlx"):
        res_mlx = train_model(cfg, data, close=market.close, backend="mlx")
        assert res_mlx.best_epoch >= 1
        assert np.isfinite(res_mlx.test.metrics["predictive_nll_normalized"])
        assert res_mlx.test.metrics["predictive_nll_normalized"] == pytest.approx(
            res_torch.test.metrics["predictive_nll_normalized"], abs=0.05
        )
