"""Parity and functional tests for the Apple Silicon MLX backend."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from bayesian_neural.core import (
    BayesianReturnModel,
    RunConfig,
    compile_analytical_weights,
    elbo_gaussian_nll,
    override_config,
    predictive_gaussian_nll,
    predictive_nll_crps_hybrid,
)
from bayesian_neural.core.mlx.train import (
    _predictive_crps_np,
    _predictive_nll_np,
    _score_selection_mx,
)
from bayesian_neural.core.mlx_backend import (
    MlxBNN,
    MlxModelConfig,
    is_mlx_available,
    train_mlx,
)
from bayesian_neural.core.mlx_backend import (
    elbo_gaussian_nll as mlx_elbo_nll,
)
from bayesian_neural.core.mlx_backend import (
    predictive_gaussian_nll as mlx_predictive_gaussian_nll,
)
from bayesian_neural.core.mlx_backend import (
    predictive_nll_crps_hybrid as mlx_predictive_nll_crps_hybrid,
)
from bayesian_neural.engine.training import _apply_eb_update, _model_kl_divergence, _optimizer

mx = pytest.importorskip("mlx.core")


def _max_rel(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected) / np.maximum(1.0, np.abs(expected))))


def _make_paired_models(
    s_dim: int,
    *,
    seed: int = 42,
    use_summary_skip: bool = True,
) -> tuple[BayesianReturnModel, MlxBNN, np.random.Generator]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = RunConfig(
        window_size=61,
        horizon=15 if s_dim == 14 else 549,
        rv_horizons=tuple(range(1, s_dim + 1)),
        use_summary_skip=use_summary_skip,
    )
    pt = BayesianReturnModel(
        window_size=61,
        num_features=6,
        num_static_features=s_dim,
        hidden_sizes=(64, 32),
        use_summary_skip=use_summary_skip,
        prior_std=0.1,
        rho_init=-4.0,
        std_floor=1e-4,
        variance_floor=1e-6,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    m_cfg = MlxModelConfig.from_run_config(cfg)
    mlx_m = MlxBNN(m_cfg, seed=0)

    with torch.no_grad():
        if use_summary_skip:
            pt.summary_skip.weight_mu.normal_(0.0, 0.2)
            pt.summary_skip.bias_mu.normal_(0.0, 0.2)
            pt.vov_head.weight_mu.normal_(0.0, 0.2)
            pt.vov_head.bias_mu.normal_(0.0, 0.2)
            fit_w = torch.from_numpy(rng.normal(0.0, 1.0, size=(256, 61, 6)).astype(np.float32))
            fit_s = (
                torch.from_numpy(rng.normal(0.0, 1.0, size=(256, s_dim)).astype(np.float32))
                if s_dim > 0
                else None
            )
            pt.fit_summary_whitening(fit_w, fit_s)

    mlx_m.load_state_dict(pt.state_dict())
    pt.eval()
    return pt, mlx_m, rng


@pytest.mark.parametrize("s_dim", [0, 14, 21])
def test_effective_width0_and_layer0_prior_std_parity(s_dim: int) -> None:
    assert is_mlx_available()
    cfg = RunConfig(
        window_size=61,
        horizon=15 if s_dim == 14 else 549,
        rv_horizons=tuple(range(1, s_dim + 1)),
    )
    pt = BayesianReturnModel(
        window_size=61,
        num_features=6,
        num_static_features=s_dim,
        hidden_sizes=(64, 32),
        use_summary_skip=True,
        prior_std=0.1,
        rho_init=-4.0,
        std_floor=1e-4,
        variance_floor=1e-6,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    m_cfg = MlxModelConfig.from_run_config(cfg)
    mlx_m = MlxBNN(m_cfg, seed=0)

    assert m_cfg.effective_width0 == 61 * (6 + s_dim)
    pt_p0 = float(pt.bnn_layers[0].prior_std.item())
    mx_p0 = float(mlx_m._layer_meta["bnn_0"]["prior_std"])
    assert abs(pt_p0 - mx_p0) <= 1e-7


@pytest.mark.parametrize("s_dim", [0, 14, 21])
def test_forward_precomputed_and_split_parity(s_dim: int) -> None:
    pt, mlx_m, rng = _make_paired_models(s_dim, seed=100 + s_dim)

    for b_size, scale in ((1, 1.0), (16, 1.0), (64, 50.0)):
        w_np = rng.normal(0.0, scale, size=(b_size, 61, 6)).astype(np.float32)
        s_np = (
            rng.normal(0.0, scale, size=(b_size, s_dim)).astype(np.float32) if s_dim > 0 else None
        )
        with torch.no_grad():
            pt_out = pt(
                torch.from_numpy(w_np),
                torch.from_numpy(s_np) if s_np is not None else None,
            )

        tol = 1e-5 if scale <= 1.0 else 2e-5
        for dev in ("auto", "gpu", "cpu"):
            for compiled in (True, False):
                out = mlx_m.predict(w_np, s_np, device=dev, compiled=compiled)
                assert _max_rel(np.array(out.mean), pt_out.mean.numpy()) <= tol, (
                    f"mean mismatch S={s_dim} B={b_size} dev={dev} compiled={compiled}"
                )
                assert (
                    _max_rel(
                        np.array(out.aleatoric_variance),
                        pt_out.aleatoric_variance.numpy(),
                    )
                    <= tol
                )
                assert (
                    _max_rel(
                        np.array(out.epistemic_variance),
                        pt_out.epistemic_variance.numpy(),
                    )
                    <= tol
                )
                assert _max_rel(np.array(out.total_variance), pt_out.total_variance.numpy()) <= tol

        pre = mlx_m.precompute_inputs(w_np, s_np, device="auto")
        pre_out = mlx_m.predict_precomputed(pre, device="auto")
        assert _max_rel(np.array(pre_out.mean), pt_out.mean.numpy()) <= tol
        assert _max_rel(np.array(pre_out.total_variance), pt_out.total_variance.numpy()) <= tol

        split_m, split_a, split_e, split_t = mlx_m.predict_split(
            pre, batch_size=max(1, b_size // 2), device="auto"
        )
        assert _max_rel(split_m, pt_out.mean.numpy()) <= tol
        assert _max_rel(split_a, pt_out.aleatoric_variance.numpy()) <= tol
        assert _max_rel(split_e, pt_out.epistemic_variance.numpy()) <= tol
        assert _max_rel(split_t, pt_out.total_variance.numpy()) <= tol


@pytest.mark.parametrize("s_dim", [0, 14, 21])
def test_uncertain_inputs_parity(s_dim: int) -> None:
    pt, mlx_m, rng = _make_paired_models(s_dim, seed=200 + s_dim)

    w_np = rng.normal(0.0, 1.0, size=(32, 61, 6)).astype(np.float32)
    wv_np = np.abs(rng.normal(0.0, 0.5, size=(32, 61, 6))).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(32, s_dim)).astype(np.float32) if s_dim > 0 else None
    sv_np = np.abs(rng.normal(0.0, 0.5, size=(32, s_dim))).astype(np.float32) if s_dim > 0 else None

    cases: list[tuple[np.ndarray | None, np.ndarray | None]] = [(wv_np, sv_np)]
    if s_dim > 0:
        cases.append((wv_np, None))
        cases.append((None, sv_np))

    for wv, sv in cases:
        with torch.no_grad():
            pt_out = pt(
                torch.from_numpy(w_np),
                torch.from_numpy(s_np) if s_np is not None else None,
                torch.from_numpy(wv) if wv is not None else None,
                torch.from_numpy(sv) if sv is not None else None,
            )
        for compiled in (True, False):
            out = mlx_m.predict(
                w_np,
                s_np,
                window_variance=wv,
                static_variance=sv,
                device="gpu",
                compiled=compiled,
            )
            assert _max_rel(np.array(out.mean), pt_out.mean.numpy()) <= 1e-5
            assert (
                _max_rel(np.array(out.aleatoric_variance), pt_out.aleatoric_variance.numpy())
                <= 1e-5
            )
            assert (
                _max_rel(np.array(out.epistemic_variance), pt_out.epistemic_variance.numpy())
                <= 1e-5
            )


@pytest.mark.parametrize("s_dim", [0, 14, 21])
def test_kl_loss_grads_and_selection_score_parity(s_dim: int) -> None:
    pt, mlx_m, rng = _make_paired_models(s_dim, seed=300 + s_dim)
    pt.train()

    w_np = rng.normal(0.0, 1.0, size=(64, 61, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(64, s_dim)).astype(np.float32) if s_dim > 0 else None
    y_np = rng.normal(0.0, 1.0, size=(64,)).astype(np.float32)
    pre_mlx = mlx_m.precompute_inputs(w_np, s_np)

    pt.zero_grad()
    po = pt(torch.from_numpy(w_np), torch.from_numpy(s_np) if s_np is not None else None)
    yt = torch.from_numpy(y_np)
    nll_t = elbo_gaussian_nll(po.mean, po.aleatoric_variance, po.epistemic_variance, yt)
    kl_t = pt.kl_divergence()
    obj_t = nll_t + (0.5 / 1000.0) * kl_t
    obj_t.backward()

    mx_out = mlx_m.predict_precomputed(pre_mlx, device="gpu")
    standalone_nll = float(
        mlx_elbo_nll(
            mx_out.mean,
            mx_out.aleatoric_variance,
            mx_out.epistemic_variance,
            mx.array(y_np, dtype=mx.float32),
        ).item()
    )
    assert abs(standalone_nll - float(nll_t.item())) / max(1.0, abs(float(nll_t.item()))) <= 1e-5

    mx_kl = float(mlx_m.kl_divergence().item())
    assert abs(mx_kl - float(kl_t.item())) / max(1.0, abs(float(kl_t.item()))) <= 1e-5

    m_obj, m_nll, m_kl, m_grads = mlx_m.loss_and_grads(
        pre_mlx,
        y_np,
        loss_mode="elbo_gaussian",
        beta=0.5,
        effective_examples=1000.0,
    )
    assert abs(m_nll - float(nll_t.item())) / max(1.0, abs(float(nll_t.item()))) <= 1e-5
    assert abs(m_kl - float(kl_t.item())) / max(1.0, abs(float(kl_t.item()))) <= 1e-5
    assert abs(m_obj - float(obj_t.item())) / max(1.0, abs(float(obj_t.item()))) <= 1e-5

    for name, param in pt.named_parameters():
        assert param.grad is not None
        gp = param.grad.detach().cpu().numpy()
        gm = m_grads[name]
        diff = float(np.max(np.abs(gp - gm)))
        rel = diff / max(1.0, float(np.max(np.abs(gp))))
        assert min(diff, rel) <= 1e-5, f"elbo_gaussian grad {name}: abs={diff} rel={rel}"

    # Compiled selection scoring parity vs NumPy reference
    dev_tgt = mx.array(y_np, dtype=mx.float32)
    mx.eval(dev_tgt)
    sel_nll, sel_score = _score_selection_mx(
        mlx_m,
        pre_mlx,
        dev_tgt,
        eval_batch_size=32,
        loss_mode="elbo_gaussian",
        device="gpu",
    )
    mean_np, _, _, tot_np = mlx_m.predict_split(pre_mlx, batch_size=32, device="gpu")
    ref_nll = _predictive_nll_np(mean_np, tot_np, y_np)
    assert abs(sel_nll - ref_nll) / max(1.0, abs(ref_nll)) <= 1e-5
    assert abs(sel_score - ref_nll) / max(1.0, abs(ref_nll)) <= 1e-5


@pytest.mark.parametrize("s_dim", [0, 14, 21])
def test_empirical_bayes_update_parity(s_dim: int) -> None:
    pt, mlx_m, _ = _make_paired_models(s_dim, seed=400 + s_dim)

    for beta in (0.15, 0.5, 1.0):
        pt_eb = pt.eb_update(beta)
        mx_eb = mlx_m.eb_update(beta)
        assert len(pt_eb) == len(mx_eb)
        max_abs = max(abs(a - b) for a, b in zip(pt_eb, mx_eb, strict=True))
        assert max_abs <= 1e-6
        pt_kl = float(pt.kl_divergence().item())
        mx_kl = float(mlx_m.kl_divergence().item())
        assert abs(mx_kl - pt_kl) / max(1.0, abs(pt_kl)) <= 1e-5


def test_10step_adamw_and_eb_parity_vs_pytorch() -> None:
    rng = np.random.default_rng(77)
    cfg = RunConfig(
        window_size=61,
        horizon=549,
        rv_horizons=tuple(range(1, 22)),
        hidden_sizes=(64, 32),
        use_summary_skip=True,
        rho_init=-2.5,
        learning_rate=1e-3,
        gradient_clip=10.0,
        kl_weight=0.5,
    )
    torch.manual_seed(0)
    pt = BayesianReturnModel(
        window_size=cfg.window_size,
        num_features=cfg.resolved_dynamic_features,
        num_static_features=cfg.resolved_static_features,
        hidden_sizes=cfg.hidden_sizes,
        use_summary_skip=cfg.use_summary_skip,
        prior_std=cfg.prior_std,
        rho_init=cfg.rho_init,
        std_floor=cfg.std_floor,
        variance_floor=cfg.variance_floor,
        stein_alpha=cfg.stein_alpha,
        input_leak=cfg.input_leak,
    )
    w_np = rng.normal(0.0, 1.0, size=(128, 61, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(128, 21)).astype(np.float32)
    y_np = rng.normal(0.0, 1.0, size=(128,)).astype(np.float32)
    pt.fit_summary_whitening(torch.from_numpy(w_np), torch.from_numpy(s_np))
    opt = _optimizer(pt, cfg)

    mlx_m = MlxBNN(MlxModelConfig.from_run_config(cfg), seed=0)
    mlx_m.load_state_dict(pt.state_dict())

    param_keys = mlx_m._param_key_order()
    p_tup = tuple(mlx_m.params[k] for k in param_keys)
    m_tup = tuple(mx.zeros_like(v) for v in p_tup)
    v_tup = tuple(mx.zeros_like(v) for v in p_tup)
    b1p = mx.array(1.0, dtype=mx.float32)
    b2p = mx.array(1.0, dtype=mx.float32)

    step_fn = mlx_m._get_compiled_tuple_train_step(
        loss_mode="elbo_gaussian",
        gradient_clip=cfg.gradient_clip,
        compute_kl=True,
        has_prior_means=False,
        device_key="gpu",
    )
    pre_mx = mlx_m.precompute_inputs(w_np, s_np, device="gpu")
    tgt_mx = mx.array(y_np, dtype=mx.float32)
    lr_mx = mx.array(cfg.learning_rate, dtype=mx.float32)
    beta_eff_mx = mx.array(0.5 / 1000.0, dtype=mx.float32)

    for step in range(1, 11):
        pr_tup, _ = mlx_m._prior_tuple_and_means()
        opt.zero_grad(set_to_none=True)
        po = pt(torch.from_numpy(w_np), torch.from_numpy(s_np))
        nll_t = elbo_gaussian_nll(
            po.mean,
            po.aleatoric_variance,
            po.epistemic_variance,
            torch.from_numpy(y_np),
        )
        kl_t = pt.kl_divergence()
        obj_t = nll_t + (0.5 / 1000.0) * kl_t
        obj_t.backward()
        torch.nn.utils.clip_grad_norm_(pt.parameters(), cfg.gradient_clip, error_if_nonfinite=True)
        opt.step()

        with mx.stream(mx.gpu):
            p_tup, m_tup, v_tup, b1p, b2p, b_nll, b_kl, b_obj = step_fn(
                p_tup,
                pr_tup,
                m_tup,
                v_tup,
                b1p,
                b2p,
                lr_mx,
                beta_eff_mx,
                pre_mx.flat_bounded,
                pre_mx.summary_x,
                pre_mx.vov_x,
                tgt_mx,
            )
        mx.eval(*p_tup, *m_tup, *v_tup, b1p, b2p, b_nll, b_kl, b_obj)
        mlx_m.params = dict(zip(param_keys, p_tup, strict=True))

        # Include Empirical-Bayes updates starting at step 3
        if step >= 3:
            pt_eb = pt.eb_update(0.5)
            mx_eb = mlx_m.eb_update(0.5)
            assert max(abs(a - b) for a, b in zip(pt_eb, mx_eb, strict=True)) <= 1e-6

        loss_rel = abs(float(b_obj.item()) - float(obj_t.item())) / max(
            1.0, abs(float(obj_t.item()))
        )
        assert loss_rel <= 1e-5, f"step {step} loss_rel={loss_rel}"

        mx_sd = mlx_m.state_dict()
        for k, v in pt.state_dict().items():
            if k in mx_sd:
                arr_p = v.detach().cpu().numpy()
                arr_m = mx_sd[k]
                rel = _max_rel(arr_m, arr_p)
                assert rel <= 1e-5, f"step {step} param {k} rel={rel}"


@pytest.mark.parametrize(
    ("loss_mode", "optimizer_name"),
    [
        ("elbo_gaussian", "adamw"),
        ("predictive_gaussian", "adamw"),
        ("hybrid_predictive_crps", "adamw"),
        ("elbo_gaussian", "muon_ngvi"),
        ("predictive_gaussian", "muon_ngvi"),
        ("hybrid_predictive_crps", "muon_ngvi"),
    ],
)
def test_train_mlx_smoke_and_selection(loss_mode: str, optimizer_name: str) -> None:
    rng = np.random.default_rng(12)
    cfg = MlxModelConfig(
        window_size=8,
        num_features=6,
        num_static_features=4,
        hidden_sizes=(16, 8),
        use_summary_skip=True,
    )
    tr_w = rng.normal(0.0, 1.0, size=(80, 8, 6)).astype(np.float32)
    tr_s = rng.normal(0.0, 1.0, size=(80, 4)).astype(np.float32)
    tr_y = (0.3 * tr_w[:, -1, 0] + rng.normal(0.0, 0.2, size=(80,))).astype(np.float32)
    va_w = rng.normal(0.0, 1.0, size=(32, 8, 6)).astype(np.float32)
    va_s = rng.normal(0.0, 1.0, size=(32, 4)).astype(np.float32)
    va_y = (0.3 * va_w[:, -1, 0] + rng.normal(0.0, 0.2, size=(32,))).astype(np.float32)
    te_w = rng.normal(0.0, 1.0, size=(32, 8, 6)).astype(np.float32)
    te_s = rng.normal(0.0, 1.0, size=(32, 4)).astype(np.float32)
    te_y = (0.3 * te_w[:, -1, 0] + rng.normal(0.0, 0.2, size=(32,))).astype(np.float32)

    res = train_mlx(
        train_win=tr_w,
        train_static=tr_s,
        train_target=tr_y,
        val_win=va_w,
        val_static=va_s,
        val_target=va_y,
        test_win=te_w,
        test_static=te_s,
        test_target=te_y,
        config=cfg,
        horizon=4,
        batch_size=32,
        epochs=5,
        min_epochs=3,
        patience=5,
        eb_enabled=True,
        loss_mode=loss_mode,
        optimizer=optimizer_name,
        selection_val_tail_fraction=0.5,
        seed=0,
        device="auto",
    )
    assert res.epochs_ran == 5
    assert 3 <= res.best_epoch <= 5
    assert np.isfinite(res.best_val_score)
    assert np.isfinite(res.validation_metrics["nll_normalized"])
    assert np.isfinite(res.test_metrics["nll_normalized"])
    assert res.test_predictions[0].shape == (32,)


@pytest.mark.parametrize("optimizer_name", ["adamw", "muon_ngvi"])
def test_async_eval_parity(optimizer_name: str) -> None:
    """Pipelined async_eval matches synchronous eval_every_batches=1."""
    rng = np.random.default_rng(99)
    cfg = MlxModelConfig(
        window_size=12,
        num_features=6,
        num_static_features=8,
        hidden_sizes=(16, 8),
        use_summary_skip=True,
    )
    tr_w = rng.normal(0.0, 1.0, size=(160, 12, 6)).astype(np.float32)
    tr_s = rng.normal(0.0, 1.0, size=(160, 8)).astype(np.float32)
    tr_y = (0.25 * tr_w[:, -1, 0] + rng.normal(0.0, 0.2, size=(160,))).astype(np.float32)
    va_w = rng.normal(0.0, 1.0, size=(32, 12, 6)).astype(np.float32)
    va_s = rng.normal(0.0, 1.0, size=(32, 8)).astype(np.float32)
    va_y = (0.25 * va_w[:, -1, 0] + rng.normal(0.0, 0.2, size=(32,))).astype(np.float32)

    common = dict(
        train_win=tr_w,
        train_static=tr_s,
        train_target=tr_y,
        val_win=va_w,
        val_static=va_s,
        val_target=va_y,
        test_win=va_w,
        test_static=va_s,
        test_target=va_y,
        config=cfg,
        horizon=4,
        batch_size=32,
        epochs=4,
        min_epochs=2,
        patience=4,
        optimizer=optimizer_name,
        seed=11,
        device="auto",
    )
    res_sync = train_mlx(**common, eval_every_batches=1, async_eval=False)
    res_async = train_mlx(**common, eval_every_batches=4, async_eval=True)
    assert res_sync.best_epoch == res_async.best_epoch
    assert abs(res_sync.best_val_score - res_async.best_val_score) <= 1e-5
    for arr_a, arr_b in zip(res_sync.test_predictions, res_async.test_predictions, strict=True):
        assert _max_rel(arr_a, arr_b) <= 1e-5


@pytest.mark.parametrize("use_summary_skip", [True, False])
def test_metal_kernels_vs_cpu_fallback_and_pytorch_parity(use_summary_skip: bool) -> None:
    """Metal-fused raw features, NPN1D, offdiag, and GH11 match CPU fallback and PyTorch."""
    pt, mlx_m, rng = _make_paired_models(21, seed=505, use_summary_skip=use_summary_skip)
    w_np = rng.normal(0.0, 1.0, size=(16, 61, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(16, 21)).astype(np.float32)

    pre_gpu = mlx_m.precompute_inputs(w_np, s_np, device="gpu")
    pre_cpu = mlx_m.precompute_inputs(w_np, s_np, device="cpu")
    assert _max_rel(np.array(pre_gpu.flat_bounded), np.array(pre_cpu.flat_bounded)) <= 1e-5
    if use_summary_skip:
        assert pre_gpu.summary_x is not None and pre_cpu.summary_x is not None
        assert pre_gpu.vov_x is not None and pre_cpu.vov_x is not None
        assert _max_rel(np.array(pre_gpu.summary_x), np.array(pre_cpu.summary_x)) <= 1e-5
        assert _max_rel(np.array(pre_gpu.vov_x), np.array(pre_cpu.vov_x)) <= 1e-5

    with torch.no_grad():
        pt_out = pt(torch.from_numpy(w_np), torch.from_numpy(s_np))
    for dev in ("auto", "gpu", "cpu"):
        out = mlx_m.predict(w_np, s_np, device=dev, compiled=True)
        assert _max_rel(np.array(out.mean), pt_out.mean.numpy()) <= 1e-5
        assert _max_rel(np.array(out.aleatoric_variance), pt_out.aleatoric_variance.numpy()) <= 1e-5
        assert _max_rel(np.array(out.epistemic_variance), pt_out.epistemic_variance.numpy()) <= 1e-5


@pytest.mark.parametrize("loss_mode", ["predictive_gaussian", "hybrid_predictive_crps"])
@pytest.mark.parametrize("free_bits", [0.0, 20.0])
def test_objectives_and_free_bits_parity(loss_mode: str, free_bits: float) -> None:
    pt, mlx_m, rng = _make_paired_models(21, seed=600)
    pt.train()

    w_np = rng.normal(0.0, 1.0, size=(64, 61, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(64, 21)).astype(np.float32)
    y_np = rng.normal(0.0, 1.0, size=(64,)).astype(np.float32)
    pre_mlx = mlx_m.precompute_inputs(w_np, s_np)
    cfg = RunConfig(
        window_size=61,
        horizon=549,
        rv_horizons=tuple(range(1, 22)),
        loss_mode=loss_mode,  # type: ignore[arg-type]
        hybrid_crps_weight=0.4,
        free_bits_per_neuron=free_bits,
    )

    pt.zero_grad()
    po = pt(torch.from_numpy(w_np), torch.from_numpy(s_np))
    yt = torch.from_numpy(y_np)
    if loss_mode == "predictive_gaussian":
        nll_t = predictive_gaussian_nll(po.mean, po.aleatoric_variance, po.epistemic_variance, yt)
        mx_fn = mlx_predictive_gaussian_nll
    else:
        nll_t = predictive_nll_crps_hybrid(
            po.mean, po.aleatoric_variance, po.epistemic_variance, yt, crps_weight=0.4
        )

        def mx_fn(m, a, e, t):
            return mlx_predictive_nll_crps_hybrid(m, a, e, t, crps_weight=0.4)

    mx_out = mlx_m.predict_precomputed(pre_mlx, device="gpu")
    mx_base = mx_fn(
        mx_out.mean,
        mx_out.aleatoric_variance,
        mx_out.epistemic_variance,
        mx.array(y_np, dtype=mx.float32),
    )
    assert (
        abs(float(mx_base.item()) - float(nll_t.item())) / max(1.0, abs(float(nll_t.item())))
        <= 2e-5
    )

    kl_t = _model_kl_divergence(pt, cfg)
    obj_t = nll_t + (0.5 / 1000.0) * kl_t
    obj_t.backward()

    mx_kl = float(mlx_m.kl_divergence(free_bits_per_neuron=free_bits).item())
    assert abs(mx_kl - float(kl_t.item())) / max(1.0, abs(float(kl_t.item()))) <= 2e-5

    m_obj, m_nll, m_kl, m_grads = mlx_m.loss_and_grads(
        pre_mlx,
        y_np,
        loss_mode=loss_mode,
        beta=0.5,
        effective_examples=1000.0,
        hybrid_crps_weight=0.4,
        free_bits_per_neuron=free_bits,
    )
    assert abs(m_nll - float(nll_t.item())) / max(1.0, abs(float(nll_t.item()))) <= 2e-5
    assert abs(m_kl - float(kl_t.item())) / max(1.0, abs(float(kl_t.item()))) <= 2e-5
    assert abs(m_obj - float(obj_t.item())) / max(1.0, abs(float(obj_t.item()))) <= 2e-5

    for name, param in pt.named_parameters():
        assert param.grad is not None
        gp = param.grad.detach().cpu().numpy()
        gm = m_grads[name]
        diff = float(np.max(np.abs(gp - gm)))
        rel = diff / max(1.0, float(np.max(np.abs(gp))))
        assert min(diff, rel) <= 2e-5, f"{loss_mode} grad {name}: abs={diff} rel={rel}"

    # Verify compiled selection scoring parity
    dev_tgt = mx.array(y_np, dtype=mx.float32)
    mx.eval(dev_tgt)
    sel_nll, sel_score = _score_selection_mx(
        mlx_m,
        pre_mlx,
        dev_tgt,
        eval_batch_size=32,
        loss_mode=loss_mode,
        hybrid_crps_weight=0.4,
        device="gpu",
    )
    mean_np, _, _, tot_np = mlx_m.predict_split(pre_mlx, batch_size=32, device="gpu")
    ref_nll = _predictive_nll_np(mean_np, tot_np, y_np)
    if loss_mode == "predictive_gaussian":
        ref_score = ref_nll
    else:
        ref_score = 0.6 * ref_nll + 0.4 * _predictive_crps_np(mean_np, tot_np, y_np)
    assert abs(sel_nll - ref_nll) / max(1.0, abs(ref_nll)) <= 1e-5
    assert abs(sel_score - ref_score) / max(1.0, abs(ref_score)) <= 1e-5


def test_10step_muon_ngvi_and_eb_parity_vs_pytorch() -> None:
    rng = np.random.default_rng(177)
    cfg = RunConfig(
        window_size=61,
        horizon=549,
        rv_horizons=tuple(range(1, 22)),
        hidden_sizes=(64, 32),
        use_summary_skip=True,
        rho_init=-2.5,
        learning_rate=1e-3,
        gradient_clip=10.0,
        kl_weight=0.5,
        batch_size=128,
        loss_mode="hybrid_predictive_crps",
        hybrid_crps_weight=0.35,
        free_bits_per_neuron=20.0,
        eb_prior_floor=0.05,
        skip_mu_lr_scale=2.5,
        rho_lr_scale=1.75,
        optimizer="muon_ngvi",
        muon_lr_scale=1.5,
    )
    torch.manual_seed(0)
    pt = BayesianReturnModel(
        window_size=cfg.window_size,
        num_features=cfg.resolved_dynamic_features,
        num_static_features=cfg.resolved_static_features,
        hidden_sizes=cfg.hidden_sizes,
        use_summary_skip=cfg.use_summary_skip,
        prior_std=cfg.prior_std,
        rho_init=cfg.rho_init,
        std_floor=cfg.std_floor,
        variance_floor=cfg.variance_floor,
        stein_alpha=cfg.stein_alpha,
        input_leak=cfg.input_leak,
    )
    w_np = rng.normal(0.0, 1.0, size=(128, 61, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(128, 21)).astype(np.float32)
    y_np = (0.3 * w_np[:, -1, 0] + rng.normal(0.0, 0.3, size=(128,))).astype(np.float32)
    pt.fit_summary_whitening(torch.from_numpy(w_np), torch.from_numpy(s_np))
    opt = _optimizer(pt, cfg)

    mlx_m = MlxBNN(MlxModelConfig.from_run_config(cfg), seed=0)
    mlx_m.load_state_dict(pt.state_dict())

    param_keys = mlx_m._param_key_order()
    p_tup = tuple(mlx_m.params[k] for k in param_keys)
    scalar_zero = mx.array(0.0, dtype=mx.float32)
    m_list, v_list, curv_list, prec_list = [], [], [], []
    for idx, k in enumerate(param_keys):
        is_rho = k.endswith("_rho")
        is_hidden_muon = (
            k.startswith("bnn_")
            and not k.startswith(f"bnn_{mlx_m.num_bnn_layers - 1}_")
            and k.endswith("_w_mu")
        )
        if is_rho:
            m_list.append(scalar_zero)
            v_list.append(scalar_zero)
            curv_list.append(scalar_zero)
            prec_list.append(scalar_zero)
        else:
            m_list.append(mx.zeros_like(p_tup[idx]))
            v_list.append(scalar_zero if is_hidden_muon else mx.zeros_like(p_tup[idx]))
            curv_list.append(mx.zeros_like(p_tup[idx]))
            init_std = cfg.std_floor + mx.logaddexp(p_tup[idx + 1], 0.0)
            prec_list.append(1.0 / (init_std * init_std))
    m_tup = tuple(m_list)
    v_tup = tuple(v_list)
    curv_tup = tuple(curv_list)
    prec_tup = tuple(prec_list)
    b1p = mx.array(1.0, dtype=mx.float32)
    b2p = mx.array(1.0, dtype=mx.float32)
    ngvi_b2p = mx.array(1.0, dtype=mx.float32)

    step_fn = mlx_m._get_compiled_tuple_ngvi_train_step(
        loss_mode=cfg.loss_mode,
        gradient_clip=cfg.gradient_clip,
        compute_kl=True,
        has_prior_means=False,
        device_key="gpu",
        hybrid_crps_weight=cfg.hybrid_crps_weight,
        free_bits_per_neuron=cfg.free_bits_per_neuron,
        optimizer="muon_ngvi",
        muon_lr_scale=cfg.muon_lr_scale,
        skip_mu_lr_scale=cfg.skip_mu_lr_scale,
        curvature_batch_scale=float(cfg.batch_size),
    )

    pre_mx = mlx_m.precompute_inputs(w_np, s_np, device="gpu")
    tgt_mx = mx.array(y_np, dtype=mx.float32)
    lr_mx = mx.array(cfg.learning_rate, dtype=mx.float32)
    kl_scale = 0.5 / 1000.0
    beta_eff_mx = mx.array(kl_scale, dtype=mx.float32)
    if hasattr(opt, "set_kl_scale"):
        opt.set_kl_scale(kl_scale)

    for step in range(1, 11):
        pr_tup, _ = mlx_m._prior_tuple_and_means()
        opt.zero_grad(set_to_none=True)
        po = pt(torch.from_numpy(w_np), torch.from_numpy(s_np))
        yt = torch.from_numpy(y_np)
        nll_t = predictive_nll_crps_hybrid(
            po.mean, po.aleatoric_variance, po.epistemic_variance, yt, crps_weight=0.35
        )
        nll_t.backward()
        data_grads = {id(p): p.grad.detach().clone() for p in pt.parameters() if p.grad is not None}
        for layer in pt._all_bayesian_layers():
            layer._step_moments = None
        kl_t = _model_kl_divergence(pt, cfg)
        (kl_scale * kl_t).backward()
        obj_t = nll_t + kl_scale * kl_t
        torch.nn.utils.clip_grad_norm_(pt.parameters(), cfg.gradient_clip, error_if_nonfinite=True)
        opt.step(data_grads=data_grads)

        with mx.stream(mx.gpu):
            (
                p_tup,
                m_tup,
                v_tup,
                curv_tup,
                prec_tup,
                b1p,
                b2p,
                ngvi_b2p,
                b_nll,
                b_kl,
                b_obj,
            ) = step_fn(
                p_tup,
                pr_tup,
                m_tup,
                v_tup,
                curv_tup,
                prec_tup,
                b1p,
                b2p,
                ngvi_b2p,
                lr_mx,
                beta_eff_mx,
                pre_mx.flat_bounded,
                pre_mx.summary_x,
                pre_mx.vov_x,
                tgt_mx,
            )
            mx.eval(
                *p_tup,
                *m_tup,
                *v_tup,
                *curv_tup,
                *prec_tup,
                b1p,
                b2p,
                ngvi_b2p,
                b_nll,
                b_kl,
                b_obj,
            )
        mlx_m.params = dict(zip(param_keys, p_tup, strict=True))

        if step >= 3:
            _apply_eb_update(pt, cfg, 0.5)
            mlx_m.eb_update(0.5, eb_prior_floor=cfg.eb_prior_floor)

        loss_rel = abs(float(b_obj.item()) - float(obj_t.item())) / max(
            1.0, abs(float(obj_t.item()))
        )
        assert loss_rel <= 2e-5, f"muon_ngvi step {step} loss_rel={loss_rel}"

        mx_sd = mlx_m.state_dict()
        for k, v in pt.state_dict().items():
            if k in mx_sd:
                arr_p = v.detach().cpu().numpy()
                arr_m = mx_sd[k]
                rel = _max_rel(arr_m, arr_p)
                assert rel <= 2e-5, f"muon_ngvi step {step} param {k} rel={rel}"


def test_train_mlx_muon_ngvi_wsp2_and_async_eval_parity() -> None:
    rng = np.random.default_rng(707)
    cfg = MlxModelConfig(
        window_size=12,
        num_features=6,
        num_static_features=8,
        hidden_sizes=(16, 8),
        use_summary_skip=True,
    )
    tr_w = rng.normal(0.0, 1.0, size=(160, 12, 6)).astype(np.float32)
    tr_s = rng.normal(0.0, 1.0, size=(160, 8)).astype(np.float32)
    tr_y = (0.3 * tr_w[:, -1, 0] + rng.normal(0.0, 0.25, size=(160,))).astype(np.float32)
    va_w = rng.normal(0.0, 1.0, size=(32, 12, 6)).astype(np.float32)
    va_s = rng.normal(0.0, 1.0, size=(32, 8)).astype(np.float32)
    va_y = (0.3 * va_w[:, -1, 0] + rng.normal(0.0, 0.25, size=(32,))).astype(np.float32)

    # Sync vs async_eval parity for muon_ngvi + hybrid_predictive_crps + free_bits + eb_prior_floor
    common = dict(
        train_win=tr_w,
        train_static=tr_s,
        train_target=tr_y,
        val_win=va_w,
        val_static=va_s,
        val_target=va_y,
        test_win=va_w,
        test_static=va_s,
        test_target=va_y,
        config=cfg,
        horizon=4,
        batch_size=32,
        epochs=4,
        min_epochs=2,
        patience=4,
        loss_mode="hybrid_predictive_crps",
        hybrid_crps_weight=0.5,
        free_bits_per_neuron=20.0,
        eb_prior_floor=0.05,
        eb_burnin_epochs=2,
        optimizer="muon_ngvi",
        muon_lr_scale=1.5,
        seed=13,
        device="auto",
    )
    res_sync = train_mlx(**common, eval_every_batches=2, async_eval=False)
    res_async = train_mlx(**common, eval_every_batches=4, async_eval=True)
    assert res_sync.best_epoch == res_async.best_epoch
    assert abs(res_sync.best_val_score - res_async.best_val_score) <= 2e-5
    for arr_a, arr_b in zip(res_sync.test_predictions, res_async.test_predictions, strict=True):
        assert _max_rel(arr_a, arr_b) <= 2e-5

    # WSP-2 warm-start via initial_state_dict without random overwrite
    run_cfg = RunConfig(
        window_size=12,
        horizon=4,
        rv_horizons=tuple(range(1, 9)),
        hidden_sizes=(16, 8),
        use_summary_skip=True,
    )
    pt_wsp2 = compile_analytical_weights(
        torch.from_numpy(tr_w),
        torch.from_numpy(tr_y),
        torch.from_numpy(tr_s),
        config=run_cfg,
        hidden_sizes=(16, 8),
        method="wsp2",
    )
    wsp2_sd = {k: v.detach().cpu().numpy() for k, v in pt_wsp2.state_dict().items()}
    res_wsp2 = train_mlx(
        train_win=tr_w,
        train_static=tr_s,
        train_target=tr_y,
        val_win=va_w,
        val_static=va_s,
        val_target=va_y,
        test_win=va_w,
        test_static=va_s,
        test_target=va_y,
        config=cfg,
        horizon=4,
        batch_size=32,
        epochs=1,
        min_epochs=1,
        patience=5,
        learning_rate=1e-7,
        kl_weight=0.0,
        eb_enabled=False,
        loss_mode="hybrid_predictive_crps",
        optimizer="muon_ngvi",
        initial_state_dict=wsp2_sd,
        device="auto",
    )
    res_sd = res_wsp2.model.state_dict()
    assert _max_rel(res_sd["summary_mean"], wsp2_sd["summary_mean"]) <= 1e-6
    assert _max_rel(res_sd["summary_whiten"], wsp2_sd["summary_whiten"]) <= 1e-6
    assert _max_rel(res_sd["bnn_layers.0.weight_mu"], wsp2_sd["bnn_layers.0.weight_mu"]) <= 1e-3

    # Verify NGVI precision floor guard sigma >= max(std_floor, 0.05 * prior_std) under extreme target
    res_guard = train_mlx(
        train_win=tr_w,
        train_static=tr_s,
        train_target=np.full_like(tr_y, 200.0),
        val_win=va_w,
        val_static=va_s,
        val_target=va_y,
        test_win=va_w,
        test_static=va_s,
        test_target=va_y,
        config=cfg,
        horizon=4,
        batch_size=32,
        epochs=6,
        min_epochs=6,
        patience=6,
        learning_rate=1e-2,
        kl_weight=0.5,
        eb_enabled=True,
        eb_burnin_epochs=1,
        eb_prior_floor=0.05,
        free_bits_per_neuron=20.0,
        loss_mode="hybrid_predictive_crps",
        optimizer="muon_ngvi",
        device="auto",
    )
    guard_sd = res_guard.model.state_dict()
    for prefix in res_guard.model._layer_keys:
        p_std = float(res_guard.model._layer_meta[prefix]["prior_std"])
        if not res_guard.model._layer_meta[prefix].get("has_prior_std_map", False):
            assert p_std >= 0.05 - 1e-7
        w_rho = np.array(res_guard.model.params[f"{prefix}_w_rho"])
        w_std = cfg.std_floor + np.logaddexp(w_rho, 0.0)
        assert float(np.min(w_std)) >= max(cfg.std_floor, 0.05 * p_std) - 1e-6
        b_rho = np.array(res_guard.model.params[f"{prefix}_b_rho"])
        b_std = cfg.std_floor + np.logaddexp(b_rho, 0.0)
        b_prior_std = float(res_guard.model._layer_meta[prefix]["bias_prior_std"])
        assert float(np.min(b_std)) >= max(cfg.std_floor, 0.05 * b_prior_std) - 1e-6
    assert np.all(np.isfinite(guard_sd["bnn_layers.0.weight_mu"]))


@pytest.mark.parametrize("s_dim", [0, 4])
def test_mlx_predict_rejects_invalid_variances_matching_pytorch(s_dim: int) -> None:
    pt, mlx_m, rng = _make_paired_models(s_dim, seed=811 + s_dim)
    batch = 4
    w_np = rng.normal(0.0, 1.0, size=(batch, 61, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(batch, s_dim)).astype(np.float32) if s_dim > 0 else None

    bad_w_neg = np.zeros_like(w_np)
    bad_w_neg[0, 0, 0] = -1e-3
    bad_w_nan = np.zeros_like(w_np)
    bad_w_nan[0, 0, 0] = np.nan
    bad_w_inf = np.zeros_like(w_np)
    bad_w_inf[0, 0, 0] = np.inf
    bad_w_shape = np.zeros((batch, 61, 5), dtype=np.float32)

    for bad_wv in (bad_w_neg, bad_w_nan, bad_w_inf, bad_w_shape):
        with pytest.raises(ValueError):
            pt(
                torch.from_numpy(w_np),
                torch.from_numpy(s_np) if s_np is not None else None,
                input_variance=torch.from_numpy(bad_wv),
            )
        with pytest.raises(ValueError):
            mlx_m.predict(w_np, s_np, window_variance=bad_wv)
        with pytest.raises(ValueError):
            mlx_m.predict(w_np, s_np, window_variance=mx.array(bad_wv, dtype=mx.float32))

    if s_dim == 0:
        # Empty (B, 0) static_variance is allowed; non-empty static_variance is rejected.
        empty_sv = np.zeros((batch, 0), dtype=np.float32)
        out_ok = mlx_m.predict(w_np, empty_sv, static_variance=empty_sv)
        assert out_ok.mean.shape == (batch,)
        for bad_sv in (
            np.zeros((batch, 2), dtype=np.float32),
            np.zeros((batch, 1), dtype=np.float32),
        ):
            with pytest.raises(ValueError):
                pt(torch.from_numpy(w_np), static_variance=torch.from_numpy(bad_sv))
            with pytest.raises(ValueError):
                mlx_m.predict(w_np, static_variance=bad_sv)
            with pytest.raises(ValueError):
                mlx_m.predict(w_np, static_variance=mx.array(bad_sv, dtype=mx.float32))
    else:
        assert s_np is not None
        bad_s_neg = np.zeros_like(s_np)
        bad_s_neg[0, 0] = -0.5
        bad_s_nan = np.zeros_like(s_np)
        bad_s_nan[0, 0] = np.nan
        bad_s_shape = np.zeros((batch, s_dim + 1), dtype=np.float32)
        for bad_sv in (bad_s_neg, bad_s_nan, bad_s_shape):
            with pytest.raises(ValueError):
                pt(
                    torch.from_numpy(w_np),
                    torch.from_numpy(s_np),
                    static_variance=torch.from_numpy(bad_sv),
                )
            with pytest.raises(ValueError):
                mlx_m.predict(w_np, s_np, static_variance=bad_sv)
            with pytest.raises(ValueError):
                mlx_m.predict(w_np, s_np, static_variance=mx.array(bad_sv, dtype=mx.float32))


def test_mlx_training_history_clamp_stats_are_none_and_exog_width_override() -> None:
    import json

    from bayesian_neural.engine import build_model, train_model
    from bayesian_neural.market import MarketSeries, prepare_data

    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=32,
        seed=5,
    )
    assert build_model(cfg, num_static_features=5).num_static_features == 5
    assert MlxModelConfig.from_run_config(cfg, num_static_features=5).num_static_features == 5

    rng = np.random.default_rng(29)
    n_bars = 280
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=n_bars)))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    market = MarketSeries(
        np.arange(n_bars, dtype=np.int64) * 60_000_000_000,
        open_,
        np.maximum(open_, close) * 1.001,
        np.minimum(open_, close) * 0.999,
        close,
        rng.uniform(5.0, 50.0, size=n_bars),
    )
    data = prepare_data(market, cfg)
    res = train_model(cfg, data, close=market.close, backend="mlx")
    assert len(res.history) >= 1
    for row in res.history:
        assert row["log_variance_clamp_fraction"] is None
        assert row["variance_floor_clamp_fraction"] is None
    serialized = json.dumps(list(res.history), allow_nan=False)
    assert '"log_variance_clamp_fraction": null' in serialized

    from bayesian_neural.market import ExogenousSeries

    exog = ExogenousSeries(
        timestamp_ns=market.timestamp_ns[::4],
        values=rng.normal(0.0, 1.0, size=(len(market.timestamp_ns[::4]), 3)).astype(np.float32),
        feature_names=("funding", "basis", "oi_delta"),
    )
    exog_data = prepare_data(market, cfg, exogenous=exog)
    exog_cfg = override_config(
        cfg,
        init_method="wsp2",
        optimizer="muon_ngvi",
        loss_mode="hybrid_predictive_crps",
    )
    exog_res = train_model(exog_cfg, exog_data, close=market.close, backend="mlx")
    assert exog_res.model.num_static_features == 5
    assert math.isfinite(float(exog_res.test.metrics["predictive_nll_normalized"]))


def test_mlx_vov_rv_curve_invariance_and_config() -> None:
    from bayesian_neural.core import ModelConfig

    cfg_mix = RunConfig(
        window_size=6,
        horizon=4,
        rv_horizons=(4, 12, 24),
        gk_horizons=(4,),
        bv_horizons=(4,),
        harq_horizons=(4,),
    )
    mcfg = MlxModelConfig.from_run_config(cfg_mix)
    assert mcfg.num_static_features == 9
    assert mcfg.num_rv_static_features == 3
    assert mcfg.resolved_rv_static_features == 3
    assert mcfg.vov_dim == 15

    mcfg_ext = MlxModelConfig.from_run_config(cfg_mix, num_static_features=12)
    assert mcfg_ext.num_static_features == 12
    assert mcfg_ext.num_rv_static_features == 3

    pt_mcfg_zero = ModelConfig(
        window_size=6,
        dynamic_features=6,
        static_features=4,
        hidden_sizes=(8, 4),
        use_summary_skip=True,
        stein_alpha=0.1,
        input_leak=0.05,
        prior_std=0.1,
        rho_init=-4.0,
        std_floor=1e-4,
        variance_floor=1e-6,
        num_rv_static_features=0,
    )
    mlx_zero = MlxModelConfig.from_run_config(pt_mcfg_zero)
    assert mlx_zero.num_static_features == 4
    assert mlx_zero.num_rv_static_features == 0
    assert mlx_zero.resolved_rv_static_features == 0
    assert mlx_zero.vov_dim == 12

    with pytest.raises(ValueError, match="num_rv_static_features"):
        MlxModelConfig(num_static_features=4, num_rv_static_features=-1)
    with pytest.raises(ValueError, match="num_rv_static_features"):
        MlxModelConfig(num_static_features=4, num_rv_static_features=5)

    # Invariance: with S=10, R=3, changing static[:, 3:] leaves the 3 RV VoV outputs unchanged
    # on both CPU and Metal GPU paths.
    rng = np.random.default_rng(77)
    mlx_cfg = MlxModelConfig(
        window_size=8,
        num_features=6,
        num_static_features=10,
        num_rv_static_features=3,
        hidden_sizes=(16, 8),
    )
    mlx_m = MlxBNN(mlx_cfg, seed=0)
    win = rng.normal(0.0, 1.0, size=(12, 8, 6)).astype(np.float32)
    stat_a = rng.normal(0.0, 1.0, size=(12, 10)).astype(np.float32)
    stat_b = stat_a.copy()
    stat_b[:, 3:] = rng.normal(0.0, 4.0, size=(12, 7)).astype(np.float32)

    devices = ("cpu", "gpu") if mx.metal.is_available() else ("cpu",)
    for dev in devices:
        pre_a = mlx_m.precompute_inputs(win, stat_a, device=dev)
        pre_b = mlx_m.precompute_inputs(win, stat_b, device=dev)
        assert pre_a.vov_x is not None and pre_b.vov_x is not None
        assert tuple(pre_a.vov_x.shape) == (12, 15)
        np.testing.assert_allclose(
            np.array(pre_a.vov_x)[:, -3:],
            np.array(pre_b.vov_x)[:, -3:],
            rtol=1e-6,
            atol=1e-6,
        )


@pytest.mark.parametrize("rv_count,s_dim", [(0, 4), (1, 4), (3, 10), (7, 41)])
def test_vov_rv_curve_cross_backend_parity(rv_count: int, s_dim: int) -> None:
    from bayesian_neural.core.native_backend import NativePfpEngine, is_native_available

    seed = 200 + rv_count * 10 + s_dim
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    win_size = 12
    pt = BayesianReturnModel(
        window_size=win_size,
        num_features=6,
        num_static_features=s_dim,
        num_rv_static_features=rv_count,
        hidden_sizes=(32, 16),
        use_summary_skip=True,
        prior_std=0.1,
        rho_init=-4.0,
        std_floor=1e-4,
        variance_floor=1e-6,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    m_cfg = MlxModelConfig(
        window_size=win_size,
        num_features=6,
        num_static_features=s_dim,
        num_rv_static_features=rv_count,
        hidden_sizes=(32, 16),
        use_summary_skip=True,
        prior_std=0.1,
        rho_init=-4.0,
        std_floor=1e-4,
        variance_floor=1e-6,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    mlx_m = MlxBNN(m_cfg, seed=0)

    with torch.no_grad():
        assert pt.summary_skip is not None and pt.vov_head is not None
        pt.summary_skip.weight_mu.normal_(0.0, 0.15)
        pt.summary_skip.bias_mu.normal_(0.0, 0.15)
        pt.vov_head.weight_mu.normal_(0.0, 0.15)
        pt.vov_head.bias_mu.normal_(0.0, 0.15)
        fit_w = torch.from_numpy(rng.normal(0.0, 1.0, size=(128, win_size, 6)).astype(np.float32))
        fit_s = torch.from_numpy(rng.normal(0.0, 1.0, size=(128, s_dim)).astype(np.float32))
        pt.fit_summary_whitening(fit_w, fit_s)

    mlx_m.load_state_dict(pt.state_dict())
    pt.eval()

    expected_vov_dim = 2 * 6 + (3 if rv_count > 0 else 0)
    assert pt.vov_head.in_features == expected_vov_dim
    assert m_cfg.vov_dim == expected_vov_dim

    w_np = rng.normal(0.0, 1.5, size=(16, win_size, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.5, size=(16, s_dim)).astype(np.float32)
    with torch.no_grad():
        w_t = torch.from_numpy(w_np)
        s_t = torch.from_numpy(s_np)
        pt_out = pt(w_t, s_t)
        pt_pre = pt.precompute_inputs(w_t, s_t)
    assert pt_pre.vov_x is not None
    pt_vov = pt_pre.vov_x.numpy()
    assert pt_vov.shape == (16, expected_vov_dim)

    devices = ("cpu", "gpu") if mx.metal.is_available() else ("cpu",)
    for dev in devices:
        for compiled in (True, False):
            out = mlx_m.predict(w_np, s_np, device=dev, compiled=compiled)
            for field in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
                assert (
                    _max_rel(np.array(getattr(out, field)), getattr(pt_out, field).numpy()) < 1e-5
                )

        pre_mx = mlx_m.precompute_inputs(w_np, s_np, device=dev)
        assert pre_mx.vov_x is not None
        assert _max_rel(np.array(pre_mx.vov_x), pt_vov) < 1e-5
        pre_out = mlx_m.predict_precomputed(pre_mx, device=dev)
        for field in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
            assert (
                _max_rel(np.array(getattr(pre_out, field)), getattr(pt_out, field).numpy()) < 1e-5
            )

    if is_native_available():
        eng = NativePfpEngine.from_pytorch_model(pt, initial_batch_cap=16)
        try:
            assert eng.vov_dim == expected_vov_dim
            assert eng.num_rv_static == rv_count
            nat_out = eng.predict_numpy(w_np, s_np)
            for field in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
                assert _max_rel(getattr(nat_out, field), getattr(pt_out, field).numpy()) < 1e-5

            fb, sx, vx = eng.precompute_inputs(w_np, s_np)
            assert vx is not None
            assert _max_rel(vx, pt_vov) < 1e-5
            nat_pre = eng.predict_precomputed(fb, sx, vx)
            for field in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
                assert _max_rel(getattr(nat_pre, field), getattr(pt_out, field).numpy()) < 1e-5
        finally:
            eng.close()
