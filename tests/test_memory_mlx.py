"""Memory optimization and numerical parity tests for the Apple Silicon MLX backend."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from bayesian_neural.core import (
    BayesianReturnModel,
    RunConfig,
    predictive_nll_crps_hybrid,
)
from bayesian_neural.core.mlx.train import (
    _SHUFFLE_EPOCH_STRIDE,
    _fit_summary_whitening_streaming,
    _score_selection_mx,
)
from bayesian_neural.core.mlx_backend import (
    MlxBNN,
    MlxModelConfig,
    MlxPrecomputedInputs,
    train_mlx,
)
from bayesian_neural.engine.training import (
    _apply_eb_update,
    _model_kl_divergence,
    _optimizer,
    _score_selection_on_device,
    kl_weight_for_epoch,
    lr_for_epoch,
)

mx = pytest.importorskip("mlx.core")


def _max_rel(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected) / np.maximum(1.0, np.abs(expected))))


def _make_paired_models(
    s_dim: int,
    *,
    window_size: int = 16,
    hidden_sizes: tuple[int, ...] = (32, 16),
    use_summary_skip: bool = True,
    seed: int = 42,
) -> tuple[BayesianReturnModel, MlxBNN, np.random.Generator]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pt = BayesianReturnModel(
        window_size=window_size,
        num_features=6,
        num_static_features=s_dim,
        hidden_sizes=hidden_sizes,
        use_summary_skip=use_summary_skip,
        prior_std=0.1,
        rho_init=-2.5,
        std_floor=1e-4,
        variance_floor=1e-6,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    if use_summary_skip:
        with torch.no_grad():
            pt.summary_skip.weight_mu.normal_(0.0, 0.2)
            pt.summary_skip.bias_mu.normal_(0.0, 0.2)
            pt.vov_head.weight_mu.normal_(0.0, 0.2)
            pt.vov_head.bias_mu.normal_(0.0, 0.2)
            fit_w = torch.from_numpy(
                rng.normal(0.0, 1.0, size=(128, window_size, 6)).astype(np.float32)
            )
            fit_s = (
                torch.from_numpy(rng.normal(0.0, 1.0, size=(128, s_dim)).astype(np.float32))
                if s_dim > 0
                else None
            )
            pt.fit_summary_whitening(fit_w, fit_s)

    cfg = MlxModelConfig(
        window_size=window_size,
        num_features=6,
        num_static_features=s_dim,
        hidden_sizes=hidden_sizes,
        use_summary_skip=use_summary_skip,
        prior_std=0.1,
        rho_init=-2.5,
        std_floor=1e-4,
        variance_floor=1e-6,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    mlx_m = MlxBNN(cfg, seed=0)
    mlx_m.load_state_dict(pt.state_dict())
    return pt, mlx_m, rng


@pytest.mark.parametrize("use_summary_skip", [True, False])
@pytest.mark.parametrize("s_dim", [0, 14])
def test_precompute_onthefly_squares_forward_and_10step_muon_ngvi_parity(
    use_summary_skip: bool, s_dim: int
) -> None:
    pt, mlx_m, rng = _make_paired_models(
        s_dim,
        window_size=16,
        hidden_sizes=(32, 16),
        use_summary_skip=use_summary_skip,
        seed=10 + s_dim,
    )

    w_np = rng.normal(0.0, 1.0, size=(64, 16, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(64, s_dim)).astype(np.float32) if s_dim > 0 else None
    y_np = (0.3 * w_np[:, -1, 0] + rng.normal(0.0, 0.25, size=(64,))).astype(np.float32)

    pre = mlx_m.precompute_inputs(w_np, s_np, device="gpu")
    if use_summary_skip:
        assert pre.summary_x is not None and pre.vov_x is not None
    else:
        assert pre.summary_x is None and pre.vov_x is None

    # Guard None safely in slice_batch and gather
    sliced = pre.slice_batch(8, 24)
    gathered = pre.gather(mx.array([3, 1, 4, 1], dtype=mx.int32))
    assert isinstance(sliced, MlxPrecomputedInputs)
    assert isinstance(gathered, MlxPrecomputedInputs)
    assert sliced.flat_bounded.shape[0] == 16
    assert gathered.flat_bounded.shape[0] == 4

    # Forward / split / selection parity against PyTorch
    with torch.no_grad():
        pt_out = pt(
            torch.from_numpy(w_np),
            torch.from_numpy(s_np) if s_np is not None else None,
        )
    out_pre = mlx_m.predict_precomputed(pre, device="gpu")
    assert _max_rel(np.array(out_pre.mean), pt_out.mean.numpy()) <= 1e-5
    assert _max_rel(np.array(out_pre.aleatoric_variance), pt_out.aleatoric_variance.numpy()) <= 1e-5
    assert _max_rel(np.array(out_pre.epistemic_variance), pt_out.epistemic_variance.numpy()) <= 1e-5

    sp = mlx_m.predict_split(pre, batch_size=16, device="gpu")
    assert _max_rel(sp[0], pt_out.mean.numpy()) <= 1e-5
    assert _max_rel(sp[1], pt_out.aleatoric_variance.numpy()) <= 1e-5
    assert _max_rel(sp[2], pt_out.epistemic_variance.numpy()) <= 1e-5
    assert _max_rel(sp[3], pt_out.total_variance.numpy()) <= 1e-5

    dev_tgt = mx.array(y_np, dtype=mx.float32)
    mx.eval(dev_tgt)
    sel_nll, sel_score = _score_selection_mx(
        mlx_m,
        pre,
        dev_tgt,
        16,
        loss_mode="hybrid_predictive_crps",
        device="gpu",
    )
    assert np.isfinite(sel_nll) and np.isfinite(sel_score)

    # 10-step MuonNGVI parity against PyTorch reference
    run_cfg = RunConfig(
        window_size=16,
        horizon=4,
        input_features=6,
        rv_horizons=tuple(range(1, s_dim + 1)),
        hidden_sizes=(32, 16),
        use_summary_skip=use_summary_skip,
        rho_init=-2.5,
        learning_rate=1e-3,
        gradient_clip=10.0,
        kl_weight=0.5,
        batch_size=64,
        loss_mode="hybrid_predictive_crps",
        hybrid_crps_weight=0.35,
        free_bits_per_neuron=20.0,
        optimizer="muon_ngvi",
        muon_lr_scale=1.5,
        skip_mu_lr_scale=2.5,
    )
    opt = _optimizer(pt, run_cfg)
    kl_scale = 0.5 / 100.0
    if hasattr(opt, "set_kl_scale"):
        opt.set_kl_scale(kl_scale)

    param_keys = mlx_m._param_key_order()
    p_no = tuple(mlx_m.params[k] for k in param_keys)
    zero = mx.array(0.0, dtype=mx.float32)
    ml, vl, cl, pl = [], [], [], []
    for idx, k in enumerate(param_keys):
        is_rho = k.endswith("_rho")
        is_muon = (
            k.startswith("bnn_")
            and not k.startswith(f"bnn_{mlx_m.num_bnn_layers - 1}_")
            and k.endswith("_w_mu")
        )
        if is_rho:
            ml.append(zero)
            vl.append(zero)
            cl.append(zero)
            pl.append(zero)
        else:
            ml.append(mx.zeros_like(p_no[idx]))
            vl.append(zero if is_muon else mx.zeros_like(p_no[idx]))
            cl.append(mx.zeros_like(p_no[idx]))
            init_std = mlx_m.config.std_floor + mx.logaddexp(p_no[idx + 1], 0.0)
            pl.append(1.0 / (init_std * init_std))
    m_no, v_no, c_no, pr_no = tuple(ml), tuple(vl), tuple(cl), tuple(pl)
    b1_no = mx.array(1.0, dtype=mx.float32)
    b2_no = mx.array(1.0, dtype=mx.float32)
    nb2_no = mx.array(1.0, dtype=mx.float32)

    step_no = mlx_m._get_compiled_tuple_ngvi_train_step(
        loss_mode="hybrid_predictive_crps",
        gradient_clip=10.0,
        compute_kl=True,
        has_prior_means=False,
        device_key="gpu",
        hybrid_crps_weight=0.35,
        free_bits_per_neuron=20.0,
        optimizer="muon_ngvi",
        muon_lr_scale=1.5,
        skip_mu_lr_scale=2.5,
        curvature_batch_scale=64.0,
    )
    lr_mx = mx.array(1e-3, dtype=mx.float32)
    beta_eff = mx.array(kl_scale, dtype=mx.float32)
    w_t = torch.from_numpy(w_np)
    s_t = torch.from_numpy(s_np) if s_np is not None else None
    y_t = torch.from_numpy(y_np)

    for step in range(1, 11):
        opt.zero_grad(set_to_none=True)
        po = pt(w_t, s_t)
        nll_t = predictive_nll_crps_hybrid(
            po.mean, po.aleatoric_variance, po.epistemic_variance, y_t, crps_weight=0.35
        )
        nll_t.backward()
        data_grads = {id(p): p.grad.detach().clone() for p in pt.parameters() if p.grad is not None}
        for layer in pt._all_bayesian_layers():
            layer._step_moments = None
        kl_t = _model_kl_divergence(pt, run_cfg)
        (kl_scale * kl_t).backward()
        obj_t = nll_t + kl_scale * kl_t
        torch.nn.utils.clip_grad_norm_(pt.parameters(), 10.0, error_if_nonfinite=True)
        opt.step(data_grads=data_grads)

        priors_no, _ = mlx_m._prior_tuple_and_means()
        with mx.stream(mx.gpu):
            p_no, m_no, v_no, c_no, pr_no, b1_no, b2_no, nb2_no, _, _, obj_no = step_no(
                p_no,
                priors_no,
                m_no,
                v_no,
                c_no,
                pr_no,
                b1_no,
                b2_no,
                nb2_no,
                lr_mx,
                beta_eff,
                pre.flat_bounded,
                pre.summary_x,
                pre.vov_x,
                dev_tgt,
            )
        mx.eval(*p_no, *m_no, *v_no, *c_no, *pr_no, b1_no, b2_no, nb2_no, obj_no)
        mlx_m.params = dict(zip(param_keys, p_no, strict=True))
        assert (
            abs(float(obj_no.item()) - float(obj_t.item())) / max(1.0, abs(float(obj_t.item())))
            <= 2e-5
        ), f"step {step} obj mismatch"

        mx_sd = mlx_m.state_dict()
        for k, v in pt.state_dict().items():
            if k in mx_sd:
                assert _max_rel(mx_sd[k], v.detach().cpu().numpy()) <= 2e-5, (
                    f"step {step} param {k}"
                )


@pytest.mark.parametrize("n_rows", [400, 1200])
@pytest.mark.parametrize("s_dim", [0, 8])
def test_chunked_fit_summary_whitening_parity(n_rows: int, s_dim: int) -> None:
    rng = np.random.default_rng(123 + n_rows + s_dim)
    cfg = MlxModelConfig(
        window_size=12,
        num_features=6,
        num_static_features=s_dim,
        hidden_sizes=(16, 8),
        use_summary_skip=True,
    )
    w_np = rng.normal(0.5, 2.0, size=(n_rows, 12, 6)).astype(np.float32)
    s_np = rng.normal(-0.3, 1.5, size=(n_rows, s_dim)).astype(np.float32) if s_dim > 0 else None

    m_chunk = MlxBNN(cfg, seed=0)
    m_full = MlxBNN(cfg, seed=0)
    m_chunk.fit_summary_whitening(w_np, s_np, chunk_size=128)
    m_full.fit_summary_whitening(w_np, s_np, chunk_size=100000)

    assert m_chunk.summary_mean is not None and m_full.summary_mean is not None
    assert m_chunk.summary_whiten is not None and m_full.summary_whiten is not None
    assert _max_rel(np.array(m_chunk.summary_mean), np.array(m_full.summary_mean)) <= 1e-5
    assert _max_rel(np.array(m_chunk.summary_whiten), np.array(m_full.summary_whiten)) <= 1e-5

    # Cross-check against PyTorch reference
    pt = BayesianReturnModel(
        window_size=12,
        num_features=6,
        num_static_features=s_dim,
        hidden_sizes=(16, 8),
        use_summary_skip=True,
    )
    pt.fit_summary_whitening(
        torch.from_numpy(w_np), torch.from_numpy(s_np) if s_np is not None else None
    )
    assert _max_rel(np.array(m_chunk.summary_mean), pt.summary_mean.numpy()) <= 1e-5
    assert _max_rel(np.array(m_chunk.summary_whiten), pt.summary_whiten.numpy()) <= 1e-5


@pytest.mark.parametrize("use_summary_skip", [True, False])
@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_chunked_precompute_inputs_parity(use_summary_skip: bool, device: str) -> None:
    rng = np.random.default_rng(456)
    cfg = MlxModelConfig(
        window_size=12,
        num_features=6,
        num_static_features=6,
        hidden_sizes=(16, 8),
        use_summary_skip=use_summary_skip,
    )
    model = MlxBNN(cfg, seed=0)
    w_np = rng.normal(0.0, 2.0, size=(600, 12, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 2.0, size=(600, 6)).astype(np.float32)
    model.fit_summary_whitening(w_np, s_np, chunk_size=128)

    pre_chunk = model.precompute_inputs(w_np, s_np, device=device, chunk_size=128)
    pre_full = model.precompute_inputs(w_np, s_np, device=device, chunk_size=100000)

    assert _max_rel(np.array(pre_chunk.flat_bounded), np.array(pre_full.flat_bounded)) <= 1e-5

    if use_summary_skip:
        assert pre_chunk.summary_x is not None and pre_full.summary_x is not None
        assert pre_chunk.vov_x is not None and pre_full.vov_x is not None
        assert _max_rel(np.array(pre_chunk.summary_x), np.array(pre_full.summary_x)) <= 1e-5
        assert _max_rel(np.array(pre_chunk.vov_x), np.array(pre_full.vov_x)) <= 1e-5
    else:
        assert pre_chunk.summary_x is None and pre_full.summary_x is None
        assert pre_chunk.vov_x is None and pre_full.vov_x is None


def test_train_mlx_parity_vs_pytorch_muon_ngvi_and_reproducibility() -> None:
    rng = np.random.default_rng(808)
    cfg = RunConfig(
        window_size=12,
        horizon=4,
        input_features=6,
        rv_horizons=tuple(range(1, 7)),
        hidden_sizes=(16, 8),
        use_summary_skip=True,
        batch_size=32,
        epochs=4,
        min_epochs=2,
        patience=4,
        learning_rate=1e-3,
        gradient_clip=10.0,
        kl_weight=0.5,
        kl_warmup_epochs=2,
        eb_enabled=True,
        eb_burnin_epochs=2,
        eb_prior_floor=0.05,
        free_bits_per_neuron=20.0,
        loss_mode="hybrid_predictive_crps",
        hybrid_crps_weight=0.35,
        skip_mu_lr_scale=2.5,
        rho_lr_scale=1.75,
        optimizer="muon_ngvi",
        muon_lr_scale=1.5,
        selection_val_tail_fraction=0.5,
        seed=17,
    )

    tr_w = rng.normal(0.0, 1.0, size=(96, 12, 6)).astype(np.float32)
    tr_s = rng.normal(0.0, 1.0, size=(96, 6)).astype(np.float32)
    tr_y = (0.3 * tr_w[:, -1, 0] + rng.normal(0.0, 0.25, size=(96,))).astype(np.float32)
    va_w = rng.normal(0.0, 1.0, size=(32, 12, 6)).astype(np.float32)
    va_s = rng.normal(0.0, 1.0, size=(32, 6)).astype(np.float32)
    va_y = (0.3 * va_w[:, -1, 0] + rng.normal(0.0, 0.25, size=(32,))).astype(np.float32)
    te_w = rng.normal(0.0, 1.0, size=(32, 12, 6)).astype(np.float32)
    te_s = rng.normal(0.0, 1.0, size=(32, 6)).astype(np.float32)
    te_y = (0.3 * te_w[:, -1, 0] + rng.normal(0.0, 0.25, size=(32,))).astype(np.float32)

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
    pt.fit_summary_whitening(torch.from_numpy(tr_w), torch.from_numpy(tr_s))
    init_sd = {k: v.detach().cpu().numpy().copy() for k, v in pt.state_dict().items()}

    # Run PyTorch reference using the exact MLX epoch permutations
    opt = _optimizer(pt, cfg)
    pre_pt = pt.precompute_inputs(torch.from_numpy(tr_w), torch.from_numpy(tr_s))
    tr_y_t = torch.from_numpy(tr_y)
    sel_start = len(va_y) // 2
    sel_w_t = torch.from_numpy(va_w[sel_start:])
    sel_s_t = torch.from_numpy(va_s[sel_start:])
    sel_y_t = torch.from_numpy(va_y[sel_start:])
    pre_sel_pt = pt.precompute_inputs(sel_w_t, sel_s_t)

    eff_examples = max(1.0, float(len(tr_y)))
    best_pt_metric = float("inf")
    best_pt_epoch = 0
    best_pt_sd = {k: v.detach().clone() for k, v in pt.state_dict().items()}

    for epoch in range(1, cfg.epochs + 1):
        ep_lr = lr_for_epoch(cfg, epoch)
        for grp in opt.param_groups:
            grp["lr"] = ep_lr * float(grp.get("lr_scale", 1.0))
        beta = kl_weight_for_epoch(cfg, epoch)
        if hasattr(opt, "set_kl_scale"):
            opt.set_kl_scale(beta / eff_examples)
        perm_np = np.array(
            mx.random.permutation(
                len(tr_y), key=mx.random.key(cfg.seed + _SHUFFLE_EPOCH_STRIDE * epoch)
            )
        )
        perm_t = torch.from_numpy(perm_np.astype(np.int64))
        shuf_pre = pre_pt.permute(perm_t)
        shuf_y = tr_y_t[perm_t]
        pt.train()
        for start in range(0, len(tr_y), cfg.batch_size):
            end = min(len(tr_y), start + cfg.batch_size)
            opt.zero_grad(set_to_none=True)
            out = pt.forward_precomputed(shuf_pre.slice_batch(slice(start, end)))
            nll = predictive_nll_crps_hybrid(
                out.mean,
                out.aleatoric_variance,
                out.epistemic_variance,
                shuf_y[start:end],
                crps_weight=cfg.hybrid_crps_weight,
            )
            kl = _model_kl_divergence(pt, cfg)
            obj = nll + (beta / eff_examples) * kl
            obj.backward()
            torch.nn.utils.clip_grad_norm_(
                pt.parameters(), cfg.gradient_clip, error_if_nonfinite=True
            )
            opt.step()
        if cfg.eb_enabled and epoch >= cfg.eb_burnin_epochs:
            _apply_eb_update(pt, cfg, max(beta, 0.05))
        _, sel_score = _score_selection_on_device(
            pt,
            sel_w_t,
            sel_s_t,
            sel_y_t,
            cfg.batch_size,
            torch.device("cpu"),
            cfg,
            precomputed=pre_sel_pt,
        )
        if epoch >= cfg.min_epochs and sel_score < best_pt_metric:
            best_pt_metric = sel_score
            best_pt_epoch = epoch
            best_pt_sd = {k: v.detach().clone() for k, v in pt.state_dict().items()}

    pt.load_state_dict(best_pt_sd, strict=True)
    pt.eval()
    with torch.no_grad():
        pt_test_out = pt(torch.from_numpy(te_w), torch.from_numpy(te_s))

    mlx_cfg = MlxModelConfig.from_run_config(cfg)
    common: dict[str, Any] = dict(
        train_win=tr_w,
        train_static=tr_s,
        train_target=tr_y,
        val_win=va_w,
        val_static=va_s,
        val_target=va_y,
        test_win=te_w,
        test_static=te_s,
        test_target=te_y,
        config=mlx_cfg,
        horizon=cfg.horizon,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        min_epochs=cfg.min_epochs,
        patience=cfg.patience,
        learning_rate=cfg.learning_rate,
        gradient_clip=cfg.gradient_clip,
        kl_weight=cfg.kl_weight,
        kl_warmup_epochs=cfg.kl_warmup_epochs,
        eb_enabled=cfg.eb_enabled,
        eb_burnin_epochs=cfg.eb_burnin_epochs,
        eb_prior_floor=cfg.eb_prior_floor,
        free_bits_per_neuron=cfg.free_bits_per_neuron,
        loss_mode=cfg.loss_mode,
        hybrid_crps_weight=cfg.hybrid_crps_weight,
        skip_mu_lr_scale=cfg.skip_mu_lr_scale,
        rho_lr_scale=cfg.rho_lr_scale,
        optimizer="muon_ngvi",
        muon_lr_scale=cfg.muon_lr_scale,
        initial_state_dict=init_sd,
        selection_val_tail_fraction=cfg.selection_val_tail_fraction,
        seed=cfg.seed,
        device="gpu",
    )
    res_1 = train_mlx(**common, async_eval=True)
    res_2 = train_mlx(**common, async_eval=True)

    assert res_1.best_epoch == best_pt_epoch
    assert abs(res_1.best_val_score - best_pt_metric) / max(1.0, abs(best_pt_metric)) <= 2e-5
    assert _max_rel(res_1.test_predictions[0], pt_test_out.mean.numpy()) <= 2e-5
    assert _max_rel(res_1.test_predictions[1], pt_test_out.aleatoric_variance.numpy()) <= 2e-5
    assert _max_rel(res_1.test_predictions[2], pt_test_out.epistemic_variance.numpy()) <= 2e-5
    assert _max_rel(res_1.test_predictions[3], pt_test_out.total_variance.numpy()) <= 2e-5

    # Exact reproducibility across 2 independent runs
    assert res_1.best_epoch == res_2.best_epoch
    assert res_1.best_val_score == pytest.approx(res_2.best_val_score, abs=1e-7)
    for arr_a, arr_b in zip(res_1.test_predictions, res_2.test_predictions, strict=True):
        assert np.array_equal(arr_a, arr_b)
    for arr_a, arr_b in zip(
        res_1.validation_predictions, res_2.validation_predictions, strict=True
    ):
        assert np.array_equal(arr_a, arr_b)


def test_train_mlx_multi_chunk_epoch_gather_reproducibility() -> None:
    """Exercise >16384-row chunked epoch gather determinism across sync/async runs."""
    rng = np.random.default_rng(909)
    n_train = 17500
    cfg = MlxModelConfig(
        window_size=4,
        num_features=4,
        num_static_features=2,
        hidden_sizes=(8, 4),
        use_summary_skip=True,
    )
    tr_w = rng.normal(0.0, 1.0, size=(n_train, 4, 4)).astype(np.float32)
    tr_s = rng.normal(0.0, 1.0, size=(n_train, 2)).astype(np.float32)
    tr_y = (0.2 * tr_w[:, -1, 0] + rng.normal(0.0, 0.3, size=(n_train,))).astype(np.float32)
    va_w = rng.normal(0.0, 1.0, size=(256, 4, 4)).astype(np.float32)
    va_s = rng.normal(0.0, 1.0, size=(256, 2)).astype(np.float32)
    va_y = (0.2 * va_w[:, -1, 0] + rng.normal(0.0, 0.3, size=(256,))).astype(np.float32)

    common: dict[str, Any] = dict(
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
        batch_size=256,
        epochs=2,
        min_epochs=1,
        patience=2,
        optimizer="muon_ngvi",
        loss_mode="hybrid_predictive_crps",
        selection_val_tail_fraction=0.5,
        seed=23,
        device="gpu",
    )
    res_sync = train_mlx(**common, eval_every_batches=16, async_eval=False)
    res_async = train_mlx(**common, eval_every_batches=32, async_eval=True)
    assert res_sync.best_epoch == res_async.best_epoch
    assert abs(res_sync.best_val_score - res_async.best_val_score) <= 2e-5
    for arr_a, arr_b in zip(res_sync.test_predictions, res_async.test_predictions, strict=True):
        assert np.array_equal(arr_a, arr_b)


@pytest.mark.parametrize("s_dim", [0, 4])
def test_streaming_fit_summary_whitening_parity_multi_chunk(s_dim: int) -> None:
    rng = np.random.default_rng(101 + s_dim)
    n_rows = 16500
    cfg = MlxModelConfig(
        window_size=6,
        num_features=4,
        num_static_features=s_dim,
        hidden_sizes=(8, 4),
        use_summary_skip=True,
    )
    w_raw = rng.normal(2.5, 3.0, size=(n_rows, 6, 4)).astype(np.float32)
    s_raw = rng.normal(-1.5, 2.0, size=(n_rows, s_dim)).astype(np.float32) if s_dim > 0 else None

    w_center = rng.normal(0.0, 1.0, size=(1, 1, 4)).astype(np.float32)
    w_inv_scale = rng.uniform(0.2, 1.5, size=(1, 1, 4)).astype(np.float32)
    s_center = rng.normal(0.0, 1.0, size=(1, s_dim)).astype(np.float32)
    s_inv_scale = rng.uniform(0.2, 1.5, size=(1, s_dim)).astype(np.float32)

    chunk_sizes_in: list[int] = []
    chunk_sizes_st: list[int] = []

    def norm_in(arr: np.ndarray) -> np.ndarray:
        chunk_sizes_in.append(int(arr.shape[0]))
        return ((arr - w_center) * w_inv_scale).astype(np.float32)

    def norm_st(arr: np.ndarray) -> np.ndarray:
        chunk_sizes_st.append(int(arr.shape[0]))
        return ((arr - s_center) * s_inv_scale).astype(np.float32)

    m_stream = MlxBNN(cfg, seed=0)
    _fit_summary_whitening_streaming(
        m_stream,
        w_raw,
        s_raw,
        normalize_inputs=norm_in,
        normalize_static=norm_st if s_dim > 0 else None,
    )
    assert max(chunk_sizes_in) <= 16384
    assert len(chunk_sizes_in) == 2
    if s_dim > 0:
        assert max(chunk_sizes_st) <= 16384
        assert len(chunk_sizes_st) == 2

    m_eager = MlxBNN(cfg, seed=0)
    w_norm = ((w_raw - w_center) * w_inv_scale).astype(np.float32)
    s_norm = ((s_raw - s_center) * s_inv_scale).astype(np.float32) if s_raw is not None else None
    m_eager.fit_summary_whitening(w_norm, s_norm)

    assert m_stream.summary_mean is not None and m_eager.summary_mean is not None
    assert m_stream.summary_whiten is not None and m_eager.summary_whiten is not None
    assert (
        float(np.max(np.abs(np.array(m_stream.summary_mean) - np.array(m_eager.summary_mean))))
        <= 1e-5
    )
    assert (
        float(np.max(np.abs(np.array(m_stream.summary_whiten) - np.array(m_eager.summary_whiten))))
        <= 1e-5
    )


@pytest.mark.parametrize("s_dim", [0, 2])
def test_train_mlx_streaming_normalization_parity(s_dim: int) -> None:
    rng = np.random.default_rng(202 + s_dim)
    n_train = 16500
    cfg = MlxModelConfig(
        window_size=4,
        num_features=4,
        num_static_features=s_dim,
        hidden_sizes=(8, 4),
        use_summary_skip=True,
    )
    tr_w = rng.normal(1.2, 2.0, size=(n_train, 4, 4)).astype(np.float32)
    tr_s = rng.normal(-0.8, 1.5, size=(n_train, s_dim)).astype(np.float32)
    tr_y = (0.25 * tr_w[:, -1, 0] + rng.normal(0.0, 0.3, size=(n_train,))).astype(np.float32)
    va_w = rng.normal(1.2, 2.0, size=(256, 4, 4)).astype(np.float32)
    va_s = rng.normal(-0.8, 1.5, size=(256, s_dim)).astype(np.float32)
    va_y = (0.25 * va_w[:, -1, 0] + rng.normal(0.0, 0.3, size=(256,))).astype(np.float32)
    te_w = rng.normal(1.2, 2.0, size=(128, 4, 4)).astype(np.float32)
    te_s = rng.normal(-0.8, 1.5, size=(128, s_dim)).astype(np.float32)
    te_y = (0.25 * te_w[:, -1, 0] + rng.normal(0.0, 0.3, size=(128,))).astype(np.float32)

    w_center = rng.normal(0.0, 1.0, size=(1, 1, 4)).astype(np.float32)
    w_inv_scale = rng.uniform(0.3, 1.4, size=(1, 1, 4)).astype(np.float32)
    s_center = rng.normal(0.0, 1.0, size=(1, s_dim)).astype(np.float32)
    s_inv_scale = rng.uniform(0.3, 1.4, size=(1, s_dim)).astype(np.float32)

    call_sizes: list[int] = []

    def norm_in(arr: np.ndarray) -> np.ndarray:
        call_sizes.append(int(arr.shape[0]))
        return ((arr - w_center) * w_inv_scale).astype(np.float32)

    def norm_st(arr: np.ndarray) -> np.ndarray:
        return ((arr - s_center) * s_inv_scale).astype(np.float32)

    common: dict[str, Any] = dict(
        config=cfg,
        horizon=4,
        batch_size=256,
        epochs=3,
        min_epochs=1,
        patience=3,
        optimizer="muon_ngvi",
        loss_mode="hybrid_predictive_crps",
        selection_val_tail_fraction=0.5,
        seed=31,
        device="gpu",
    )
    res_eager = train_mlx(
        train_win=((tr_w - w_center) * w_inv_scale).astype(np.float32),
        train_static=((tr_s - s_center) * s_inv_scale).astype(np.float32) if s_dim > 0 else None,
        train_target=tr_y,
        val_win=((va_w - w_center) * w_inv_scale).astype(np.float32),
        val_static=((va_s - s_center) * s_inv_scale).astype(np.float32) if s_dim > 0 else None,
        val_target=va_y,
        test_win=((te_w - w_center) * w_inv_scale).astype(np.float32),
        test_static=((te_s - s_center) * s_inv_scale).astype(np.float32) if s_dim > 0 else None,
        test_target=te_y,
        **common,
    )
    res_stream = train_mlx(
        train_win=tr_w,
        train_static=tr_s,
        train_target=tr_y,
        val_win=va_w,
        val_static=va_s,
        val_target=va_y,
        test_win=te_w,
        test_static=te_s,
        test_target=te_y,
        normalize_inputs=norm_in,
        normalize_static=norm_st,
        **common,
    )

    assert max(call_sizes) <= 16384
    assert res_stream.best_epoch == res_eager.best_epoch
    assert abs(res_stream.best_val_score - res_eager.best_val_score) <= 1e-5
    for row_s, row_e in zip(res_stream.history, res_eager.history, strict=True):
        for key in ("train_nll", "objective", "kl", "validation_nll", "selection_metric"):
            assert abs(row_s[key] - row_e[key]) <= 1e-5
    sd_stream = res_stream.model.state_dict()
    sd_eager = res_eager.model.state_dict()
    for key in sd_eager:
        assert float(np.max(np.abs(sd_stream[key] - sd_eager[key]))) <= 1e-5
    for arr_s, arr_e in zip(
        res_stream.validation_predictions, res_eager.validation_predictions, strict=True
    ):
        assert float(np.max(np.abs(arr_s - arr_e))) <= 1e-5
    for arr_s, arr_e in zip(res_stream.test_predictions, res_eager.test_predictions, strict=True):
        assert float(np.max(np.abs(arr_s - arr_e))) <= 1e-5
