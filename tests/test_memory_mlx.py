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
    predictive_qlike_penalty,
)
from bayesian_neural.core.mlx_backend import (
    _SHUFFLE_EPOCH_STRIDE,
    MlxBNN,
    MlxModelConfig,
    MlxPrecomputedInputs,
    _score_selection_mx,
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
def test_precompute_no_squares_forward_and_10step_muon_ngvi_parity(
    use_summary_skip: bool, s_dim: int
) -> None:
    pt, mlx_sq, rng = _make_paired_models(
        s_dim,
        window_size=16,
        hidden_sizes=(32, 16),
        use_summary_skip=use_summary_skip,
        seed=10 + s_dim,
    )
    mlx_nosq = MlxBNN(mlx_sq.config, seed=0)
    mlx_nosq.load_state_dict(pt.state_dict())

    w_np = rng.normal(0.0, 1.0, size=(64, 16, 6)).astype(np.float32)
    s_np = rng.normal(0.0, 1.0, size=(64, s_dim)).astype(np.float32) if s_dim > 0 else None
    y_np = (0.3 * w_np[:, -1, 0] + rng.normal(0.0, 0.25, size=(64,))).astype(np.float32)

    pre_sq = mlx_sq.precompute_inputs(w_np, s_np, device="gpu", include_squares=True)
    pre_nosq = mlx_nosq.precompute_inputs(w_np, s_np, device="gpu", include_squares=False)

    assert pre_sq.flat_bounded_sq is not None
    assert pre_nosq.flat_bounded_sq is None
    assert pre_nosq.summary_x_sq is None
    assert pre_nosq.vov_x_sq is None
    if use_summary_skip:
        assert pre_sq.summary_x_sq is not None and pre_sq.vov_x_sq is not None
        assert pre_nosq.summary_x is not None and pre_nosq.vov_x is not None
        assert _max_rel(np.array(pre_nosq.summary_x), np.array(pre_sq.summary_x)) <= 1e-6
        assert _max_rel(np.array(pre_nosq.vov_x), np.array(pre_sq.vov_x)) <= 1e-6
    assert _max_rel(np.array(pre_nosq.flat_bounded), np.array(pre_sq.flat_bounded)) <= 1e-6

    # Guard None safely in slice_batch and gather
    sliced = pre_nosq.slice_batch(8, 24)
    gathered = pre_nosq.gather(mx.array([3, 1, 4, 1], dtype=mx.int32))
    assert isinstance(sliced, MlxPrecomputedInputs) and sliced.flat_bounded_sq is None
    assert isinstance(gathered, MlxPrecomputedInputs) and gathered.flat_bounded_sq is None

    # Forward / split / selection / grads parity
    out_sq = mlx_sq.predict_precomputed(pre_sq, device="gpu")
    out_nosq = mlx_nosq.predict_precomputed(pre_nosq, device="gpu")
    assert _max_rel(np.array(out_nosq.mean), np.array(out_sq.mean)) <= 1e-5
    assert (
        _max_rel(np.array(out_nosq.aleatoric_variance), np.array(out_sq.aleatoric_variance)) <= 1e-5
    )
    assert (
        _max_rel(np.array(out_nosq.epistemic_variance), np.array(out_sq.epistemic_variance)) <= 1e-5
    )

    sp_sq = mlx_sq.predict_split(pre_sq, batch_size=16, device="gpu")
    sp_nosq = mlx_nosq.predict_split(pre_nosq, batch_size=16, device="gpu")
    for a, b in zip(sp_nosq, sp_sq, strict=True):
        assert _max_rel(a, b) <= 1e-5

    dev_tgt = mx.array(y_np, dtype=mx.float32)
    mx.eval(dev_tgt)
    sel_sq = _score_selection_mx(
        mlx_sq,
        pre_sq,
        dev_tgt,
        16,
        loss_mode="hybrid_predictive_crps",
        student_t_df=4.5,
        device="gpu",
    )
    sel_nosq = _score_selection_mx(
        mlx_nosq,
        pre_nosq,
        dev_tgt,
        16,
        loss_mode="hybrid_predictive_crps",
        student_t_df=4.5,
        device="gpu",
    )
    assert abs(sel_nosq[0] - sel_sq[0]) / max(1.0, abs(sel_sq[0])) <= 1e-5
    assert abs(sel_nosq[1] - sel_sq[1]) / max(1.0, abs(sel_sq[1])) <= 1e-5

    # 10-step MuonNGVI parity between include_squares=False and include_squares=True
    param_keys = mlx_sq._param_key_order()

    def _init_ngvi_state(m: MlxBNN) -> tuple[Any, ...]:
        p = tuple(m.params[k] for k in param_keys)
        zero = mx.array(0.0, dtype=mx.float32)
        ml, vl, cl, pl = [], [], [], []
        for idx, k in enumerate(param_keys):
            is_rho = k.endswith("_rho")
            is_muon = (
                k.startswith("bnn_")
                and not k.startswith(f"bnn_{m.num_bnn_layers - 1}_")
                and k.endswith("_w_mu")
            )
            if is_rho:
                ml.append(zero)
                vl.append(zero)
                cl.append(zero)
                pl.append(zero)
            else:
                ml.append(mx.zeros_like(p[idx]))
                vl.append(zero if is_muon else mx.zeros_like(p[idx]))
                cl.append(mx.zeros_like(p[idx]))
                init_std = m.config.std_floor + mx.logaddexp(p[idx + 1], 0.0)
                pl.append(1.0 / (init_std * init_std))
        return (
            p,
            tuple(ml),
            tuple(vl),
            tuple(cl),
            tuple(pl),
            mx.array(1.0, dtype=mx.float32),
            mx.array(1.0, dtype=mx.float32),
            mx.array(1.0, dtype=mx.float32),
        )

    p_sq, m_sq, v_sq, c_sq, pr_sq, b1_sq, b2_sq, nb2_sq = _init_ngvi_state(mlx_sq)
    p_no, m_no, v_no, c_no, pr_no, b1_no, b2_no, nb2_no = _init_ngvi_state(mlx_nosq)
    step_sq = mlx_sq._get_compiled_tuple_ngvi_train_step(
        loss_mode="hybrid_predictive_crps",
        student_t_df=4.5,
        gradient_clip=10.0,
        compute_kl=True,
        has_prior_means=False,
        device_key="gpu",
        hybrid_crps_weight=0.35,
        qlike_weight=0.1,
        free_bits_per_neuron=20.0,
        optimizer="muon_ngvi",
        muon_lr_scale=1.5,
        skip_mu_lr_scale=2.5,
        curvature_batch_scale=64.0,
    )
    step_no = mlx_nosq._get_compiled_tuple_ngvi_train_step(
        loss_mode="hybrid_predictive_crps",
        student_t_df=4.5,
        gradient_clip=10.0,
        compute_kl=True,
        has_prior_means=False,
        device_key="gpu",
        hybrid_crps_weight=0.35,
        qlike_weight=0.1,
        free_bits_per_neuron=20.0,
        optimizer="muon_ngvi",
        muon_lr_scale=1.5,
        skip_mu_lr_scale=2.5,
        curvature_batch_scale=64.0,
    )
    lr_mx = mx.array(1e-3, dtype=mx.float32)
    beta_eff = mx.array(0.5 / 100.0, dtype=mx.float32)

    for _ in range(10):
        priors_sq, _ = mlx_sq._prior_tuple_and_means()
        priors_no, _ = mlx_nosq._prior_tuple_and_means()
        with mx.stream(mx.gpu):
            p_sq, m_sq, v_sq, c_sq, pr_sq, b1_sq, b2_sq, nb2_sq, _, _, obj_sq = step_sq(
                p_sq,
                priors_sq,
                m_sq,
                v_sq,
                c_sq,
                pr_sq,
                b1_sq,
                b2_sq,
                nb2_sq,
                lr_mx,
                beta_eff,
                pre_sq.flat_bounded,
                pre_sq.flat_bounded_sq,
                pre_sq.summary_x,
                pre_sq.summary_x_sq,
                pre_sq.vov_x,
                pre_sq.vov_x_sq,
                dev_tgt,
            )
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
                pre_nosq.flat_bounded,
                pre_nosq.flat_bounded_sq,
                pre_nosq.summary_x,
                pre_nosq.summary_x_sq,
                pre_nosq.vov_x,
                pre_nosq.vov_x_sq,
                dev_tgt,
            )
        mx.eval(*p_sq, *p_no, obj_sq, obj_no)
        assert (
            abs(float(obj_no.item()) - float(obj_sq.item())) / max(1.0, abs(float(obj_sq.item())))
            <= 1e-5
        )

    for a, b in zip(p_no, p_sq, strict=True):
        assert _max_rel(np.array(a), np.array(b)) <= 1e-5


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
@pytest.mark.parametrize("include_squares", [False, True])
@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_chunked_precompute_inputs_parity(
    use_summary_skip: bool, include_squares: bool, device: str
) -> None:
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

    pre_chunk = model.precompute_inputs(
        w_np, s_np, device=device, include_squares=include_squares, chunk_size=128
    )
    pre_full = model.precompute_inputs(
        w_np, s_np, device=device, include_squares=include_squares, chunk_size=100000
    )

    assert _max_rel(np.array(pre_chunk.flat_bounded), np.array(pre_full.flat_bounded)) <= 1e-5
    if include_squares:
        assert pre_chunk.flat_bounded_sq is not None and pre_full.flat_bounded_sq is not None
        assert (
            _max_rel(np.array(pre_chunk.flat_bounded_sq), np.array(pre_full.flat_bounded_sq))
            <= 1e-5
        )
    else:
        assert pre_chunk.flat_bounded_sq is None
        assert pre_chunk.summary_x_sq is None
        assert pre_chunk.vov_x_sq is None

    if use_summary_skip:
        assert pre_chunk.summary_x is not None and pre_full.summary_x is not None
        assert pre_chunk.vov_x is not None and pre_full.vov_x is not None
        assert _max_rel(np.array(pre_chunk.summary_x), np.array(pre_full.summary_x)) <= 1e-5
        assert _max_rel(np.array(pre_chunk.vov_x), np.array(pre_full.vov_x)) <= 1e-5
        if include_squares:
            assert pre_chunk.summary_x_sq is not None and pre_full.summary_x_sq is not None
            assert pre_chunk.vov_x_sq is not None and pre_full.vov_x_sq is not None
            assert (
                _max_rel(np.array(pre_chunk.summary_x_sq), np.array(pre_full.summary_x_sq)) <= 1e-5
            )
            assert _max_rel(np.array(pre_chunk.vov_x_sq), np.array(pre_full.vov_x_sq)) <= 1e-5


@pytest.mark.parametrize("optimizer_name", ["ngvi", "muon_ngvi"])
def test_train_mlx_parity_vs_pytorch_ngvi_and_reproducibility(optimizer_name: str) -> None:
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
        qlike_weight=0.1,
        skip_mu_lr_scale=2.5,
        rho_lr_scale=1.75,
        optimizer=optimizer_name,  # type: ignore[arg-type]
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
            ) + cfg.qlike_weight * predictive_qlike_penalty(
                out.mean, out.total_variance, shuf_y[start:end]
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
    common = dict(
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
        qlike_weight=cfg.qlike_weight,
        skip_mu_lr_scale=cfg.skip_mu_lr_scale,
        rho_lr_scale=cfg.rho_lr_scale,
        optimizer=optimizer_name,
        muon_lr_scale=cfg.muon_lr_scale,
        initial_state_dict=init_sd,
        selection_val_tail_fraction=cfg.selection_val_tail_fraction,
        seed=cfg.seed,
        device="gpu",
    )
    res_1 = train_mlx(**common, multi_batch_k=2, async_eval=True)
    res_2 = train_mlx(**common, multi_batch_k=2, async_eval=True)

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
    """Exercise >16384-row chunked epoch gather with k_chunk=4 and remainder batches."""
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
    res_k1 = train_mlx(**common, multi_batch_k=1, async_eval=False)
    res_k4 = train_mlx(**common, multi_batch_k=4, async_eval=True)
    assert res_k1.best_epoch == res_k4.best_epoch
    assert abs(res_k1.best_val_score - res_k4.best_val_score) <= 2e-5
    for arr_a, arr_b in zip(res_k1.test_predictions, res_k4.test_predictions, strict=True):
        assert _max_rel(arr_a, arr_b) <= 2e-5
