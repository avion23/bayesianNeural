"""Eternal laws: predictive CRPS invariance, train/selection identity, and NGVI curvature/rho rules."""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from bayesian_neural.core import (
    BayesianLinear,
    BayesianReturnModel,
    ModelOutput,
    RunConfig,
    gaussian_crps,
    gaussian_kl_divergence,
    predictive_nll_crps_hybrid,
)
from bayesian_neural.core.mlx_backend import (
    MlxBNN,
    MlxModelConfig,
    MlxPrecomputedInputs,
    is_mlx_available,
)
from bayesian_neural.engine import MuonNGVI, train_epoch
from bayesian_neural.engine.evaluation import PredictionArrays
from bayesian_neural.engine.training import (
    _compute_batch_data_loss,
    _score_selection_numpy,
    _score_selection_on_device,
    _selection_metric,
)


class _FrozenOutputModel(nn.Module):
    """Minimal deterministic module returning fixed ModelOutput moments for selection scoring."""

    def __init__(self, output: ModelOutput) -> None:
        super().__init__()
        self._output = output

    def forward(
        self,
        window_inputs: torch.Tensor,
        static_inputs: torch.Tensor | None = None,
    ) -> ModelOutput:
        del window_inputs, static_inputs
        return self._output


def _extract_param_tensor(result: Any, param: nn.Parameter) -> torch.Tensor:
    if isinstance(result, torch.Tensor):
        return result
    if isinstance(result, dict):
        if param in result:
            return result[param]
        if id(param) in result:
            return result[id(param)]
        for key, val in result.items():
            if isinstance(key, torch.Tensor) and key is param:
                return val
        if len(result) == 1:
            return next(iter(result.values()))
    if isinstance(result, (list, tuple)):
        if len(result) == 1:
            return result[0]
        return result[0]
    raise TypeError(f"unexpected Fisher diagnostic return type: {type(result).__name__}")


def _call_empirical_fisher_diag(
    fn: Any,
    *,
    param: nn.Parameter,
    per_sample_losses: torch.Tensor,
    per_sample_grads: torch.Tensor,
) -> torch.Tensor:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    names = [p.name for p in params]
    if len(params) == 1:
        name = names[0]
        if "grad" in name:
            return _extract_param_tensor(fn(per_sample_grads), param)
        return _extract_param_tensor(fn(per_sample_losses), param)

    first_name = names[0]
    if "grad" in first_name:
        if "param" in names[1]:
            return _extract_param_tensor(fn(per_sample_grads, [param]), param)
        return _extract_param_tensor(fn(per_sample_grads), param)
    if "loss" in first_name:
        return _extract_param_tensor(fn(per_sample_losses, [param]), param)
    if "model" in first_name or "param" in first_name:
        if "grad" in names[1]:
            return _extract_param_tensor(fn([param], per_sample_grads), param)
        return _extract_param_tensor(fn([param], per_sample_losses), param)
    return _extract_param_tensor(fn(per_sample_losses, [param]), param)


def _call_exact_gaussian_fisher_diag(
    fn: Any,
    *,
    model: nn.Module,
    param: nn.Parameter,
    inputs: torch.Tensor,
    output: ModelOutput,
) -> torch.Tensor:
    sig = inspect.signature(fn)
    names = [p.name for p in sig.parameters.values()]
    if len(names) >= 3 and ("mean" in names[0] or "mu" in names[0]):
        return _extract_param_tensor(fn(output.mean, output.total_variance, [param]), param)
    if len(names) >= 3 and ("model" in names[0] or "param" in names[0]):
        if "mean" in names[1] or "mu" in names[1]:
            return _extract_param_tensor(fn([param], output.mean, output.total_variance), param)
        return _extract_param_tensor(fn(model, inputs), param)
    if len(names) == 2:
        if "output" in names[0] or "pred" in names[0]:
            return _extract_param_tensor(fn(output, [param]), param)
        if "model" in names[0]:
            return _extract_param_tensor(fn(model, inputs), param)
        return _extract_param_tensor(fn(output.mean, output.total_variance), param)
    return _extract_param_tensor(fn(output.mean, output.total_variance, [param]), param)


@pytest.mark.parametrize("crps_weight", [0.5, 1.0])
def test_predictive_crps_decomposition_invariance_torch_and_mlx(crps_weight: float) -> None:
    """Predictive NLL+CRPS hybrid depends solely on (mu, A + E, target), never the (A, E) split."""
    mean = torch.tensor([-1.1, -0.2, 0.4, 1.3], dtype=torch.float32)
    target = torch.tensor([-0.5, 0.6, -0.8, 2.0], dtype=torch.float32)
    splits = ((0.99, 0.01), (0.25, 0.75), (0.01, 0.99))

    torch_values = [
        float(
            predictive_nll_crps_hybrid(
                mean,
                torch.full_like(mean, ale),
                torch.full_like(mean, epi),
                target,
                crps_weight=crps_weight,
            ).item()
        )
        for ale, epi in splits
    ]
    assert max(torch_values) - min(torch_values) < 1e-6

    if crps_weight == 1.0:
        expected_crps = float(gaussian_crps(mean, torch.ones_like(mean), target).mean().item())
        assert abs(torch_values[0] - expected_crps) < 1e-6

    if is_mlx_available():
        import mlx.core as mx

        from bayesian_neural.core.mlx.kernels import _predictive_nll_crps_hybrid_mx

        mx_mean = mx.array(mean.numpy())
        mx_target = mx.array(target.numpy())
        mx_values = [
            float(
                _predictive_nll_crps_hybrid_mx(
                    mx,
                    mx_mean,
                    mx.full(mx_mean.shape, ale, dtype=mx.float32),
                    mx.full(mx_mean.shape, epi, dtype=mx.float32),
                    mx_target,
                    crps_weight=crps_weight,
                ).item()
            )
            for ale, epi in splits
        ]
        assert max(mx_values) - min(mx_values) < 1e-6
        assert abs(mx_values[0] - torch_values[0]) < 1e-5


@pytest.mark.parametrize("crps_weight", [0.0, 0.5, 1.0])
def test_training_and_selection_score_exact_identity(crps_weight: float) -> None:
    """Torch train/selection and MLX train/selection formulas agree within float32 1e-5."""
    mean = torch.tensor([-0.9, 0.15, 0.85, 1.7], dtype=torch.float32)
    ale = torch.tensor([0.20, 0.55, 0.12, 0.90], dtype=torch.float32)
    epi = torch.tensor([0.15, 0.35, 0.48, 0.30], dtype=torch.float32)
    tot = ale + epi
    target = torch.tensor([-0.4, -0.3, 1.2, 0.9], dtype=torch.float32)

    cfg = RunConfig(
        loss_mode="hybrid_predictive_crps",
        hybrid_crps_weight=crps_weight,
    )
    out = ModelOutput(
        mean=mean,
        aleatoric_variance=ale,
        epistemic_variance=epi,
        total_variance=tot,
    )

    torch_train = float(_compute_batch_data_loss(out, target, cfg).item())
    stub = _FrozenOutputModel(out)
    _, torch_val_device = _score_selection_on_device(
        stub,  # type: ignore[arg-type]
        torch.zeros((len(target), 1), dtype=torch.float32),
        None,
        target,
        len(target),
        torch.device("cpu"),
        cfg,
    )
    _, torch_val_numpy = _score_selection_numpy(
        mean.numpy(),
        tot.numpy(),
        target.numpy(),
        cfg,
    )
    torch_val_preds = _selection_metric(
        PredictionArrays(
            location=mean.numpy(),
            aleatoric_variance=ale.numpy(),
            epistemic_variance=epi.numpy(),
            total_variance=tot.numpy(),
            target=target.numpy(),
        ),
        cfg,
    )

    scores = [torch_train, torch_val_device, torch_val_numpy, torch_val_preds]

    if is_mlx_available():
        import mlx.core as mx

        from bayesian_neural.core.mlx.kernels import (
            _F32_TINY,
            _INV_SQRT_2,
            _INV_SQRT_2PI,
            _INV_SQRT_PI,
            _LOG_TWO_PI,
            _elbo_loss_mx,
            _predictive_nll_crps_hybrid_mx,
        )

        mx_mean = mx.array(mean.numpy())
        mx_ale = mx.array(ale.numpy())
        mx_epi = mx.array(epi.numpy())
        mx_tot = mx_ale + mx_epi
        mx_target = mx.array(target.numpy())

        mlx_train_hybrid = float(
            _predictive_nll_crps_hybrid_mx(
                mx,
                mx_mean,
                mx_ale,
                mx_epi,
                mx_target,
                crps_weight=crps_weight,
            ).item()
        )
        mlx_train_elbo = float(
            _elbo_loss_mx(
                mx,
                mx_mean,
                mx_ale,
                mx_epi,
                mx_target,
                loss_mode="hybrid_predictive_crps",
                hybrid_crps_weight=crps_weight,
            ).item()
        )

        safe_var = mx.maximum(mx_tot, _F32_TINY)
        diff = mx_target - mx_mean
        nll_sum = mx.sum(0.5 * (_LOG_TWO_PI + mx.log(safe_var) + (diff * diff) / safe_var))
        if crps_weight == 0.0:
            sel_sum = nll_sum
        else:
            tot_std = mx.sqrt(safe_var)
            z = diff / tot_std
            normal_pdf = mx.exp(-0.5 * z * z) * _INV_SQRT_2PI
            erf_term = mx.erf(z * _INV_SQRT_2)
            crps_sum = mx.sum(tot_std * (z * erf_term + 2.0 * normal_pdf - _INV_SQRT_PI))
            sel_sum = (
                crps_sum
                if crps_weight == 1.0
                else (1.0 - crps_weight) * nll_sum + crps_weight * crps_sum
            )
        mlx_val = float(sel_sum.item()) / float(len(target))
        scores.extend([mlx_train_hybrid, mlx_train_elbo, mlx_val])

    for i, s_i in enumerate(scores):
        for j in range(i + 1, len(scores)):
            assert abs(s_i - scores[j]) < 1e-5, (
                f"Train/selection score mismatch at crps_weight={crps_weight}: "
                f"{scores[i]} vs {scores[j]}"
            )


def test_empirical_fisher_cancels_opposing_gradients_not_mean_zero() -> None:
    """Empirical Fisher averages per-sample squared gradients; exact Gaussian Fisher matches formula."""
    from bayesian_neural.engine.optimizers import (
        compute_empirical_fisher_diag,
        compute_exact_gaussian_fisher_diag,
    )

    param = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    opposing_losses = param * torch.tensor([1.0, -1.0], dtype=torch.float32)
    opposing_grads = torch.tensor([[1.0], [-1.0]], dtype=torch.float32)
    fisher_opposing = _call_empirical_fisher_diag(
        compute_empirical_fisher_diag,
        param=param,
        per_sample_losses=opposing_losses,
        per_sample_grads=opposing_grads,
    )
    assert abs(float(fisher_opposing.item()) - 1.0) < 1e-6

    aligned_losses = param * torch.tensor([1.0, 1.0], dtype=torch.float32)
    aligned_grads = torch.tensor([[1.0], [1.0]], dtype=torch.float32)
    fisher_aligned = _call_empirical_fisher_diag(
        compute_empirical_fisher_diag,
        param=param,
        per_sample_losses=aligned_losses,
        per_sample_grads=aligned_grads,
    )
    assert abs(float(fisher_aligned.item()) - 1.0) < 1e-6

    class _TinyGaussianModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.theta = nn.Parameter(torch.tensor([0.35], dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> ModelOutput:
            a = x[:, 0]
            b = x[:, 1]
            mean = self.theta * a
            log_v = self.theta * b
            v = torch.exp(log_v)
            return ModelOutput(
                mean=mean,
                aleatoric_variance=0.7 * v,
                epistemic_variance=0.3 * v,
                total_variance=v,
            )

    tiny = _TinyGaussianModel()
    inputs = torch.tensor(
        [[1.2, 0.4], [-0.7, -0.9], [0.5, 1.1], [-1.4, 0.25]],
        dtype=torch.float32,
    )
    out = tiny(inputs)
    a = inputs[:, 0]
    b = inputs[:, 1]
    expected_fisher = ((a.square() / out.total_variance.detach()) + 0.5 * b.square()).mean()

    actual_fisher = _call_exact_gaussian_fisher_diag(
        compute_exact_gaussian_fisher_diag,
        model=tiny,
        param=tiny.theta,
        inputs=inputs,
        output=out,
    )
    torch.testing.assert_close(
        actual_fisher.reshape(()),
        expected_fisher.reshape(()),
        atol=1e-6,
        rtol=1e-6,
    )


def test_inactive_free_bits_produces_zero_data_curvature() -> None:
    """Zero data_grads or inactive Free-Bits KL masks must yield curvature_ema == 0.0."""
    torch.manual_seed(0)
    layer = BayesianLinear(3, 2, prior_std=0.2, rho_init=-2.5, std_floor=1e-4)
    with torch.no_grad():
        layer.weight_mu.fill_(0.5)
        layer.bias_mu.fill_(0.25)

    opt_data_zero = MuonNGVI(layer, lr=1e-3, kl_scale=0.1, curvature_batch_scale=16.0)
    w_std, b_std = layer.posterior_std()
    kl = gaussian_kl_divergence(
        layer.weight_mu,
        w_std,
        layer.bias_mu,
        b_std,
        layer._log_prior_var,
        layer._inv_prior_var,
        layer._log_bias_prior_var,
        layer._inv_bias_prior_var,
        free_bits_per_neuron=100.0,
    )
    opt_data_zero.zero_grad(set_to_none=True)
    (0.1 * kl).backward()
    for p in (layer.weight_mu, layer.bias_mu):
        if p.grad is None:
            p.grad = torch.zeros_like(p)

    step_sig = inspect.signature(opt_data_zero.step)
    assert "data_grads" in step_sig.parameters or "kl_active_masks" in step_sig.parameters
    if "data_grads" in step_sig.parameters:
        data_grads = {
            id(layer.weight_mu): torch.zeros_like(layer.weight_mu),
            id(layer.bias_mu): torch.zeros_like(layer.bias_mu),
        }
        opt_data_zero.step(data_grads=data_grads)
        assert torch.equal(
            opt_data_zero.state[layer.weight_mu]["curvature_ema"],
            torch.zeros_like(layer.weight_mu),
        )
        assert torch.equal(
            opt_data_zero.state[layer.bias_mu]["curvature_ema"],
            torch.zeros_like(layer.bias_mu),
        )

    if "kl_active_masks" in step_sig.parameters:
        layer_fb = BayesianLinear(3, 2, prior_std=0.2, rho_init=-2.5, std_floor=1e-4)
        with torch.no_grad():
            layer_fb.weight_mu.fill_(0.5)
            layer_fb.bias_mu.fill_(0.25)
        opt_fb = MuonNGVI(layer_fb, lr=1e-3, kl_scale=0.1, curvature_batch_scale=16.0)
        layer_fb.weight_mu.grad = torch.zeros_like(layer_fb.weight_mu)
        layer_fb.bias_mu.grad = torch.zeros_like(layer_fb.bias_mu)
        kl_active_masks = {
            id(layer_fb.weight_mu): torch.zeros_like(layer_fb.weight_mu, dtype=torch.bool),
            id(layer_fb.bias_mu): torch.zeros_like(layer_fb.bias_mu, dtype=torch.bool),
        }
        opt_fb.step(kl_active_masks=kl_active_masks)
        assert torch.equal(
            opt_fb.state[layer_fb.weight_mu]["curvature_ema"],
            torch.zeros_like(layer_fb.weight_mu),
        )
        assert torch.equal(
            opt_fb.state[layer_fb.bias_mu]["curvature_ema"],
            torch.zeros_like(layer_fb.bias_mu),
        )

    # Also verify end-to-end train_epoch wiring with zero inputs and free_bits_per_neuron=100.
    cfg = RunConfig(
        window_size=4,
        horizon=2,
        input_features=2,
        rv_horizons=(),
        hidden_sizes=(4,),
        use_summary_skip=False,
        batch_size=4,
        epochs=1,
        min_epochs=1,
        learning_rate=1e-3,
        kl_weight=0.5,
        kl_warmup_epochs=0,
        free_bits_per_neuron=100.0,
        optimizer="muon_ngvi",
        seed=0,
        device="cpu",
    )
    model = BayesianReturnModel(
        window_size=4,
        num_features=2,
        num_static_features=0,
        hidden_sizes=(4,),
        use_summary_skip=False,
        prior_std=0.2,
        rho_init=-2.5,
        std_floor=1e-4,
    )
    with torch.no_grad():
        model.bnn_layers[0].weight_mu.fill_(0.5)
    opt_e2e = MuonNGVI(model, lr=1e-3, kl_scale=0.1, curvature_batch_scale=4.0)
    win = torch.zeros((4, 4, 2), dtype=torch.float32)
    target = torch.zeros(4, dtype=torch.float32)
    train_epoch(model, win, target, opt_e2e, cfg, epoch=1, device=torch.device("cpu"))
    assert torch.equal(
        opt_e2e.state[model.bnn_layers[0].weight_mu]["curvature_ema"],
        torch.zeros_like(model.bnn_layers[0].weight_mu),
    )

    if is_mlx_available():
        import mlx.core as mx

        from bayesian_neural.core.mlx.kernels import _ngvi_update_precision_mx

        kern_sig = inspect.signature(_ngvi_update_precision_mx)
        if "kl_active_mask" in kern_sig.parameters or "data_grad" in kern_sig.parameters:
            mu_mx = mx.full((2, 3), 0.5, dtype=mx.float32)
            grad_mx = mx.zeros_like(mu_mx)
            curv_prev = mx.zeros_like(mu_mx)
            inv_pv = mx.array(25.0, dtype=mx.float32)
            kwargs: dict[str, Any] = {}
            if "kl_active_mask" in kern_sig.parameters:
                kwargs["kl_active_mask"] = mx.zeros_like(mu_mx)
            if "data_grad" in kern_sig.parameters:
                kwargs["data_grad"] = mx.zeros_like(mu_mx)
            _, curv_mx, _ = _ngvi_update_precision_mx(
                mx,
                mu_mx,
                grad_mx,
                curv_prev,
                mx.full(mu_mx.shape, 25.0, dtype=mx.float32),
                inv_pv,
                None,
                kl_scale=mx.array(0.1, dtype=mx.float32),
                ngvi_bias_corr2=mx.array(0.01, dtype=mx.float32),
                curvature_batch_scale=16.0,
                ngvi_beta2=0.99,
                precision_ema=0.02,
                std_floor=1e-4,
                **kwargs,
            )
            mx.eval(curv_mx)
            assert np.allclose(np.asarray(curv_mx), 0.0, atol=1e-7)

        mlx_cfg = MlxModelConfig.from_run_config(cfg, num_static_features=0)
        mlx_m = MlxBNN(mlx_cfg, seed=0)
        mlx_m.params["bnn_0_w_mu"] = mx.full(
            mlx_m.params["bnn_0_w_mu"].shape, 0.5, dtype=mx.float32
        )
        param_keys = mlx_m._param_key_order()
        p_tup = tuple(mlx_m.params[k] for k in param_keys)
        prior_tup, prior_mean_tup = mlx_m._prior_tuple_and_means()
        zeros_tup = tuple(mx.zeros_like(p) for p in p_tup)
        prec_tup = tuple(mx.full(p.shape, 25.0, dtype=mx.float32) for p in p_tup)
        pre = MlxPrecomputedInputs(
            flat_bounded=mx.zeros((4, 8), dtype=mx.float32),
            summary_x=None,
            vov_x=None,
        )
        step_core = mlx_m._build_tuple_step_core(
            loss_mode="elbo_gaussian",
            gradient_clip=0.0,
            compute_kl=True,
            device_key="cpu",
            free_bits_per_neuron=100.0,
            optimizer="muon_ngvi",
            curvature_batch_scale=4.0,
        )
        core_sig = inspect.signature(step_core)
        extra_args: dict[str, Any] = {}
        if "actual_batch_size" in core_sig.parameters:
            extra_args["actual_batch_size"] = mx.array(4.0, dtype=mx.float32)
        core_out = step_core(
            p_tup,
            prior_tup,
            prior_mean_tup,
            zeros_tup,
            zeros_tup,
            zeros_tup,
            prec_tup,
            mx.array(1.0, dtype=mx.float32),
            mx.array(1.0, dtype=mx.float32),
            mx.array(1.0, dtype=mx.float32),
            mx.array(1e-3, dtype=mx.float32),
            mx.array(0.1, dtype=mx.float32),
            pre.flat_bounded,
            pre.summary_x,
            pre.vov_x,
            mx.zeros((4,), dtype=mx.float32),
            **extra_args,
        )
        new_curv = core_out[3]
        mx.eval(new_curv[0])
        assert np.allclose(np.asarray(new_curv[0]), 0.0, atol=1e-7)


def test_muon_precision_uses_pre_update_mu_and_actual_batch_size() -> None:
    """Muon updates mu cleanly while precision uses pre-update mu and actual_batch_size."""

    def _make_pair(
        seed: int,
    ) -> tuple[BayesianReturnModel, torch.Tensor, torch.Tensor, torch.Tensor]:
        torch.manual_seed(seed)
        model = BayesianReturnModel(
            window_size=6,
            num_features=4,
            num_static_features=2,
            hidden_sizes=(12, 6),
            prior_std=0.2,
            rho_init=-3.0,
            std_floor=1e-4,
            use_summary_skip=True,
        )
        t = torch.linspace(-1.5, 1.5, 16, dtype=torch.float32)
        win = torch.sin(t)[:, None, None].expand(16, 6, 4).clone()
        static = torch.cos(t)[:, None].expand(16, 2).clone()
        target = 0.5 * torch.sin(2.0 * t)
        return model, win, static, target

    def _populate_identical_grads(
        model: BayesianReturnModel,
        win: torch.Tensor,
        static: torch.Tensor,
        target: torch.Tensor,
        *,
        kl_scale: float,
    ) -> None:
        out = model(win, static)
        loss = (
            _compute_batch_data_loss(
                out,
                target,
                RunConfig(loss_mode="elbo_gaussian"),
            )
            + kl_scale * model.kl_divergence()
        )
        loss.backward()

    # Part A: Step-1 curvature on Muon-updated hidden weight_mu must be independent of lr.
    m_small, win, static, target = _make_pair(seed=5)
    m_large, _, _, _ = _make_pair(seed=5)
    init_w0 = m_small.bnn_layers[0].weight_mu.detach().clone()

    _populate_identical_grads(m_small, win, static, target, kl_scale=0.1)
    _populate_identical_grads(m_large, win, static, target, kl_scale=0.1)

    opt_small = MuonNGVI(
        m_small,
        lr=1e-4,
        muon_lr=1e-4,
        kl_scale=0.1,
        curvature_batch_scale=16.0,
    )
    opt_large = MuonNGVI(
        m_large,
        lr=5e-2,
        muon_lr=5e-2,
        kl_scale=0.1,
        curvature_batch_scale=16.0,
    )
    opt_small.step()
    opt_large.step()

    delta_small = (m_small.bnn_layers[0].weight_mu.detach() - init_w0).abs().max().item()
    delta_large = (m_large.bnn_layers[0].weight_mu.detach() - init_w0).abs().max().item()
    assert delta_small > 0.0
    assert delta_large > 10.0 * delta_small

    w0_small = m_small.bnn_layers[0].weight_mu
    w0_large = m_large.bnn_layers[0].weight_mu
    torch.testing.assert_close(
        opt_small.state[w0_small]["curvature_ema"],
        opt_large.state[w0_large]["curvature_ema"],
        atol=1e-7,
        rtol=1e-7,
    )
    torch.testing.assert_close(
        opt_small.state[w0_small]["precision"],
        opt_large.state[w0_large]["precision"],
        atol=1e-7,
        rtol=1e-7,
    )
    torch.testing.assert_close(
        m_small.bnn_layers[0].weight_rho.detach(),
        m_large.bnn_layers[0].weight_rho.detach(),
        atol=1e-7,
        rtol=1e-7,
    )

    # Part B: actual_batch_size=37 gives identical curvature whether configured batch_size=512 or 37.
    m_512, _, _, _ = _make_pair(seed=9)
    m_37, _, _, _ = _make_pair(seed=9)
    m_full, _, _, _ = _make_pair(seed=9)

    _populate_identical_grads(m_512, win, static, target, kl_scale=1e-3)
    _populate_identical_grads(m_37, win, static, target, kl_scale=1e-3)
    _populate_identical_grads(m_full, win, static, target, kl_scale=1e-3)

    opt_512 = MuonNGVI(m_512, lr=1e-3, muon_lr=1e-3, kl_scale=1e-3, curvature_batch_scale=512.0)
    opt_37 = MuonNGVI(m_37, lr=1e-3, muon_lr=1e-3, kl_scale=1e-3, curvature_batch_scale=37.0)
    opt_full = MuonNGVI(m_full, lr=1e-3, muon_lr=1e-3, kl_scale=1e-3, curvature_batch_scale=512.0)

    opt_512.step(actual_batch_size=37)
    opt_37.step(actual_batch_size=37)
    opt_full.step(actual_batch_size=512)

    for layer_512, layer_37 in zip(
        m_512._all_bayesian_layers(),
        m_37._all_bayesian_layers(),
        strict=True,
    ):
        for p_512, p_37 in (
            (layer_512.weight_mu, layer_37.weight_mu),
            (layer_512.bias_mu, layer_37.bias_mu),
        ):
            torch.testing.assert_close(
                opt_512.state[p_512]["curvature_ema"],
                opt_37.state[p_37]["curvature_ema"],
                atol=1e-7,
                rtol=1e-7,
            )
            torch.testing.assert_close(
                opt_512.state[p_512]["precision"],
                opt_37.state[p_37]["precision"],
                atol=1e-7,
                rtol=1e-7,
            )

    curv_37 = opt_512.state[m_512.bnn_layers[0].weight_mu]["curvature_ema"]
    curv_512 = opt_full.state[m_full.bnn_layers[0].weight_mu]["curvature_ema"]
    assert float(curv_512.max().item()) > float(curv_37.max().item()) * 10.0


def test_direct_adam_mode_updates_rho_exactly() -> None:
    """rho_update_mode='direct_adam' updates rho via rho.grad while respecting min_prior_std_ratio."""
    torch.manual_seed(0)
    layer = BayesianLinear(
        4,
        2,
        prior_std=0.2,
        rho_init=-2.0,
        std_floor=1e-4,
    )
    opt = MuonNGVI(
        layer,
        lr=1e-2,
        kl_scale=1e-3,
        rho_update_mode="direct_adam",
        min_prior_std_ratio=0.05,
    )

    # 1. Non-zero rho.grad drives exact AdamW-style rho update opposite to rho.grad.
    w_rho_0 = layer.weight_rho.detach().clone()
    b_rho_0 = layer.bias_rho.detach().clone()
    x = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).reshape(4, 4)
    y = torch.tensor([0.3, -0.5, 0.8, -0.2], dtype=torch.float32).unsqueeze(-1).expand(4, 2)
    out_m, out_v = layer.forward_moments(x)
    loss = (out_m - y).square().mean() + 0.1 * out_v.mean() + 0.01 * layer.kl_divergence()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert layer.weight_rho.grad is not None
    assert layer.bias_rho.grad is not None
    w_rho_grad = layer.weight_rho.grad.detach().clone()
    b_rho_grad = layer.bias_rho.grad.detach().clone()
    w_grad_sign = torch.sign(w_rho_grad)
    b_grad_sign = torch.sign(b_rho_grad)
    assert torch.all(w_grad_sign != 0)
    rho_groups = [g for g in opt.param_groups if g.get("group_kind") == "rho"]
    assert len(rho_groups) == 1
    rho_lr = float(rho_groups[0]["lr"])
    eps = float(rho_groups[0].get("eps", 1e-8))
    opt.step()

    expected_w_rho = w_rho_0 - rho_lr * w_rho_grad / (w_rho_grad.abs() + eps)
    expected_b_rho = b_rho_0 - rho_lr * b_rho_grad / (b_rho_grad.abs() + eps)
    torch.testing.assert_close(layer.weight_rho.detach(), expected_w_rho, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(layer.bias_rho.detach(), expected_b_rho, atol=1e-6, rtol=1e-6)
    w_delta = layer.weight_rho.detach() - w_rho_0
    b_delta = layer.bias_rho.detach() - b_rho_0
    assert not torch.equal(layer.weight_rho.detach(), w_rho_0)
    assert torch.all(w_delta * w_grad_sign < 0)
    assert torch.all(b_delta * b_grad_sign < 0)

    # 2. Zero rho.grad on a fresh optimizer state leaves rho strictly unchanged
    #    (not overwritten by NGVI closed-form precision).
    layer_zero = BayesianLinear(4, 2, prior_std=0.2, rho_init=-2.0, std_floor=1e-4)
    opt_zero = MuonNGVI(layer_zero, lr=0.05, kl_scale=1e-3, rho_update_mode="direct_adam")
    w_rho_before = layer_zero.weight_rho.detach().clone()
    b_rho_before = layer_zero.bias_rho.detach().clone()
    layer_zero.weight_mu.grad = torch.ones_like(layer_zero.weight_mu)
    layer_zero.bias_mu.grad = torch.ones_like(layer_zero.bias_mu)
    layer_zero.weight_rho.grad = torch.zeros_like(layer_zero.weight_rho)
    layer_zero.bias_rho.grad = torch.zeros_like(layer_zero.bias_rho)
    opt_zero.step()
    assert torch.equal(layer_zero.weight_rho.detach(), w_rho_before)
    assert torch.equal(layer_zero.bias_rho.detach(), b_rho_before)

    # 3. Extreme positive rho.grad trying to shrink posterior_std below floor is clamped cleanly.
    opt_clamp = MuonNGVI(
        layer,
        lr=0.5,
        kl_scale=1e-3,
        rho_update_mode="direct_adam",
        min_prior_std_ratio=0.05,
    )
    for _ in range(15):
        opt_clamp.zero_grad(set_to_none=True)
        layer.weight_mu.grad = torch.zeros_like(layer.weight_mu)
        layer.bias_mu.grad = torch.zeros_like(layer.bias_mu)
        layer.weight_rho.grad = torch.full_like(layer.weight_rho, 1e3)
        layer.bias_rho.grad = torch.full_like(layer.bias_rho, 1e3)
        opt_clamp.step()

    w_std, b_std = layer.posterior_std()
    min_w_std = max(layer.std_floor, 0.05 * float(layer.prior_std.item()))
    min_b_std = max(layer.std_floor, 0.05 * float(layer.bias_prior_std))
    assert math.isfinite(float(w_std.min().item()))
    assert float(w_std.min().item()) >= min_w_std - 1e-6
    assert float(b_std.min().item()) >= min_b_std - 1e-6
    assert float(w_std.min().item()) <= min_w_std + 1e-4
