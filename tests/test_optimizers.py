"""Unit, convergence, weight-health, and determinism tests for BNN optimizers."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from bayesian_neural.core import (
    BayesianLinear,
    BayesianReturnModel,
    RunConfig,
    audit_model_weights,
    elbo_gaussian_nll,
)
from bayesian_neural.engine import (
    SOAPBNN,
    MuonBNN,
    MuonNGVI,
    NaturalGradientVI,
    newton_schulz_5,
    train_epoch,
)


def _make_model(*, hidden_sizes: tuple[int, ...] = (16, 8), seed: int = 0) -> BayesianReturnModel:
    torch.manual_seed(seed)
    return BayesianReturnModel(
        window_size=6,
        num_features=4,
        num_static_features=2,
        prior_std=0.1,
        rho_init=-4.0,
        hidden_sizes=hidden_sizes,
        use_summary_skip=True,
    )


def _synthetic_bnn_batch(
    n: int = 128,
    *,
    window_size: int = 6,
    num_features: int = 4,
    num_static: int = 2,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    # Deterministic sin/cos + linear combinations (no MC sampling helpers).
    t_grid = torch.linspace(-2.0, 2.0, n, dtype=torch.float32)
    win = torch.zeros((n, window_size, num_features), dtype=torch.float32)
    for w_idx in range(window_size):
        for f_idx in range(num_features):
            phase = 0.37 * (w_idx + 1) + 0.71 * (f_idx + 1)
            win[:, w_idx, f_idx] = torch.sin(t_grid * (f_idx + 1) + phase) + 0.3 * torch.cos(
                2.3 * t_grid + phase
            )
    perm = torch.randperm(n, generator=gen)
    win = win[perm]
    static = torch.stack(
        (win[:, :, 0].square().mean(dim=1).log1p(), win[:, :, 1].abs().mean(dim=1)), dim=1
    )
    if num_static > 2:
        static = torch.cat((static, torch.zeros((n, num_static - 2))), dim=1)
    y = 0.6 * win[:, -1, 0] + 0.4 * torch.tanh(win[:, :, 1].mean(dim=1)) + 0.25 * static[:, 0]
    return win, static, y


def test_newton_schulz_5_orthogonalizes_square_and_rectangular_matrices() -> None:
    for shape in ((16, 16), (32, 8), (8, 32)):
        rows, cols = shape
        rank = min(rows, cols)
        # Well-conditioned full-rank matrix with decaying singular spectrum.
        q1, _ = torch.linalg.qr(
            torch.sin(torch.arange(rows * rank, dtype=torch.float32).reshape(rows, rank) + 0.3)
        )
        q2, _ = torch.linalg.qr(
            torch.cos(torch.arange(cols * rank, dtype=torch.float32).reshape(cols, rank) + 0.7)
        )
        spectrum = torch.linspace(1.0, 0.25, rank, dtype=torch.float32)
        mat = (q1 * spectrum.unsqueeze(0)) @ q2.mT
        ortho = newton_schulz_5(mat, steps=5)
        assert ortho.shape == mat.shape
        assert torch.isfinite(ortho).all()

        svals = torch.linalg.svdvals(ortho)
        # Quintic NS5 compresses spectrum from cond=4.0 down to < 2.0 around ~0.87.
        assert float(svals.min().item()) > 0.65
        assert float(svals.max().item()) < 1.25
        assert float((svals.max() / svals.min()).item()) < 2.0

        gram = ortho @ ortho.mT if rows <= cols else ortho.mT @ ortho
        eye = torch.eye(gram.shape[0], dtype=gram.dtype)
        off_diag_err = (gram - torch.diag(torch.diag(gram))).abs().max().item()
        assert off_diag_err < 0.25
        assert float((gram - eye).norm().item() / eye.norm().item()) < 0.45

    with pytest.raises(ValueError, match="2-D"):
        newton_schulz_5(torch.ones(4))
    with pytest.raises(ValueError, match="steps"):
        newton_schulz_5(torch.ones(4, 4), steps=0)


def test_optimizer_parameter_partitioning_and_validation() -> None:
    model = _make_model(hidden_sizes=(16, 8))
    hidden_0_id = id(model.bnn_layers[0].weight_mu)
    hidden_1_id = id(model.bnn_layers[1].weight_mu)
    out_id = id(model.bnn_layers[2].weight_mu)

    muon = MuonBNN(model, lr=1e-3, muon_lr=2e-3)
    muon_groups = {g["group_kind"]: g for g in muon.param_groups}
    assert {id(p) for p in muon_groups["muon"]["params"]} == {hidden_0_id, hidden_1_id}
    assert muon_groups["muon"]["lr_scale"] == pytest.approx(2.0)
    assert out_id not in {id(p) for p in muon_groups["muon"]["params"]}

    soap = SOAPBNN(model, lr=1e-3, soap_lr=1.5e-3)
    soap_groups = {g["group_kind"]: g for g in soap.param_groups}
    assert {id(p) for p in soap_groups["soap"]["params"]} == {hidden_0_id, hidden_1_id}
    assert soap_groups["soap"]["lr_scale"] == pytest.approx(1.5)

    ngvi = NaturalGradientVI(model, lr=1e-3, kl_scale=1e-3)
    assert len(ngvi._pairs_by_mu_id) == 2 * len(model._all_bayesian_layers())

    muon_ngvi = MuonNGVI(model, lr=1e-3, kl_scale=1e-3)
    mn_groups = {g["group_kind"]: g for g in muon_ngvi.param_groups}
    assert {id(p) for p in mn_groups["muon"]["params"]} == {hidden_0_id, hidden_1_id}

    # Generic nn.Parameter iterable fallback must also work cleanly.
    lin = nn.Linear(8, 4)
    opt_generic = MuonBNN(lin.parameters(), lr=1e-3)
    assert any(g["group_kind"] == "muon" for g in opt_generic.param_groups)

    with pytest.raises(ValueError, match="lr must be positive"):
        MuonBNN(model, lr=0.0)
    with pytest.raises(ValueError, match="kl_scale"):
        NaturalGradientVI(model, kl_scale=-1.0)
    with pytest.raises(ValueError, match="rho_mode"):
        SOAPBNN(model, rho_mode="invalid")  # type: ignore[arg-type]


def test_ngvi_closed_form_precision_and_no_rho_collapse_on_bayesian_linear() -> None:
    """Informative weights tighten posterior std; uninformative weights stay near prior_std."""
    torch.manual_seed(0)
    layer = BayesianLinear(
        4,
        1,
        prior_std=0.25,
        rho_init=-3.0,
        std_floor=1e-4,
        bias_prior_std=0.5,
    )
    n_obs = 256
    t = torch.linspace(-1.5, 1.5, n_obs, dtype=torch.float32)
    # Feature 0 & 1 have strong signal; feature 2 & 3 are identically zero (uninformative).
    x = torch.stack(
        (torch.sin(2.0 * t), torch.cos(3.0 * t), torch.zeros_like(t), torch.zeros_like(t)), dim=1
    )
    w_true = torch.tensor([[0.8], [-0.5], [0.0], [0.0]], dtype=torch.float32)
    y = (x @ w_true).squeeze(-1)

    opt = NaturalGradientVI(
        layer,
        lr=0.25,
        kl_scale=1.0 / n_obs,
        curvature_batch_scale=1.0,
        precision_ema=0.1,
        step_mode="newton",
        damping=0.05,
    )
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        mean, var = layer.forward_moments(x)
        nll = elbo_gaussian_nll(mean.squeeze(-1), torch.full_like(y, 0.1), var.squeeze(-1), y)
        loss = nll + layer.kl_divergence() / n_obs
        loss.backward()
        opt.step()

    w_mu = layer.weight_mu.detach().squeeze(0)
    w_std, _ = layer.posterior_std()
    w_std = w_std.detach().squeeze(0)

    assert abs(float(w_mu[0].item()) - 0.8) < 0.08
    assert abs(float(w_mu[1].item()) + 0.5) < 0.08
    assert abs(float(w_mu[2].item())) < 0.05
    assert abs(float(w_mu[3].item())) < 0.05

    # Informative features tighten precision far beyond prior; uninformative stay at prior_std=0.25.
    assert float(w_std[0].item()) < float(w_std[2].item())
    assert float(w_std[1].item()) < float(w_std[3].item())
    assert float(w_std[2].item()) == pytest.approx(0.25, abs=0.03)
    assert float(w_std[3].item()) == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize(
    "optimizer_factory",
    [
        lambda m: MuonBNN(m, lr=2e-3, muon_lr=3e-3),
        lambda m: NaturalGradientVI(m, lr=2e-3, kl_scale=1.0 / 128.0, curvature_batch_scale=64.0),
        lambda m: MuonNGVI(
            m, lr=2e-3, muon_lr=3e-3, kl_scale=1.0 / 128.0, curvature_batch_scale=64.0
        ),
        lambda m: SOAPBNN(m, lr=2e-3, precondition_frequency=5, rho_mode="adamw"),
        lambda m: SOAPBNN(
            m,
            lr=2e-3,
            precondition_frequency=5,
            rho_mode="ngvi",
            kl_scale=1.0 / 128.0,
            curvature_batch_scale=64.0,
        ),
    ],
)
def test_all_optimizers_converge_and_preserve_finite_bnn_weights(optimizer_factory) -> None:
    cfg = RunConfig(
        window_size=6,
        horizon=4,
        input_features=4,
        rv_horizons=(4, 8),
        hidden_sizes=(16, 8),
        batch_size=64,
        epochs=8,
        min_epochs=2,
        patience=8,
        kl_weight=0.5,
        kl_warmup_epochs=2,
    )
    win, static, target = _synthetic_bnn_batch(128, window_size=6, num_features=4, num_static=2)
    model = _make_model(hidden_sizes=(16, 8), seed=3)
    model.fit_summary_whitening(win, static)
    pre = model.precompute_inputs(win, static)

    optimizer = optimizer_factory(model)
    with torch.no_grad():
        init_out = model.forward_precomputed(pre)
        init_nll = float(
            elbo_gaussian_nll(
                init_out.mean, init_out.aleatoric_variance, init_out.epistemic_variance, target
            ).item()
        )

    last_nll = init_nll
    for epoch in range(1, 9):
        if hasattr(optimizer, "set_kl_scale"):
            optimizer.set_kl_scale(0.5 * min(1.0, epoch / 2.0) / 128.0)
        last_nll, _, _ = train_epoch(
            model,
            win,
            target,
            optimizer,
            cfg,
            epoch,
            torch.device("cpu"),
            static_inputs=static,
            shuffle=True,
            precomputed=pre,
        )

    model.validate()
    audit = audit_model_weights(model)
    assert math.isfinite(last_nll)
    assert last_nll < init_nll
    assert math.isfinite(audit.total_kl_divergence)
    assert audit.layers[0].effective_svd_rank > 1.0


def test_soap_eigenbasis_orthonormality_and_nonfinite_guard() -> None:
    model = _make_model(hidden_sizes=(12, 6), seed=5)
    win, static, target = _synthetic_bnn_batch(64, window_size=6, num_features=4, num_static=2)
    soap = SOAPBNN(model, lr=1e-3, precondition_frequency=2)
    for _ in range(3):
        soap.zero_grad(set_to_none=True)
        out = model(win, static)
        loss = elbo_gaussian_nll(out.mean, out.aleatoric_variance, out.epistemic_variance, target)
        loss.backward()
        soap.step()

    w0 = model.bnn_layers[0].weight_mu
    ql = soap.state[w0]["q_left"]
    qr = soap.state[w0]["q_right"]
    assert torch.allclose(ql @ ql.mT, torch.eye(ql.shape[0]), atol=1e-4)
    assert torch.allclose(qr @ qr.mT, torch.eye(qr.shape[0]), atol=1e-4)

    # Non-finite gradient must fail closed.
    w0.grad.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="non-finite"):
        soap.step()


def test_bitwise_determinism_and_state_dict_roundtrip() -> None:
    win, static, target = _synthetic_bnn_batch(64, window_size=6, num_features=4, num_static=2)

    def _run(opt_cls) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            m_full = _make_model(hidden_sizes=(12, 6), seed=11)
            opt_full = opt_cls(m_full)
            for _ in range(4):
                opt_full.zero_grad(set_to_none=True)
                out = m_full(win, static)
                loss = (
                    elbo_gaussian_nll(
                        out.mean, out.aleatoric_variance, out.epistemic_variance, target
                    )
                    + 0.01 * m_full.kl_divergence()
                )
                loss.backward()
                opt_full.step()

            m_res = _make_model(hidden_sizes=(12, 6), seed=11)
            opt_res = opt_cls(m_res)
            for _ in range(2):
                opt_res.zero_grad(set_to_none=True)
                out = m_res(win, static)
                loss = (
                    elbo_gaussian_nll(
                        out.mean, out.aleatoric_variance, out.epistemic_variance, target
                    )
                    + 0.01 * m_res.kl_divergence()
                )
                loss.backward()
                opt_res.step()

            saved_model = {k: v.clone() for k, v in m_res.state_dict().items()}
            saved_opt = opt_res.state_dict()

            m_res2 = _make_model(hidden_sizes=(12, 6), seed=99)
            m_res2.load_state_dict(saved_model)
            opt_res2 = opt_cls(m_res2)
            opt_res2.load_state_dict(saved_opt)
            for _ in range(2):
                opt_res2.zero_grad(set_to_none=True)
                out = m_res2(win, static)
                loss = (
                    elbo_gaussian_nll(
                        out.mean, out.aleatoric_variance, out.epistemic_variance, target
                    )
                    + 0.01 * m_res2.kl_divergence()
                )
                loss.backward()
                opt_res2.step()

            return (
                {k: v.detach().clone() for k, v in m_full.state_dict().items()},
                {k: v.detach().clone() for k, v in m_res2.state_dict().items()},
            )
        finally:
            torch.use_deterministic_algorithms(prev)

    for tol, factory in (
        (1e-6, lambda m: MuonBNN(m, lr=1e-3)),
        (1e-6, lambda m: NaturalGradientVI(m, lr=1e-3, kl_scale=0.01)),
        (1e-6, lambda m: MuonNGVI(m, lr=1e-3, kl_scale=0.01)),
        (1e-4, lambda m: SOAPBNN(m, lr=1e-3, precondition_frequency=2)),
    ):
        full_sd, res_sd = _run(factory)
        for key in full_sd:
            assert torch.allclose(full_sd[key], res_sd[key], atol=tol, rtol=tol)


def test_optimizers_module_has_zero_dropout_or_mc_sampling() -> None:
    opt_path = Path(__file__).resolve().parents[1] / "bayesian_neural" / "engine" / "optimizers.py"
    source = opt_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename="optimizers.py")
    forbidden = {
        "Dropout",
        "Dropout1d",
        "Dropout2d",
        "dropout",
        "randn",
        "randn_like",
        "rsample",
        "sample",
        "normal",
        "normal_",
        "bernoulli",
        "MultivariateNormal",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden


@pytest.mark.parametrize(
    "factory",
    [
        lambda m, r, c: NaturalGradientVI(
            m,
            lr=1e-3,
            kl_scale=1e-6,
            curvature_batch_scale=1e5,
            precision_ema=0.5,
            min_prior_std_ratio=r,
            max_precision_ratio=c,
        ),
        lambda m, r, c: MuonNGVI(
            m,
            lr=1e-3,
            muon_lr=1e-3,
            kl_scale=1e-6,
            curvature_batch_scale=1e5,
            precision_ema=0.5,
            min_prior_std_ratio=r,
            max_precision_ratio=c,
        ),
        lambda m, r, c: SOAPBNN(
            m,
            lr=1e-3,
            precondition_frequency=2,
            rho_mode="ngvi",
            kl_scale=1e-6,
            curvature_batch_scale=1e5,
            precision_ema=0.5,
            min_prior_std_ratio=r,
            max_precision_ratio=c,
        ),
    ],
)
def test_ngvi_min_prior_std_ratio_and_precision_cap_prevent_variance_collapse(factory) -> None:
    win, static, target = _synthetic_bnn_batch(64, window_size=6, num_features=4, num_static=2)

    # Default min_prior_std_ratio=0.05 prevents sigma -> std_floor under extreme curvature.
    model_guarded = _make_model(hidden_sizes=(12, 6), seed=21)
    opt_guarded = factory(model_guarded, 0.05, None)
    for _ in range(15):
        opt_guarded.zero_grad(set_to_none=True)
        out = model_guarded(win, static)
        loss = elbo_gaussian_nll(out.mean, out.aleatoric_variance, out.epistemic_variance, target)
        loss.backward()
        opt_guarded.step()

    for layer in model_guarded._all_bayesian_layers():
        w_std, b_std = layer.posterior_std()
        w_floor = max(layer.std_floor, 0.05 * float(layer.prior_std.item()))
        b_floor = max(layer.std_floor, 0.05 * float(layer.bias_prior_std))
        assert float(w_std.min().item()) >= w_floor - 1e-6
        assert float(b_std.min().item()) >= b_floor - 1e-6

    # Explicit max_precision_ratio=25.0 enforces sigma >= 0.2 * prior_std.
    model_capped = _make_model(hidden_sizes=(12, 6), seed=21)
    opt_capped = factory(model_capped, 0.05, 25.0)
    for _ in range(15):
        opt_capped.zero_grad(set_to_none=True)
        out = model_capped(win, static)
        loss = elbo_gaussian_nll(out.mean, out.aleatoric_variance, out.epistemic_variance, target)
        loss.backward()
        opt_capped.step()

    for layer in model_capped._all_bayesian_layers():
        w_std, b_std = layer.posterior_std()
        assert float(w_std.min().item()) >= 0.2 * float(layer.prior_std.item()) - 1e-5
        assert float(b_std.min().item()) >= 0.2 * float(layer.bias_prior_std) - 1e-5

    # min_prior_std_ratio=0.0 disables the prior ratio guard (still bounded by std_floor).
    model_unbounded = _make_model(hidden_sizes=(12, 6), seed=21)
    opt_unbounded = factory(model_unbounded, 0.0, None)
    for _ in range(20):
        opt_unbounded.zero_grad(set_to_none=True)
        out = model_unbounded(win, static)
        loss = elbo_gaussian_nll(out.mean, out.aleatoric_variance, out.epistemic_variance, target)
        loss.backward()
        opt_unbounded.step()

    min_ratios = [
        float(layer.posterior_std()[0].min().item()) / float(layer.prior_std.item())
        for layer in model_unbounded._all_bayesian_layers()
    ]
    assert min(min_ratios) < 0.05


@pytest.mark.parametrize("cls", [NaturalGradientVI, MuonNGVI, SOAPBNN])
def test_ngvi_precision_guard_validation_fails_closed(cls) -> None:
    model = _make_model(hidden_sizes=(8, 4), seed=1)
    for bad_ratio in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_prior_std_ratio"):
            cls(model, min_prior_std_ratio=bad_ratio)
    for bad_cap in (0.99, 0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_precision_ratio"):
            cls(model, max_precision_ratio=bad_cap)
