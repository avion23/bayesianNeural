"""Eternal law: analytical PFP moments and KL match external Monte Carlo oracle."""

from __future__ import annotations

import math

import pytest
import torch

from bayesian_neural.core import (
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianLinear,
    BayesianReturnModel,
    NPNActivation,
    lognormal_aleatoric_moments,
)


def _sample_bayesian_linear_params(
    layer: BayesianLinear,
    n_samples: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw N independent (W, b) samples from factorized Gaussian posterior q(theta)."""
    w_std, b_std = layer.posterior_std()
    w_eps = torch.randn(
        (n_samples, layer.out_features, layer.in_features),
        generator=generator,
        dtype=layer.weight_mu.dtype,
    )
    b_eps = torch.randn(
        (n_samples, layer.out_features),
        generator=generator,
        dtype=layer.bias_mu.dtype,
    )
    return (
        layer.weight_mu.unsqueeze(0) + w_std.unsqueeze(0) * w_eps,
        layer.bias_mu.unsqueeze(0) + b_std.unsqueeze(0) * b_eps,
    )


def _gaussian_log_density(
    x: torch.Tensor,
    mean: torch.Tensor | float,
    std: torch.Tensor | float,
) -> torch.Tensor:
    std_t = torch.as_tensor(std, dtype=x.dtype, device=x.device)
    mean_t = torch.as_tensor(mean, dtype=x.dtype, device=x.device)
    z = (x - mean_t) / std_t
    return -0.5 * (math.log(2.0 * math.pi) + 2.0 * torch.log(std_t) + z.square())


def test_bayesian_linear_forward_moments_matches_mc_oracle() -> None:
    """BayesianLinear.forward_moments matches N=50,000 MC draws with & without input_variance."""
    gen = torch.Generator().manual_seed(2026)
    torch.manual_seed(2026)
    layer = BayesianLinear(6, 3, prior_std=0.25, rho_init=-2.0, std_floor=1e-4)
    with torch.no_grad():
        layer.weight_mu.copy_(torch.randn(3, 6, generator=gen) * 0.4)
        layer.bias_mu.copy_(torch.randn(3, generator=gen) * 0.3)

    x_mean = torch.randn(4, 6, generator=gen) * 0.9
    x_var = torch.rand(4, 6, generator=gen) * 0.5 + 0.05

    n_samples = 50_000
    w_draws, b_draws = _sample_bayesian_linear_params(layer, n_samples, gen)

    # Deterministic input case (input_variance=None).
    mc_det = torch.einsum("bi,noi->nbo", x_mean, w_draws) + b_draws.unsqueeze(1)
    an_mean_det, an_var_det = layer.forward_moments(x_mean)
    torch.testing.assert_close(an_mean_det, mc_det.mean(dim=0), rtol=0.02, atol=0.01)
    torch.testing.assert_close(an_var_det, mc_det.var(dim=0, unbiased=False), rtol=0.03, atol=0.01)

    # Uncertain independent Gaussian input case (input_variance != None).
    x_draws = x_mean.unsqueeze(0) + x_var.sqrt().unsqueeze(0) * torch.randn(
        (n_samples, *x_mean.shape), generator=gen
    )
    mc_unc = torch.einsum("nbi,noi->nbo", x_draws, w_draws) + b_draws.unsqueeze(1)
    an_mean_unc, an_var_unc = layer.forward_moments(x_mean, x_var)
    torch.testing.assert_close(an_mean_unc, mc_unc.mean(dim=0), rtol=0.02, atol=0.01)
    torch.testing.assert_close(an_var_unc, mc_unc.var(dim=0, unbiased=False), rtol=0.03, atol=0.015)


@pytest.mark.parametrize(
    ("r", "q", "tau", "alpha"),
    [
        (1.0, 2.0, 1.0, 0.0),
        (1.0, 2.0, 1.0, 0.15),
        (0.5, 1.5, 1.4, 0.25),
    ],
)
def test_npn_activation_forward_moments_matches_mc_oracle(
    r: float, q: float, tau: float, alpha: float
) -> None:
    """NPNActivation.forward_moments matches N=60,000 external Gaussian draws."""
    gen = torch.Generator().manual_seed(31)
    act = NPNActivation(r=r, q=q, tau=tau, alpha=alpha)
    mean = torch.tensor([-2.2, -0.7, 0.0, 0.9, 2.8])
    var = torch.tensor([0.08, 0.35, 1.1, 2.2, 0.7])

    z = mean.unsqueeze(0) + var.sqrt().unsqueeze(0) * torch.randn(
        (60_000, len(mean)), generator=gen
    )
    mc_vals = act(z)

    an_mean, an_var = act.forward_moments(mean, var)
    torch.testing.assert_close(an_mean, mc_vals.mean(dim=0), rtol=0.02, atol=0.015)
    torch.testing.assert_close(an_var, mc_vals.var(dim=0, unbiased=False), rtol=0.03, atol=0.02)

    det_mean, det_var = act.forward_moments(mean, None)
    torch.testing.assert_close(det_mean, act(mean))
    assert torch.equal(det_var, torch.zeros_like(mean))


def _mc_trunk_forward(
    model: BayesianReturnModel,
    win_inputs: torch.Tensor,
    n_samples: int,
    generator: torch.Generator,
    *,
    input_variance: torch.Tensor | None = None,
) -> torch.Tensor:
    """External MC forward evaluation through trunk bnn_layers (test oracle only)."""
    if input_variance is None:
        x = win_inputs.unsqueeze(0).expand(n_samples, -1, -1, -1)
    else:
        x = win_inputs.unsqueeze(0) + input_variance.sqrt().unsqueeze(0) * torch.randn(
            (n_samples, *win_inputs.shape), generator=generator
        )
    h = model._bound_inputs(x).flatten(2)
    last_idx = len(model.bnn_layers) - 1
    for idx, layer in enumerate(model.bnn_layers):
        assert isinstance(layer, BayesianLinear)
        w, b = _sample_bayesian_linear_params(layer, n_samples, generator)
        h = torch.einsum("nbi,noi->nbo", h, w) + b.unsqueeze(1)
        if idx < last_idx:
            h = model.activation(h)
    return h


def test_kl_divergence_and_lognormal_aleatoric_match_mc_oracle() -> None:
    """Analytical KL and 11-node GH aleatoric moments match N=50,000 external MC draws."""
    gen = torch.Generator().manual_seed(55)
    torch.manual_seed(55)

    # 1) Standard prior KL and concept-prior KL vs E_q[log q(theta) - log p(theta)].
    layer = BayesianLinear(4, 2, prior_std=0.35, rho_init=-1.5, bias_prior_std=0.8)
    with torch.no_grad():
        layer.weight_mu.copy_(torch.randn(2, 4, generator=gen) * 0.4)
        layer.bias_mu.copy_(torch.randn(2, generator=gen) * 0.3)

    prior_mean = torch.full((2, 4), 0.25)
    prior_std_map = torch.tensor([[0.2, 0.3, 0.4, 0.5], [0.5, 0.4, 0.3, 0.2]])
    concept_layer = BayesianLinear(
        4,
        2,
        prior_std=0.35,
        rho_init=-1.5,
        bias_prior_std=0.8,
        prior_mean=prior_mean,
        prior_std_map=prior_std_map,
    )
    with torch.no_grad():
        concept_layer.weight_mu.copy_(torch.randn(2, 4, generator=gen) * 0.4)
        concept_layer.bias_mu.copy_(torch.randn(2, generator=gen) * 0.3)

    n_samples = 50_000
    for mod, p_mean, p_std in (
        (layer, torch.zeros(2, 4), torch.full((2, 4), 0.35)),
        (concept_layer, prior_mean, prior_std_map),
    ):
        w_std, b_std = mod.posterior_std()
        w_draws, b_draws = _sample_bayesian_linear_params(mod, n_samples, gen)
        log_q = _gaussian_log_density(w_draws, mod.weight_mu, w_std).sum(
            dim=(1, 2)
        ) + _gaussian_log_density(b_draws, mod.bias_mu, b_std).sum(dim=1)
        log_p = _gaussian_log_density(w_draws, p_mean, p_std).sum(
            dim=(1, 2)
        ) + _gaussian_log_density(b_draws, 0.0, mod.bias_prior_std).sum(dim=1)
        mc_kl = (log_q - log_p).mean()
        an_kl = mod.kl_divergence()
        torch.testing.assert_close(an_kl, mc_kl, rtol=0.02, atol=0.1)

    # 2) Lognormal aleatoric variance head: GH11 vs N=60,000 draws.
    raw_mean = torch.tensor([-3.0, -0.5, 0.5, 2.5])
    raw_var = torch.tensor([0.1, 0.8, 2.0, 4.0])
    log_min = -6.0
    log_range = 10.0
    var_floor = 1e-6

    u = raw_mean.unsqueeze(0) + raw_var.sqrt().unsqueeze(0) * torch.randn(
        (60_000, len(raw_mean)), generator=gen
    )
    sig_u = torch.sigmoid(u)
    log_var_u = log_min + log_range * sig_u
    ale_u = var_floor + torch.exp(log_var_u)

    an_ale, an_var_log_var = lognormal_aleatoric_moments(
        raw_mean,
        raw_var,
        log_min=log_min,
        log_range=log_range,
        variance_floor=var_floor,
        return_var_log_var=True,
    )
    torch.testing.assert_close(an_ale, ale_u.mean(dim=0), rtol=0.02, atol=0.02)
    torch.testing.assert_close(
        an_var_log_var, log_var_u.var(dim=0, unbiased=False), rtol=0.03, atol=0.03
    )


def test_two_and_three_layer_pfp_matches_mc_oracle() -> None:
    """2-layer and 3-layer analytical PFP moments match N=45,000 external MC draws."""
    gen = torch.Generator().manual_seed(99)
    torch.manual_seed(99)

    # 1) 2-layer PFP with uncertain inputs (exercises penultimate off-diagonal covariance).
    model_2l = BayesianReturnModel(
        window_size=2,
        num_features=3,
        hidden_sizes=(10,),
        use_summary_skip=False,
        prior_std=0.25,
        rho_init=-2.8,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    model_2l.eval()
    x2 = torch.randn((3, 2, 3), generator=gen) * 0.8
    x2_var = torch.rand((3, 2, 3), generator=gen) * 0.25 + 0.05

    for var_arg in (None, x2_var):
        mc_raw = _mc_trunk_forward(model_2l, x2, 45_000, gen, input_variance=var_arg)
        mc_mean = mc_raw[:, :, 0].mean(dim=0)
        mc_epi = mc_raw[:, :, 0].var(dim=0, unbiased=False)
        mc_ale = (
            model_2l.variance_floor
            + torch.exp(LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * torch.sigmoid(mc_raw[:, :, 1]))
        ).mean(dim=0)
        mc_tot = mc_ale + mc_epi

        out = model_2l.predict(x2, input_variance=var_arg)
        torch.testing.assert_close(out.mean, mc_mean, rtol=0.04, atol=0.01)
        torch.testing.assert_close(out.epistemic_variance, mc_epi, rtol=0.06, atol=0.005)
        torch.testing.assert_close(out.aleatoric_variance, mc_ale, rtol=0.04, atol=0.02)
        torch.testing.assert_close(out.total_variance, mc_tot, rtol=0.04, atol=0.02)

    # 2) 3-layer PFP (Layer0 -> NPN -> Layer1 -> NPN + 24x24 Weierstrass+Stein -> Layer2).
    model_3l = BayesianReturnModel(
        window_size=2,
        num_features=4,
        hidden_sizes=(24, 16),
        use_summary_skip=False,
        prior_std=0.20,
        rho_init=-3.0,
        stein_alpha=0.10,
        input_leak=0.05,
    )
    model_3l.eval()
    x3 = torch.randn((3, 2, 4), generator=gen) * 0.7
    mc_raw_3l = _mc_trunk_forward(model_3l, x3, 45_000, gen)
    mc_mean_3l = mc_raw_3l[:, :, 0].mean(dim=0)
    mc_epi_3l = mc_raw_3l[:, :, 0].var(dim=0, unbiased=False)
    mc_ale_3l = (
        model_3l.variance_floor
        + torch.exp(LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * torch.sigmoid(mc_raw_3l[:, :, 1]))
    ).mean(dim=0)

    out_3l = model_3l.predict(x3)
    torch.testing.assert_close(out_3l.mean, mc_mean_3l, rtol=0.05, atol=0.01)
    torch.testing.assert_close(out_3l.epistemic_variance, mc_epi_3l, rtol=0.08, atol=0.005)
    torch.testing.assert_close(out_3l.aleatoric_variance, mc_ale_3l, rtol=0.05, atol=0.02)
