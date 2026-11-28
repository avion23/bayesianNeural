"""First-principles regression tests: stochastic dominance, Stein-Weierstrass, OOD shocks, and tail losses."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from bayesian_neural import (
    BayesianReturnModel,
    MarketSeries,
    RunConfig,
    elbo_gaussian_crps,
    elbo_student_t_nll,
    prepare_data,
    train_model,
)
from bayesian_neural.model import LOG_VARIANCE_MIN, LOG_VARIANCE_RANGE, NPNActivation
from bayesian_neural.probability import (
    gaussian_crps,
    lognormal_aleatoric_moments,
    npn_moments,
    npn_offdiag_covariance,
)


def test_variance_head_stochastic_dominance_and_zero_variance_grad():
    grid = torch.linspace(-15.0, 15.0, 601)
    max_bound = 1e-6 + math.exp(LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE)
    min_bound = 1e-6 + math.exp(LOG_VARIANCE_MIN)
    for raw_var in (0.0, 0.5, 3.0, 8.0):
        var_tensor = torch.full_like(grid, raw_var)
        ale, var_lv = lognormal_aleatoric_moments(
            grid,
            var_tensor,
            log_min=LOG_VARIANCE_MIN,
            log_range=LOG_VARIANCE_RANGE,
            variance_floor=1e-6,
        )
        diffs = ale[1:] - ale[:-1]
        assert bool(torch.all(diffs >= -1e-6)), f"non-monotone at raw_var={raw_var}"
        assert float(ale.max()) <= max_bound * (1.0 + 1e-5)
        assert float(ale.min()) >= min_bound * (1.0 - 1e-5)
        assert bool(torch.all(var_lv >= 0.0))

    # Zero-variance autograd boundary must not produce NaN gradients.
    mu = torch.tensor([0.5, -1.2], requires_grad=True)
    zero_var = torch.zeros(2, requires_grad=True)
    ale0, _ = lognormal_aleatoric_moments(
        mu,
        zero_var,
        log_min=LOG_VARIANCE_MIN,
        log_range=LOG_VARIANCE_RANGE,
        variance_floor=1e-6,
    )
    ale0.sum().backward()
    assert mu.grad is not None and torch.isfinite(mu.grad).all()
    assert zero_var.grad is not None and torch.isfinite(zero_var.grad).all()


def test_stein_weierstrass_unary_and_bivariate_match_monte_carlo():
    gen = torch.Generator().manual_seed(42)
    z_mu = torch.tensor([[0.7, -0.5, 1.4]])
    corr_cov = torch.tensor(
        [[[0.60, 0.32, -0.20], [0.32, 0.85, 0.25], [-0.20, 0.25, 0.50]]]
    )
    z_var = torch.diagonal(corr_cov, dim1=-2, dim2=-1)
    chol = torch.linalg.cholesky(corr_cov[0])
    draws = z_mu + torch.randn((120_000, 3), generator=gen) @ chol.T

    for alpha in (0.10, 0.25):
        act = NPNActivation(alpha=alpha)
        p_mean, p_var = act.forward_moments(z_mu, z_var)
        p_off = npn_offdiag_covariance(z_mu, z_var, corr_cov, alpha=alpha)
        mc_acts = act(draws)
        mc_mean = mc_acts.mean(dim=0, keepdim=True)
        mc_var = mc_acts.var(dim=0, unbiased=False, keepdim=True)
        centered = mc_acts - mc_mean
        mc_cov = (centered.T @ centered) / float(len(draws))
        mc_off = mc_cov * (1.0 - torch.eye(3))
        torch.testing.assert_close(p_mean, mc_mean, rtol=0.02, atol=0.01)
        torch.testing.assert_close(p_var, mc_var, rtol=0.03, atol=0.01)
        torch.testing.assert_close(p_off[0], mc_off, rtol=0.04, atol=0.01)


def test_ood_shock_epistemic_uncertainty_grows_monotonically_with_and_without_skip():
    torch.manual_seed(7)
    train_x = torch.randn(256, 8, 6)
    model = BayesianReturnModel(
        window_size=8,
        num_features=6,
        hidden_sizes=(32, 16),
        stein_alpha=0.15,
        input_leak=0.05,
    )
    model.fit_summary_whitening(train_x)
    model.eval()

    in_dist = train_x[0:1]
    direction = torch.ones_like(in_dist)
    scales = (0.0, 3.0, 6.0, 10.0, 20.0, 50.0)

    full_epi = [
        float(model.predict(in_dist + s * direction).epistemic_variance[0].sqrt())
        for s in scales
    ]
    for prev, curr in zip(full_epi, full_epi[1:]):
        assert curr > prev, f"full-model OOD epistemic failed monotonicity: {full_epi}"

    trunk_stein = BayesianReturnModel(
        window_size=8,
        num_features=6,
        hidden_sizes=(32, 16),
        use_summary_skip=False,
        stein_alpha=0.15,
        input_leak=0.05,
    )
    trunk_pure = BayesianReturnModel(
        window_size=8,
        num_features=6,
        hidden_sizes=(32, 16),
        use_summary_skip=False,
        stein_alpha=0.0,
        input_leak=0.0,
    )
    trunk_pure.load_state_dict(trunk_stein.state_dict(), strict=True)
    trunk_stein.eval()
    trunk_pure.eval()
    tail_scales = (10.0, 20.0, 50.0, 100.0)
    trunk_epi = [
        float(trunk_stein.predict(s * direction).epistemic_variance[0].sqrt())
        for s in tail_scales
    ]
    for prev, curr in zip(trunk_epi, trunk_epi[1:]):
        assert curr > prev, f"trunk-only OOD tail epistemic collapsed: {trunk_epi}"
    pure_100 = float(trunk_pure.predict(100.0 * direction).epistemic_variance[0].sqrt())
    assert trunk_epi[-1] > pure_100


def test_single_hidden_layer_with_input_variance_propagates_offdiag_covariance():
    torch.manual_seed(11)
    model = BayesianReturnModel(
        window_size=4,
        num_features=6,
        hidden_sizes=(16,),
        stein_alpha=0.10,
        input_leak=0.05,
    )
    x = torch.randn(5, 4, 6)
    v_zero = torch.zeros_like(x)
    v_pos = torch.full_like(x, 0.25)

    out_det = model.predict(x)
    out_zero = model.predict(x, input_variance=v_zero)
    out_unc = model.predict(x, input_variance=v_pos)

    torch.testing.assert_close(out_det.mean, out_zero.mean, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        out_det.epistemic_variance, out_zero.epistemic_variance, rtol=1e-5, atol=1e-6
    )
    assert bool(torch.all(out_unc.epistemic_variance > out_det.epistemic_variance))

    with pytest.raises(ValueError, match="non-negative"):
        model.predict(x, input_variance=torch.full_like(x, -0.1))


def test_elbo_crps_student_t_and_effective_sample_size():
    gen = torch.Generator().manual_seed(19)
    mean = torch.tensor([0.3, -0.8, 1.2])
    ale_var = torch.tensor([0.25, 0.64, 1.10])
    epi_var = torch.tensor([0.16, 0.36, 0.49])
    target = torch.tensor([0.0, -1.5, 2.4])

    exact_crps = elbo_gaussian_crps(mean, ale_var, epi_var, target)
    mu_draws = mean.unsqueeze(0) + epi_var.sqrt().unsqueeze(0) * torch.randn(
        (80_000, 3), generator=gen
    )
    mc_crps = gaussian_crps(
        mu_draws, ale_var.sqrt().unsqueeze(0).expand_as(mu_draws), target.unsqueeze(0)
    ).mean()
    torch.testing.assert_close(exact_crps, mc_crps, rtol=0.01, atol=0.005)

    # Zero epistemic variance collapses elbo_gaussian_crps to ordinary gaussian_crps.
    torch.testing.assert_close(
        elbo_gaussian_crps(mean, ale_var, torch.zeros_like(epi_var), target),
        gaussian_crps(mean, ale_var.sqrt(), target).mean(),
    )
    assert torch.isfinite(elbo_student_t_nll(mean, ale_var, epi_var, target, df=4.5))
    with pytest.raises(ValueError, match="greater than 2"):
        elbo_student_t_nll(mean, ale_var, epi_var, target, df=2.0)

    # Synthetic heavy-tailed market: verify elbo_student_t, elbo_crps, and effective_sample_size.
    rng = np.random.default_rng(23)
    n = 900
    ts = np.arange(n, dtype=np.int64) * 60_000_000_000
    steps = rng.standard_t(df=3.5, size=n) * 0.003
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0015, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0015, size=n)))
    volume = rng.lognormal(mean=3.0, sigma=0.4, size=n)
    market = MarketSeries(ts, open_, high, low, close, volume)

    for loss_mode in ("elbo_student_t", "elbo_crps"):
        cfg = RunConfig(
            window_size=12,
            horizon=10,
            target_mode="delayed_return",
            hidden_sizes=(16, 8),
            epochs=6,
            min_epochs=2,
            patience=6,
            loss_mode=loss_mode,
            effective_sample_size=25.0,
        )
        data = prepare_data(market, cfg)
        res = train_model(cfg, data)
        assert math.isfinite(res.test.metrics["predictive_nll_normalized"])
    assert npn_moments(torch.tensor([1.0]), None, alpha=0.2)[0].item() != npn_moments(
        torch.tensor([1.0]), None, alpha=0.0
    )[0].item()
