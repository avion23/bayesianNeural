"""Core analytical BNN math: Stein-Weierstrass moments, GH11 variance head, ELBOs, EB, fair value."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bayesian_neural.core import (
    BayesianLinear,
    BayesianReturnModel,
    RunConfig,
    elbo_gaussian_crps,
    elbo_gaussian_nll,
    elbo_student_t_nll,
    gaussian_crps,
    gaussian_kl_divergence,
    gaussian_nll,
    hybrid_gaussian_elbo_nll,
    lognormal_aleatoric_moments,
    npn_moments,
    npn_moments_and_offdiag_utri,
    npn_offdiag_covariance,
    predictive_gaussian_nll,
    predictive_nll_crps_hybrid,
    predictive_qlike_penalty,
    predictive_student_t_nll_loss,
)
from bayesian_neural.core.probability import _GH7_CACHE, _GH11_CACHE
from bayesian_neural.engine import train_model
from bayesian_neural.market import MarketSeries, prepare_data
from bayesian_neural.pricing import prob_up


def test_bayesian_linear_moments_kl_and_eb_bias_consistency():
    layer = BayesianLinear(4, 2, prior_std=0.2, rho_init=-4.0, std_floor=1e-4, bias_prior_std=None)
    explicit = BayesianLinear(
        4, 2, prior_std=0.2, rho_init=-4.0, std_floor=1e-4, bias_prior_std=1.0
    )
    with torch.no_grad():
        for mod in (layer, explicit):
            mod.weight_mu.fill_(0.05)
            mod.weight_rho.fill_(-4.0)
            mod.bias_mu.fill_(2.5)
            mod.bias_rho.fill_(-4.0)

    x = torch.randn(16, 4)
    mean, var = layer.forward_moments(x, torch.full_like(x, 0.25))
    assert mean.shape == (16, 2) and var.shape == (16, 2)
    assert torch.all(var > 0.0)
    assert float(layer.kl_divergence().detach()) > 0.0

    # Shared-prior EB includes bias moments; explicit-bias EB leaves bias_prior_std fixed.
    std_shared = layer.eb_update(beta=1.0)
    std_explicit = explicit.eb_update(beta=1.0)
    assert std_shared > std_explicit
    assert layer.bias_prior_std == pytest.approx(std_shared)
    assert explicit.bias_prior_std == pytest.approx(1.0)

    # Non-zero concept prior mean shifts KL minimum to prior_mean.
    prior_mean = torch.full((2, 4), 0.3)
    prior_std_map = torch.full((2, 4), 0.25)
    concept = BayesianLinear(
        4,
        2,
        prior_std=0.2,
        rho_init=-4.0,
        std_floor=1e-4,
        prior_mean=prior_mean,
        prior_std_map=prior_std_map,
    )
    with torch.no_grad():
        concept.weight_mu.copy_(prior_mean)
    kl_at_prior = float(concept.kl_divergence().detach())
    with torch.no_grad():
        concept.weight_mu.zero_()
    assert float(concept.kl_divergence().detach()) > kl_at_prior


def test_stein_weierstrass_unary_and_bivariate_match_mc():
    gen = torch.Generator().manual_seed(11)
    alpha, r, q, tau = 0.15, 1.0, 2.0, 1.0
    mu = torch.tensor([-2.5, -0.4, 0.0, 1.2, 4.0])
    var = torch.tensor([0.05, 0.4, 1.2, 2.5, 0.8])
    z = mu.unsqueeze(0) + var.sqrt().unsqueeze(0) * torch.randn((80_000, len(mu)), generator=gen)
    f_z = alpha * z + r - q * torch.exp(-0.5 * tau * z.square())
    m_hat, v_hat = npn_moments(mu, var, r=r, q=q, tau=tau, alpha=alpha)
    torch.testing.assert_close(m_hat, f_z.mean(0), rtol=0.02, atol=0.015)
    torch.testing.assert_close(v_hat, f_z.var(0, unbiased=False), rtol=0.03, atol=0.02)

    # Bivariate covariance via Stein's lemma + Weierstrass bivariate Gaussian integral.
    d = 5
    a = torch.randn((d, d), generator=gen) * 0.45
    cov = a @ a.T + 0.25 * torch.eye(d)
    mu_b = torch.randn((1, d), generator=gen)
    var_b = cov.diag().unsqueeze(0)
    samples = torch.distributions.MultivariateNormal(mu_b.squeeze(0), covariance_matrix=cov).sample(
        (100_000,)
    )
    f_s = alpha * samples + r - q * torch.exp(-0.5 * tau * samples.square())
    mc_cov = ((f_s - f_s.mean(0)).T @ (f_s - f_s.mean(0))) / len(f_s)
    diag_idx = torch.arange(d)
    mc_cov[diag_idx, diag_idx] = 0.0

    offdiag = npn_offdiag_covariance(
        mu_b, var_b, cov.unsqueeze(0), q=q, tau=tau, alpha=alpha
    ).squeeze(0)
    torch.testing.assert_close(offdiag, mc_cov, rtol=0.05, atol=0.02)


def test_upper_triangular_hadamard_matches_dense_formula():
    torch.manual_seed(23)
    batch, d_prev, d_pen, d_out = 12, 64, 32, 2
    prev_var = torch.rand(batch, d_prev) * 0.5
    w_mu = torch.randn(d_pen, d_prev) * 0.2
    w_out = torch.randn(d_out, d_pen) * 0.2
    z_mean = torch.randn(batch, d_pen)
    z_var = torch.rand(batch, d_pen) * 0.8 + 0.05

    # Dense reference.
    scaled_v = prev_var.unsqueeze(1) * w_mu.unsqueeze(0)
    cov_z_dense = torch.matmul(scaled_v, w_mu.T)
    dense_m, dense_v = npn_moments(z_mean, z_var, r=1.0, q=2.0, tau=1.0, alpha=0.10)
    dense_offdiag = npn_offdiag_covariance(z_mean, z_var, cov_z_dense, q=2.0, tau=1.0, alpha=0.10)
    cw = torch.matmul(dense_offdiag, w_out.T)
    dense_proj = (cw * w_out.T.unsqueeze(0)).sum(dim=1)

    # Upper-triangular Hadamard path.
    tri = torch.triu_indices(d_pen, d_pen, offset=1)
    idx_i, idx_j = tri[0], tri[1]
    p_utri = w_mu[idx_i] * w_mu[idx_j]
    cov_z_utri = F.linear(prev_var, p_utri)
    utri_m, utri_v, cov_utri = npn_moments_and_offdiag_utri(
        z_mean, z_var, cov_z_utri, idx_i, idx_j, r=1.0, q=2.0, tau=1.0, alpha=0.10
    )
    utri_proj = 2.0 * F.linear(cov_utri, w_out[:, idx_i] * w_out[:, idx_j])

    torch.testing.assert_close(utri_m, dense_m, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(utri_v, dense_v, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(utri_proj, dense_proj, rtol=1e-5, atol=1e-5)


def test_gh11_aleatoric_moments_monotone_and_bounded():
    upper = 1e-6 + math.exp(4.0)
    raw_means = torch.linspace(-10.0, 10.0, 41)
    for raw_var in (0.0, 0.25, 2.0, 8.0, 25.0):
        ale, var_log = lognormal_aleatoric_moments(
            raw_means,
            torch.full_like(raw_means, raw_var),
            log_min=-6.0,
            log_range=10.0,
            variance_floor=1e-6,
            return_var_log_var=True,
        )
        ale_fast, var_none = lognormal_aleatoric_moments(
            raw_means,
            torch.full_like(raw_means, raw_var),
            log_min=-6.0,
            log_range=10.0,
            variance_floor=1e-6,
            return_var_log_var=False,
        )
        assert var_none is None
        torch.testing.assert_close(ale_fast, ale)
        assert torch.all(ale >= 1e-6) and torch.all(ale <= upper + 1e-5)
        assert torch.all(ale[1:] >= ale[:-1] - 1e-6)
        assert torch.all(var_log >= 0.0)


def test_elbo_losses_match_mc_and_exact_formulas():
    gen = torch.Generator().manual_seed(19)
    mean = torch.tensor([0.3, -0.8, 1.2])
    ale = torch.tensor([0.25, 0.64, 1.10])
    epi = torch.tensor([0.16, 0.36, 0.49])
    target = torch.tensor([0.0, -1.5, 2.4])

    # Gaussian ELBO = base NLL + 0.5 * epi / ale.
    expected_gnll = gaussian_nll(mean, ale, target) + (0.5 * epi / ale).mean()
    torch.testing.assert_close(elbo_gaussian_nll(mean, ale, epi, target), expected_gnll)

    # CRPS ELBO matches MC expectation over q(mu_W).
    mu_draws = mean.unsqueeze(0) + epi.sqrt().unsqueeze(0) * torch.randn((80_000, 3), generator=gen)
    mc_crps = gaussian_crps(
        mu_draws, ale.sqrt().unsqueeze(0).expand_as(mu_draws), target.unsqueeze(0)
    ).mean()
    torch.testing.assert_close(
        elbo_gaussian_crps(mean, ale, epi, target), mc_crps, rtol=0.01, atol=0.005
    )

    # Student-t ELBO finite & rejects df <= 2.
    assert torch.isfinite(elbo_student_t_nll(mean, ale, epi, target, df=4.5))
    with pytest.raises(ValueError, match="greater than 2"):
        elbo_student_t_nll(mean, ale, epi, target, df=2.0)


def test_fair_value_prob_up_limits_and_uncertainty_pull():
    assert prob_up(0.0, 0.01) == pytest.approx(0.5)
    p_hi = prob_up(0.02, 0.01)
    assert 0.5 < p_hi < 1.0
    assert prob_up(-0.02, 0.01) == pytest.approx(1.0 - p_hi)
    # Epistemic log-sigma uncertainty pulls extreme probabilities toward 0.5.
    p_uncertain = prob_up(0.02, 0.01, log_sigma_std=0.6)
    assert 0.5 < p_uncertain < p_hi


def test_single_layer_input_variance_propagates_offdiag_covariance():
    torch.manual_seed(7)
    model = BayesianReturnModel(
        window_size=2, num_features=3, hidden_sizes=(8,), use_summary_skip=False
    )
    x = torch.randn(4, 2, 3)
    out_det = model.predict(x)
    out_unc = model.predict(x, input_variance=torch.full_like(x, 0.5))
    assert torch.all(out_unc.epistemic_variance > out_det.epistemic_variance)


def test_predict_before_train_does_not_poison_gh_cache_with_inference_tensors():
    # Clear module caches so this test always exercises cold cache population inside inference_mode.
    _GH11_CACHE.clear()
    _GH7_CACHE.clear()

    rng = np.random.default_rng(17)
    count = 300
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=count)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    market = MarketSeries(
        np.arange(count, dtype=np.int64) * 60_000_000_000,
        open_,
        np.maximum(open_, close) * 1.001,
        np.minimum(open_, close) * 0.999,
        close,
        np.full(count, 100.0),
    )

    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8,),
        epochs=2,
        min_epochs=1,
        patience=2,
        loss_mode="elbo_student_t",
    )
    data = prepare_data(market, cfg)
    n_feat = data.train.inputs.shape[-1]
    n_stat = data.train.static_inputs.shape[-1]

    probe_model = BayesianReturnModel(
        window_size=cfg.window_size,
        num_features=n_feat,
        num_static_features=n_stat,
        hidden_sizes=cfg.hidden_sizes,
    )
    # Populate GH11 via model.predict() (@torch.inference_mode()) and GH7 inside inference_mode.
    out = probe_model.predict(
        torch.zeros(2, cfg.window_size, n_feat),
        torch.zeros(2, n_stat) if n_stat > 0 else None,
    )
    with torch.inference_mode():
        _ = elbo_student_t_nll(
            out.mean, out.aleatoric_variance, out.epistemic_variance, torch.zeros_like(out.mean)
        )

    for pair in (*_GH11_CACHE.values(), *_GH7_CACHE.values()):
        assert not pair[0].is_inference()
        assert not pair[1].is_inference()

    result = train_model(cfg, data)
    assert math.isfinite(result.test.metrics["predictive_nll_normalized"])


def test_round1_predictive_hybrid_qlike_and_free_bits_kl_laws():
    mean = torch.tensor([0.2, -0.5, 1.0], requires_grad=True)
    ale = torch.tensor([0.25, 0.36, 0.49])
    epi = torch.tensor([0.09, 0.16, 0.25], requires_grad=True)
    target = torch.tensor([2.0, -0.5, -1.0])

    # Predictive Gaussian NLL matches gaussian_nll(mean, ale + epi, target) and allows negative dL/depi.
    pred_loss = predictive_gaussian_nll(mean, ale, epi, target)
    torch.testing.assert_close(pred_loss, gaussian_nll(mean, ale + epi, target))
    (epi_grad_pred,) = torch.autograd.grad(pred_loss, epi, retain_graph=True)
    assert float(epi_grad_pred[0]) < 0.0
    (epi_grad_elbo,) = torch.autograd.grad(elbo_gaussian_nll(mean, ale, epi, target), epi)
    assert torch.all(epi_grad_elbo > 0.0)

    # Predictive Student-t NLL matches finite evaluation formula and validates df.
    t_loss = predictive_student_t_nll_loss(mean.detach(), ale, epi.detach(), target, df=4.5)
    assert torch.isfinite(t_loss)
    with pytest.raises(ValueError, match="greater than 2"):
        predictive_student_t_nll_loss(mean.detach(), ale, epi.detach(), target, df=2.0)

    # Convex hybrids interpolate their endpoints cleanly and reject invalid weights.
    torch.testing.assert_close(
        hybrid_gaussian_elbo_nll(mean.detach(), ale, epi.detach(), target, elbo_weight=0.0),
        pred_loss.detach(),
    )
    torch.testing.assert_close(
        hybrid_gaussian_elbo_nll(mean.detach(), ale, epi.detach(), target, elbo_weight=1.0),
        elbo_gaussian_nll(mean.detach(), ale, epi.detach(), target),
    )
    torch.testing.assert_close(
        predictive_nll_crps_hybrid(mean.detach(), ale, epi.detach(), target, crps_weight=0.0),
        pred_loss.detach(),
    )
    torch.testing.assert_close(
        predictive_nll_crps_hybrid(mean.detach(), ale, epi.detach(), target, crps_weight=1.0),
        elbo_gaussian_crps(mean.detach(), ale, epi.detach(), target),
    )
    with pytest.raises(ValueError, match="elbo_weight"):
        hybrid_gaussian_elbo_nll(mean.detach(), ale, epi.detach(), target, elbo_weight=1.5)
    with pytest.raises(ValueError, match="crps_weight"):
        predictive_nll_crps_hybrid(mean.detach(), ale, epi.detach(), target, crps_weight=-0.1)

    # QLIKE penalty >= 0, equals 0 at variance == (target - mean)^2, and detaches mean.
    m_det = torch.tensor([0.5, -1.0], requires_grad=True)
    y_det = torch.tensor([1.5, -3.0])
    v_exact = (y_det - m_det.detach()).square().requires_grad_(True)
    ql_zero = predictive_qlike_penalty(m_det, v_exact, y_det)
    assert float(ql_zero.detach()) == pytest.approx(0.0, abs=1e-7)
    (m_grad, v_grad) = torch.autograd.grad(ql_zero, (m_det, v_exact), allow_unused=True)
    assert m_grad is None
    assert v_grad is not None and torch.allclose(v_grad, torch.zeros_like(v_exact), atol=1e-7)

    # Free-Bits KL matches BayesianLinear.kl_divergence at 0 and zeroes sub-threshold KL gradients.
    layer = BayesianLinear(4, 3, prior_std=0.1, rho_init=-4.0, std_floor=1e-4)
    with torch.no_grad():
        layer.weight_mu.zero_()
        layer.bias_mu.zero_()
        # Set posterior_std == prior_std so unconstrained KL is ~0 for all neurons.
        layer.weight_rho.fill_(math.log(math.expm1(0.1 - 1e-4)))
        layer.bias_rho.fill_(math.log(math.expm1(0.1 - 1e-4)))
    w_std, b_std = layer.posterior_std()
    kl_zero_fb = gaussian_kl_divergence(
        layer.weight_mu,
        w_std,
        layer.bias_mu,
        b_std,
        layer._log_prior_var,
        layer._inv_prior_var,
        layer._log_bias_prior_var,
        layer._inv_bias_prior_var,
        free_bits_per_neuron=0.0,
    )
    torch.testing.assert_close(kl_zero_fb, layer.kl_divergence())
    kl_fb = gaussian_kl_divergence(
        layer.weight_mu,
        w_std,
        layer.bias_mu,
        b_std,
        layer._log_prior_var,
        layer._inv_prior_var,
        layer._log_bias_prior_var,
        layer._inv_bias_prior_var,
        free_bits_per_neuron=2.5,
    )
    assert float(kl_fb.detach()) == pytest.approx(3 * 2.5)
    (w_grad,) = torch.autograd.grad(kl_fb, layer.weight_mu)
    assert torch.equal(w_grad, torch.zeros_like(layer.weight_mu))
