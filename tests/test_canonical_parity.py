"""Parity with the audited crypto-updown canonical probabilistic primitives."""
from pathlib import Path
import sys

import torch

CANONICAL = Path('/Users/avion/Documents.nosync/programming/deepLearning/crypto-updown-predictor')
if not CANONICAL.exists():
    raise RuntimeError(f'canonical BNN checkout missing: {CANONICAL}')
sys.path.append(str(CANONICAL))

from bnn.models.layers import (  # noqa: E402
    NPNActivation as CanonicalNPN,
    StudentTPricer as CanonicalPricer,
    VariationalLayer as CanonicalLayer,
    _npn_moments as canonical_npn_moments,
    BNNSigmaBase as CanonicalBNNSigma,
)

from src.models import BNN, NPNActivation, VariationalLayer, npn_moments
from src.probabilistic import StudentTPricer, student_t_nll


def test_npn_activation_and_moments_match_canonical():
    mean = torch.tensor([-.7, 0., 1.3])
    var = torch.tensor([.02, .4, 2.])
    torch.testing.assert_close(NPNActivation()(mean), CanonicalNPN()(mean))
    local = npn_moments(mean, var)
    canonical = canonical_npn_moments(mean, var)
    torch.testing.assert_close(local[0], canonical[0])
    torch.testing.assert_close(local[1], canonical[1], atol=2e-7, rtol=2e-6)


def test_variational_linear_pfp_and_kl_match_canonical_identical_weights():
    torch.manual_seed(12)
    local = VariationalLayer(4, 3, prior_std=.4, rho_init=-2.3)
    canonical = CanonicalLayer(4, 3, prior_std=.4, rho_init=-2.3)
    canonical.load_state_dict(local.state_dict(), strict=False)
    mean = torch.randn(5, 4)
    var = torch.rand(5, 4)
    local_m, local_v = local.forward_probabilistic(mean, var)
    canonical_m, canonical_v = canonical.forward_probabilistic(mean, var)
    torch.testing.assert_close(local_m, canonical_m)
    torch.testing.assert_close(local_v, canonical_v)
    torch.testing.assert_close(local.kl_divergence(), canonical.kl_divergence())


def test_student_t_pricer_values_and_gradients_match_canonical():
    local = StudentTPricer(3.0)
    canonical = CanonicalPricer(3.0)
    sigma_l = torch.tensor([.001, .01, .1], requires_grad=True)
    mu_l = torch.tensor([-.002, 0., .003], requires_grad=True)
    lm_l = torch.tensor([-.01, 0., .02], requires_grad=True)
    tte = torch.tensor([5., 30., 300.])
    nu_l = torch.tensor(4.2, requires_grad=True)
    p_l = local(sigma_l, lm_l, tte, mu=mu_l, nu=nu_l)

    sigma_c = sigma_l.detach().clone().requires_grad_()
    mu_c = mu_l.detach().clone().requires_grad_()
    lm_c = lm_l.detach().clone().requires_grad_()
    nu_c = nu_l.detach().clone().requires_grad_()
    p_c = canonical(sigma_c, lm_c, tte, mu=mu_c, nu=nu_c)
    torch.testing.assert_close(p_l, p_c, atol=2e-7, rtol=2e-6)
    grads_l = torch.autograd.grad(p_l.sum(), (sigma_l, mu_l, lm_l, nu_l))
    grads_c = torch.autograd.grad(p_c.sum(), (sigma_c, mu_c, lm_c, nu_c))
    for actual, expected in zip(grads_l, grads_c):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_bnn_return_probability_matches_canonical_pricer_limiting_case():
    horizon = 12.
    model = BNN(
        window_size=2, bnn_sizes=[5, 2], num_features=2,
        horizon_steps=horizon, student_t_df=4.0,
    )
    mean = torch.tensor([[.0003], [-.0002], [0.]])
    raw_scale = torch.tensor([[.2], [-.4], [0.]])
    distribution = model._return_distribution(mean, torch.zeros_like(mean), raw_scale)
    per_step_std = torch.sqrt(distribution['aleatoric_var'] / horizon).squeeze(-1)
    canonical = CanonicalPricer(3.0)
    expected = canonical(
        per_step_std,
        torch.zeros(3),
        torch.full((3,), 5. * horizon),
        mu=mean.squeeze(-1),
        nu=model.student_t_df(),
    )
    torch.testing.assert_close(distribution['p_up'].squeeze(-1), expected, atol=3e-6, rtol=3e-5)
    assert torch.equal(distribution['p_down'], 1.0 - distribution['p_up'])


def test_predict_mu_pfp_matches_canonical_bnn_on_identical_mapped_weights():
    """Delayed location head is canonical BNNSigma predict_mu=True semantics."""
    torch.manual_seed(44)
    canonical = CanonicalBNNSigma(
        input_dim=6, hidden_sizes=[5], prior_std=.2, rho_init=-2.,
        activation='npn', predict_mu=True, aleatoric_head=False,
    )
    local = BNN(
        window_size=3, num_features=2, bnn_sizes=[5, 2],
        prior_std=.2, rho_init=-2., horizon_steps=1, predict_mu=True,
    )
    local.bnn_layers[0].load_state_dict(canonical.bnn_layers[0].state_dict())
    with torch.no_grad():
        # Canonical slots are [log_sigma, mu]; delayed compatibility slots are
        # [mu, raw_scale]. Map the canonical mu posterior exactly.
        for local_name, canonical_name in (
            ('weight_mu', 'weight_mu'), ('weight_rho', 'weight_rho'),
        ):
            getattr(local.bnn_layers[1], local_name)[0].copy_(
                getattr(canonical.bnn_layers[1], canonical_name)[1]
            )
        for local_name, canonical_name in (
            ('bias_mu', 'bias_mu'), ('bias_rho', 'bias_rho'),
        ):
            getattr(local.bnn_layers[1], local_name)[0].copy_(
                getattr(canonical.bnn_layers[1], canonical_name)[1]
            )
    x = torch.randn(9, 3, 2)
    _, _, canonical_mean, canonical_var = canonical._pfp_moments_core(x)
    local_output = local.forward_pfp_train(x)
    torch.testing.assert_close(local_output['location'].squeeze(-1), canonical_mean[:, 1])
    torch.testing.assert_close(local_output['epistemic_var'].squeeze(-1), canonical_var[:, 1])
    assert canonical.predict_mu and local.predict_mu


def test_student_t_predictive_likelihood_trains_all_rho_and_df():
    torch.manual_seed(5)
    model = BNN(window_size=3, bnn_sizes=[7, 4, 2], num_features=2, horizon_steps=6)
    output = model.forward_pfp_train(torch.randn(16, 3, 2))
    loss = student_t_nll(
        output['location'].squeeze(-1), output['student_t_scale'].squeeze(-1),
        output['student_t_df'], torch.randn(16),
    )
    loss.backward()
    grads = {
        name: parameter.grad for name, parameter in model.named_parameters()
        if 'rho' in name or name == 'nu_raw'
    }
    assert grads and all(value is not None for value in grads.values())
    assert all(torch.isfinite(value).all() for value in grads.values())
    assert all(value.abs().sum() > 0 for value in grads.values())


def test_probability_monotonicity_scale_and_horizon_contract():
    model = BNN(window_size=1, bnn_sizes=[2], num_features=1, horizon_steps=4)
    raw = torch.zeros(1, 1)
    zero_var = torch.zeros(1, 1)
    negative = model._return_distribution(torch.tensor([[-.1]]), zero_var, raw)
    atm = model._return_distribution(torch.zeros(1, 1), zero_var, raw)
    positive = model._return_distribution(torch.tensor([[.1]]), zero_var, raw)
    assert negative['p_up'].item() < .5
    assert atm['p_up'].item() == .5
    assert positive['p_up'].item() > .5
    assert positive['location'].item() == torch.tensor(.4).item()
    inferred = model.predict_with_pfp(torch.zeros(1, 1, 1))
    torch.testing.assert_close(
        inferred['pred_interval_95']['lower'],
        inferred['location'] - 1.96 * inferred['total_std'],
    )
