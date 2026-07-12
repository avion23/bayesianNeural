"""Parity with the audited crypto-updown canonical probabilistic primitives."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import t as scipy_t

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
from src.probabilistic import StudentTPricer, student_t_crps_numpy, student_t_nll
from src.student_t_math import _student_t_cdf_general, student_t_quantile
from src.training.config import get_default_config, return_horizon_factors, validate_config


def test_npn_activation_and_moments_match_canonical():
    mean = torch.tensor([-.7, 0., 1.3])
    var = torch.tensor([.02, .4, 2.])
    torch.testing.assert_close(NPNActivation()(mean), CanonicalNPN()(mean))
    local = npn_moments(mean, var)
    canonical = canonical_npn_moments(mean, var)
    torch.testing.assert_close(local[0], canonical[0])
    # The local implementation uses an expm1 factorization to retain tiny
    # float32 variances; the canonical direct subtraction loses a few ulps.
    torch.testing.assert_close(local[1], canonical[1], atol=4e-7, rtol=2e-5)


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
    q95 = student_t_quantile(.975, inferred['student_t_df'])
    torch.testing.assert_close(inferred['pred_interval_95']['lower'],
                               inferred['location'] - q95 * inferred['student_t_scale'])


def test_student_t_quantiles_and_crps_match_deterministic_scipy_reference():
    for df in (2.01, 3.0, 10.0, 1000.0):
        actual_q = student_t_quantile(.975, torch.tensor(df, dtype=torch.float64))
        assert actual_q.item() == pytest.approx(scipy_t.ppf(.975, df), rel=2e-9)
    df, target = 4.2, .7
    actual = student_t_crps_numpy(0.0, 1.0, df, target).item()
    reference = (
        quad(lambda x: scipy_t.cdf(x, df) ** 2, -np.inf, target)[0]
        + quad(lambda x: (1.0 - scipy_t.cdf(x, df)) ** 2, target, np.inf)[0]
    )
    assert actual == pytest.approx(reference, rel=2e-10)


def test_aggregate_normalized_target_is_not_accumulated_twice():
    location, variance = return_horizon_factors({
        'target_mode': 'delayed_reward', 'horizon': 3, 'gamma': .5,
        'target_parameterization': 'aggregate_normalized',
    })
    assert location == pytest.approx(1.0)
    assert variance == pytest.approx(1.0)
    model = BNN(window_size=1, bnn_sizes=[2], num_features=1,
                horizon_steps=location, horizon_variance_steps=variance)
    dist = model._return_distribution(torch.ones(1, 1), torch.ones(1, 1),
                                      torch.zeros(1, 1))
    assert dist['location'].item() == pytest.approx(location)
    assert dist['epistemic_var'].item() == pytest.approx(location ** 2)


def test_delayed_reward_is_default_and_can_be_disabled_explicitly():
    config = get_default_config()
    assert config['target_mode'] == 'delayed_reward'
    assert return_horizon_factors(config) == pytest.approx((1.0, 1.0))

    config['allow_discounted_return_target'] = False
    with pytest.raises(ValueError, match='internally derived discounted sum'):
        validate_config(config)
    config['allow_discounted_return_target'] = True
    assert validate_config(config)['target_mode'] == 'delayed_reward'


def test_target_parameterization_is_validated_and_legacy_per_step_is_preserved():
    config = get_default_config()
    config["target_parameterization"] = "typo"
    with pytest.raises(ValueError, match="target_parameterization"):
        validate_config(config)

    assert return_horizon_factors({
        "target_mode": "delayed_reward", "horizon": 3, "gamma": 0.5,
        "target_parameterization": "per_step",
    }) == pytest.approx((1.75, 1.3125))

def test_binary_and_volatility_targets_are_rejected_as_return_distributions():
    for mode in ('direction', 'reversal', 'magnitude_reversal', 'volatility'):
        config = get_default_config()
        config['target_mode'] = mode
        with pytest.raises(ValueError, match='not conditional return distributions'):
            validate_config(config)


def test_training_rejects_missing_scale_head():
    config = get_default_config()
    config['likelihood'] = 'mse'
    with pytest.raises(ValueError, match='positive scale head'):
        validate_config(config)


def test_large_df_student_t_cdf_is_finite_for_extreme_standardized_returns():
    """The Gaussian-limit branch must not evaluate the indeterminate inf*0."""
    standardized = torch.tensor(
        [-torch.finfo(torch.float32).max, -1e20, -12.0, 0.0, 12.0, 1e20,
         torch.finfo(torch.float32).max]
    )
    probability = _student_t_cdf_general(standardized, torch.tensor(1001.0))

    assert torch.isfinite(probability).all()
    assert torch.all((probability >= 0.0) & (probability <= 1.0))
    assert torch.all(probability[1:] >= probability[:-1])
    assert probability[0].item() == 0.0
    assert probability[-1].item() == 1.0


def test_large_df_student_t_cdf_retains_finite_gradients_in_informative_region():
    standardized = torch.tensor([-3.0, 0.0, 3.0], requires_grad=True)
    df = torch.tensor(1001.0, requires_grad=True)
    probability = _student_t_cdf_general(standardized, df)
    probability.sum().backward()

    assert torch.isfinite(standardized.grad).all()
    assert torch.isfinite(df.grad)
    assert torch.all(standardized.grad > 0.0)


def test_large_df_student_t_cdf_extreme_tail_backward_is_finite():
    standardized = torch.tensor([-1e20, 1e20], requires_grad=True)
    df = torch.tensor(1001.0, requires_grad=True)

    _student_t_cdf_general(standardized, df).sum().backward()

    assert torch.isfinite(standardized.grad).all()
    assert torch.isfinite(df.grad)
