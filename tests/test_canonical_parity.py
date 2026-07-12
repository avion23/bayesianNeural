"""Parity with the audited crypto-updown canonical probabilistic primitives."""
from pathlib import Path
import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import t as scipy_t

from canonical_bnn.core import (
    CANONICAL_BNN_API_VERSION,
    NPNActivation as CanonicalNPN,
    VariationalLayer as CanonicalLayer,
    npn_moments as canonical_npn_moments,
)

from src.models import BNN, NPNActivation, VariationalLayer, npn_moments
from src.probabilistic import student_t_crps_numpy, student_t_nll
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


def test_vendored_canonical_source_manifest_prevents_silent_drift():
    import hashlib

    root = Path(__file__).parents[1] / "canonical_bnn"
    entries = [line.split() for line in (root / "MANIFEST.sha256").read_text().splitlines()]
    assert CANONICAL_BNN_API_VERSION == "1.0"
    for expected, relative in entries:
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected


def test_project_models_are_canonical_reexports_and_checkpoint_schema_is_stable():
    assert NPNActivation is CanonicalNPN
    assert VariationalLayer is CanonicalLayer
    model = BNN(window_size=2, num_features=2, bnn_sizes=[3, 2])
    keys = set(model.state_dict())
    assert "bnn_layers.0.weight_mu" in keys
    assert "bnn_layers.1.bias_rho" in keys
    restored = BNN(window_size=2, num_features=2, bnn_sizes=[3, 2])
    restored.load_state_dict(model.state_dict(), strict=True)
    assert set(restored.state_dict()) == keys


def test_canonical_layer_full_module_pickle_round_trip():
    import io

    layer = VariationalLayer(3, 2, prior_std=0.4)
    payload = io.BytesIO()
    torch.save(layer, payload)
    payload.seek(0)
    restored = torch.load(payload, weights_only=False)
    assert type(restored) is CanonicalLayer
    torch.testing.assert_close(restored.prior_log_var, layer.prior_log_var)
