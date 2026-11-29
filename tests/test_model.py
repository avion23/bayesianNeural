"""Model architecture invariants: depth config, OOD shock scaling, variance skip, precompute parity."""

from __future__ import annotations

import pytest
import torch

from bayesian_neural.config import RunConfig
from bayesian_neural.model import (
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianReturnModel,
)
from bayesian_neural.probability import lognormal_aleatoric_moments


def test_config_hidden_sizes_and_json_roundtrip():
    cfg = RunConfig(
        hidden_sizes=(24, 12, 6),
        selection_val_tail_fraction=0.5,
        loss_mode="elbo_student_t",
        effective_sample_size=120.0,
    )
    rt = RunConfig.from_dict(cfg.to_dict())
    assert rt == cfg

    model = BayesianReturnModel(
        window_size=4, num_features=6, hidden_sizes=(24, 12, 6)
    )
    assert len(model.bnn_layers) == 4
    out = model.predict(torch.randn(5, 4, 6))
    assert out.mean.shape == (5,) and torch.all(out.total_variance > 0.0)

    for bad in ((), (0,), (-4, 8)):
        with pytest.raises(ValueError):
            RunConfig(hidden_sizes=bad)
    for bad_frac in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            RunConfig(selection_val_tail_fraction=bad_frac)


def test_ood_shock_widens_epistemic_variance_monotonically():
    torch.manual_seed(17)
    train_x = torch.randn(256, 6, 6) + 0.5
    model = BayesianReturnModel(
        window_size=6, num_features=6, hidden_sizes=(16, 8), stein_alpha=0.10
    )
    model.fit_summary_whitening(train_x)
    model.eval()

    anchor = train_x[0:1]
    direction = torch.randn_like(anchor)
    direction = direction / direction.norm()
    epis = [
        float(model.predict(anchor + s * direction).epistemic_variance.item())
        for s in (0.0, 2.0, 6.0, 15.0, 40.0)
    ]
    assert all(b > a for a, b in zip(epis, epis[1:]))

    # Even without summary_skip, Stein linear slope prevents trunk epistemic collapse at OOD tails.
    trunk = BayesianReturnModel(
        window_size=6,
        num_features=6,
        hidden_sizes=(16, 8),
        use_summary_skip=False,
        stein_alpha=0.15,
        input_leak=0.05,
    )
    trunk.eval()
    unit = torch.ones_like(anchor)
    trunk_epis = [
        float(trunk.predict(s * unit).epistemic_variance.item())
        for s in (10.0, 20.0, 50.0, 100.0)
    ]
    assert all(b > a for a, b in zip(trunk_epis, trunk_epis[1:]))


def test_variance_skip_exact_shift_and_precomputed_parity():
    torch.manual_seed(3)
    base = BayesianReturnModel(window_size=3, num_features=8)
    skip = BayesianReturnModel(window_size=3, num_features=8, variance_skip=(0, 3))
    skip.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        skip.variance_skip_weight.copy_(torch.tensor([0.7, -1.3]))

    x = torch.randn(9, 3, 8)
    base_mean, base_var = base._moments(x)
    out = skip.predict(x)
    shift = x[:, -1, [0, 3]] @ skip.variance_skip_weight
    expected_ale, _ = lognormal_aleatoric_moments(
        base_mean[:, 1] + shift,
        base_var[:, 1],
        log_min=LOG_VARIANCE_MIN,
        log_range=LOG_VARIANCE_RANGE,
        variance_floor=base.variance_floor,
    )
    assert torch.equal(out.mean, base_mean[:, 0])
    assert torch.equal(out.epistemic_variance, base_var[:, 0])
    assert torch.equal(out.aleatoric_variance, expected_ale)

    # PrecomputedInputs matches direct forward even with variance_skip active.
    skip.eval()
    pre = skip.forward_precomputed(skip.precompute_inputs(x))
    torch.testing.assert_close(pre.mean, out.mean)
    torch.testing.assert_close(pre.aleatoric_variance, out.aleatoric_variance)
    torch.testing.assert_close(pre.epistemic_variance, out.epistemic_variance)
