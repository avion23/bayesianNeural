"""Model architecture invariants: config views, v3 separated inputs, OOD shocks, precompute parity."""

from __future__ import annotations

import pytest
import torch

from bayesian_neural.core import (
    BayesianReturnModel,
    DataConfig,
    ModelConfig,
    RunConfig,
    RuntimeConfig,
    TrainConfig,
)


def test_config_hidden_sizes_views_validation_and_json_roundtrip():
    cfg = RunConfig(
        hidden_sizes=(24, 12, 6),
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        semivariance_horizons=(15,),
        selection_val_tail_fraction=0.5,
        loss_mode="hybrid_predictive_crps",
        effective_sample_size=120.0,
    )
    rt = RunConfig.from_dict(cfg.to_dict())
    assert rt == cfg
    assert cfg.resolved_dynamic_features == 6
    assert cfg.resolved_static_features == 4
    assert isinstance(cfg.data_config, DataConfig)
    assert isinstance(cfg.model_config, ModelConfig)
    assert isinstance(cfg.train_config, TrainConfig)
    assert isinstance(cfg.runtime_config, RuntimeConfig)
    assert cfg.model_config.static_features == 4

    model = BayesianReturnModel(
        window_size=4,
        num_features=6,
        num_static_features=4,
        hidden_sizes=(24, 12, 6),
    )
    assert int(model.architecture_version.item()) == 3
    assert len(model.bnn_layers) == 4
    assert model.bnn_layers[0].in_features == 4 * 6 + 4
    out = model.predict(torch.randn(5, 4, 6), torch.randn(5, 4))
    assert out.mean.shape == (5,) and torch.all(out.total_variance > 0.0)

    for bad in ((), (0,), (-4, 8)):
        with pytest.raises(ValueError):
            RunConfig(hidden_sizes=bad)
    for bad_frac in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            RunConfig(selection_val_tail_fraction=bad_frac)
    with pytest.raises(ValueError):
        RunConfig(window_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RunConfig(rv_horizons=(5, 5))
    with pytest.raises(ValueError, match="unknown configuration keys"):
        RunConfig.from_dict({"gamma": 0.9998})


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
    assert all(b > a for a, b in zip(epis, epis[1:], strict=False))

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
        float(trunk.predict(s * unit).epistemic_variance.item()) for s in (10.0, 20.0, 50.0, 100.0)
    ]
    assert all(b > a for a, b in zip(trunk_epis, trunk_epis[1:], strict=False))


def test_separated_static_precomputed_parity_and_kl_sharing():
    torch.manual_seed(3)
    train_win = torch.randn(64, 5, 6)
    train_static = torch.randn(64, 4)
    model = BayesianReturnModel(
        window_size=5, num_features=6, num_static_features=4, hidden_sizes=(16, 8)
    )
    model.fit_summary_whitening(train_win, train_static)
    model.eval()

    win = torch.randn(9, 5, 6)
    static = torch.randn(9, 4)
    direct = model.predict(win, static)
    pre = model.forward_precomputed(model.precompute_inputs(win, static))
    torch.testing.assert_close(pre.mean, direct.mean)
    torch.testing.assert_close(pre.aleatoric_variance, direct.aleatoric_variance)
    torch.testing.assert_close(pre.epistemic_variance, direct.epistemic_variance)

    # Static summary variance does not divide static_variance by window_size.
    unc_static = model.predict(
        win,
        static,
        input_variance=torch.zeros_like(win),
        static_variance=torch.ones_like(static),
    )
    assert torch.all(unc_static.epistemic_variance > direct.epistemic_variance)

    # Sharing forward -> kl_divergence matches standalone kl_divergence and supports EB + reload.
    model.train()
    kl_before = model.kl_divergence().detach().clone()
    _ = model(win, static)
    kl_shared = model.kl_divergence()
    torch.testing.assert_close(kl_shared, kl_before)
    kl_shared.backward()
    model.eb_update(1.0)
    reloaded = BayesianReturnModel(
        window_size=5, num_features=6, num_static_features=4, hidden_sizes=(16, 8)
    )
    reloaded.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(reloaded.kl_divergence(), model.kl_divergence())
