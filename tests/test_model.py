"""Model architecture invariants: config views, v3 separated inputs, OOD shocks, precompute parity."""

from __future__ import annotations

import numpy as np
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


def test_num_rv_static_features_config_and_validation():
    from dataclasses import replace

    from bayesian_neural.core.weight_space import (
        _build_model_from_config,
        _resolve_model_config,
        audit_model_weights,
    )

    # RunConfig.model_config sets num_rv_static_features = len(rv_horizons) when non-empty.
    cfg_mix = RunConfig(
        window_size=6,
        horizon=4,
        rv_horizons=(4, 12, 24),
        gk_horizons=(4,),
        bv_horizons=(4,),
        harq_horizons=(4,),
    )
    assert cfg_mix.resolved_static_features == 3 + 1 + 3 + 2
    assert cfg_mix.model_config.num_rv_static_features == 3

    cfg_no_rv = RunConfig(window_size=6, horizon=4, gk_horizons=(4, 12))
    assert cfg_no_rv.resolved_static_features == 2
    assert cfg_no_rv.model_config.num_rv_static_features is None

    # ModelConfig validation.
    with pytest.raises(ValueError, match="num_rv_static_features"):
        replace(cfg_mix.model_config, num_rv_static_features=-1)
    with pytest.raises(ValueError, match="num_rv_static_features"):
        replace(cfg_mix.model_config, num_rv_static_features=cfg_mix.resolved_static_features + 1)
    with pytest.raises(ValueError, match="num_rv_static_features"):
        replace(cfg_mix.model_config, num_rv_static_features=True)  # type: ignore[arg-type]

    # BayesianReturnModel default vs explicit num_rv_static_features and validation.
    default_m = BayesianReturnModel(window_size=4, num_features=6, num_static_features=10)
    assert default_m.num_rv_static_features == 10
    assert default_m.vov_head is not None and default_m.vov_head.in_features == 15

    for bad_rv in (-1, 11, True, 1.5):
        with pytest.raises(ValueError, match="num_rv_static_features"):
            BayesianReturnModel(
                window_size=4,
                num_features=6,
                num_static_features=10,
                num_rv_static_features=bad_rv,  # type: ignore[arg-type]
            )

    # weight_space._resolve_model_config preserves num_rv_static_features on exogenous extension
    # and raises when num_rv_static_features > overridden static width.
    win = torch.randn(4, 6, 6)
    exog_stat = torch.randn(4, 12)
    cfg_rv7 = RunConfig(window_size=6, horizon=4, rv_horizons=(1, 2, 3, 4, 5, 6, 7))
    resolved_ext = _resolve_model_config(win, exog_stat, cfg_rv7, num_static_features=12)
    assert resolved_ext.static_features == 12
    assert resolved_ext.num_rv_static_features == 7
    built_ext = _build_model_from_config(resolved_ext)
    assert built_ext.num_static_features == 12
    assert built_ext.num_rv_static_features == 7

    with pytest.raises(ValueError, match="num_rv_static_features"):
        _resolve_model_config(win, torch.randn(4, 3), cfg_rv7, num_static_features=3)

    # audit_model_weights handles R=0, S=4 (no RV VoV channels) cleanly.
    m_r0 = BayesianReturnModel(
        window_size=4, num_features=6, num_static_features=4, num_rv_static_features=0
    )
    audit_r0 = audit_model_weights(m_r0)
    assert audit_r0.vov_head_weights is not None
    assert len(audit_r0.vov_head_weights) == 12
    assert "static_rv_std" not in audit_r0.vov_head_weights


def test_vov_features_rv_curve_invariance_and_edge_cases():
    from bayesian_neural.core.native_backend import NativePfpEngine, is_native_available

    torch.manual_seed(23)
    win = torch.randn(8, 5, 6)
    stat_a = torch.randn(8, 10)
    stat_b = stat_a.clone()
    stat_b[:, 3:] = torch.randn(8, 7) * 5.0

    model = BayesianReturnModel(
        window_size=5,
        num_features=6,
        num_static_features=10,
        num_rv_static_features=3,
        hidden_sizes=(16, 8),
    )
    model.eval()
    assert model.vov_head is not None
    assert model.vov_head.in_features == 2 * 6 + 3

    with torch.no_grad():
        bw = model._bound_inputs(win)
        vov_a = model._vov_features(bw, model._bound_inputs(stat_a))
        vov_b = model._vov_features(bw, model._bound_inputs(stat_b))
    torch.testing.assert_close(vov_a[:, -3:], vov_b[:, -3:], rtol=0.0, atol=0.0)
    torch.testing.assert_close(vov_a, vov_b, rtol=0.0, atol=0.0)

    # Edge cases: (R=0, S=4), (R=1, S=4), (R=3, S=10), (R=7, S=41)
    for r_count, s_count in ((0, 4), (1, 4), (3, 10), (7, 41)):
        torch.manual_seed(100 + r_count * 10 + s_count)
        m = BayesianReturnModel(
            window_size=6,
            num_features=6,
            num_static_features=s_count,
            num_rv_static_features=r_count,
            hidden_sizes=(16, 8),
        )
        with torch.no_grad():
            assert m.summary_skip is not None and m.vov_head is not None
            m.summary_skip.weight_mu.normal_(0.0, 0.1)
            m.summary_skip.bias_mu.normal_(0.0, 0.1)
            m.vov_head.weight_mu.normal_(0.0, 0.1)
            m.vov_head.bias_mu.normal_(0.0, 0.1)
            m.fit_summary_whitening(torch.randn(64, 6, 6), torch.randn(64, s_count))
        m.eval()

        expected_vov_dim = 2 * 6 + (3 if r_count > 0 else 0)
        assert m.vov_head.in_features == expected_vov_dim

        w_in = torch.randn(5, 6, 6)
        s_in = torch.randn(5, s_count)
        pre = m.precompute_inputs(w_in, s_in)
        assert pre.vov_x is not None
        assert pre.vov_x.shape == (5, expected_vov_dim)
        if r_count == 1:
            # With a single RV column, slope and max deviation are identically 0.
            torch.testing.assert_close(pre.vov_x[:, -2], torch.zeros(5), rtol=0.0, atol=0.0)
            torch.testing.assert_close(pre.vov_x[:, -1], torch.zeros(5), rtol=0.0, atol=0.0)

        direct = m.predict(w_in, s_in)
        pre_out = m.forward_precomputed(pre)
        torch.testing.assert_close(pre_out.mean, direct.mean)
        torch.testing.assert_close(pre_out.aleatoric_variance, direct.aleatoric_variance)
        torch.testing.assert_close(pre_out.epistemic_variance, direct.epistemic_variance)

        if is_native_available():
            eng = NativePfpEngine.from_pytorch_model(m, initial_batch_cap=8)
            try:
                assert eng.vov_dim == expected_vov_dim
                assert eng.num_rv_static == r_count
                nat_out = eng.predict_numpy(w_in.numpy(), s_in.numpy())
                fb, sx, vx = eng.precompute_inputs(w_in.numpy(), s_in.numpy())
                assert vx is not None and vx.shape == (5, expected_vov_dim)
                np.testing.assert_allclose(vx, pre.vov_x.numpy(), rtol=1e-5, atol=1e-5)
                nat_pre = eng.predict_precomputed(fb, sx, vx)
                for field in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
                    pt_arr = getattr(direct, field).numpy()
                    np.testing.assert_allclose(
                        getattr(nat_out, field), pt_arr, rtol=1e-5, atol=1e-5
                    )
                    np.testing.assert_allclose(
                        getattr(nat_pre, field), pt_arr, rtol=1e-5, atol=1e-5
                    )
            finally:
                eng.close()
