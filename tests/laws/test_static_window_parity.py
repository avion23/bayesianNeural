"""Eternal law: parity between separated [N, W, 6] + [N, S] and dense equivalents."""

from __future__ import annotations

import numpy as np
import torch

from bayesian_neural.core import BayesianReturnModel, RunConfig
from bayesian_neural.market import MarketSeries, Normalizer, prepare_data


def _synthetic_market(bars: int = 240, seed: int = 12) -> MarketSeries:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.004, size=bars)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0015, size=bars)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0015, size=bars)))
    volume = rng.lognormal(mean=4.2, sigma=0.35, size=bars)
    ts = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(ts, open_, high, low, close, volume)


def test_separated_vs_dense_normalized_features_and_targets_parity() -> None:
    """Separated [N, W, 6] + [N, S] normalization matches flattened dense normalization exactly."""
    market = _synthetic_market(240, seed=5)
    cfg_sep = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        semivariance_horizons=(15,),
        train_fraction=0.60,
        validation_fraction=0.20,
    )
    cfg_no_static = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        train_fraction=0.60,
        validation_fraction=0.20,
    )
    data_sep = prepare_data(market, cfg_sep)
    data_plain = prepare_data(market, cfg_no_static)

    # Dynamic windows, targets, and base normalizer stats must be identical regardless of static horizons.
    for split_name in ("train", "validation", "test"):
        sep_split = getattr(data_sep, split_name)
        plain_split = getattr(data_plain, split_name)
        assert np.array_equal(sep_split.inputs, plain_split.inputs)
        assert np.array_equal(sep_split.targets, plain_split.targets)
    assert np.array_equal(data_sep.normalizer.feature_center, data_plain.normalizer.feature_center)
    assert np.array_equal(data_sep.normalizer.feature_scale, data_plain.normalizer.feature_scale)
    assert data_sep.normalizer.target_center == data_plain.normalizer.target_center
    assert data_sep.normalizer.target_scale == data_plain.normalizer.target_scale

    # Dense [N, 1, W*6 + S] equivalence:
    # - Window columns share pooled per-feature (center, scale) across time lags,
    # - Static columns use per-static-feature (static_center, static_scale).
    train_static = data_sep.train.static_inputs
    assert train_static is not None and train_static.shape[1] == 4
    w_len = cfg_sep.window_size
    n_dyn = cfg_sep.resolved_dynamic_features
    dense_center = np.concatenate(
        [
            np.tile(data_sep.normalizer.feature_center, w_len),
            data_sep.normalizer.static_center,
        ]
    )
    dense_scale = np.concatenate(
        [
            np.tile(data_sep.normalizer.feature_scale, w_len),
            data_sep.normalizer.static_scale,
        ]
    )
    dense_norm = Normalizer(
        feature_center=dense_center,
        feature_scale=dense_scale,
        target_scale=data_sep.normalizer.target_scale,
        target_center=data_sep.normalizer.target_center,
    )
    for split_name in ("train", "validation", "test"):
        split = getattr(data_sep, split_name)
        assert split.static_inputs is not None
        norm_win = data_sep.normalizer.normalize_inputs(split.inputs)
        norm_static = data_sep.normalizer.normalize_static(split.static_inputs)
        sep_concat = np.concatenate(
            [norm_win.reshape(len(split), w_len * n_dyn), norm_static], axis=1
        )
        raw_dense = np.concatenate(
            [split.inputs.reshape(len(split), w_len * n_dyn), split.static_inputs],
            axis=1,
        )
        dense_out = dense_norm.normalize_inputs(raw_dense)
        np.testing.assert_allclose(sep_concat, dense_out, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(
            data_sep.normalizer.normalize_targets(split.targets),
            dense_norm.normalize_targets(split.targets),
            rtol=1e-6,
            atol=1e-7,
        )


def test_separated_model_matches_dense_trunk_and_valid_skip_behavior() -> None:
    """Separated [N, W, 6] + [N, S] BNN matches dense trunk and preserves valid skip/vov behavior."""
    torch.manual_seed(41)
    win_size, n_dyn, n_static = 5, 6, 4
    sep_trunk = BayesianReturnModel(
        window_size=win_size,
        num_features=n_dyn,
        num_static_features=n_static,
        hidden_sizes=(16, 8),
        use_summary_skip=False,
    )
    dense_trunk = BayesianReturnModel(
        window_size=1,
        num_features=win_size * n_dyn + n_static,
        num_static_features=0,
        hidden_sizes=(16, 8),
        use_summary_skip=False,
    )
    dense_trunk.load_state_dict(sep_trunk.state_dict(), strict=True)
    sep_trunk.eval()
    dense_trunk.eval()

    win = torch.randn(7, win_size, n_dyn)
    static = torch.randn(7, n_static)
    win_var = torch.rand_like(win) * 0.2
    static_var = torch.rand_like(static) * 0.2

    dense_x = torch.cat((win.flatten(1), static), dim=-1).unsqueeze(1)
    dense_var = torch.cat((win_var.flatten(1), static_var), dim=-1).unsqueeze(1)

    for use_var in (False, True):
        out_sep = sep_trunk.predict(
            win,
            static,
            input_variance=win_var if use_var else None,
            static_variance=static_var if use_var else None,
        )
        out_dense = dense_trunk.predict(
            dense_x,
            None,
            input_variance=dense_var if use_var else None,
        )
        torch.testing.assert_close(out_sep.mean, out_dense.mean, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(
            out_sep.aleatoric_variance, out_dense.aleatoric_variance, rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            out_sep.epistemic_variance, out_dense.epistemic_variance, rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            out_sep.total_variance, out_dense.total_variance, rtol=1e-6, atol=1e-6
        )

    torch.testing.assert_close(sep_trunk.kl_divergence(), dense_trunk.kl_divergence())

    # Skip + VoV head invariants with separated static features.
    skip_model = BayesianReturnModel(
        window_size=win_size,
        num_features=n_dyn,
        num_static_features=n_static,
        hidden_sizes=(16, 8),
        use_summary_skip=True,
    )
    assert skip_model.summary_skip is not None
    assert skip_model.summary_skip.in_features == 3 * n_dyn + 2 * n_static
    assert skip_model.vov_head is not None
    assert skip_model.vov_head.in_features == 2 * n_dyn + 3

    train_w = torch.randn(48, win_size, n_dyn)
    train_s = torch.randn(48, n_static)
    skip_model.fit_summary_whitening(train_w, train_s)
    skip_model.eval()

    direct = skip_model.predict(win, static)
    with torch.no_grad():
        pre = skip_model.forward_precomputed(skip_model.precompute_inputs(win, static))
    torch.testing.assert_close(pre.mean, direct.mean)
    torch.testing.assert_close(pre.aleatoric_variance, direct.aleatoric_variance)
    torch.testing.assert_close(pre.epistemic_variance, direct.epistemic_variance)
    torch.testing.assert_close(pre.total_variance, direct.total_variance)

    # Static uncertainty increases epistemic variance even with zero dynamic input variance.
    with_static_var = skip_model.predict(
        win,
        static,
        input_variance=torch.zeros_like(win),
        static_variance=torch.ones_like(static),
    )
    assert torch.all(with_static_var.epistemic_variance > direct.epistemic_variance)
