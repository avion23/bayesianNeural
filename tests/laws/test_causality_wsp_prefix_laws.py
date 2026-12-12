"""Eternal laws: Part C causality, schema binding, WSP-2 cross-fitting, and prefix conditioning."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from bayesian_neural.core import BayesianReturnModel, RunConfig
from bayesian_neural.core.weight_space import (
    _compute_post_layer_oof_residuals,
    _overlap_factor_from_config,
    _purged_block_cv_ridge_oof,
    _purged_fold_train_stats,
    compile_analytical_weights,
)
from bayesian_neural.engine import (
    BayesianPredictor,
    load_checkpoint_payload,
    save_checkpoint,
    train_model,
)
from bayesian_neural.market import (
    ExogenousSeries,
    MarketSeries,
    build_cross_asset_exogenous,
    build_market_exogenous_series,
    infer_interval_ns,
    multiscale_volatility_features,
    prepare_data,
    static_feature_names_for_config,
)
from bayesian_neural.market.baseline import (
    harq_bv_jump_feature_names,
    harq_bv_jump_features,
)

MINUTE_NS = 60_000_000_000


def _make_market_with_prefix_gap(
    *,
    seed: int,
    prefix_bars: int = 45,
    gap_bar: int = 20,
    gap_return: float = 0.025,
    suffix_bars: int = 100,
    suffix_step_ns: int = MINUTE_NS,
    mutate_suffix_values: bool = False,
) -> tuple[MarketSeries, int]:
    """Construct a MarketSeries with a single 2-minute gap in prefix <= calibration_end_ns."""
    rng = np.random.default_rng(seed)
    t0 = 1_700_000_000_000_000_000
    prefix_ts = np.empty(prefix_bars, dtype=np.int64)
    prefix_ts[0] = t0
    for i in range(1, prefix_bars):
        step = 2 * MINUTE_NS if i == gap_bar else MINUTE_NS
        prefix_ts[i] = prefix_ts[i - 1] + step
    calibration_end_ns = int(prefix_ts[-1])

    suffix_ts = calibration_end_ns + np.arange(1, suffix_bars + 1, dtype=np.int64) * suffix_step_ns
    ts = np.concatenate((prefix_ts, suffix_ts))

    total = len(ts)
    rets = rng.normal(0.0, 0.004, size=total)
    rets[gap_bar] = gap_return
    if mutate_suffix_values:
        rets[prefix_bars:] = rng.normal(0.02, 0.06, size=suffix_bars)

    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1]))
    spread = np.abs(rng.normal(0.0, 0.002, size=total))
    if mutate_suffix_values:
        spread[prefix_bars:] += 0.08
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(1.0 - spread, 0.1)
    volume = rng.lognormal(mean=5.0, sigma=0.3, size=total)
    if mutate_suffix_values:
        volume[prefix_bars:] = volume[prefix_bars:] * 30.0 + 500.0
    return MarketSeries(ts, open_, high, low, close, volume), calibration_end_ns


def _synthetic_regular_market(bars: int = 220, seed: int = 17) -> MarketSeries:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=bars)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = np.full(bars, 150.0)
    ts = np.arange(bars, dtype=np.int64) * MINUTE_NS
    return MarketSeries(ts, open_, high, low, close, volume)


def test_cross_asset_future_timestamp_mutation_invariance() -> None:
    """Exogenous builders reject unanchored spacing and stay bit-identical on t <= calibration_end_ns."""
    btc_orig, calibration_end_ns = _make_market_with_prefix_gap(
        seed=11, gap_return=-0.018, suffix_step_ns=MINUTE_NS, mutate_suffix_values=False
    )
    btc_mut, btc_mut_end_ns = _make_market_with_prefix_gap(
        seed=11, gap_return=-0.018, suffix_step_ns=2 * MINUTE_NS, mutate_suffix_values=True
    )
    eth_orig, eth_end_ns = _make_market_with_prefix_gap(
        seed=23, gap_return=0.025, suffix_step_ns=MINUTE_NS, mutate_suffix_values=False
    )
    eth_mut, eth_mut_end_ns = _make_market_with_prefix_gap(
        seed=23, gap_return=0.025, suffix_step_ns=2 * MINUTE_NS, mutate_suffix_values=True
    )
    assert btc_mut_end_ns == eth_end_ns == eth_mut_end_ns == calibration_end_ns
    assert infer_interval_ns(eth_orig.timestamp_ns) == MINUTE_NS
    assert infer_interval_ns(eth_mut.timestamp_ns) == 2 * MINUTE_NS

    # (a) Unanchored call without expected_interval_ns and without calibration_end_ns fails closed.
    with pytest.raises(ValueError):
        build_market_exogenous_series(
            "eth",
            eth_orig,
            rv_horizons=(5, 15),
            return_horizons=(5,),
        )
    with pytest.raises(ValueError):
        build_cross_asset_exogenous(
            btc_orig.timestamp_ns,
            {"eth": eth_orig},
            rv_horizons=(5, 15),
            return_horizons=(5,),
        )

    # (b1) With calibration_end_ns, prefix rows <= calibration_end_ns are bit-identical under future mutations.
    mkt_cal_orig = build_market_exogenous_series(
        "eth",
        eth_orig,
        rv_horizons=(5, 15, 30),
        return_horizons=(5, 15),
        calibration_end_ns=calibration_end_ns,
    )
    mkt_cal_mut = build_market_exogenous_series(
        "eth",
        eth_mut,
        rv_horizons=(5, 15, 30),
        return_horizons=(5, 15),
        calibration_end_ns=calibration_end_ns,
    )
    mkt_mask_o = mkt_cal_orig.timestamp_ns <= calibration_end_ns
    mkt_mask_m = mkt_cal_mut.timestamp_ns <= calibration_end_ns
    assert int(np.count_nonzero(mkt_mask_o)) == 44
    assert np.array_equal(
        mkt_cal_orig.timestamp_ns[mkt_mask_o], mkt_cal_mut.timestamp_ns[mkt_mask_m]
    )
    assert np.array_equal(mkt_cal_orig.values[mkt_mask_o], mkt_cal_mut.values[mkt_mask_m])
    assert not np.array_equal(mkt_cal_orig.values[~mkt_mask_o], mkt_cal_mut.values[~mkt_mask_m])

    cross_cal_orig = build_cross_asset_exogenous(
        btc_orig.timestamp_ns,
        {"eth": eth_orig},
        rv_horizons=(5, 15, 30),
        return_horizons=(5, 15),
        calibration_end_ns=calibration_end_ns,
    )
    cross_cal_mut = build_cross_asset_exogenous(
        btc_mut.timestamp_ns,
        {"eth": eth_mut},
        rv_horizons=(5, 15, 30),
        return_horizons=(5, 15),
        calibration_end_ns=calibration_end_ns,
    )
    cross_mask_o = cross_cal_orig.timestamp_ns <= calibration_end_ns
    cross_mask_m = cross_cal_mut.timestamp_ns <= calibration_end_ns
    assert int(np.count_nonzero(cross_mask_o)) == 45
    assert np.array_equal(
        cross_cal_orig.timestamp_ns[cross_mask_o], cross_cal_mut.timestamp_ns[cross_mask_m]
    )
    assert np.array_equal(cross_cal_orig.values[cross_mask_o], cross_cal_mut.values[cross_mask_m])
    assert not np.array_equal(
        cross_cal_orig.values[~cross_mask_o], cross_cal_mut.values[~cross_mask_m]
    )

    # (b2) With explicit expected_interval_ns=60_000_000_000, prefix rows match both mut and calibration_end_ns.
    mkt_exp_orig = build_market_exogenous_series(
        "eth",
        eth_orig,
        rv_horizons=(5, 15, 30),
        return_horizons=(5, 15),
        expected_interval_ns=MINUTE_NS,
    )
    mkt_exp_mut = build_market_exogenous_series(
        "eth",
        eth_mut,
        rv_horizons=(5, 15, 30),
        return_horizons=(5, 15),
        expected_interval_ns=MINUTE_NS,
    )
    assert np.array_equal(mkt_exp_orig.values[mkt_mask_o], mkt_exp_mut.values[mkt_mask_m])
    assert np.array_equal(mkt_exp_orig.values[mkt_mask_o], mkt_cal_orig.values[mkt_mask_o])

    cross_exp_orig = build_cross_asset_exogenous(
        btc_orig.timestamp_ns,
        {"eth": eth_orig},
        rv_horizons=(5, 15, 30),
        return_horizons=(5, 15),
        expected_interval_ns=MINUTE_NS,
    )
    cross_exp_mut = build_cross_asset_exogenous(
        btc_mut.timestamp_ns,
        {"eth": eth_mut},
        rv_horizons=(5, 15, 30),
        return_horizons=(5, 15),
        expected_interval_ns=MINUTE_NS,
    )
    assert np.array_equal(cross_exp_orig.values[cross_mask_o], cross_exp_mut.values[cross_mask_m])
    assert np.array_equal(cross_exp_orig.values[cross_mask_o], cross_cal_orig.values[cross_mask_o])


def test_checkpoint_permuted_exogenous_schema_rejected(tmp_path: Path) -> None:
    """Checkpoint records ordered exogenous names and fails closed when predict_market receives swapped names."""
    market = _synthetic_regular_market(bars=220, seed=31)
    rng = np.random.default_rng(31)
    exog_values = rng.normal(0.0, 1.0, size=(market.bars, 2)).astype(np.float32)
    exog_train = ExogenousSeries(
        timestamp_ns=market.timestamp_ns,
        values=exog_values,
        feature_names=("eth_rv_15", "eth_ret_15"),
    )

    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(5,),
        hidden_sizes=(8,),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=32,
        seed=7,
    )
    data = prepare_data(market, cfg, exogenous=exog_train)
    result = train_model(cfg, data, close=market.close, backend="torch")
    ckpt_path = tmp_path / "exog_schema.pt"
    save_checkpoint(ckpt_path, result)

    payload = load_checkpoint_payload(ckpt_path)
    expected_static_names = [*static_feature_names_for_config(cfg), "eth_rv_15", "eth_ret_15"]
    assert payload["static_feature_names"] == expected_static_names

    predictor = BayesianPredictor.load(ckpt_path, device="cpu", backend="torch")
    try:
        out_ok = predictor.predict_market(market, exogenous=exog_train)
        assert math.isfinite(float(out_ok["mean"] or 0.0))

        exog_swapped = ExogenousSeries(
            timestamp_ns=exog_train.timestamp_ns,
            values=exog_train.values[:, [1, 0]],
            feature_names=("eth_ret_15", "eth_rv_15"),
        )
        with pytest.raises(ValueError):
            predictor.predict_market(market, exogenous=exog_swapped)
    finally:
        predictor.close()


def test_wsp2_genuine_cross_fitting_oof_invariant_to_heldout_label_perturbation() -> None:
    """Perturbing target y strictly inside held-out fold k changes fold k OOF predictions by exact 0.0."""
    rng = np.random.default_rng(53)
    n_rows, win_size, dyn_dim = 200, 8, 2
    cfg = RunConfig(
        window_size=win_size,
        horizon=1,
        train_stride=1,
        input_features=dyn_dim,
        hidden_sizes=(8, 4),
    )
    assert _overlap_factor_from_config(cfg) == 1.0

    win_x = torch.from_numpy(
        rng.normal(0.0, 1.0, size=(n_rows, win_size, dyn_dim)).astype(np.float32)
    )
    y_orig = torch.from_numpy(
        (
            0.5 * win_x[:, -1, 0].numpy()
            - 0.3 * np.tanh(win_x[:, 0, 1].numpy())
            + 0.1 * rng.normal(0.0, 1.0, size=n_rows)
        ).astype(np.float64)
    )
    weights = torch.ones(n_rows, dtype=torch.float64)

    torch.manual_seed(53)
    model = BayesianReturnModel(
        window_size=win_size,
        num_features=dyn_dim,
        num_static_features=0,
        hidden_sizes=cfg.hidden_sizes,
    )
    model.fit_summary_whitening(win_x, None)
    pre = model.precompute_inputs(win_x, None)
    ones = torch.ones((n_rows, 1), dtype=pre.flat_bounded.dtype)
    des_m = torch.cat((pre.summary_x, pre.flat_bounded, ones), dim=1)
    h_prev = pre.flat_bounded[:, :8]

    n_folds = 4
    fold_k = 1
    a, b = n_rows // n_folds, 2 * (n_rows // n_folds)
    y_pert = y_orig.clone()
    y_pert[a:b] += 1_000.0

    # 1) Direct cross-fitting fold stats + ridge OOF prediction on held-out fold k.
    bounds_0, stats_0, _, _ = _purged_fold_train_stats(
        des_m, y_orig, weights, n_folds=n_folds, purge=0
    )
    bounds_1, stats_1, _, _ = _purged_fold_train_stats(
        des_m, y_pert, weights, n_folds=n_folds, purge=0
    )
    assert bounds_0 == bounds_1
    assert bounds_0[fold_k] == (a, b)
    g_tr_0, r_tr_0 = stats_0[fold_k]
    g_tr_1, r_tr_1 = stats_1[fold_k]
    assert torch.equal(g_tr_0, g_tr_1)
    assert torch.equal(r_tr_0, r_tr_1)

    diag_pen = torch.eye(des_m.shape[1], dtype=torch.float64) * 2.0
    th_0 = torch.cholesky_solve(
        r_tr_0.unsqueeze(-1), torch.linalg.cholesky(g_tr_0 + diag_pen)
    ).squeeze(-1)
    th_1 = torch.cholesky_solve(
        r_tr_1.unsqueeze(-1), torch.linalg.cholesky(g_tr_1 + diag_pen)
    ).squeeze(-1)
    des_val64 = des_m[a:b].to(dtype=torch.float64)
    oof_fold_0 = des_val64 @ th_0
    oof_fold_1 = des_val64 @ th_1
    assert float((oof_fold_0 - oof_fold_1).abs().max().item()) == 0.0
    assert torch.equal(oof_fold_0, oof_fold_1)

    # 2) Blocked CV OOF predictor at fixed regularization penalty.
    _, oof_cv_0 = _purged_block_cv_ridge_oof(
        des_m, y_orig, weights, (2.0,), horizon_purge=0, n_folds=n_folds
    )
    _, oof_cv_1 = _purged_block_cv_ridge_oof(
        des_m, y_pert, weights, (2.0,), horizon_purge=0, n_folds=n_folds
    )
    assert float((oof_cv_0[a:b] - oof_cv_1[a:b]).abs().max().item()) == 0.0
    assert torch.equal(oof_cv_0[a:b], oof_cv_1[a:b])

    # 3) Post-layer OOF residual builder inherits fold-k invariance.
    r_post_0, _, _, _ = _compute_post_layer_oof_residuals(
        h_prev,
        pre.summary_x,
        None,
        y_orig,
        weights,
        lam_s=1.0,
        lam_v=2.0,
        ov_s=1.0,
        overlap_factor=_overlap_factor_from_config(cfg),
    )
    r_post_1, _, _, _ = _compute_post_layer_oof_residuals(
        h_prev,
        pre.summary_x,
        None,
        y_pert,
        weights,
        lam_s=1.0,
        lam_v=2.0,
        ov_s=1.0,
        overlap_factor=_overlap_factor_from_config(cfg),
    )
    oof_post_0 = y_orig[a:b] - r_post_0[a:b]
    oof_post_1 = y_pert[a:b] - r_post_1[a:b]
    assert torch.allclose(oof_post_0, oof_post_1, atol=1e-11, rtol=0.0)

    # Negative control: perturbing another fold (fold 0) DOES change fold 1's OOF prediction.
    y_other = y_orig.clone()
    y_other[:a] += 100.0
    _, oof_cv_other = _purged_block_cv_ridge_oof(
        des_m, y_other, weights, (2.0,), horizon_purge=0, n_folds=n_folds
    )
    assert float((oof_cv_0[a:b] - oof_cv_other[a:b]).abs().max().item()) > 1e-2


def test_wsp2_exact_ceiling_overlap_purge_and_infeasible_rejection() -> None:
    """Purge width equals ceil(H/stride) - 1, enforces disjoint target intervals, and fails closed."""
    cases = (
        (13, 10, 1),
        (15, 7, 2),
        (549, 100, 5),
    )
    n_rows = 120
    n_folds = 4
    fold_a, fold_b = 30, 60  # Fold 1 of 4
    weights = torch.ones(n_rows, dtype=torch.float64)

    for horizon, stride, expected_purge in cases:
        cfg = RunConfig(
            window_size=4,
            horizon=horizon,
            train_stride=stride,
            input_features=2,
        )
        overlap = _overlap_factor_from_config(cfg)
        assert expected_purge == math.ceil(horizon / stride) - 1

        # Behavioral exact-purge check on both sides of held-out fold [30, 60).
        def _residual_with_spike(
            spike_idx: int, val_probe_idx: int, *, _ov: float = overlap
        ) -> float:
            h_p = torch.zeros((n_rows, 2), dtype=torch.float32)
            y_p = torch.zeros(n_rows, dtype=torch.float64)
            h_p[val_probe_idx, 0] = 5.0
            h_p[spike_idx, 0] = 5.0
            y_p[spike_idx] = 5.0
            h_p[:, 1] = torch.linspace(-1.0, 1.0, n_rows)
            r_after, _, _, _ = _compute_post_layer_oof_residuals(
                h_p,
                None,
                None,
                y_p,
                weights,
                lam_s=1.0,
                lam_v=2.0,
                ov_s=1.0,
                overlap_factor=_ov,
            )
            return float(r_after[val_probe_idx].item())

        # Left boundary: row (fold_a - expected_purge) is purged; (fold_a - expected_purge - 1) is retained.
        assert _residual_with_spike(fold_a - expected_purge, fold_a) == 0.0
        assert _residual_with_spike(fold_a - expected_purge - 1, fold_a) != 0.0
        # Right boundary: row (fold_b + expected_purge - 1) is purged; (fold_b + expected_purge) is retained.
        assert _residual_with_spike(fold_b + expected_purge - 1, fold_b - 1) == 0.0
        assert _residual_with_spike(fold_b + expected_purge, fold_b - 1) != 0.0

        # Verify NO retained training target [t_tr, t_tr + H) overlaps ANY held-out fold target [t_val, t_val + H).
        bounds = [int(round(i * n_rows / n_folds)) for i in range(n_folds + 1)]
        for k in range(n_folds):
            a_k, b_k = bounds[k], bounds[k + 1]
            la = max(0, a_k - expected_purge)
            rb = min(n_rows, b_k + expected_purge)
            retained = [*range(0, la), *range(rb, n_rows)]
            for idx_tr in retained:
                tr_start = idx_tr * stride
                tr_end = tr_start + horizon
                for idx_val in range(a_k, b_k):
                    val_start = idx_val * stride
                    val_end = val_start + horizon
                    assert max(tr_start, val_start) >= min(tr_end, val_end)

    # Infeasible purged fold specs must fail closed with ValueError (never silently drop purge to 0).
    n_small = 40
    h_small = torch.randn((n_small, 4), dtype=torch.float32)
    y_small = torch.randn(n_small, dtype=torch.float64)
    w_small = torch.ones(n_small, dtype=torch.float64)

    with pytest.raises(ValueError):
        _purged_fold_train_stats(h_small, y_small, w_small, n_folds=4, purge=25)

    with pytest.raises(ValueError):
        _compute_post_layer_oof_residuals(
            h_small,
            None,
            None,
            y_small,
            w_small,
            lam_s=1.0,
            lam_v=2.0,
            ov_s=1.0,
            overlap_factor=100.0,
        )

    with pytest.raises(ValueError):
        _purged_block_cv_ridge_oof(
            h_small,
            y_small,
            w_small,
            (1.0,),
            horizon_purge=25,
            n_folds=4,
        )

    x_small = torch.randn((n_small, 4, 2), dtype=torch.float32)
    with pytest.raises(ValueError):
        compile_analytical_weights(
            x_small,
            y_small.to(dtype=torch.float32),
            None,
            config=RunConfig(window_size=4, horizon=100, train_stride=1, input_features=2),
            method="wsp2",
        )


def test_rolling_prefix_jump_does_not_erase_subsequent_quiet_quarticity() -> None:
    """An early 0.1 log-jump does not wash out 1e-25 quarticity across 5,000 quiet bars."""
    n_quiet = 5_000
    rets = np.concatenate(([0.0, 0.1], np.full(n_quiet, 1e-6, dtype=np.float64)))
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close)
    low = np.minimum(open_, close)
    volume = np.full(len(close), 100.0, dtype=np.float64)
    ts = np.arange(len(close), dtype=np.int64) * MINUTE_NS
    market = MarketSeries(ts, open_, high, low, close, volume)

    tail_start = 100
    tail_market = MarketSeries(
        ts[tail_start:],
        open_[tail_start:],
        high[tail_start:],
        low[tail_start:],
        close[tail_start:],
        volume[tail_start:],
    )

    horizons = (15, 60)
    tail_anchors = np.array([1000, 3000, len(close) - 1], dtype=np.int64)
    ms_full = multiscale_volatility_features(
        market,
        rv_horizons=horizons,
        harq_horizons=horizons,
        anchors=tail_anchors,
        interval_ns=MINUTE_NS,
    )
    ms_tail = multiscale_volatility_features(
        tail_market,
        rv_horizons=horizons,
        harq_horizons=horizons,
        anchors=tail_anchors - tail_start,
        interval_ns=MINUTE_NS,
    )

    hbj_names = harq_bv_jump_feature_names(horizons, harq_horizons=horizons, include_log_rv=True)
    hbj_full = harq_bv_jump_features(
        market,
        horizons=horizons,
        harq_horizons=horizons,
        anchors=tail_anchors,
        interval_ns=MINUTE_NS,
        include_log_rv=True,
    )
    hbj_tail = harq_bv_jump_features(
        tail_market,
        horizons=horizons,
        harq_horizons=horizons,
        anchors=tail_anchors - tail_start,
        interval_ns=MINUTE_NS,
        include_log_rv=True,
    )

    n_rv = len(horizons)
    for h_idx, h in enumerate(horizons):
        log_rv_col = h_idx
        log_rq_col = n_rv + 2 * h_idx
        interact_col = log_rq_col + 1
        hbj_log_rv_col = hbj_names.index(f"log_rv_{h}")
        hbj_log_rq_col = hbj_names.index(f"log_rq_{h}")
        hbj_interact_col = hbj_names.index(f"harq_interact_{h}")

        for row_idx, anchor in enumerate(tail_anchors):
            r_local = np.diff(np.log(close[int(anchor) - h : int(anchor) + 1]))
            local_rv = float(np.mean(r_local * r_local))
            local_log_rv = math.log(local_rv)
            local_rq = float(np.mean(r_local**4) / 3.0)
            local_log_rq = math.log(local_rq)
            local_interact = local_log_rv * math.sqrt(local_rq)
            assert 1e-26 < local_rq < 1e-23

            got_log_rv = float(ms_full[row_idx, log_rv_col])
            got_log_rq = float(ms_full[row_idx, log_rq_col])
            got_rq = math.exp(got_log_rq)
            got_interact = float(ms_full[row_idx, interact_col])

            assert got_rq > 1e-30
            assert abs(got_rq - local_rq) / local_rq < 1e-12
            assert abs(got_log_rq - local_log_rq) / abs(local_log_rq) < 1e-12
            assert abs(got_log_rv - local_log_rv) / abs(local_log_rv) < 1e-12
            assert abs(got_interact - local_interact) / abs(local_interact) < 1e-12

            # Match truncated tail series without the early jump to < 1e-12 relative error.
            tail_rq = math.exp(float(ms_tail[row_idx, log_rq_col]))
            tail_log_rq = float(ms_tail[row_idx, log_rq_col])
            tail_log_rv = float(ms_tail[row_idx, log_rv_col])
            assert abs(got_rq - tail_rq) / tail_rq < 1e-12
            assert abs(got_log_rq - tail_log_rq) / abs(tail_log_rq) < 1e-12
            assert abs(got_log_rv - tail_log_rv) / abs(tail_log_rv) < 1e-12

            # Also verify harq_bv_jump_features path.
            hbj_got_rq = math.exp(float(hbj_full[row_idx, hbj_log_rq_col]))
            hbj_tail_rq = math.exp(float(hbj_tail[row_idx, hbj_log_rq_col]))
            hbj_got_log_rv = float(hbj_full[row_idx, hbj_log_rv_col])
            hbj_got_interact = float(hbj_full[row_idx, hbj_interact_col])
            assert abs(hbj_got_rq - local_rq) / local_rq < 1e-12
            assert abs(hbj_got_rq - hbj_tail_rq) / hbj_tail_rq < 1e-12
            assert abs(hbj_got_log_rv - local_log_rv) / abs(local_log_rv) < 1e-12
            assert abs(hbj_got_interact - local_interact) / abs(local_interact) < 1e-12
