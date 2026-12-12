"""Eternal laws for bounded volatility mixtures, horizon invariance, and calibration controls."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from bayesian_neural.cli import main as cli_main
from bayesian_neural.core import BayesianReturnModel, RunConfig
from bayesian_neural.core.paired import PairedReturnVolatilityModel
from bayesian_neural.engine import MODEL_TYPE, SCHEMA_VERSION, BayesianPredictor, build_model
from bayesian_neural.engine.paired_training import (
    assess_paired_model_position,
    joint_output_to_return_forecast,
)
from bayesian_neural.engine.pnl_evaluation import (
    EvalDecisionPolicy,
    PositionPredictions,
    decide_weights,
    evaluate_variance_calibration,
    mz_variance_attribution,
    probability_profitable,
)
from bayesian_neural.market import (
    MarketSeries,
    Normalizer,
    latest_window,
    static_feature_names_for_config,
    window_feature_names_for_config,
)
from bayesian_neural.pricing.fair_value import fair_value
from bayesian_neural.pricing.position import (
    DecisionPolicy,
    PositionSide,
    PositionSignal,
    PositionSpec,
    ReturnForecast,
    _gh_sigma_nodes,
    assess_position,
    assess_positions_batch,
)


def _synthetic_1m_market(bars: int = 64, seed: int = 2026) -> MarketSeries:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.0012, size=bars - 1)
    close = np.empty(bars, dtype=np.float64)
    close[0] = 50_000.0
    close[1:] = 50_000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.0005
    low = np.minimum(open_, close) * 0.9995
    volume = np.full(bars, 100.0, dtype=np.float64)
    timestamps = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamps, open_, high, low, close, volume)


def _write_schema8_checkpoint(
    path: Path,
    config: RunConfig,
    normalizer: Normalizer,
    model: BayesianReturnModel,
    expected_interval_ns: int,
) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE,
        "window_feature_names": window_feature_names_for_config(config),
        "static_feature_names": static_feature_names_for_config(config),
        "config": config.to_dict(),
        "normalizer": normalizer.to_dict(),
        "expected_interval_ns": int(expected_interval_ns),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "summary": {},
        "history": [],
    }
    torch.save(payload, path)


@pytest.mark.parametrize("log_sigma_std", [0.0, 0.05, 0.25, 0.5, 1.0, 2.0, 5.0])
def test_bounded_mixture_conserves_expected_aleatoric_variance(log_sigma_std: float) -> None:
    """Bounded GH16 mixture conserves E[A_i] == aleatoric_variance and total_variance == Var(R)."""
    mu = 0.004
    ale_var = 0.0016
    epi_var = 0.0009

    weights, ale_nodes = _gh_sigma_nodes(ale_var, log_sigma_std)
    assert float(np.sum(weights)) == pytest.approx(1.0, rel=1e-13, abs=1e-13)
    assert np.all(weights >= 0.0)
    assert np.all(ale_nodes >= 0.0)
    assert abs(float(np.dot(weights, ale_nodes)) - ale_var) < 1e-13

    w_zero, a_zero = _gh_sigma_nodes(0.0, log_sigma_std)
    assert abs(float(np.dot(w_zero, a_zero))) < 1e-15

    fc = ReturnForecast(
        mean=mu,
        aleatoric_variance=ale_var,
        epistemic_variance=epi_var,
        horizon=15,
        log_sigma_std=log_sigma_std,
    )
    assert fc.total_variance == pytest.approx(ale_var + epi_var, rel=1e-13, abs=1e-15)

    # Direct 2D GH16 integration of R = mu + sqrt(A_i + epi_var) * Z_j confirms Var(R).
    raw_nodes, raw_weights = np.polynomial.hermite.hermgauss(16)
    z16 = raw_nodes * math.sqrt(2.0)
    w16 = raw_weights / math.sqrt(math.pi)
    joint_w = weights[:, None] * w16[None, :]
    r_grid = mu + np.sqrt(ale_nodes[:, None] + epi_var) * z16[None, :]
    mean_r = float(np.sum(joint_w * r_grid))
    var_r = float(np.sum(joint_w * ((r_grid - mean_r) ** 2)))
    var_r_ltv = float(np.dot(weights, ale_nodes + epi_var))

    assert mean_r == pytest.approx(mu, rel=1e-13, abs=1e-14)
    assert abs(var_r - fc.total_variance) < 1e-13
    assert abs(var_r_ltv - fc.total_variance) < 1e-13

    # PairedReturnVolatilityModel -> joint_output_to_return_forecast parity.
    if log_sigma_std == 0.25:
        torch.manual_seed(7)
        ret_model = BayesianReturnModel(
            window_size=6,
            num_features=6,
            num_static_features=0,
            hidden_sizes=(8, 4),
        )
        vol_model = BayesianReturnModel(
            window_size=6,
            num_features=6,
            num_static_features=2,
            hidden_sizes=(8, 4),
        )
        paired = PairedReturnVolatilityModel(
            ret_model,
            vol_model,
            horizon=15,
            return_target_scale=0.004,
            return_target_center=0.0002,
            vol_target_scale=0.75,
            vol_target_center=-10.0,
        )
        paired.eval()
        win_x = torch.randn(2, 6, 6)
        vol_static = torch.randn(2, 2)
        with torch.inference_mode():
            joint_out = paired.forward_joint(win_x, None, vol_static_x=vol_static)
            joint_single = paired.forward_joint(win_x[:1], None, vol_static_x=vol_static[:1])

        for idx in range(2):
            fc_joint = joint_output_to_return_forecast(joint_out, horizon=15, index=idx)
            exp_mean = float(joint_out.return_mean[idx])
            exp_ale = float(joint_out.return_aleatoric_variance[idx])
            exp_epi = float(joint_out.return_epistemic_variance[idx])
            exp_tot = float(joint_out.return_total_variance[idx])
            exp_lss = 0.5 * float(joint_out.vol_log_var_std[idx])

            assert fc_joint.mean == pytest.approx(exp_mean, rel=1e-13, abs=1e-15)
            assert fc_joint.aleatoric_variance == pytest.approx(exp_ale, rel=1e-13, abs=1e-15)
            assert fc_joint.epistemic_variance == pytest.approx(exp_epi, rel=1e-13, abs=1e-15)
            assert fc_joint.total_variance == pytest.approx(exp_tot, rel=1e-13, abs=1e-15)
            assert fc_joint.log_sigma_std == pytest.approx(exp_lss, rel=1e-13, abs=1e-15)

            w_j, a_j = _gh_sigma_nodes(fc_joint.aleatoric_variance, fc_joint.log_sigma_std)
            assert abs(float(np.dot(w_j, a_j)) - exp_ale) < 1e-13
            assert abs(float(np.dot(w_j, a_j + fc_joint.epistemic_variance)) - exp_tot) < 1e-13

        pos = PositionSpec(
            side=PositionSide.LONG,
            size=1.5,
            entry_price=50_000.0,
            current_price=50_200.0,
            fee_bps=5.0,
            horizon=15,
        )
        assessed = assess_paired_model_position(
            paired, win_x[0], None, position=pos, vol_static_x=vol_static[0]
        )
        direct = assess_position(
            pos, joint_output_to_return_forecast(joint_single, horizon=15, index=0)
        )
        assert assessed == direct


def test_horizon_dimensional_invariance_15m_60m_549m_and_cli_rejection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """15m/60m/549m checkpoints with equal mu_log_rv yield identical fair-value; mismatch raises."""
    interval_ns = 60_000_000_000
    market = _synthetic_1m_market(bars=64, seed=2026)
    csv_path = tmp_path / "market.csv"
    pl.DataFrame(
        {
            "timestamp_ns": market.timestamp_ns,
            "open": market.open,
            "high": market.high,
            "low": market.low,
            "close": market.close,
            "volume": market.volume,
        }
    ).write_csv(csv_path)

    sigma_per_min = 0.0012
    mu_log_rv = math.log(sigma_per_min * sigma_per_min)

    torch.manual_seed(19)
    base_cfg = RunConfig(
        window_size=6,
        horizon=15,
        target_mode="log_realized_volatility",
        hidden_sizes=(8, 4),
        expected_interval_ns=interval_ns,
    )
    model = build_model(base_cfg)
    model.eval()
    win = latest_window(market, base_cfg, interval_ns)
    raw_norm = Normalizer(
        feature_center=np.zeros(base_cfg.resolved_dynamic_features, dtype=np.float32),
        feature_scale=np.ones(base_cfg.resolved_dynamic_features, dtype=np.float32),
        target_scale=0.5,
        target_center=0.0,
    )
    norm_win = raw_norm.normalize_inputs(win.inputs)
    with torch.inference_mode():
        raw_out = model.predict(torch.from_numpy(norm_win).unsqueeze(0))
    target_center = mu_log_rv - float(raw_out.mean[0]) * 0.5
    normalizer = Normalizer(
        feature_center=np.zeros(base_cfg.resolved_dynamic_features, dtype=np.float32),
        feature_scale=np.ones(base_cfg.resolved_dynamic_features, dtype=np.float32),
        target_scale=0.5,
        target_center=target_center,
    )

    horizons = (15, 60, 549)
    ckpt_paths: dict[int, Path] = {}
    cli_results: dict[int, dict[str, float]] = {}
    direct_results: dict[int, dict[str, float]] = {}

    current_price = float(market.close[-1])
    strike = current_price * 0.9985
    minutes_left = 7.5

    for horizon in horizons:
        cfg = RunConfig(
            window_size=6,
            horizon=horizon,
            target_mode="log_realized_volatility",
            hidden_sizes=(8, 4),
            expected_interval_ns=interval_ns,
        )
        ckpt_path = tmp_path / f"vol_{horizon}m.pt"
        _write_schema8_checkpoint(ckpt_path, cfg, normalizer, model, interval_ns)
        ckpt_paths[horizon] = ckpt_path

        predictor = BayesianPredictor.load(ckpt_path, device="cpu")
        try:
            assert predictor.horizon_minutes == pytest.approx(float(horizon), rel=1e-13, abs=1e-12)
            pred = predictor.predict_market(market)
            assert pred["mean"] == pytest.approx(mu_log_rv, rel=1e-6, abs=1e-7)
            assert pred["predicted_volatility_median"] == pytest.approx(
                math.sqrt(float(horizon)) * sigma_per_min, rel=1e-6, abs=1e-9
            )
            assert pred["predicted_volatility_median"] is not None
            assert pred["log_sigma_std"] is not None
            direct_results[horizon] = fair_value(
                strike,
                current_price,
                minutes_left,
                float(pred["predicted_volatility_median"]),
                window_minutes=predictor.horizon_minutes,
                log_sigma_std=float(pred["log_sigma_std"]),
            )
        finally:
            predictor.close()

        rc = cli_main(
            [
                "fair-value",
                "--strike",
                repr(strike),
                "--minutes-left",
                repr(minutes_left),
                "--checkpoint",
                str(ckpt_path),
                "--data",
                str(csv_path),
                "--json",
            ]
        )
        assert rc == 0
        cli_results[horizon] = json.loads(capsys.readouterr().out)

    ref_cli = cli_results[15]
    ref_direct = direct_results[15]
    assert ref_cli["p_up"] == pytest.approx(ref_direct["p_up"], rel=1e-13, abs=1e-15)
    assert ref_cli["fair_yes"] == pytest.approx(ref_direct["fair_yes"], rel=1e-13, abs=1e-15)
    for horizon in (60, 549):
        assert cli_results[horizon]["p_up"] == pytest.approx(ref_cli["p_up"], rel=1e-13, abs=1e-15)
        assert cli_results[horizon]["fair_yes"] == pytest.approx(
            ref_cli["fair_yes"], rel=1e-13, abs=1e-15
        )
        assert direct_results[horizon]["p_up"] == pytest.approx(
            ref_direct["p_up"], rel=1e-13, abs=1e-15
        )
        assert direct_results[horizon]["fair_yes"] == pytest.approx(
            ref_direct["fair_yes"], rel=1e-13, abs=1e-15
        )

    with pytest.raises(ValueError):
        cli_main(
            [
                "fair-value",
                "--strike",
                repr(strike),
                "--minutes-left",
                repr(minutes_left),
                "--window-minutes",
                "15",
                "--checkpoint",
                str(ckpt_paths[549]),
                "--data",
                str(csv_path),
                "--json",
            ]
        )


def test_fixed_cost_policy_conditioned_profitability_law() -> None:
    """decide_weights must reject when policy-conditioned P(w*(G-C)-F > 0) < min_prob_profitable."""
    mean_net = 0.01
    std = 0.01
    weight = 0.1
    fixed_cost = 0.0009
    min_prob_profitable = 0.80

    unweighted_prob = probability_profitable(mean_net, std)
    assert unweighted_prob == pytest.approx(0.8413447460685429, rel=1e-12)
    assert unweighted_prob > min_prob_profitable

    conditioned_prob = probability_profitable(mean_net - fixed_cost / weight, std)
    assert conditioned_prob == pytest.approx(0.539827837277029, rel=1e-12)
    assert conditioned_prob < min_prob_profitable

    preds = PositionPredictions(
        mean_gross=np.array([mean_net]),
        aleatoric_variance=np.array([std * std]),
        epistemic_variance=np.array([0.0]),
        total_variance=np.array([std * std]),
        realized_gross=np.array([mean_net]),
        round_trip_cost=0.0,
    )

    fixed_policy = EvalDecisionPolicy(
        mode="fixed",
        max_weight=weight,
        fixed_cost=fixed_cost,
        min_prob_profitable=min_prob_profitable,
    )
    assert float(decide_weights(preds, fixed_policy)[0]) == 0.0

    kelly_policy = EvalDecisionPolicy(
        mode="kelly",
        kelly_fraction=0.001,
        max_weight=1.0,
        fixed_cost=fixed_cost,
        min_prob_profitable=min_prob_profitable,
    )
    assert float(decide_weights(preds, kelly_policy)[0]) == 0.0

    # Positive controls: removing fixed_cost or lowering min_prob_profitable below 54.0% accepts.
    assert float(
        decide_weights(
            preds,
            EvalDecisionPolicy(
                mode="fixed",
                max_weight=weight,
                fixed_cost=0.0,
                min_prob_profitable=min_prob_profitable,
            ),
        )[0]
    ) == pytest.approx(weight)
    assert float(
        decide_weights(
            preds,
            EvalDecisionPolicy(
                mode="fixed",
                max_weight=weight,
                fixed_cost=fixed_cost,
                min_prob_profitable=0.50,
            ),
        )[0]
    ) == pytest.approx(weight)


def test_deterministic_strict_zero_threshold_tie_is_zero() -> None:
    """Zero-std profitability is strict P(R > 0), so exact tie at 0.0 returns 0.0."""
    assert probability_profitable(0.0, 0.0) == 0.0
    assert probability_profitable(0.0, 0.0, df=5.0) == 0.0
    assert probability_profitable(1e-9, 0.0) == 1.0
    assert probability_profitable(-1e-9, 0.0) == 0.0

    means = np.array([0.0, 1e-9, -1e-9], dtype=np.float64)
    stds = np.zeros(3, dtype=np.float64)
    expected = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    np.testing.assert_array_equal(probability_profitable(means, stds), expected)
    np.testing.assert_array_equal(probability_profitable(means, 0.0), expected)
    np.testing.assert_array_equal(probability_profitable(means, stds, df=5.0), expected)


def test_flat_position_two_sided_zero_mean_limit_honesty() -> None:
    """Verify two-sided FLAT behavior at +1e-12 vs -1e-12 vs 0.0 (convexity jump vs ABSTAIN tie)."""
    ale_var = 0.09
    epi_var = 0.0
    total_var = ale_var + epi_var
    pos = PositionSpec(
        side=PositionSide.FLAT,
        size=10.0,
        entry_price=100.0,
        current_price=100.0,
        fee_bps=0.0,
        horizon=15,
    )
    notional = pos.size * pos.current_price
    convexity_jump = notional * math.expm1(0.5 * total_var)

    fc_pos = ReturnForecast(
        mean=1e-12, aleatoric_variance=ale_var, epistemic_variance=epi_var, horizon=15
    )
    fc_zero = ReturnForecast(
        mean=0.0, aleatoric_variance=ale_var, epistemic_variance=epi_var, horizon=15
    )
    fc_neg = ReturnForecast(
        mean=-1e-12, aleatoric_variance=ale_var, epistemic_variance=epi_var, horizon=15
    )

    permissive = DecisionPolicy(min_edge_prob=0.45)
    res_pos = assess_position(pos, fc_pos, permissive)
    res_zero = assess_position(pos, fc_zero, permissive)
    res_neg = assess_position(pos, fc_neg, permissive)

    assert res_pos.expected_net_pnl == pytest.approx(convexity_jump, abs=1e-6)
    assert res_neg.expected_net_pnl == pytest.approx(-convexity_jump, abs=1e-6)
    assert res_pos.expected_net_pnl - res_neg.expected_net_pnl == pytest.approx(
        2.0 * convexity_jump, abs=1e-6
    )

    # Abstention tie at mean == 0.0 even under permissive min_edge_prob; negative mean also abstains.
    assert res_zero.signal is PositionSignal.ABSTAIN
    assert res_zero.kelly_fraction == 0.0
    assert res_neg.signal is PositionSignal.ABSTAIN
    assert res_neg.kelly_fraction == 0.0
    assert res_pos.signal is PositionSignal.TRADE_LONG
    assert res_pos.kelly_fraction > 0.0

    # Explicitly record how mean == 0.0 aligns with the 0+ branch while 0- jumps by 2*N*(e^{V/2}-1).
    assert abs(res_zero.expected_net_pnl - res_pos.expected_net_pnl) < 1e-6
    assert abs(res_zero.expected_net_pnl - res_neg.expected_net_pnl) == pytest.approx(
        2.0 * convexity_jump, abs=1e-6
    )

    batch = assess_positions_batch(
        [1e-12, 0.0, -1e-12],
        [ale_var, ale_var, ale_var],
        [epi_var, epi_var, epi_var],
        position=pos,
        forecast_horizon=15,
        policy=permissive,
    )
    np.testing.assert_allclose(
        batch.expected_net_pnl,
        [res_pos.expected_net_pnl, res_zero.expected_net_pnl, res_neg.expected_net_pnl],
        rtol=1e-13,
        atol=1e-11,
    )
    assert batch.signals == (
        PositionSignal.TRADE_LONG,
        PositionSignal.ABSTAIN,
        PositionSignal.ABSTAIN,
    )
    np.testing.assert_allclose(
        batch.kelly_fraction,
        [res_pos.kelly_fraction, 0.0, 0.0],
        rtol=1e-13,
        atol=1e-12,
    )


def test_mz_vs_ence_adversarial_counterexample_control() -> None:
    """Two-group adversarial control shows MZ slope ~0.1531 while ENCE ~0.065 and exact Cov identity."""
    rng = np.random.default_rng(202612)
    n_total = 2_000
    n_group = 1_000
    chunk = 200  # Divides n_group evenly so both bins=2 and bins=10 preserve group means.

    v_low, e2_low = 0.835, 0.85129
    v_high, e2_high = 1.165, 0.90181

    def _build_group_errors(target_e2: float) -> np.ndarray:
        blocks = []
        for _ in range(n_group // chunk):
            half = rng.normal(0.0, 1.0, size=chunk // 2)
            raw = np.concatenate((half, -half))
            scale = math.sqrt(target_e2 / float(np.mean(raw * raw)))
            blocks.append(raw * scale)
        return np.concatenate(blocks)

    err_low = _build_group_errors(e2_low)
    err_high = _build_group_errors(e2_high)

    total_var = np.concatenate((np.full(n_group, v_low), np.full(n_group, v_high)))
    mean_net = np.zeros(n_total, dtype=np.float64)
    realized_net = np.concatenate((err_low, err_high))
    err_sq = (realized_net - mean_net) ** 2

    assert float(np.mean(err_sq[:n_group])) == pytest.approx(e2_low, rel=1e-14, abs=1e-15)
    assert float(np.mean(err_sq[n_group:])) == pytest.approx(e2_high, rel=1e-14, abs=1e-15)

    empirical_cov = float(np.mean((total_var - np.mean(total_var)) * (err_sq - np.mean(err_sq))))
    expected_slope = (e2_high - e2_low) / (v_high - v_low)
    expected_ence = 0.5 * (
        abs(math.sqrt(v_low) - math.sqrt(e2_low)) / math.sqrt(v_low)
        + abs(math.sqrt(v_high) - math.sqrt(e2_high)) / math.sqrt(v_high)
    )
    assert expected_slope == pytest.approx(0.1530909090909091, abs=1e-12)
    assert expected_ence == pytest.approx(0.06494294716093027, abs=1e-12)

    for bins in (2, 10):
        cal = evaluate_variance_calibration(mean_net, total_var, realized_net, bins=bins)
        attr = mz_variance_attribution(realized_net, mean_net, total_var, n_bins=bins)

        assert cal["mz_slope"] == pytest.approx(0.1531, abs=1e-4)
        assert cal["ence"] == pytest.approx(0.065, abs=1e-3)
        assert attr["mz_full"]["slope"] == pytest.approx(0.1531, abs=1e-4)
        if "ence" in attr:
            assert attr["ence"] == pytest.approx(0.065, abs=1e-3)
            assert attr["ence"] == pytest.approx(cal["ence"], rel=1e-13, abs=1e-15)
        assert attr["cov_between"] + attr["cov_within"] == pytest.approx(
            empirical_cov, rel=1e-13, abs=1e-15
        )
        if "cov_total" in attr:
            assert attr["cov_total"] == pytest.approx(empirical_cov, rel=1e-13, abs=1e-15)

    # Non-trivial within-bin covariance variant: cov_within != 0 and exact decomposition holds.
    delta = np.linspace(-0.08, 0.08, n_group)
    var_hetero = np.concatenate((v_low + delta, v_high + delta))
    realized_hetero = np.sqrt(var_hetero) * np.concatenate(
        (
            rng.normal(0.0, 1.0, size=n_group),
            rng.normal(0.0, 1.0, size=n_group),
        )
    )
    err_sq_hetero = (realized_hetero - mean_net) ** 2
    cov_hetero = float(
        np.mean((var_hetero - np.mean(var_hetero)) * (err_sq_hetero - np.mean(err_sq_hetero)))
    )
    attr_hetero = mz_variance_attribution(realized_hetero, mean_net, var_hetero, n_bins=2)
    assert abs(attr_hetero["cov_within"]) > 0.0
    assert attr_hetero["cov_between"] + attr_hetero["cov_within"] == pytest.approx(
        cov_hetero, rel=1e-13, abs=1e-15
    )
