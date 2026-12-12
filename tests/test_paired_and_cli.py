"""Tests for paired return-volatility BNN, asymmetric conformal calibration, evaluation guards, and CLI."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn as nn

import bayesian_neural.engine.paired_training as paired_training_mod
from bayesian_neural.cli import main as cli_main
from bayesian_neural.core import BayesianReturnModel, ModelOutput, RunConfig
from bayesian_neural.core.native_backend import is_native_available
from bayesian_neural.core.paired import (
    _LOG_ALE_MAX,
    _LOG_ALE_MIN,
    JointForecastOutput,
    PairedReturnVolatilityModel,
    joint_output_from_model_outputs,
)
from bayesian_neural.engine import (
    BayesianPredictor,
    PredictionArrays,
    evaluate_predictions,
    load_checkpoint_payload,
    save_checkpoint,
    train_model,
)
from bayesian_neural.engine.calibration import asymmetric_conformal_multipliers
from bayesian_neural.engine.paired_training import (
    PairedTrainingResult,
    assess_paired_model_position,
    forecast_from_predictors,
    joint_output_to_return_forecast,
    predict_position_from_predictor,
    train_paired_model,
)
from bayesian_neural.market import (
    ExampleSplit,
    ExogenousSeries,
    MarketSeries,
    PreparedData,
    latest_window,
    prepare_data,
)
from bayesian_neural.pricing.position import (
    DecisionPolicy,
    PositionSide,
    PositionSpec,
    assess_position,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_market(count: int = 420, seed: int = 17) -> MarketSeries:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.004, size=count - 1)
    close = np.empty(count, dtype=np.float64)
    close[0] = 50_000.0
    close[1:] = 50_000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0002, 0.002, size=count))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0002, 0.002, size=count))
    volume = rng.uniform(10.0, 250.0, size=count)
    timestamps = np.arange(count, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamps, open_, high, low, close, volume)


def test_joint_forecast_output_and_to_return_forecast_adapter() -> None:
    vol_mean = -10.5
    vol_std = 0.24
    horizon = 15
    expected_ale = horizon * math.exp(vol_mean + 0.5 * vol_std * vol_std)
    epi = 3.0e-5
    out = JointForecastOutput(
        return_mean=0.0025,
        return_aleatoric_variance=expected_ale,
        return_epistemic_variance=epi,
        return_total_variance=expected_ale + epi,
        vol_log_var_mean=vol_mean,
        vol_log_var_std=vol_std,
        horizon=horizon,
    )
    assert out.mean == pytest.approx(0.0025)
    assert out.location == pytest.approx(0.0025)
    assert out.aleatoric_variance == pytest.approx(expected_ale)
    assert out.epistemic_variance == pytest.approx(epi)
    assert out.total_variance == pytest.approx(expected_ale + epi)
    assert out.total_std == pytest.approx(math.sqrt(expected_ale + epi))
    assert out.log_sigma_std == pytest.approx(0.5 * vol_std)

    fc = joint_output_to_return_forecast(out)
    assert fc.horizon == horizon
    assert fc.mean == pytest.approx(0.0025)
    assert fc.epistemic_variance == pytest.approx(epi)
    assert fc.log_sigma_std == pytest.approx(0.5 * vol_std)
    assert fc.aleatoric_variance == pytest.approx(horizon * math.exp(vol_mean), rel=1e-12)

    batched = JointForecastOutput(
        return_mean=torch.tensor([0.001, -0.002]),
        return_aleatoric_variance=torch.tensor([expected_ale, expected_ale * 1.5]),
        return_epistemic_variance=torch.tensor([epi, epi * 2.0]),
        return_total_variance=torch.tensor([expected_ale + epi, expected_ale * 1.5 + epi * 2.0]),
        vol_log_var_mean=torch.tensor([vol_mean, vol_mean + 0.2]),
        vol_log_var_std=torch.tensor([vol_std, 0.0]),
    )
    fc1 = joint_output_to_return_forecast(batched, horizon=15, index=1)
    assert fc1.mean == pytest.approx(-0.002)
    assert fc1.aleatoric_variance == pytest.approx(expected_ale * 1.5)
    assert fc1.log_sigma_std == pytest.approx(0.0)

    with pytest.raises(ValueError, match="horizon mismatch"):
        joint_output_to_return_forecast(out, horizon=5)
    with pytest.raises(ValueError, match="horizon is required"):
        joint_output_to_return_forecast(batched)
    with pytest.raises(ValueError, match="non-negative"):
        JointForecastOutput(0.0, -1e-5, 0.0, 1e-5, -10.0, 0.1)


def test_paired_model_analytical_forward_ltv_and_assess_position() -> None:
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
    paired.validate()

    # Zero dropout layers anywhere in the paired architecture.
    assert not any(isinstance(m, nn.Dropout) for m in paired.modules())

    win_x = torch.randn(3, 6, 6)
    vol_static = torch.randn(3, 2)
    out_a = paired.forward_joint(win_x, None, vol_static_x=vol_static)
    out_b = paired.forward_joint(win_x, None, vol_static_x=vol_static)
    assert torch.equal(out_a.return_mean, out_b.return_mean)
    assert torch.equal(out_a.return_aleatoric_variance, out_b.return_aleatoric_variance)
    assert torch.equal(out_a.return_epistemic_variance, out_b.return_epistemic_variance)
    assert torch.equal(out_a.vol_log_var_mean, out_b.vol_log_var_mean)
    assert torch.equal(out_a.vol_log_var_std, out_b.vol_log_var_std)

    # Exact Law of Total Variance identity in raw log-return units.
    torch.testing.assert_close(
        out_a.return_aleatoric_variance + out_a.return_epistemic_variance,
        out_a.return_total_variance,
    )
    expected_ale = 15.0 * torch.exp(out_a.vol_log_var_mean + 0.5 * out_a.vol_log_var_std.square())
    torch.testing.assert_close(out_a.return_aleatoric_variance, expected_ale)

    out_single = paired.forward_joint(win_x[:1], None, vol_static_x=vol_static[:1])
    for side in (PositionSide.LONG, PositionSide.SHORT, PositionSide.FLAT):
        pos = PositionSpec(
            side=side,
            size=1.5,
            entry_price=50_000.0,
            current_price=50_200.0,
            fee_bps=5.0,
            horizon=15,
        )
        assessed = assess_paired_model_position(
            paired, win_x[0], None, position=pos, vol_static_x=vol_static[0]
        )
        direct_single = assess_position(
            pos, joint_output_to_return_forecast(out_single, horizon=15, index=0)
        )
        direct_batch = assess_position(
            pos, joint_output_to_return_forecast(out_a, horizon=15, index=0)
        )
        assert assessed == direct_single
        assert assessed.expected_net_pnl == pytest.approx(
            direct_batch.expected_net_pnl, rel=1e-5, abs=1e-6
        )
        assert assessed.total_pnl_variance == pytest.approx(
            direct_batch.total_pnl_variance, rel=1e-5, abs=1e-6
        )

    with pytest.raises(ValueError, match="batch size 1"):
        assess_paired_model_position(
            paired,
            win_x,
            None,
            position=PositionSpec(PositionSide.FLAT, 1.0, 100.0, 100.0, horizon=15),
            vol_static_x=vol_static,
        )


def test_train_paired_model_and_predict_position_from_predictor(tmp_path: Path) -> None:
    market = _synthetic_market(360, seed=21)
    ret_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=3,
        min_epochs=1,
        patience=3,
        batch_size=64,
        seed=5,
    )
    vol_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12, 24),
        hidden_sizes=(8, 4),
        epochs=3,
        min_epochs=1,
        patience=3,
        batch_size=64,
        seed=5,
    )
    paired_res = train_paired_model(market, ret_cfg, vol_cfg)
    assert paired_res.return_config.target_mode == "horizon_return"
    assert paired_res.vol_config.target_mode == "log_realized_volatility"

    split_out = paired_res.predict_split("test")
    assert split_out.horizon == 4
    assert isinstance(split_out.return_mean, torch.Tensor)
    assert len(split_out.return_mean) == len(paired_res.return_result.data.test)
    torch.testing.assert_close(
        split_out.return_aleatoric_variance + split_out.return_epistemic_variance,
        split_out.return_total_variance,
    )

    ret_ckpt = tmp_path / "ret.pt"
    vol_ckpt = tmp_path / "vol.pt"
    save_checkpoint(ret_ckpt, paired_res.return_result)
    save_checkpoint(vol_ckpt, paired_res.vol_result)

    ret_predictor_torch = BayesianPredictor.load(ret_ckpt, backend="torch")
    vol_predictor_torch = BayesianPredictor.load(vol_ckpt, backend="torch")
    ret_predictor = BayesianPredictor.load(ret_ckpt)
    vol_predictor = BayesianPredictor.load(vol_ckpt)
    try:
        pos = PositionSpec(
            side=PositionSide.LONG,
            size=0.5,
            entry_price=float(market.close[-5]),
            current_price=float(market.close[-1]),
            fee_bps=4.0,
            horizon=4,
        )
        policy = DecisionPolicy(max_epistemic_share=0.95, min_edge_prob=0.50)

        paired_assessment = paired_res.assess_position(market, position=pos, policy=policy)
        from_torch = predict_position_from_predictor(
            ret_predictor_torch, vol_predictor_torch, market, position=pos, policy=policy
        )
        via_torch_method = ret_predictor_torch.predict_position(
            market, position=pos, policy=policy, vol_predictor=vol_predictor_torch
        )
        assert from_torch == paired_assessment
        assert via_torch_method == paired_assessment

        from_predictors = predict_position_from_predictor(
            ret_predictor, vol_predictor, market, position=pos, policy=policy
        )
        via_method = ret_predictor.predict_position(
            market, position=pos, policy=policy, vol_predictor=vol_predictor
        )
        assert from_predictors == via_method
        assert from_predictors.signal == paired_assessment.signal
        assert from_predictors.expected_net_pnl == pytest.approx(
            paired_assessment.expected_net_pnl, rel=1e-5, abs=1e-5
        )
        assert from_predictors.total_pnl_variance == pytest.approx(
            paired_assessment.total_pnl_variance, rel=1e-5, abs=1e-5
        )

        # Single return predictor fallback works without a volatility predictor.
        ret_only = predict_position_from_predictor(
            ret_predictor, None, market, position=pos, policy=policy
        )
        assert ret_predictor.predict_position(market, position=pos, policy=policy) == ret_only
        assert math.isfinite(ret_only.expected_net_pnl)
        assert ret_only.aleatoric_pnl_variance + ret_only.epistemic_pnl_variance == pytest.approx(
            ret_only.total_pnl_variance, rel=1e-12
        )

        # InferenceWindow path also works cleanly when configs share static features.
        ret_win = latest_window(market, ret_cfg, paired_res.return_result.data.expected_interval_ns)
        ret_only_win = predict_position_from_predictor(
            ret_predictor, None, ret_win, position=pos, policy=policy
        )
        assert ret_only_win == ret_only

        # Fail closed on wrong target_mode or horizon mismatch.
        with pytest.raises(ValueError, match="horizon_return"):
            predict_position_from_predictor(vol_predictor, None, market, position=pos)
        wrong_h_pos = PositionSpec(PositionSide.FLAT, 1.0, 100.0, 100.0, horizon=15)
        with pytest.raises(ValueError, match="horizon mismatch"):
            predict_position_from_predictor(
                ret_predictor, vol_predictor, market, position=wrong_h_pos
            )
    finally:
        ret_predictor_torch.close()
        vol_predictor_torch.close()
        ret_predictor.close()
        vol_predictor.close()


def test_asymmetric_conformal_multipliers_skewed_coverage_and_validation() -> None:
    rng = np.random.default_rng(99)
    # Right-skewed calibration residuals (short left tail, heavy right tail).
    cal_z = rng.exponential(scale=1.0, size=400) - 0.8
    mults = asymmetric_conformal_multipliers(cal_z, levels=(0.5, 0.8, 0.95))
    for level in (0.5, 0.8, 0.95):
        q_lo, q_hi = mults[level]
        assert q_lo < q_hi
        assert q_lo + q_hi >= 0.0

    # Empirical coverage on fresh exchangeable draws meets or exceeds nominal level.
    test_z = rng.exponential(scale=1.0, size=4000) - 0.8
    for level, (q_lo, q_hi) in mults.items():
        covered = float(np.mean((test_z >= -q_lo) & (test_z <= q_hi)))
        assert covered >= level - 0.02

    # Custom tail allocation shifts lower vs upper quantiles monotonically.
    left_heavy = asymmetric_conformal_multipliers(cal_z, levels=(0.8,), lower_tail_share=0.25)[0.8]
    right_heavy = asymmetric_conformal_multipliers(cal_z, levels=(0.8,), lower_tail_share=0.75)[0.8]
    assert left_heavy[0] >= right_heavy[0]
    assert left_heavy[1] <= right_heavy[1]

    # Finite-sample rank boundary check: n=38 requires rank 39 > 38 at 0.95 (tail 0.975).
    with pytest.raises(ValueError, match="requires rank"):
        asymmetric_conformal_multipliers(np.ones(38), levels=(0.95,))
    with pytest.raises(ValueError, match="lower_tail_share"):
        asymmetric_conformal_multipliers(cal_z, lower_tail_share=1.0)


def test_evaluation_target_mode_guard() -> None:
    market = _synthetic_market(300, seed=12)
    vol_cfg = RunConfig(
        window_size=5,
        horizon=4,
        target_mode="log_realized_volatility",
    )
    vol_data = prepare_data(market, vol_cfg)
    # Deliberately mix target signs in normalized space so raw targets could cross zero.
    mixed_preds = PredictionArrays(
        location=np.linspace(-0.5, 0.5, 12),
        aleatoric_variance=np.full(12, 0.4),
        epistemic_variance=np.full(12, 0.1),
        total_variance=np.full(12, 0.5),
        target=np.linspace(-2.0, 20.0, 12),
    )
    vol_eval = evaluate_predictions(mixed_preds, vol_data.normalizer, vol_cfg)
    assert vol_eval.metrics["target_mode"] == "log_realized_volatility"
    assert vol_eval.metrics["directional_metrics_valid"] is False
    assert vol_eval.metrics["directional_accuracy"] is None
    assert vol_eval.metrics["directional_log_loss"] is None
    assert vol_eval.metrics["brier_score"] is None
    assert vol_eval.metrics["direction_calibration_ece"] is None
    assert vol_eval.metrics["mean_probability_up"] is None
    assert vol_eval.metrics["mean_probability_down"] is None
    assert vol_eval.metrics["qlike_variance"] >= 0.0
    assert (
        vol_eval.metrics["mean_predicted_volatility_median"]
        <= vol_eval.metrics["mean_predicted_volatility_mean"]
    )
    assert math.isfinite(vol_eval.metrics["volatility_rmse_raw"])
    assert math.isfinite(vol_eval.metrics["log_sigma_std_mean"])
    assert "predictive_student_t_nll_normalized" not in vol_eval.metrics

    ret_cfg = RunConfig(window_size=5, horizon=4, target_mode="horizon_return")
    ret_data = prepare_data(market, ret_cfg)
    ret_eval = evaluate_predictions(mixed_preds, ret_data.normalizer, ret_cfg)
    assert ret_eval.metrics["target_mode"] == "horizon_return"
    assert ret_eval.metrics["directional_metrics_valid"] is True
    assert ret_eval.metrics["directional_accuracy"] is not None
    assert ret_eval.metrics["mean_probability_up"] is not None
    assert "qlike_variance" not in ret_eval.metrics


def test_cli_help_and_position_and_fair_value_execution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONPATH"] = str(REPO_ROOT)

    for subcmd in ([], ["position"], ["fair-value"]):
        proc = subprocess.run(
            [sys.executable, "-m", "bayesian_neural", *subcmd, "--help"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # Explicit-moment `position` CLI execution (JSON + readable summary).
    rc = cli_main(
        [
            "position",
            "--side",
            "long",
            "--size",
            "2.0",
            "--entry-price",
            "50000",
            "--current-price",
            "50100",
            "--fee-bps",
            "5",
            "--horizon",
            "15",
            "--mean",
            "0.004",
            "--aleatoric-var",
            "1e-4",
            "--epistemic-var",
            "1e-5",
            "--log-sigma-std",
            "0.1",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["signal"] in ("HOLD", "EXIT", "ABSTAIN")
    assert payload["aleatoric_pnl_variance"] + payload["epistemic_pnl_variance"] == pytest.approx(
        payload["total_pnl_variance"], rel=1e-12
    )

    rc_text = cli_main(
        [
            "position",
            "--side",
            "flat",
            "--size",
            "1.0",
            "--current-price",
            "50000",
            "--mean",
            "0.005",
            "--aleatoric-var",
            "1e-4",
            "--epistemic-var",
            "1e-5",
        ]
    )
    assert rc_text == 0
    text_out = capsys.readouterr().out
    assert "Signal:" in text_out
    assert "PnL intervals:" in text_out

    # Real paired checkpoint + CSV & Parquet execution for `position` and `fair-value`.
    market = _synthetic_market(320, seed=31)
    ret_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=64,
    )
    paired_res = train_paired_model(market, ret_cfg)
    ret_ckpt = tmp_path / "ret.pt"
    vol_ckpt = tmp_path / "vol.pt"
    save_checkpoint(ret_ckpt, paired_res.return_result)
    save_checkpoint(vol_ckpt, paired_res.vol_result)

    csv_path = tmp_path / "market.csv"
    parquet_path = tmp_path / "market.parquet"
    frame = pl.DataFrame(
        {
            "timestamp_ns": market.timestamp_ns,
            "open": market.open,
            "high": market.high,
            "low": market.low,
            "close": market.close,
            "volume": market.volume,
        }
    )
    frame.write_csv(csv_path)
    frame.write_parquet(parquet_path)

    rc_paired_csv = cli_main(
        [
            "position",
            str(ret_ckpt),
            "--vol-checkpoint",
            str(vol_ckpt),
            "--data",
            str(csv_path),
            "--side",
            "short",
            "--size",
            "1.0",
            "--json",
        ]
    )
    assert rc_paired_csv == 0
    csv_payload = json.loads(capsys.readouterr().out)

    rc_paired_pq = cli_main(
        [
            "position",
            "--checkpoint",
            str(ret_ckpt),
            "--vol-checkpoint",
            str(vol_ckpt),
            "--data",
            str(parquet_path),
            "--side",
            "short",
            "--size",
            "1.0",
            "--json",
        ]
    )
    assert rc_paired_pq == 0
    pq_payload = json.loads(capsys.readouterr().out)
    assert csv_payload == pq_payload

    # `fair-value` with explicit inputs and with vol checkpoint + data.
    rc_fv_json = cli_main(
        [
            "fair-value",
            "--strike",
            "50000",
            "--current",
            "50250",
            "--minutes-left",
            "7.5",
            "--sigma15",
            "0.004",
            "--market-yes",
            "0.55",
            "--json",
        ]
    )
    assert rc_fv_json == 0
    fv_payload = json.loads(capsys.readouterr().out)
    assert 0.5 < fv_payload["p_up"] < 1.0
    assert fv_payload["edge"] == pytest.approx(fv_payload["fair_yes"] - 0.55)

    rc_fv_ckpt = cli_main(
        [
            "fair-value",
            "--strike",
            str(float(market.close[-1]) * 0.999),
            "--minutes-left",
            "7.5",
            "--checkpoint",
            str(vol_ckpt),
            "--data",
            str(parquet_path),
            "--json",
        ]
    )
    assert rc_fv_ckpt == 0
    fv_ckpt_payload = json.loads(capsys.readouterr().out)
    assert 0.0 < fv_ckpt_payload["p_up"] < 1.0


def test_train_paired_model_backend_passthrough_and_alignment_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _synthetic_market(320, seed=41)
    ret_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=64,
        seed=3,
    )
    vol_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=64,
        seed=3,
    )

    seen_backends: list[str] = []
    real_train_model = paired_training_mod.train_model

    def _spy_train_model(config, data, **kwargs):
        seen_backends.append(str(kwargs.get("backend")))
        return real_train_model(config, data, **kwargs)

    monkeypatch.setattr(paired_training_mod, "train_model", _spy_train_model)
    paired_res = train_paired_model(market, ret_cfg, vol_cfg, backend="torch")
    assert seen_backends == ["torch", "torch"]

    # Misalign test split timestamps & anchors in a copied PreparedData and verify both
    # train_paired_model and PairedTrainingResult.predict_split fail loudly.
    ret_data = paired_res.return_result.data
    vol_data = paired_res.vol_result.data
    bad_test = ExampleSplit(
        inputs=vol_data.test.inputs,
        targets=vol_data.test.targets,
        start_bar=vol_data.test.start_bar,
        end_bar=vol_data.test.end_bar,
        target_end_bar=vol_data.test.target_end_bar,
        end_time_ns=vol_data.test.end_time_ns + 1,
        static_inputs=vol_data.test.static_inputs,
    )
    bad_vol_data = PreparedData(
        train=vol_data.train,
        validation=vol_data.validation,
        test=bad_test,
        normalizer=vol_data.normalizer,
        expected_interval_ns=vol_data.expected_interval_ns,
    )
    with pytest.raises(ValueError, match="end_time_ns mismatch"):
        train_paired_model(
            market,
            ret_cfg,
            vol_cfg,
            return_data=ret_data,
            vol_data=bad_vol_data,
            backend="torch",
        )

    bad_bar_test = ExampleSplit(
        inputs=vol_data.test.inputs,
        targets=vol_data.test.targets,
        start_bar=vol_data.test.start_bar + 1,
        end_bar=vol_data.test.end_bar + 1,
        target_end_bar=vol_data.test.target_end_bar + 1,
        end_time_ns=vol_data.test.end_time_ns,
        static_inputs=vol_data.test.static_inputs,
    )
    bad_bar_vol_data = PreparedData(
        train=vol_data.train,
        validation=vol_data.validation,
        test=bad_bar_test,
        normalizer=vol_data.normalizer,
        expected_interval_ns=vol_data.expected_interval_ns,
    )
    bad_paired = PairedTrainingResult(
        paired_model=paired_res.paired_model,
        return_result=paired_res.return_result,
        vol_result=replace(paired_res.vol_result, data=bad_bar_vol_data),
        return_config=paired_res.return_config,
        vol_config=paired_res.vol_config,
    )
    with pytest.raises(ValueError, match="start_bar mismatch"):
        bad_paired.predict_split("test")


def test_joint_output_ltv_aggregation_and_log_ale_clamp_laws() -> None:
    """Verify exact H*exp(mu_V + 0.5*sigma_V^2) + sigma_epi^2 law, clamp safety, and shape guards."""
    ret_scale = 0.004
    ret_center = -0.0001
    vol_scale = 0.8
    vol_center = -10.5
    horizon = 15

    ret_out = ModelOutput(
        mean=torch.tensor([0.25, -0.50]),
        aleatoric_variance=torch.tensor([0.8, 1.2]),
        epistemic_variance=torch.tensor([0.15, 0.30]),
        total_variance=torch.tensor([0.95, 1.50]),
    )
    vol_out = ModelOutput(
        mean=torch.tensor([-0.4, 0.7]),
        aleatoric_variance=torch.tensor([0.20, 0.45]),
        epistemic_variance=torch.tensor([0.05, 0.15]),
        total_variance=torch.tensor([0.25, 0.60]),
    )

    out_h = joint_output_from_model_outputs(
        ret_out,
        vol_out,
        horizon=horizon,
        return_target_scale=ret_scale,
        return_target_center=ret_center,
        vol_target_scale=vol_scale,
        vol_target_center=vol_center,
    )
    out_1 = joint_output_from_model_outputs(
        ret_out,
        vol_out,
        horizon=1,
        return_target_scale=ret_scale,
        return_target_center=ret_center,
        vol_target_scale=vol_scale,
        vol_target_center=vol_center,
    )

    mu_r = ret_out.mean.to(torch.float64) * ret_scale + ret_center
    epi_r = ret_out.epistemic_variance.to(torch.float64) * (ret_scale**2)
    mu_v = vol_out.mean.to(torch.float64) * vol_scale + vol_center
    var_v = vol_out.total_variance.to(torch.float64) * (vol_scale**2)
    expected_ale = float(horizon) * torch.exp(mu_v + 0.5 * var_v)
    expected_tot = expected_ale + epi_r

    torch.testing.assert_close(out_h.return_mean, mu_r, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(
        out_h.return_aleatoric_variance, expected_ale, rtol=1e-12, atol=1e-15
    )
    torch.testing.assert_close(out_h.return_epistemic_variance, epi_r, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(out_h.return_total_variance, expected_tot, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(out_h.vol_log_var_mean, mu_v, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(out_h.vol_log_var_std, torch.sqrt(var_v), rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(
        out_h.return_aleatoric_variance,
        float(horizon) * out_1.return_aleatoric_variance,
        rtol=1e-12,
        atol=1e-15,
    )

    # Extreme mu_V + 0.5 * sigma_V^2 values must clamp cleanly without overflow or underflow.
    ret_ext = ModelOutput(
        mean=torch.zeros(3),
        aleatoric_variance=torch.ones(3) * 0.1,
        epistemic_variance=torch.tensor([1e-6, 2e-6, 3e-6]),
        total_variance=torch.tensor([0.1 + 1e-6, 0.1 + 2e-6, 0.1 + 3e-6]),
    )
    vol_ext = ModelOutput(
        mean=torch.tensor([-200.0, 100.0, -50.0]),
        aleatoric_variance=torch.tensor([0.0, 0.0, 300.0]),
        epistemic_variance=torch.tensor([0.0, 0.0, 100.0]),
        total_variance=torch.tensor([0.0, 0.0, 400.0]),
    )
    out_ext = joint_output_from_model_outputs(ret_ext, vol_ext, horizon=horizon)
    assert torch.isfinite(out_ext.return_aleatoric_variance).all()
    assert torch.isfinite(out_ext.return_total_variance).all()
    expected_clamped = torch.tensor(
        [
            horizon * math.exp(_LOG_ALE_MIN),
            horizon * math.exp(_LOG_ALE_MAX),
            horizon * math.exp(_LOG_ALE_MAX),
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(
        out_ext.return_aleatoric_variance, expected_clamped, rtol=1e-12, atol=0.0
    )
    torch.testing.assert_close(
        out_ext.return_total_variance,
        out_ext.return_aleatoric_variance + out_ext.return_epistemic_variance,
        rtol=1e-12,
        atol=0.0,
    )

    # Shape mismatch guard prevents silent [1] vs [3] broadcasting.
    ret_one = ModelOutput(
        mean=torch.zeros(1),
        aleatoric_variance=torch.ones(1),
        epistemic_variance=torch.ones(1),
        total_variance=torch.full((1,), 2.0),
    )
    with pytest.raises(ValueError, match="shapes must match"):
        joint_output_from_model_outputs(ret_one, vol_out, horizon=horizon)
    with pytest.raises(ValueError, match="all be floats or all be tensors"):
        JointForecastOutput(0.0, torch.tensor([1.0]), 0.0, 1.0, -10.0, 0.1)


@pytest.mark.skipif(not is_native_available(), reason="Native C11 backend unavailable")
def test_bayesian_predictor_native_vs_torch_parity_with_rv_and_gk(tmp_path: Path) -> None:
    """Native predictor matches PyTorch < 1e-5 even when num_rv_static_features < num_static_features."""
    market = _synthetic_market(420, seed=55)
    cfg = RunConfig(
        window_size=8,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
        gk_horizons=(5, 15),
        hidden_sizes=(16, 8),
        epochs=3,
        min_epochs=1,
        patience=3,
        batch_size=64,
        seed=11,
    )
    data = prepare_data(market, cfg)
    result = train_model(cfg, data, close=market.close, backend="torch")
    assert result.model.num_rv_static_features == 2
    assert result.model.num_static_features == 4

    ckpt_path = tmp_path / "rv_gk.pt"
    save_checkpoint(ckpt_path, result)

    with pytest.raises(ValueError, match="supports 'auto', 'torch', or 'native'"):
        BayesianPredictor.load(ckpt_path, backend="mlx")

    pred_native = BayesianPredictor.load(ckpt_path, device="cpu", backend="native")
    pred_torch = BayesianPredictor.load(ckpt_path, device="cpu", backend="torch")
    pred_auto = BayesianPredictor.load(ckpt_path, device="cpu", backend="auto")
    try:
        assert pred_native.native_engine is not None
        assert pred_auto.native_engine is not None
        assert pred_torch.native_engine is None

        norm_win = data.normalizer.normalize_inputs(data.test.inputs[0])
        assert data.test.static_inputs is not None
        norm_static = data.normalizer.normalize_static(data.test.static_inputs[0])

        out_native = pred_native.predict_normalized(norm_win, norm_static)
        out_torch = pred_torch.predict_normalized(norm_win, norm_static)
        out_auto = pred_auto.predict_normalized(norm_win, norm_static)
        for field in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
            diff = float((getattr(out_native, field) - getattr(out_torch, field)).abs().max())
            assert diff < 1e-5
            assert torch.equal(getattr(out_native, field), getattr(out_auto, field))

        mkt_native = pred_native.predict_market(market)
        mkt_torch = pred_torch.predict_market(market)
        for key in (
            "mean",
            "aleatoric_variance",
            "epistemic_variance",
            "total_variance",
            "predicted_volatility_median",
        ):
            assert abs(float(mkt_native[key] or 0.0) - float(mkt_torch[key] or 0.0)) < 1e-5
    finally:
        pred_native.close()
        pred_torch.close()
        pred_auto.close()


def test_schema8_exogenous_checkpoint_roundtrip_and_trust_boundaries(tmp_path: Path) -> None:
    """Schema-8 checkpoints support exogenous static features while preserving fail-closed checks."""
    market = _synthetic_market(420, seed=77)
    rng = np.random.default_rng(77)
    exog_vals = rng.normal(0.0, 1.0, size=(market.bars, 2)).astype(np.float32)
    exog = ExogenousSeries(market.timestamp_ns, exog_vals, ("funding_rate", "basis_bps"))

    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        hidden_sizes=(12, 6),
        epochs=3,
        min_epochs=1,
        patience=3,
        batch_size=64,
        seed=7,
    )
    data = prepare_data(market, cfg, exogenous=exog)
    assert data.normalizer.static_center is not None
    assert len(data.normalizer.static_center) == cfg.resolved_static_features + 2

    result = train_model(cfg, data, close=market.close, backend="torch")
    ckpt_path = tmp_path / "exog.pt"
    save_checkpoint(ckpt_path, result)

    payload = load_checkpoint_payload(ckpt_path)
    assert payload["static_feature_names"] == [
        "log_rv_5",
        "log_rv_15",
        "log_gk_5",
        "exog_0",
        "exog_1",
    ]

    pred_torch = BayesianPredictor.load(ckpt_path, device="cpu", backend="torch")
    try:
        assert pred_torch.model.num_static_features == 5
        mkt_out = pred_torch.predict_market(market, exogenous=exog)
        assert math.isfinite(float(mkt_out["mean"] or 0.0))
        assert float(mkt_out["total_variance"] or 0.0) > 0.0

        # Omitting exogenous for an exogenous-trained checkpoint fails closed.
        with pytest.raises(ValueError, match="static features"):
            pred_torch.predict_market(market)
    finally:
        pred_torch.close()

    if is_native_available():
        pred_native = BayesianPredictor.load(ckpt_path, device="cpu", backend="native")
        pred_torch_cmp = BayesianPredictor.load(ckpt_path, device="cpu", backend="torch")
        try:
            mkt_n = pred_native.predict_market(market, exogenous=exog)
            mkt_t = pred_torch_cmp.predict_market(market, exogenous=exog)
            assert abs(float(mkt_n["mean"] or 0.0) - float(mkt_t["mean"] or 0.0)) < 1e-5
            assert (
                abs(float(mkt_n["total_variance"] or 0.0) - float(mkt_t["total_variance"] or 0.0))
                < 1e-5
            )
        finally:
            pred_native.close()
            pred_torch_cmp.close()

    # Trust boundaries still reject tampered base names, duplicate names, or mismatched normalizer width.
    bad_base = dict(payload)
    bad_base["static_feature_names"] = [
        "tampered_rv_5",
        "log_rv_15",
        "log_gk_5",
        "exog_0",
        "exog_1",
    ]
    torch.save(bad_base, tmp_path / "bad_base.pt")
    with pytest.raises(ValueError, match="contract"):
        load_checkpoint_payload(tmp_path / "bad_base.pt")

    bad_dup = dict(payload)
    bad_dup["static_feature_names"] = ["log_rv_5", "log_rv_15", "log_gk_5", "exog_0", "exog_0"]
    torch.save(bad_dup, tmp_path / "bad_dup.pt")
    with pytest.raises(ValueError, match="contract"):
        load_checkpoint_payload(tmp_path / "bad_dup.pt")

    bad_short = dict(payload)
    bad_short["static_feature_names"] = ["log_rv_5", "log_rv_15", "log_gk_5"]
    torch.save(bad_short, tmp_path / "bad_short.pt")
    with pytest.raises(ValueError, match="static feature width"):
        load_checkpoint_payload(tmp_path / "bad_short.pt")


@pytest.mark.skipif(not is_native_available(), reason="Native C11 backend unavailable")
def test_paired_predict_split_native_vs_torch_parity() -> None:
    """PairedTrainingResult.predict_split('test', backend='native') matches 'torch' within <= 1e-5."""
    market = _synthetic_market(380, seed=88)
    ret_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        hidden_sizes=(12, 6),
        epochs=3,
        min_epochs=1,
        patience=3,
        batch_size=64,
        seed=8,
    )
    vol_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
        gk_horizons=(5, 15),
        hidden_sizes=(12, 6),
        epochs=3,
        min_epochs=1,
        patience=3,
        batch_size=64,
        seed=8,
    )
    paired_res = train_paired_model(market, ret_cfg, vol_cfg, backend="torch")
    out_native = paired_res.predict_split("test", backend="native")
    out_torch = paired_res.predict_split("test", backend="torch")
    out_auto = paired_res.predict_split("test", backend="auto")

    for field in (
        "return_mean",
        "return_aleatoric_variance",
        "return_epistemic_variance",
        "return_total_variance",
        "vol_log_var_mean",
        "vol_log_var_std",
    ):
        native_t = getattr(out_native, field)
        torch_t = getattr(out_torch, field)
        auto_t = getattr(out_auto, field)
        assert isinstance(native_t, torch.Tensor)
        assert isinstance(torch_t, torch.Tensor)
        assert isinstance(auto_t, torch.Tensor)
        assert float((native_t - torch_t).abs().max()) <= 1e-5
        assert torch.equal(native_t, auto_t)

    with pytest.raises(ValueError, match="supports 'auto', 'torch', or 'native'"):
        paired_res.predict_split("test", backend="mlx")


def test_train_paired_model_and_forecast_with_exogenous_smoke(tmp_path: Path) -> None:
    """train_paired_model(..., exogenous=...) and forecast_from_predictors(..., exogenous=...) work end-to-end."""
    market = _synthetic_market(360, seed=99)
    rng = np.random.default_rng(99)
    exog = ExogenousSeries(
        market.timestamp_ns,
        rng.normal(0.0, 1.0, size=(market.bars, 2)).astype(np.float32),
        ("oi_z", "funding_z"),
    )
    ret_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(5, 15),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=64,
        seed=12,
    )
    vol_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=64,
        seed=12,
    )

    paired_res = train_paired_model(market, ret_cfg, vol_cfg, exogenous=exog, backend="torch")
    assert paired_res.return_result.model.num_static_features == 4
    assert paired_res.vol_result.model.num_static_features == 5

    split_out = paired_res.predict_split("test", backend="torch")
    assert len(split_out.return_mean) == len(paired_res.return_result.data.test)

    ret_ckpt = tmp_path / "ret_exog.pt"
    vol_ckpt = tmp_path / "vol_exog.pt"
    save_checkpoint(ret_ckpt, paired_res.return_result)
    save_checkpoint(vol_ckpt, paired_res.vol_result)

    ret_pred = BayesianPredictor.load(ret_ckpt)
    vol_pred = BayesianPredictor.load(vol_ckpt)
    try:
        ret_mkt = ret_pred.predict_market(market, exogenous=exog)
        assert math.isfinite(float(ret_mkt["mean"] or 0.0))

        forecast = forecast_from_predictors(ret_pred, vol_pred, market, exogenous=exog)
        assert forecast.horizon == 4
        assert math.isfinite(forecast.mean)
        assert forecast.aleatoric_variance > 0.0

        pos = PositionSpec(
            side=PositionSide.LONG,
            size=1.0,
            entry_price=float(market.close[-5]),
            current_price=float(market.close[-1]),
            horizon=4,
        )
        assessment = ret_pred.predict_position(
            market, position=pos, vol_predictor=vol_pred, exogenous=exog
        )
        assert math.isfinite(assessment.expected_net_pnl)
    finally:
        ret_pred.close()
        vol_pred.close()


def test_cli_predict_and_position_backend_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI predict, fair-value, and position forward --backend cleanly."""
    market = _synthetic_market(320, seed=105)
    ret_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="horizon_return",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=2,
        min_epochs=1,
        patience=2,
        batch_size=64,
    )
    paired_res = train_paired_model(market, ret_cfg, backend="torch")
    ret_ckpt = tmp_path / "ret.pt"
    vol_ckpt = tmp_path / "vol.pt"
    save_checkpoint(ret_ckpt, paired_res.return_result)
    save_checkpoint(vol_ckpt, paired_res.vol_result)

    parquet_path = tmp_path / "market.parquet"
    pl.DataFrame(
        {
            "timestamp_ns": market.timestamp_ns,
            "open": market.open,
            "high": market.high,
            "low": market.low,
            "close": market.close,
            "volume": market.volume,
        }
    ).write_parquet(parquet_path)

    assert (
        cli_main(
            [
                "predict",
                str(vol_ckpt),
                "--data",
                str(parquet_path),
                "--backend",
                "torch",
            ]
        )
        == 0
    )
    pred_torch_json = json.loads(capsys.readouterr().out)

    if is_native_available():
        assert (
            cli_main(
                [
                    "predict",
                    str(vol_ckpt),
                    "--data",
                    str(parquet_path),
                    "--backend",
                    "native",
                ]
            )
            == 0
        )
        pred_native_json = json.loads(capsys.readouterr().out)
        assert abs(pred_native_json["mean"] - pred_torch_json["mean"]) < 1e-5

        assert (
            cli_main(
                [
                    "fair-value",
                    "--strike",
                    str(float(market.close[-1])),
                    "--minutes-left",
                    "7.5",
                    "--checkpoint",
                    str(vol_ckpt),
                    "--data",
                    str(parquet_path),
                    "--backend",
                    "native",
                    "--json",
                ]
            )
            == 0
        )
        fv_json = json.loads(capsys.readouterr().out)
        assert 0.0 < fv_json["p_up"] < 1.0

        assert (
            cli_main(
                [
                    "position",
                    str(ret_ckpt),
                    "--vol-checkpoint",
                    str(vol_ckpt),
                    "--data",
                    str(parquet_path),
                    "--backend",
                    "native",
                    "--json",
                ]
            )
            == 0
        )
        pos_json = json.loads(capsys.readouterr().out)
        assert pos_json["signal"] in ("HOLD", "EXIT", "ABSTAIN")
