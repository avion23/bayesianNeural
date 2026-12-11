"""Eternal mathematical laws and MC-oracle verification for position pricing & PnL eval."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bayesian_neural.engine.pnl_evaluation import (
    EvalDecisionPolicy,
    PositionPredictions,
    decide_weights,
    evaluate_conformal_pnl_intervals,
    evaluate_pit,
    evaluate_position_forecaster,
    evaluate_variance_calibration,
    probability_profitable,
)
from bayesian_neural.pricing.position import (
    DecisionPolicy,
    PositionSide,
    PositionSignal,
    PositionSpec,
    ReturnForecast,
    assess_position,
)
from bayesian_neural.pricing.position import (
    main as position_main,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_zero_torch_imports_in_pricing_and_pnl_modules() -> None:
    """Pure core math modules must never import torch (neither statically nor dynamically)."""
    for rel in (
        "bayesian_neural/pricing/position.py",
        "bayesian_neural/engine/pnl_evaluation.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] != "torch"

    probe = "\n".join(
        [
            "import importlib.util, sys",
            "for name, path in [('pos_mod', 'bayesian_neural/pricing/position.py'), ('pnl_mod', 'bayesian_neural/engine/pnl_evaluation.py')]:",
            "    spec = importlib.util.spec_from_file_location(name, path)",
            "    mod = importlib.util.module_from_spec(spec)",
            "    sys.modules[name] = mod",
            "    spec.loader.exec_module(mod)",
            "assert 'torch' not in sys.modules, [k for k in sys.modules if 'torch' in k]",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("side", [PositionSide.LONG, PositionSide.SHORT, PositionSide.FLAT])
@pytest.mark.parametrize("log_sigma_std", [0.0, 0.25])
@pytest.mark.parametrize("mean", [-0.006, 0.0, 0.008])
def test_law_of_total_variance_identity(
    side: PositionSide, log_sigma_std: float, mean: float
) -> None:
    """aleatoric_pnl_variance + epistemic_pnl_variance == total_pnl_variance identically."""
    pos = PositionSpec(
        side=side,
        size=2.5,
        entry_price=50_000.0,
        current_price=50_400.0,
        fee_bps=8.0,
        horizon=15,
        entry_fee_paid=0.0 if side is PositionSide.FLAT else 100.0,
    )
    fc = ReturnForecast(
        mean=mean,
        aleatoric_variance=9e-5,
        epistemic_variance=4e-5,
        horizon=15,
        log_sigma_std=log_sigma_std,
    )
    res = assess_position(pos, fc)
    assert res.aleatoric_pnl_variance >= 0.0
    assert res.epistemic_pnl_variance >= 0.0
    assert res.aleatoric_pnl_variance + res.epistemic_pnl_variance == pytest.approx(
        res.total_pnl_variance, rel=1e-13, abs=1e-12
    )
    assert res.epistemic_variance_share == pytest.approx(
        res.epistemic_pnl_variance / res.total_pnl_variance, rel=1e-13, abs=1e-15
    )


@pytest.mark.parametrize("side", [PositionSide.LONG, PositionSide.SHORT])
@pytest.mark.parametrize("log_sigma_std", [0.0, 0.30])
def test_mc_oracle_matches_lognormal_and_gh16_moments_and_probs(
    side: PositionSide, log_sigma_std: float
) -> None:
    """Test-only nested MC oracle confirms exact moments, LTV decomposition, P(profit), and intervals."""
    rng = np.random.default_rng(202612)
    size = 1.5
    entry_price = 100.0
    current_price = 103.0
    fee_bps = 12.0
    fee_rate = fee_bps / 10_000.0
    entry_fee = 1.8
    mu = 0.004 if side is PositionSide.LONG else -0.005
    ale_var = 0.0016
    epi_var = 0.0009

    pos = PositionSpec(
        side=side,
        size=size,
        entry_price=entry_price,
        current_price=current_price,
        fee_bps=fee_bps,
        horizon=15,
        entry_fee_paid=entry_fee,
    )
    fc = ReturnForecast(
        mean=mu,
        aleatoric_variance=ale_var,
        epistemic_variance=epi_var,
        horizon=15,
        log_sigma_std=log_sigma_std,
    )
    res = assess_position(pos, fc)

    # Nested MC: outer epistemic draws (M, S_a), inner aleatoric draws (eps | M, S_a).
    n_outer = 4_000
    n_inner = 400
    m_draws = rng.normal(mu, math.sqrt(epi_var), size=(n_outer, 1))
    if log_sigma_std > 0.0:
        z_sigma = rng.normal(0.0, 1.0, size=(n_outer, 1))
        sigma_a = math.sqrt(ale_var) * np.exp(log_sigma_std * z_sigma)
    else:
        sigma_a = np.full((n_outer, 1), math.sqrt(ale_var))
    eps_draws = rng.normal(0.0, 1.0, size=(n_outer, n_inner)) * sigma_a
    r = m_draws + eps_draws
    exp_r = np.exp(r)

    if side is PositionSide.LONG:
        pnl = size * ((1.0 - fee_rate) * current_price * exp_r - entry_price) - entry_fee
        inc = size * (1.0 - fee_rate) * current_price * (exp_r - 1.0)
    else:
        pnl = size * (entry_price - (1.0 + fee_rate) * current_price * exp_r) - entry_fee
        inc = size * (1.0 + fee_rate) * current_price * (1.0 - exp_r)

    mc_mean = float(np.mean(pnl))
    mc_inc_mean = float(np.mean(inc))
    mc_ale_var = float(np.mean(np.var(pnl, axis=1, ddof=0)))
    mc_epi_var = float(np.var(np.mean(pnl, axis=1), ddof=0))
    mc_tot_var = float(np.var(pnl, ddof=0))
    mc_prob_prof = float(np.mean(pnl > 0.0))
    mc_prob_hold = float(np.mean(inc > 0.0))
    mc_q10, mc_q90 = np.quantile(pnl, [0.10, 0.90])

    assert res.expected_net_pnl == pytest.approx(mc_mean, rel=0.03, abs=0.05)
    assert res.expected_incremental_pnl == pytest.approx(mc_inc_mean, rel=0.03, abs=0.05)
    assert res.aleatoric_pnl_variance == pytest.approx(mc_ale_var, rel=0.04, abs=0.05)
    assert res.epistemic_pnl_variance == pytest.approx(mc_epi_var, rel=0.05, abs=0.05)
    assert res.total_pnl_variance == pytest.approx(mc_tot_var, rel=0.04, abs=0.05)
    assert res.probability_profitable == pytest.approx(mc_prob_prof, abs=0.01)
    assert res.probability_hold_beats_exit == pytest.approx(mc_prob_hold, abs=0.01)
    assert res.pnl_interval_80[0] == pytest.approx(float(mc_q10), rel=0.03, abs=0.1)
    assert res.pnl_interval_80[1] == pytest.approx(float(mc_q90), rel=0.03, abs=0.1)


def test_fee_monotonicity_and_sunk_entry_fee_separation() -> None:
    """Higher fee_bps reduces expected PnL and P(profit); entry_fee_paid is sunk for HOLD/EXIT."""
    fc = ReturnForecast(mean=0.004, aleatoric_variance=1e-4, epistemic_variance=1e-5, horizon=15)
    fees = (0.0, 5.0, 20.0, 50.0)
    for side in (PositionSide.LONG, PositionSide.SHORT, PositionSide.FLAT):
        fc_dir = (
            fc
            if side is not PositionSide.SHORT
            else ReturnForecast(
                mean=-0.004, aleatoric_variance=1e-4, epistemic_variance=1e-5, horizon=15
            )
        )
        assessments = [
            assess_position(
                PositionSpec(
                    side=side, size=1.0, entry_price=100.0, current_price=100.0, fee_bps=f
                ),
                fc_dir,
            )
            for f in fees
        ]
        for a, b in zip(assessments, assessments[1:], strict=False):
            assert a.expected_net_pnl > b.expected_net_pnl
            assert a.probability_profitable > b.probability_profitable

    # Sunk entry_fee_paid shifts expected_net_pnl 1-for-1, not incremental PnL or variance.
    base = assess_position(
        PositionSpec(
            PositionSide.LONG, size=2.0, entry_price=100.0, current_price=102.0, fee_bps=5.0
        ),
        fc,
    )
    paid = assess_position(
        PositionSpec(
            PositionSide.LONG,
            size=2.0,
            entry_price=100.0,
            current_price=102.0,
            fee_bps=5.0,
            entry_fee_paid=3.5,
        ),
        fc,
    )
    assert paid.expected_net_pnl == pytest.approx(base.expected_net_pnl - 3.5)
    assert paid.expected_incremental_pnl == pytest.approx(base.expected_incremental_pnl)
    assert paid.probability_hold_beats_exit == pytest.approx(base.probability_hold_beats_exit)
    assert paid.total_pnl_variance == pytest.approx(base.total_pnl_variance)


@pytest.mark.parametrize("ale_var", [1e-4, 0.09])
def test_flat_at_zero_mean_and_positive_fee_is_negative_pnl_and_abstain(ale_var: float) -> None:
    """FLAT with mean=0 and fee_bps>0 must yield expected_net_pnl < 0 and ABSTAIN."""
    pos = PositionSpec(
        side=PositionSide.FLAT,
        size=10.0,
        entry_price=100.0,
        current_price=100.0,
        fee_bps=10.0,
        horizon=15,
    )
    fc = ReturnForecast(mean=0.0, aleatoric_variance=ale_var, epistemic_variance=1e-5, horizon=15)
    res = assess_position(pos, fc)
    assert res.expected_net_pnl < 0.0
    assert res.signal is PositionSignal.ABSTAIN
    assert res.kelly_fraction == 0.0
    assert res.aleatoric_pnl_variance + res.epistemic_pnl_variance == pytest.approx(
        res.total_pnl_variance, rel=1e-13
    )


def test_size_scaling_epistemic_abstain_and_direction_signals() -> None:
    """PnL scales as k, variance as k^2; epistemic gate forces ABSTAIN; Kelly has signed direction."""
    fc_long = ReturnForecast(
        mean=0.02, aleatoric_variance=1e-4, epistemic_variance=1e-5, horizon=15
    )
    fc_short = ReturnForecast(
        mean=-0.02, aleatoric_variance=1e-4, epistemic_variance=1e-5, horizon=15
    )

    p1 = assess_position(
        PositionSpec(
            PositionSide.LONG, size=1.0, entry_price=100.0, current_price=100.0, fee_bps=5.0
        ),
        fc_long,
    )
    p3 = assess_position(
        PositionSpec(
            PositionSide.LONG, size=3.0, entry_price=100.0, current_price=100.0, fee_bps=5.0
        ),
        fc_long,
    )
    assert p3.expected_net_pnl == pytest.approx(3.0 * p1.expected_net_pnl)
    assert p3.total_pnl_variance == pytest.approx(9.0 * p1.total_pnl_variance)
    assert p3.probability_profitable == pytest.approx(p1.probability_profitable)
    assert p3.kelly_fraction == pytest.approx(p1.kelly_fraction)
    assert p1.signal is PositionSignal.HOLD and p1.kelly_fraction > 0.0

    # Short HOLD has negative Kelly weight; LONG with bearish forecast triggers EXIT.
    s_hold = assess_position(
        PositionSpec(
            PositionSide.SHORT, size=1.0, entry_price=100.0, current_price=100.0, fee_bps=5.0
        ),
        fc_short,
    )
    assert s_hold.signal is PositionSignal.HOLD and s_hold.kelly_fraction < 0.0
    l_exit = assess_position(
        PositionSpec(
            PositionSide.LONG, size=1.0, entry_price=100.0, current_price=100.0, fee_bps=5.0
        ),
        fc_short,
    )
    assert l_exit.signal is PositionSignal.EXIT and l_exit.kelly_fraction == 0.0

    # FLAT directional entries.
    f_long = assess_position(
        PositionSpec(
            PositionSide.FLAT, size=1.0, entry_price=100.0, current_price=100.0, fee_bps=5.0
        ),
        fc_long,
    )
    f_short = assess_position(
        PositionSpec(
            PositionSide.FLAT, size=1.0, entry_price=100.0, current_price=100.0, fee_bps=5.0
        ),
        fc_short,
    )
    assert f_long.signal is PositionSignal.TRADE_LONG and f_long.kelly_fraction > 0.0
    assert f_short.signal is PositionSignal.TRADE_SHORT and f_short.kelly_fraction < 0.0

    # Epistemic share > max_epistemic_share forces ABSTAIN with kelly_fraction == 0.0.
    fc_high_epi = ReturnForecast(
        mean=0.05, aleatoric_variance=1e-4, epistemic_variance=5e-4, horizon=15
    )
    abstained = assess_position(
        PositionSpec(
            PositionSide.FLAT, size=1.0, entry_price=100.0, current_price=100.0, fee_bps=5.0
        ),
        fc_high_epi,
        DecisionPolicy(max_epistemic_share=0.50),
    )
    assert abstained.epistemic_variance_share > 0.50
    assert abstained.signal is PositionSignal.ABSTAIN
    assert abstained.kelly_fraction == 0.0


def test_zero_volatility_limit_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    """Zero-vol collapses intervals and variances cleanly; standalone CLI outputs valid JSON."""
    pos = PositionSpec(
        PositionSide.FLAT, size=2.0, entry_price=100.0, current_price=100.0, fee_bps=10.0
    )
    fc = ReturnForecast(mean=0.01, aleatoric_variance=0.0, epistemic_variance=0.0, horizon=15)
    res = assess_position(pos, fc, DecisionPolicy(max_kelly_fraction=0.75))
    assert res.total_pnl_variance == 0.0
    assert res.epistemic_variance_share == 0.0
    assert res.probability_profitable == 1.0
    assert res.pnl_interval_50 == (res.expected_net_pnl, res.expected_net_pnl)
    assert res.pnl_interval_95 == (res.expected_net_pnl, res.expected_net_pnl)
    assert res.signal is PositionSignal.TRADE_LONG
    assert res.kelly_fraction == pytest.approx(0.75)

    position_main(
        [
            "--side",
            "flat",
            "--size",
            "2",
            "--entry-price",
            "100",
            "--current-price",
            "100",
            "--fee-bps",
            "10",
            "--mean",
            "0.01",
            "--aleatoric-var",
            "0.0",
            "--epistemic-var",
            "0.0",
            "--max-kelly-fraction",
            "0.75",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["signal"] == "TRADE_LONG"
    assert payload["kelly_fraction"] == pytest.approx(0.75)


def test_kelly_shrinkage_under_epistemic_noise_and_ruin_accounting() -> None:
    """Raising epistemic variance shrinks Kelly weights and raises abstention when gated."""
    n = 100
    mean_gross = np.full(n, 0.004)
    cost = np.full(n, 0.001)
    ale = np.full(n, 1e-4)
    realized = np.full(n, 0.003)

    low_epi = PositionPredictions(mean_gross, ale, np.full(n, 1e-5), ale + 1e-5, realized, cost)
    med_epi = PositionPredictions(mean_gross, ale, np.full(n, 8e-5), ale + 8e-5, realized, cost)
    high_epi = PositionPredictions(mean_gross, ale, np.full(n, 3e-4), ale + 3e-4, realized, cost)

    policy = EvalDecisionPolicy(
        mode="kelly",
        kelly_fraction=0.25,
        max_weight=10.0,
        max_epistemic_share=0.60,
    )
    r_low = evaluate_position_forecaster(low_epi, policy=policy, periods_per_year=252)
    r_med = evaluate_position_forecaster(med_epi, policy=policy, periods_per_year=252)
    r_high = evaluate_position_forecaster(high_epi, policy=policy, periods_per_year=252)

    assert np.all(r_low.weights > r_med.weights)
    assert np.all(r_med.weights > 0.0)
    assert r_high.metrics["abstention_rate"] == 1.0
    assert np.all(r_high.weights == 0.0)

    # Verify ruin and max_drawdown when a net return drops <= -1.0.
    ruin_preds = PositionPredictions(
        np.array([0.05, 0.05]),
        np.array([1e-4, 1e-4]),
        np.array([0.0, 0.0]),
        np.array([1e-4, 1e-4]),
        np.array([0.02, -1.5]),
        0.0,
    )
    ruin_res = evaluate_position_forecaster(
        ruin_preds,
        policy=EvalDecisionPolicy(mode="unit", max_weight=1.0),
        periods_per_year=252,
    )
    assert ruin_res.metrics["ruin"] is True
    assert ruin_res.metrics["max_drawdown"] == pytest.approx(1.0)
    assert ruin_res.metrics["kelly_realized_growth"] == float("-inf")


def test_mincer_zarnowitz_and_pit_uniformity_on_calibrated_synthetic_data() -> None:
    """Calibrated heteroscedastic synthetic data recovers MZ slope~1, intercept~0, uniform PIT."""
    rng = np.random.default_rng(12345)
    n = 12_000
    total_var = rng.uniform(0.0002, 0.01, size=n)
    ale_var = 0.7 * total_var
    epi_var = 0.3 * total_var
    mean_gross = rng.normal(0.002, 0.01, size=n)
    cost = np.full(n, 0.0005)
    realized_gross = mean_gross + np.sqrt(total_var) * rng.normal(0.0, 1.0, size=n)

    preds = PositionPredictions(mean_gross, ale_var, epi_var, total_var, realized_gross, cost)
    res = evaluate_position_forecaster(preds, periods_per_year=252)
    m = res.metrics

    assert m["dispersion_ratio"] == pytest.approx(1.0, abs=0.04)
    assert m["mz_intercept"] == pytest.approx(0.0, abs=0.0005)
    assert m["mz_slope"] == pytest.approx(1.0, abs=0.08)
    assert m["homoscedastic_delta_nll"] < 0.0
    assert m["ence"] < 0.05
    assert m["spearman_total"] > 0.30
    assert m["pit_mean"] == pytest.approx(0.5, abs=0.01)
    assert m["pit_variance"] == pytest.approx(1.0 / 12.0, abs=0.005)
    assert m["pit_ks_pvalue"] > 0.05
    assert m["pit_left_tail_05"] == pytest.approx(0.05, abs=0.01)
    assert m["pit_right_tail_95"] == pytest.approx(0.05, abs=0.01)
    assert m["quantile_calibration_rmse"] < 0.015

    # Also verify Student-t PIT recovery when data are Student-t(df=5.0).
    df = 5.0
    t_draws = rng.standard_t(df, size=n) / math.sqrt(df / (df - 2.0))
    y_t = mean_gross - cost + np.sqrt(total_var) * t_draws
    pit_t = evaluate_pit(preds.mean_net, preds.total_std, y_t, df=df)
    assert pit_t["pit_ks_pvalue"] > 0.05
    assert pit_t["pit_left_tail_05"] == pytest.approx(0.05, abs=0.01)


def test_conformal_finite_sample_coverage_and_var_lcb_miss_rate() -> None:
    """Split-conformal symmetric, asymmetric, and one-sided VaR/LCB satisfy finite-sample guarantees."""
    rng = np.random.default_rng(777)
    n_cal, n_test = 1_500, 3_000

    def _make_preds(n: int) -> PositionPredictions:
        var = rng.uniform(0.0005, 0.005, size=n)
        mu = rng.normal(0.003, 0.005, size=n)
        # Skewed heavy-tailed noise (centered) to test asymmetric vs symmetric conformal.
        raw = rng.gamma(4.0, 1.0, size=n) - 4.0
        noise = (raw / 2.0) * np.sqrt(var)
        return PositionPredictions(mu, 0.8 * var, 0.2 * var, var, mu + noise, 0.0005)

    cal_preds = _make_preds(n_cal)
    test_preds = _make_preds(n_test)

    conf = evaluate_conformal_pnl_intervals(test_preds, cal_preds, levels=(0.5, 0.8, 0.9, 0.95))
    for lvl in (0.5, 0.8, 0.9, 0.95):
        entry = conf["levels"][lvl]
        assert entry["sym_coverage"] >= lvl - 0.03
        assert entry["asym_coverage"] >= lvl - 0.03
        assert entry["lcb_miss_rate"] <= (1.0 - lvl) + 0.025
        assert entry["sym_winkler_score"] >= entry["sym_mean_width"]

    # Integrated evaluation with cal_preds and conformal_lower_multiplier gate.
    res = evaluate_position_forecaster(
        test_preds,
        policy=EvalDecisionPolicy(conformal_lower_multiplier=0.5),
        periods_per_year=252,
        cal_preds=cal_preds,
    )
    assert "conformal" in res.metrics
    assert res.metrics["mean_net_pnl"] == pytest.approx(
        res.metrics["mean_gross_pnl"] - res.metrics["mean_fee_drag"]
    )


def test_validation_guards_fail_loudly() -> None:
    """Invalid inputs, bool horizons, negative variances, and mismatches raise ValueError."""
    with pytest.raises(ValueError, match="horizon"):
        assess_position(
            PositionSpec(PositionSide.FLAT, 1.0, 100.0, 100.0, horizon=15),
            ReturnForecast(0.01, 1e-4, 1e-5, horizon=60),
        )
    with pytest.raises(ValueError):
        PositionSpec(PositionSide.FLAT, 1.0, 100.0, 100.0, horizon=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PositionSpec(PositionSide.FLAT, 1.0, 100.0, 100.0, entry_fee_paid=1.0)
    with pytest.raises(ValueError):
        ReturnForecast(0.0, -1e-6, 0.0, horizon=15)
    with pytest.raises(ValueError):
        EvalDecisionPolicy(mode="invalid_mode")
    with pytest.raises(ValueError):
        probability_profitable(0.01, -0.1)
    with pytest.raises(ValueError):
        evaluate_variance_calibration(np.array([0.1]), np.array([0.0]), np.array([0.1]))
    with pytest.raises(ValueError):
        decide_weights(
            PositionPredictions([0.01], [1e-4], [0.0], [1e-4], [0.01], 0.0),
            EvalDecisionPolicy(min_prob_profitable=0.5),
            df=1.5,
        )
