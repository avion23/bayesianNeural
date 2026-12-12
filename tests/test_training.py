"""Training loop invariants: warmup gating, loss-matched selection, hardened v8 checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest
import torch

import bayesian_neural.engine.training as training_mod
from bayesian_neural.cli import main as cli_main
from bayesian_neural.core import RunConfig, audit_model_weights
from bayesian_neural.engine import (
    SCHEMA_VERSION,
    evaluate_predictions,
    kl_weight_for_epoch,
    load_checkpoint_payload,
    predictive_crps,
    predictive_nll,
    save_checkpoint,
    train_model,
)
from bayesian_neural.engine.checkpoint import BayesianPredictor
from bayesian_neural.engine.evaluation import PredictionArrays
from bayesian_neural.engine.training import _selection_metric, _train_ranges
from bayesian_neural.market import MarketSeries, prepare_data


def _market(count: int = 500, seed: int = 3) -> MarketSeries:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=count)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    return MarketSeries(
        np.arange(count, dtype=np.int64) * 60_000_000_000,
        open_,
        np.maximum(open_, close) * 1.001,
        np.minimum(open_, close) * 0.999,
        close,
        np.full(count, 100.0),
    )


def test_kl_schedule_train_ranges_and_selection_metric():
    cfg = RunConfig(kl_weight=0.5, kl_warmup_epochs=5)
    assert kl_weight_for_epoch(cfg, 1) == pytest.approx(0.1)
    assert kl_weight_for_epoch(cfg, 5) == pytest.approx(0.5)
    assert kl_weight_for_epoch(cfg, 10) == pytest.approx(0.5)

    # Tiny tail (< batch_size // 2) merges into prior batch with full coverage.
    assert list(_train_ranges(260, 256)) == [(0, 260)]
    assert list(_train_ranges(520, 256)) == [(0, 256), (256, 520)]
    assert list(_train_ranges(400, 256)) == [(0, 256), (256, 400)]

    preds = PredictionArrays(
        location=np.array([0.0, 1.0, -0.5]),
        aleatoric_variance=np.array([0.5, 0.5, 0.5]),
        epistemic_variance=np.array([0.1, 0.1, 0.1]),
        total_variance=np.array([0.6, 0.6, 0.6]),
        target=np.array([0.1, 5.0, -0.4]),
    )
    assert _selection_metric(preds, RunConfig(loss_mode="elbo_gaussian")) == pytest.approx(
        predictive_nll(preds)
    )
    assert _selection_metric(preds, RunConfig(loss_mode="predictive_gaussian")) == pytest.approx(
        predictive_nll(preds)
    )
    assert _selection_metric(
        preds, RunConfig(loss_mode="hybrid_predictive_crps", hybrid_crps_weight=0.4)
    ) == pytest.approx(0.6 * predictive_nll(preds) + 0.4 * predictive_crps(preds))


def test_warmup_gating_loss_modes_and_hardened_checkpoint_roundtrip(tmp_path):
    market = _market(600, seed=11)
    for loss_mode in ("elbo_gaussian", "predictive_gaussian", "hybrid_predictive_crps"):
        cfg = RunConfig(
            window_size=6,
            horizon=4,
            target_mode="horizon_return",
            rv_horizons=(4, 12),
            hidden_sizes=(12, 6),
            epochs=5,
            min_epochs=3,
            patience=5,
            loss_mode=loss_mode,
            effective_sample_size=25.0,
            selection_val_tail_fraction=0.5,
        )
        data = prepare_data(market, cfg)
        res = train_model(cfg, data)
        assert res.best_epoch >= 3
        assert all("selection_metric" in row for row in res.history)
        assert res.validation.metrics["sample_count"] == len(data.validation)
        assert math.isfinite(res.test.metrics["predictive_nll_normalized"])

    ckpt = tmp_path / "model.pt"
    save_checkpoint(ckpt, res)
    payload = load_checkpoint_payload(ckpt)
    assert payload["schema_version"] == SCHEMA_VERSION == 8
    assert "window_feature_names" in payload and "static_feature_names" in payload
    loaded = BayesianPredictor.load(ckpt)
    pred = loaded.predict_market(market)
    assert math.isfinite(pred["mean"]) and pred["total_std"] > 0.0

    # Fail closed on legacy v7 schema.
    v7_payload = dict(payload)
    v7_payload["schema_version"] = 7
    v7_ckpt = tmp_path / "v7.pt"
    torch.save(v7_payload, v7_ckpt)
    with pytest.raises(ValueError):
        load_checkpoint_payload(v7_ckpt)

    # Log-realized-volatility checkpoints emit explicit median <= mean <= rms volatility.
    vol_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=3,
        min_epochs=1,
        patience=3,
    )
    vol_data = prepare_data(market, vol_cfg)
    vol_res = train_model(vol_cfg, vol_data, close=market.close)
    vol_ckpt = tmp_path / "vol_model.pt"
    save_checkpoint(vol_ckpt, vol_res)
    vol_pred = BayesianPredictor.load(vol_ckpt).predict_market(market)
    assert (
        vol_pred["predicted_volatility_median"]
        <= vol_pred["predicted_volatility_mean"]
        <= vol_pred["predicted_volatility_rms"]
    )


def test_evaluation_guards_single_sign_targets_and_cli_fair_value(capsys):
    cfg = RunConfig(window_size=5, horizon=3, target_mode="horizon_return")
    data = prepare_data(_market(300, seed=4), cfg)
    preds = PredictionArrays(
        location=np.full(10, 0.2),
        aleatoric_variance=np.full(10, 0.5),
        epistemic_variance=np.full(10, 0.1),
        total_variance=np.full(10, 0.6),
        target=np.full(10, 1.0),
    )
    ev = evaluate_predictions(preds, data.normalizer, cfg)
    assert math.isfinite(ev.metrics["predictive_nll_normalized"])
    assert ev.metrics["directional_accuracy"] is None

    rc = cli_main(
        [
            "fair-value",
            "--strike",
            "100000",
            "--current",
            "100500",
            "--minutes-left",
            "7.5",
            "--sigma15",
            "0.005",
        ]
    )
    assert rc == 0
    assert "Probability up:" in capsys.readouterr().out


def test_round1_new_loss_modes_free_bits_eb_floor_and_native_rejected():
    for bad_kw in (
        {"skip_mu_lr_scale": 0.0},
        {"rho_lr_scale": -1.0},
        {"eb_burnin_epochs": -1},
        {"eb_prior_floor": -0.01},
        {"free_bits_per_neuron": -0.5},
        {"hybrid_crps_weight": -0.2},
    ):
        with pytest.raises(ValueError):
            RunConfig(**bad_kw)

    market = _market(420, seed=13)
    for loss_mode in (
        "predictive_gaussian",
        "hybrid_predictive_crps",
    ):
        cfg = RunConfig(
            window_size=6,
            horizon=4,
            target_mode="horizon_return",
            rv_horizons=(4, 12),
            hidden_sizes=(8, 4),
            epochs=4,
            min_epochs=2,
            patience=4,
            batch_size=32,
            loss_mode=loss_mode,
            skip_mu_lr_scale=1.0,
            eb_burnin_epochs=3,
            eb_prior_floor=0.05,
            free_bits_per_neuron=2.0,
        )
        data = prepare_data(market, cfg)
        res = train_model(cfg, data, backend="auto")
        assert res.best_epoch >= 2
        assert math.isfinite(res.test.metrics["predictive_nll_normalized"])
        audit = audit_model_weights(res.model)
        assert audit.hidden_dead_neuron_count == 0
        for layer in res.model._all_bayesian_layers():
            assert float(layer.prior_std.item()) >= 0.05 - 1e-7

    market_nat = _market(350, seed=21)
    cfg_nat = RunConfig(
        window_size=5,
        horizon=3,
        target_mode="log_realized_volatility",
        rv_horizons=(3, 9),
        hidden_sizes=(8, 4),
        epochs=4,
        min_epochs=2,
        patience=4,
        batch_size=32,
        skip_mu_lr_scale=1.0,
        eb_burnin_epochs=2,
    )
    data_nat = prepare_data(market_nat, cfg_nat)
    with pytest.raises(ValueError, match="inference-only"):
        train_model(cfg_nat, data_nat, close=market_nat.close, backend="native")


def test_train_model_dispatches_muon_ngvi_and_validates_optimizer() -> None:
    with pytest.raises(ValueError):
        RunConfig(optimizer="invalid_opt")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RunConfig(muon_lr_scale=0.0)

    market = _market(360, seed=33)
    cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        hidden_sizes=(8, 4),
        epochs=3,
        min_epochs=2,
        patience=3,
        batch_size=32,
        optimizer="muon_ngvi",
        muon_lr_scale=1.0,
    )
    data = prepare_data(market, cfg)
    res = train_model(cfg, data, close=market.close, backend="auto")
    assert res.best_epoch >= 2
    assert math.isfinite(res.test.metrics["predictive_nll_normalized"])


def _wsp2_config(base: RunConfig, *, use_swim: bool = True) -> RunConfig:
    if hasattr(base, "init_method"):
        return replace(base, init_method="wsp2", wsp2_use_swim=use_swim)  # type: ignore[call-arg]

    @dataclass(frozen=True)
    class _Wsp2RunConfig(RunConfig):
        init_method: str = "wsp2"
        wsp2_use_swim: bool = use_swim

    return _Wsp2RunConfig(**base.to_dict())


def test_wsp2_warm_start_and_auto_backend_mlx_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    market = _market(420, seed=41)
    base_cfg = RunConfig(
        window_size=6,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        gk_horizons=(4, 12),
        hidden_sizes=(16, 8),
        epochs=4,
        min_epochs=2,
        patience=4,
        batch_size=32,
        optimizer="muon_ngvi",
        loss_mode="hybrid_predictive_crps",
        eb_prior_floor=0.05,
        free_bits_per_neuron=20.0,
    )
    cfg = _wsp2_config(base_cfg, use_swim=True)
    data = prepare_data(market, cfg)

    res = train_model(cfg, data, close=market.close, backend="torch")
    assert res.best_epoch >= 2
    assert math.isfinite(res.test.metrics["predictive_nll_normalized"])
    audit = audit_model_weights(res.model)
    assert audit.hidden_dead_neuron_count == 0
    assert float(res.test.predictions.epistemic_variance.mean()) > 0.0

    # Verify backend="auto" tries MLX before PyTorch when native does not support the config.
    calls: dict[str, Any] = {}

    def _fake_mlx_loop(
        model,
        config,
        train_win,
        train_static,
        train_target,
        val_win,
        val_static,
        val_target,
        test_win,
        test_static,
        test_target,
    ):
        calls["called"] = True
        calls["init_method"] = getattr(config, "init_method", "random")
        # Model must already be WSP-2 initialized (non-zero summary_skip weights) before MLX loop.
        assert model.summary_skip is not None
        assert float(model.summary_skip.weight_mu.abs().max().item()) > 0.0
        return ([{"stage": "training", "epoch": 1.0, "selection_metric": 0.5}], 1)

    monkeypatch.setattr(training_mod, "resolve_backend", lambda b: "native")
    monkeypatch.setattr(training_mod, "is_backend_available", lambda b: b == "mlx")
    monkeypatch.setattr(training_mod, "_mlx_training_supported", lambda *a, **kw: True)
    monkeypatch.setattr(training_mod, "_train_mlx_loop", _fake_mlx_loop)

    res_auto = train_model(cfg, data, close=market.close, backend="auto")
    assert calls.get("called") is True
    assert calls.get("init_method") == "wsp2"
    assert res_auto.best_epoch == 1

    # When MLX is also unsupported, backend="auto" falls back cleanly to PyTorch.
    monkeypatch.setattr(training_mod, "_mlx_training_supported", lambda *a, **kw: False)
    res_fallback = train_model(cfg, data, close=market.close, backend="auto")
    assert res_fallback.best_epoch >= 2
