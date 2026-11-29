"""Training loop invariants: warmup gating, loss-matched selection, tail-batch merge, checkpoints, resume."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from bayesian_neural.checkpoint import BayesianPredictor, save_checkpoint
from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.evaluation import (
    PredictionArrays,
    evaluate_predictions,
    predictive_crps,
    predictive_nll,
    predictive_student_t_nll,
)
from bayesian_neural.progress import ProgressStore
from bayesian_neural.training import (
    _selection_metric,
    _train_ranges,
    kl_weight_for_epoch,
    train_model,
)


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
    assert _selection_metric(
        preds, RunConfig(loss_mode="elbo_student_t", student_t_df=4.5)
    ) == pytest.approx(predictive_student_t_nll(preds, df=4.5))
    assert _selection_metric(preds, RunConfig(loss_mode="elbo_crps")) == pytest.approx(
        predictive_crps(preds)
    )


def test_warmup_gating_loss_modes_and_checkpoint_roundtrip(tmp_path):
    market = _market(600, seed=11)
    for loss_mode in ("elbo_gaussian", "elbo_student_t", "elbo_crps"):
        cfg = RunConfig(
            window_size=6,
            horizon=4,
            target_mode="delayed_return",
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
    loaded = BayesianPredictor.load(ckpt)
    pred = loaded.predict_market(market)
    assert math.isfinite(pred["mean"]) and pred["total_std"] > 0.0


def test_progress_store_resume_matches_uninterrupted_run(tmp_path):
    market = _market(400, seed=9)
    cfg = RunConfig(
        window_size=5,
        horizon=3,
        target_mode="delayed_return",
        hidden_sizes=(8, 4),
        epochs=4,
        min_epochs=1,
        patience=4,
        seed=7,
    )
    data = prepare_data(market, cfg)
    full = train_model(cfg, data)

    store = ProgressStore(tmp_path / "run")

    def _stop_at_epoch_2(event: dict[str, object]) -> None:
        if event.get("epoch") == 2:
            raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_model(cfg, data, progress=store, progress_callback=_stop_at_epoch_2)
    resumed = train_model(cfg, data, progress=store, resume=True)
    assert resumed.best_epoch == full.best_epoch
    for k, v in full.model.state_dict().items():
        assert torch.equal(v, resumed.model.state_dict()[k])


def test_evaluation_guards_single_sign_targets():
    cfg = RunConfig(window_size=5, horizon=3, target_mode="delayed_return")
    data = prepare_data(_market(300, seed=4), cfg)
    preds = PredictionArrays(
        location=np.full(10, 0.2),
        aleatoric_variance=np.full(10, 0.5),
        epistemic_variance=np.full(10, 0.1),
        total_variance=np.full(10, 0.6),
        target=np.full(10, 1.0),  # strictly positive -> directional AUC/Brier undefined
    )
    ev = evaluate_predictions(preds, data.normalizer, cfg)
    assert math.isfinite(ev.metrics["predictive_nll_normalized"])
    assert ev.metrics["directional_accuracy"] is None
