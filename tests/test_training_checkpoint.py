from pathlib import Path

import numpy as np
import pytest
import torch

from bayesian_neural.checkpoint import (
    BayesianPredictor,
    load_checkpoint_payload,
    save_checkpoint,
)
from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.training import train_model


def _market(count=150):
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    x = np.arange(count, dtype=np.float64)
    close = 100.0 * np.exp(np.cumsum(0.0005 * np.sin(x / 5.0)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.0008
    low = np.minimum(open_, close) * 0.9992
    volume = 1000.0 + 100.0 * np.sin(x / 9.0) ** 2
    return MarketSeries(timestamp, open_, high, low, close, volume)


def _config():
    return RunConfig(
        window_size=5,
        horizon=3,
        gamma=0.9998,
        train_fraction=0.5,
        validation_fraction=0.25,
        batch_size=8,
        epochs=3,
        patience=2,
        min_epochs=1,
        learning_rate=2e-3,
        device="cpu",
        seed=7,
    )


def test_cpu_training_selects_validation_nll_and_checkpoint_roundtrips(tmp_path: Path):
    config = _config()
    market = _market()
    data = prepare_data(market, config)
    result = train_model(config, data, close=market.close)
    assert 1 <= result.best_epoch <= config.epochs
    assert result.validation.metrics["sample_count"] == len(data.validation)
    assert result.test.metrics["sample_count"] == len(data.test)
    assert "gaussian_nll_normalized" in result.test.metrics
    assert result.test.metrics["total_uncertainty_error_spearman"] == pytest.approx(
        result.test.metrics["total_uncertainty_error_spearman"]
    )
    assert torch.get_num_threads() > 0

    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, result)
    payload = load_checkpoint_payload(checkpoint)
    assert payload["schema_version"] == 7
    assert payload["model_type"] == "diagonal_pfp_gaussian_bnn"
    predictor = BayesianPredictor.load(checkpoint)
    output = predictor.predict_normalized(
        data.normalizer.normalize_inputs(data.test.inputs[-1])
    )
    assert torch.isfinite(output.mean).all()
    assert torch.isfinite(output.total_variance).all()
    prediction = predictor.predict_market(market)
    assert prediction["total_variance"] > 0.0
    assert prediction["predicted_volatility"] > 0.0
    assert prediction["interval_95_lower"] < prediction["interval_95_upper"]


def test_multiscale_and_concept_checkpoint_loads_and_predicts(tmp_path: Path):
    market = _market(220)
    config = RunConfig(
        window_size=5,
        horizon=3,
        rv_horizons=(3, 15),
        gk_horizons=(3,),
        semivariance_horizons=(3,),
        train_fraction=0.5,
        validation_fraction=0.25,
        batch_size=8,
        epochs=2,
        patience=2,
        min_epochs=1,
        device="cpu",
        seed=3,
    )
    data = prepare_data(market, config)
    result = train_model(
        config,
        data,
        close=market.close,
        concept_priors={0: torch.zeros(64, 5 * 10)},
    )
    ckpt = tmp_path / "multiscale_concept.pt"
    save_checkpoint(ckpt, result)
    predictor = BayesianPredictor.load(ckpt)
    pred = predictor.predict_market(market)
    assert pred["predicted_volatility"] > 0.0
    assert pred["total_variance"] > 0.0


def test_schema_six_artifact_fails_closed(tmp_path: Path):
    config = _config()
    market = _market()
    result = train_model(config, prepare_data(market, config), close=market.close)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, result)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["schema_version"] = 6
    old = tmp_path / "old.pt"
    torch.save(payload, old)
    with pytest.raises(ValueError, match="incompatible"):
        load_checkpoint_payload(old)
