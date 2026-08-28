from pathlib import Path

import numpy as np
import torch

from bayesian_neural.checkpoint import BayesianPredictor, save_checkpoint
from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.training import train_model


def _market(count=180):
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    x = np.arange(count, dtype=np.float64)
    returns = 0.0004 * np.sin(x / 5.0) + 0.0002 * np.cos(x / 13.0)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.0008
    low = np.minimum(open_, close) * 0.9992
    volume = 1000.0 + 100.0 * np.sin(x / 9.0) ** 2
    return MarketSeries(timestamp, open_, high, low, close, volume)


def _config():
    return RunConfig(
        window_size=8,
        horizon=2,
        encoder_channels=3,
        encoder_blocks=3,
        kernel_size=2,
        static_epochs=1,
        dynamic_epochs=2,
        minimum_dynamic_epochs=1,
        patience=2,
        rich_anchors=14,
        evidence_batch_size=32,
        filter_chunk_size=16,
        learning_rate=5e-3,
        process_search_iterations=8,
        device="cpu",
        seed=7,
    )


def test_complete_training_is_deterministic_and_checkpoint_roundtrips(tmp_path: Path):
    config = _config()
    data = prepare_data(_market(), config)
    original_threads = torch.get_num_threads()
    first = train_model(config, data)
    assert torch.get_num_threads() == original_threads
    second = train_model(config, data)
    assert torch.get_num_threads() == original_threads
    for key, value in first.model.state_dict().items():
        torch.testing.assert_close(value, second.model.state_dict()[key], rtol=0, atol=0)
    assert first.rich is not None
    assert first.validation.metrics["sample_count"] == len(data.validation)
    assert first.test.metrics["sample_count"] == len(data.test)
    assert "rich_dynamic_nll_gain_vs_standard_dynamic" in first.test.metrics
    assert "nll_improvement_vs_dynamic_unconditional" in first.test.metrics
    assert "crps_improvement_vs_dynamic_unconditional" in first.test.metrics

    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, first)
    predictor = BayesianPredictor.load(checkpoint)
    assert predictor.state_timestamp_ns == int(data.test.end_time_ns[-1])
    market_prediction = predictor.predict_market(_market())
    assert market_prediction["transition_steps"] >= 0.0
    normalized = data.normalizer.normalize_inputs(data.test.inputs[-1])
    output = predictor.predict_normalized(normalized)
    assert torch.isfinite(output.location).all()
    assert torch.isfinite(output.predictive_scale).all()
    before = predictor.model.dynamic_mean.clone()
    before_timestamp = predictor.state_timestamp_ns
    predictor.update_raw(normalized, float(data.test.targets[-1]))
    assert not torch.equal(before, predictor.model.dynamic_mean)
    assert predictor.state_timestamp_ns == before_timestamp + predictor.horizon_ns


def test_production_package_contains_no_sampling_inference_loop():
    root = Path(__file__).resolve().parents[1] / "bayesian_neural"
    forbidden = (
        "num_posterior_samples",
        "posterior_sample",
        "mc_dropout",
        "for _ in range(num_samples)",
        "torch.distributions.Normal.sample",
    )
    violations = []
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            if token.lower() in text:
                violations.append(f"{path.name}: {token}")
    assert not violations, "\n".join(violations)
