import numpy as np
import pytest

from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.training import build_model, train_model
from bayesian_neural.tuning import tune_dynamic_hyperparameters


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
        dynamic_epochs=1,
        minimum_dynamic_epochs=1,
        patience=1,
        rich_anchors=14,
        evidence_batch_size=32,
        filter_chunk_size=16,
        learning_rate=5e-3,
        process_search_iterations=4,
        device="cpu",
        seed=7,
    )


def test_exact_tuning_reports_validation_selection_and_requires_state():
    config = _config()
    data = prepare_data(_market(), config)
    result = train_model(config, data)
    report = tune_dynamic_hyperparameters(
        result.model,
        data,
        config,
        process_std_values=(0.01, 0.02),
        variance_discount_values=(0.90, 0.98),
    )
    assert report["diagnostic_only"] is True
    assert report["uses_ultimate_test_split"] is False
    assert report["selection_metric"]["primary"].endswith("predictive_nll_normalized")
    assert report["selection_metric"]["secondary"].endswith("normalized_mean_rmse")
    assert len(report["candidates"]) == 4
    assert all("crps_raw_return" in item["validation"] for item in report["candidates"])
    assert all("coverage_95" in item["validation"] for item in report["candidates"])
    expected = min(
        report["candidates"],
        key=lambda item: (
            item["validation"]["predictive_nll_normalized"],
            item["validation"]["normalized_mean_rmse"],
            item["process_std"],
            item["variance_discount"],
        ),
    )
    assert report["selected"]["process_std"] == expected["process_std"]
    assert report["selected"]["variance_discount"] == expected["variance_discount"]

    unconditioned = build_model(config)
    with pytest.raises(ValueError, match="conditioned posterior"):
        tune_dynamic_hyperparameters(
            unconditioned,
            data,
            config,
            process_std_values=(0.02,),
            variance_discount_values=(0.98,),
        )
