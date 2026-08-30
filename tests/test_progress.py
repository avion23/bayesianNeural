from pathlib import Path

import numpy as np

from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.progress import ProgressStore
from bayesian_neural.training import train_model


def _market(count=150):
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    x = np.arange(count, dtype=np.float64)
    close = 100.0 * np.exp(np.cumsum(0.0005 * np.cos(x / 8.0)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    return MarketSeries(timestamp, open_, high, low, close, np.ones(count) * 1000.0)


def _config():
    return RunConfig(
        window_size=5,
        horizon=3,
        train_fraction=0.5,
        validation_fraction=0.25,
        batch_size=8,
        epochs=2,
        patience=2,
        min_epochs=1,
        device="cpu",
        seed=11,
    )


def test_progress_reports_normal_epoch_boundaries(tmp_path: Path):
    config = _config()
    data = prepare_data(_market(), config)
    store = ProgressStore(tmp_path)
    events = []
    train_model(config, data, progress=store, progress_callback=events.append)
    phases = [(event["phase"], event["epoch"]) for event in events]
    assert phases[0] == ("training", 0)
    assert any(phase == "training" and epoch == 1 for phase, epoch in phases)
    assert phases[-1][0] == "final"
    manifest = store.read_manifest()
    assert manifest["phase"] == "final"
    assert manifest["status"] == "running"
    assert store.history_path.exists()
