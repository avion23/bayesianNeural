from pathlib import Path

import numpy as np
import pytest
import torch

import bayesian_neural.training as training_module
from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.progress import (
    ProgressStore,
    build_run_identity,
    canonical_config_identity,
    identity_digest,
)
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
        target_mode="delayed_return",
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


def test_resume_from_prepare_pending_state_restarts_training(tmp_path: Path):
    config = _config()
    data = prepare_data(_market(), config)
    identity = build_run_identity(config, data, raw_data_sha256="raw")
    partial_identity = {
        "config_identity": canonical_config_identity(config),
        "config_sha256": identity_digest(canonical_config_identity(config)),
        "data_identity": {
            "raw_data_sha256": "raw",
            "exchange": None,
            "symbol": None,
        },
    }
    store = ProgressStore(tmp_path)
    store.initialize_pending(partial_identity)

    result = train_model(
        config,
        data,
        progress=store,
        resume=True,
        run_identity=identity,
    )

    assert result.history
    assert store.read_manifest()["phase"] == "final"


def test_resume_honors_restored_patience_before_training(tmp_path: Path, monkeypatch):
    config = RunConfig(
        **{**_config().to_dict(), "epochs": 5, "patience": 2, "min_epochs": 5}
    )
    data = prepare_data(_market(), config)
    store = ProgressStore(tmp_path)

    def interrupt(event):
        if event["phase"] == "training" and event["epoch"] == 3:
            raise RuntimeError("interrupt after epoch boundary")

    with pytest.raises(RuntimeError, match="interrupt"):
        train_model(config, data, progress=store, progress_callback=interrupt)

    state = store.load_state()
    state["stale_count"] = config.patience
    store.save_state(state)

    resumed_epochs = []

    def resumed_epoch(*args, **kwargs):
        resumed_epochs.append(args[5])
        return 1.0, 1.0, 1.0

    monkeypatch.setattr(training_module, "train_epoch", resumed_epoch)
    result = train_model(config, data, progress=store, resume=True)

    assert resumed_epochs == [4, 5]
    assert len(result.history) == 5


def test_rejected_resume_leaves_torch_settings_unchanged():
    config = _config()
    data = prepare_data(_market(), config)
    deterministic = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()

    with pytest.raises(ValueError, match="progress store"):
        train_model(config, data, resume=True)

    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert torch.get_num_threads() == threads
