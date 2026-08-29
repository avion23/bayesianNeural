from pathlib import Path

import numpy as np
import pytest
import torch

from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.progress import (
    ProgressError,
    ProgressStore,
    build_run_identity,
)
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
        static_epochs=2,
        dynamic_epochs=3,
        minimum_dynamic_epochs=1,
        patience=3,
        rich_anchors=14,
        evidence_batch_size=32,
        filter_chunk_size=16,
        learning_rate=5e-3,
        process_search_iterations=4,
        device="cpu",
        seed=7,
    )


def test_atomic_progress_roundtrip_and_identity_mismatch(tmp_path: Path):
    config = _config()
    data = prepare_data(_market(), config)
    identity = build_run_identity(config, data)
    store = ProgressStore(tmp_path)
    store.initialize(identity)
    state = store.load_state()
    state["model_state_dict"] = {"value": torch.tensor([1.0, 2.0])}
    state["phase"] = "initial"
    state["last_completed_phase"] = "initial"
    store.save_state(state)

    manifest = store.read_manifest()
    assert manifest["state_path"] == "progress_state.pt"
    assert manifest["phase"] == "initial"
    assert manifest["elapsed_seconds"] >= 0.0
    assert manifest["last_step_seconds"] >= 0.0
    assert manifest["epoch_duration_seconds"] >= 0.0
    assert manifest["examples_per_second"] >= 0.0
    assert torch.equal(store.load_state()["model_state_dict"]["value"], torch.tensor([1.0, 2.0]))
    assert store.history_path.read_text(encoding="utf-8").startswith("[")

    with pytest.raises(ProgressError, match="identity"):
        store.load_state({"different": True})


def test_interrupted_static_and_dynamic_resume_are_deterministic(tmp_path: Path):
    config = _config()
    data = prepare_data(_market(), config)
    identity = build_run_identity(config, data)
    uninterrupted = train_model(config, data)

    for name, stop_phase, stop_epoch in (
        ("static", "static_evidence", 1),
        ("dynamic", "dynamic_prequential", 1),
    ):
        root = tmp_path / name
        store = ProgressStore(root)

        def interrupt(event):
            if event["phase"] == stop_phase and event["epoch"] == stop_epoch:
                raise RuntimeError("intentional interruption")

        with pytest.raises(RuntimeError, match="intentional"):
            train_model(
                config,
                data,
                progress=store,
                progress_callback=interrupt,
                run_identity=identity,
            )
        assert store.read_manifest()["phase"] == stop_phase
        resumed = train_model(
            config,
            data,
            progress=ProgressStore(root),
            resume=True,
            run_identity=identity,
        )
        assert resumed.history == uninterrupted.history
        assert resumed.best_epoch == uninterrupted.best_epoch
        for name, value in uninterrupted.model.state_dict().items():
            assert torch.equal(value, resumed.model.state_dict()[name]), name
        assert resumed.validation.metrics == uninterrupted.validation.metrics
        assert resumed.test.metrics == uninterrupted.test.metrics
