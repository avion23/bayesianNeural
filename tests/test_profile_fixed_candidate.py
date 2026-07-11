import math

import pytest

from scripts.profile_fixed_candidate import (
    assert_equivalent_payload, assert_finite_metrics, configure_reproducible_cpu, payload_fingerprint,
    sampled_file_fingerprint, stable_payload,
)
import torch


def test_stable_payload_excludes_paths_and_timestamps():
    base = {"config": {"epochs": 1}, "fitness": 0.1, "metrics": {"val_loss": 2.0}, "seed": 4}
    a = dict(base, evaluated_at="yesterday", config_path="/a")
    b = dict(base, evaluated_at="today", config_path="/b")
    assert payload_fingerprint(stable_payload(a)) == payload_fingerprint(stable_payload(b))


def test_fingerprint_rejects_nan_and_metric_gate_reports_it():
    with pytest.raises(ValueError):
        payload_fingerprint({"value": math.nan})
    with pytest.raises(RuntimeError, match="val_loss"):
        assert_finite_metrics({"val_loss": math.inf})


def test_sampled_file_fingerprint_detects_edge_changes(tmp_path):
    path = tmp_path / "market.parquet"
    path.write_bytes(b"a" * 32)
    first = sampled_file_fingerprint(path, chunk_size=8)
    path.write_bytes(b"a" * 31 + b"b")
    second = sampled_file_fingerprint(path, chunk_size=8)
    assert first["size_bytes"] == second["size_bytes"]
    assert first["sha256"] != second["sha256"]
    path.write_bytes(b"a" * 16 + b"c" + b"a" * 15)
    assert sampled_file_fingerprint(path, chunk_size=8)["sha256"] != first["sha256"]


def test_correctness_gate_allows_roundoff_but_not_result_drift():
    assert_equivalent_payload({"metric": 1.0}, {"metric": 1.0 + 1e-7})
    with pytest.raises(RuntimeError, match="numeric mismatch"):
        assert_equivalent_payload({"metric": 1.0}, {"metric": 1.01})


def test_cpu_benchmark_forces_single_thread_reductions(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", lambda value: calls.append(("intra", value)))
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda value: calls.append(("inter", value)))
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda value: calls.append(("deterministic", value)))
    configure_reproducible_cpu()
    assert calls == [("intra", 1), ("deterministic", True), ("inter", 1)]
