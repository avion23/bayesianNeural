import math

import pytest

from scripts.profile_fixed_candidate import (
    assert_finite_metrics, payload_fingerprint, sampled_file_fingerprint, stable_payload,
)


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
    assert first["sample_sha256"] != second["sample_sha256"]
