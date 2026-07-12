import math
import sys

import pytest

from scripts.profile_fixed_candidate import (
    assert_equivalent_payload, assert_finite_metrics, configure_reproducible_cpu, payload_fingerprint,
    run_isolated, sampled_file_fingerprint, stable_payload,
)
import torch
from types import SimpleNamespace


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
    with pytest.raises(RuntimeError, match=r"held_out\.calibration\[0\]"):
        assert_finite_metrics({"held_out": {"calibration": [math.nan]}})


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


def test_isolated_run_uses_fresh_python_process(monkeypatch, tmp_path):
    output = tmp_path / "out" / "cma_opt_fixed"
    output.mkdir(parents=True)
    evaluation = {"config": {}, "fitness": 1.0, "metrics": {}, "seed": 2}
    (output / "evaluation.json").write_text(__import__("json").dumps(evaluation))
    (output / "cma_profile.json").write_text('{"scope": "child"}')
    seen = []
    monkeypatch.setattr("subprocess.run", lambda command, check, env: seen.append((command, check, env)))
    args = SimpleNamespace(seed=2, max_rows=10, epochs=1, exchange=None, symbol=None)
    result = run_isolated(args, ["data.parquet"], tmp_path / "c.json", tmp_path / "out")
    assert seen[0][0][0] == sys.executable
    assert seen[0][1] is True
    assert seen[0][2]["DELAYED_REWARDS_DETERMINISTIC_PROFILE"] == "1"
    assert result["profile"] == {"scope": "child"}
    assert result["outer_phases"]["external_unprofiled_process_wall_seconds"] >= 0
    command = seen[0][0]
    assert "--evaluate-config-production" in command
    assert command[command.index("--n-folds") + 1] == "3"


def test_cpu_benchmark_forces_single_thread_reductions(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", lambda value: calls.append(("intra", value)))
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda value: calls.append(("inter", value)))
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda value: calls.append(("deterministic", value)))
    configure_reproducible_cpu()
    assert calls == [("intra", 1), ("deterministic", True), ("inter", 1)]
