#!/usr/bin/env python3
"""Repeatably profile one fixed BNN candidate on chronological market data."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training import get_default_config
import torch


def configure_reproducible_cpu():
    """Remove parallel reduction order as a source of benchmark drift."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def stable_payload(result):
    """Return outcome fields whose equality proves equivalent repeated runs."""
    return {
        "config": result["config"],
        "fitness": result["fitness"],
        "metrics": result["metrics"],
        "seed": result["seed"],
    }


def _canonical_floats(value):
    if isinstance(value, dict):
        return {key: _canonical_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_floats(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.6g}")
    return value


def payload_fingerprint(payload):
    encoded = json.dumps(_canonical_floats(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def assert_equivalent_payload(expected, actual, path="result"):
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            raise RuntimeError(f"correctness gate key mismatch at {path}")
        for key in expected:
            assert_equivalent_payload(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            raise RuntimeError(f"correctness gate length mismatch at {path}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            assert_equivalent_payload(left, right, f"{path}[{index}]")
    elif isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if not math.isclose(float(expected), float(actual), rel_tol=1e-6, abs_tol=1e-8):
            raise RuntimeError(f"correctness gate numeric mismatch at {path}: {actual} != {expected}")
    elif expected != actual:
        raise RuntimeError(f"correctness gate mismatch at {path}: {actual!r} != {expected!r}")


def assert_finite_metrics(metrics):
    bad = {}

    def visit(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
        elif isinstance(value, (int, float)) and not math.isfinite(float(value)):
            bad[path] = value

    visit(metrics, "")
    if bad:
        raise RuntimeError(f"non-finite benchmark metrics: {bad}")


def sampled_file_fingerprint(path, chunk_size=1024 * 1024):
    """Identify every input byte; hashing is outside the measured run timing."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return {"path": str(path.resolve()), "size_bytes": size, "sha256": digest.hexdigest()}


def fixed_config(epochs):
    config = get_default_config()
    config.update({
        "epochs": epochs, "min_epochs": epochs, "patience": epochs,
        "learning_rate": 0.001, "horizon": 773, "hidden_size": 92,
        "gamma": 0.999, "batch_size": 256, "num_threads": 1,
        "target_mode": "delayed_reward", "allow_discounted_return_target": True,
    })
    return config


def run_isolated(args, assets, config_path, output_dir):
    """Run in a fresh process so native numerical-library state cannot leak."""
    command = [
        sys.executable, str(Path(__file__).with_name("cma_optimize.py")),
        "--assets", ",".join(assets), "--output-dir", str(output_dir),
        "--target-mode", "delayed_reward", "--seed", str(args.seed),
        "--evaluate-config-production", str(config_path), "--n-folds", "3",
        "--n-workers", "1", "--held-out-frac", "0.1",
        "--max-rows", str(args.max_rows), "--candidate-epochs", str(args.epochs),
        "--device", "cpu", "--profile",
    ]
    if args.exchange:
        command += ["--exchange", args.exchange]
    if args.symbol:
        command += ["--symbol", args.symbol]
    child_env = os.environ.copy()
    child_env["DELAYED_REWARDS_DETERMINISTIC_PROFILE"] = "1"
    process_started = time.perf_counter()
    subprocess.run(command, check=True, env=child_env)
    process_seconds = time.perf_counter() - process_started
    run_dirs = list(Path(output_dir).glob("cma_opt_*"))
    if len(run_dirs) != 1:
        raise RuntimeError(f"expected one isolated result directory, found {run_dirs}")
    run_dir = run_dirs[0]
    deserialize_started = time.perf_counter()
    result = json.loads((run_dir / "evaluation.json").read_text())
    result["profile"] = json.loads((run_dir / "cma_profile.json").read_text())
    deserialize_seconds = time.perf_counter() - deserialize_started
    profiled_wall = result["profile"].get("profile_scope_wall_seconds", 0.0)
    result["outer_phases"] = {
        "external_unprofiled_process_wall_seconds": process_seconds,
        "child_cprofile_scope_wall_seconds": profiled_wall,
        "result_deserialization_seconds": deserialize_seconds,
        "outside_cprofile_scope_and_process_startup_seconds": max(
            0.0, process_seconds - profiled_wall,
        ),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--output-dir", default="results/fixed_candidate_profile")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-rows", type=int, default=150_000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exchange")
    parser.add_argument("--symbol")
    args = parser.parse_args()
    if args.iterations < 2 or args.epochs < 1 or args.max_rows < 1:
        parser.error("iterations must be at least 2; epochs and max-rows must be positive")
    configure_reproducible_cpu()

    root = Path(args.output_dir) / time.strftime("profile_%Y%m%d_%H%M%S")
    root.mkdir(parents=True)
    config_path = root / "fixed_candidate.json"
    config_path.write_text(json.dumps(fixed_config(args.epochs), indent=2) + "\n")
    assets = [item.strip() for item in args.assets.split(",")]
    report = {
        "schema_version": 2,
        "scope": "end-to-end fixed candidate, including data loading, three walk-forward folds, and held-out retraining/evaluation",
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "torch": torch.__version__,
            "git": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                check=True, capture_output=True, text=True,
            ).stdout.strip(),
        },
        "inputs": [sampled_file_fingerprint(path) for path in assets],
        "parameters": vars(args), "fixed_config": fixed_config(args.epochs), "runs": [],
    }
    expected = None
    expected_payload = None
    for iteration in range(1, args.iterations + 1):
        started = time.perf_counter()
        result = run_isolated(
            args, assets, config_path, root / f"run_{iteration:02d}"
        )
        elapsed = time.perf_counter() - started
        payload = stable_payload(result)
        assert_finite_metrics(payload["metrics"])
        fingerprint = payload_fingerprint(payload)
        expected = expected or fingerprint
        if expected_payload is None:
            expected_payload = payload
        else:
            assert_equivalent_payload(expected_payload, payload)
        if fingerprint != expected:
            raise RuntimeError(f"canonical fingerprint mismatch on run {iteration}")
        report["runs"].append({
            "iteration": iteration, "wall_seconds": elapsed,
            "outcome_sha256": fingerprint,
            "fitness": payload["fitness"], "metrics": payload["metrics"],
            "profile": result["profile"],
            "outer_phases": result["outer_phases"],
            "data_manifest": result["data_manifest"],
            "execution": result["execution"],
        })
        (root / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"run {iteration}/{args.iterations}: {elapsed:.3f}s {fingerprint}", flush=True)
    walls = [run["wall_seconds"] for run in report["runs"]]
    report["summary"] = {
        "wall_mean_seconds": sum(walls) / len(walls), "wall_min_seconds": min(walls),
        "wall_max_seconds": max(walls),
        "numerically_reproducible": True,
        "reproducibility_runs": args.iterations,
        "outcome_sha256": expected,
    }
    (root / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(root / "benchmark.json")


if __name__ == "__main__":
    main()
