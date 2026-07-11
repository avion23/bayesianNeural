#!/usr/bin/env python3
"""Repeatably profile one fixed BNN candidate on chronological market data."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cma_optimize import run_cma_optimization
from src.training import get_default_config


def stable_payload(result):
    """Return outcome fields whose equality proves equivalent repeated runs."""
    return {
        "config": result["config"],
        "fitness": result["fitness"],
        "metrics": result["metrics"],
        "seed": result["seed"],
    }


def payload_fingerprint(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def assert_finite_metrics(metrics):
    bad = {
        key: value for key, value in metrics.items()
        if isinstance(value, (int, float)) and not math.isfinite(float(value))
    }
    if bad:
        raise RuntimeError(f"non-finite benchmark metrics: {bad}")


def sampled_file_fingerprint(path, chunk_size=1024 * 1024):
    """Cheaply identify a large input without adding a full extra read pass."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        digest.update(stream.read(chunk_size))
        if size > chunk_size:
            stream.seek(max(0, size - chunk_size))
            digest.update(stream.read(chunk_size))
    return {"path": str(path.resolve()), "size_bytes": size, "sample_sha256": digest.hexdigest()}


def fixed_config(epochs):
    config = get_default_config()
    config.update({
        "epochs": epochs, "min_epochs": epochs, "patience": epochs,
        "learning_rate": 0.001, "horizon": 773, "hidden_size": 92,
        "gamma": 0.999, "batch_size": 256, "num_threads": 1,
        "target_mode": "delayed_reward", "allow_discounted_return_target": True,
    })
    return config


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
    if args.iterations < 1 or args.epochs < 1 or args.max_rows < 1:
        parser.error("iterations, epochs, and max-rows must be positive")

    root = Path(args.output_dir) / time.strftime("profile_%Y%m%d_%H%M%S")
    root.mkdir(parents=True)
    config_path = root / "fixed_candidate.json"
    config_path.write_text(json.dumps(fixed_config(args.epochs), indent=2) + "\n")
    assets = [item.strip() for item in args.assets.split(",")]
    report = {
        "schema_version": 1,
        "scope": "end-to-end fixed candidate, including data loading and one training/evaluation",
        "environment": {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count()},
        "inputs": [sampled_file_fingerprint(path) for path in assets],
        "parameters": vars(args), "runs": [],
    }
    expected = None
    for iteration in range(1, args.iterations + 1):
        started = time.perf_counter()
        result = run_cma_optimization(
            asset_files=assets, output_dir=str(root / f"run_{iteration:02d}"),
            target_mode="delayed_reward", seed=args.seed,
            evaluate_config=str(config_path), n_folds=1, n_workers=1,
            held_out_frac=0.1, exchange=args.exchange, symbol=args.symbol,
            max_rows=args.max_rows, candidate_epochs=args.epochs, device="cpu", profile=True,
        )
        elapsed = time.perf_counter() - started
        payload = stable_payload(result)
        assert_finite_metrics(payload["metrics"])
        fingerprint = payload_fingerprint(payload)
        expected = expected or fingerprint
        if fingerprint != expected:
            raise RuntimeError(
                f"correctness gate failed on run {iteration}: {fingerprint} != {expected}"
            )
        report["runs"].append({
            "iteration": iteration, "wall_seconds": elapsed,
            "outcome_sha256": fingerprint,
            "fitness": payload["fitness"], "metrics": payload["metrics"],
            "profile": result["profile"],
        })
        (root / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"run {iteration}/{args.iterations}: {elapsed:.3f}s {fingerprint}", flush=True)
    walls = [run["wall_seconds"] for run in report["runs"]]
    report["summary"] = {
        "wall_mean_seconds": sum(walls) / len(walls), "wall_min_seconds": min(walls),
        "wall_max_seconds": max(walls), "deterministic": True,
        "outcome_sha256": expected,
    }
    (root / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(root / "benchmark.json")


if __name__ == "__main__":
    main()
