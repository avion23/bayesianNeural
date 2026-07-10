#!/usr/bin/env python3.12
"""Wall-clock benchmark for one analytical PFP training step."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import BNN
from src.training.core import _batch_train_step


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def benchmark(device, batch_size, threads, steps, rows):
    torch.set_num_threads(threads)
    torch.manual_seed(2304)
    model = BNN(
        window_size=30, bnn_sizes=[128, 2], num_features=6,
        prior_std=0.05, rho_init=-3.0,
        horizon_steps=10, horizon_variance_steps=10,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    features = torch.randn(batch_size, 30, 6, device=device)
    targets = torch.randn(batch_size, device=device)
    config = {"grad_clip": 1.0}
    for _ in range(2):
        _batch_train_step(
            model, optimizer, features, targets, rows, 0.01, config=config
        )
    synchronize(device)
    started = time.perf_counter()
    for _ in range(steps):
        _batch_train_step(
            model, optimizer, features, targets, rows, 0.01, config=config
        )
    synchronize(device)
    elapsed = time.perf_counter() - started
    return {"step_seconds": elapsed / steps, "steps": steps}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--output")
    args = parser.parse_args()
    results = []
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    for device_name in devices:
        threads_values = (1, 4) if device_name == "cpu" else (1,)
        for threads in threads_values:
            for batch_size in (128, 512, 2048):
                result = benchmark(
                    torch.device(device_name), batch_size, threads,
                    args.steps, args.rows,
                )
                result.update({
                    "device": device_name,
                    "threads": threads,
                    "batch_size": batch_size,
                })
                results.append(result)
    payload = {
        "torch_version": torch.__version__,
        "analytical_single_pass": True,
        "results": results,
    }
    rendered = json.dumps(payload, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
