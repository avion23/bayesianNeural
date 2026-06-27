#!/usr/bin/env python3
"""Quick sanity check: does the reversal classification pipeline work at all?

Runs a tiny experiment (few epochs, small data subset) to verify:
1. New target modes compute correctly
2. Model trains without errors
3. Metrics are computed and reported
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.config import PRESETS, get_preset_config, validate_config


def main():
    print("=" * 60)
    print("QUICK REVERSAL TEST")
    print("=" * 60)

    # Use the simplest config
    config = get_preset_config("reversal_1m")
    config["horizon"] = 3
    config["epochs"] = 5
    config["data_limit"] = 50000  # small subset
    config = validate_config(config)

    print(f"Config: horizon={config['horizon']}, window={config['window_size']}, "
          f"target={config['target_mode']}, epochs={config['epochs']}")

    from src.training.core import run_training

    asset_file = str(PROJECT_ROOT / "data/processed/btc_training.parquet")

    print("\nRunning training...")
    result = run_training(config, asset_files=[asset_file])

    metrics = result.get("final_metrics", {})
    print(f"\nMetrics:")
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    # Basic sanity checks
    errors = []
    if "hit_rate" not in metrics and "correlation" not in metrics:
        errors.append("No hit_rate or correlation in metrics")
    if config["target_mode"] == "direction" and "hit_rate" in metrics:
        hr = metrics["hit_rate"]
        if hr < 0.45 or hr > 0.55:
            print(f"\nWARNING: hit_rate={hr:.4f} is suspiciously far from 0.5")
            print("This could indicate a bug or real signal. Check carefully.")

    if errors:
        print(f"\nERRORS: {errors}")
        sys.exit(1)

    print("\nPipeline appears functional.")


if __name__ == "__main__":
    main()
