#!/usr/bin/env python3
"""Run mean-reversion detection experiments.

Sweeps horizons and feature sets to find the sweet spot for
short-term autocorrelation in Bitcoin returns.
"""
import sys
import os
import json
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.core import run_training
from src.training.config import PRESETS, validate_config


EXPERIMENTS = {
    "exp1_direction_1m": {
        "preset": "reversal_1m",
        "description": "Binary next-bar direction classification",
    },
    "exp2_reversal_sweep": {
        "horizons": [1, 2, 3, 5, 10, 15, 30, 60],
        "base_preset": "reversal_5m",
        "description": "Reversal classification across horizons",
    },
    "exp3_reversal_with_features": {
        "horizons": [1, 2, 3, 5, 10, 15, 30, 60],
        "base_preset": "reversal_with_features",
        "description": "Reversal with enhanced features across horizons",
    },
    "exp4_magnitude_conditioned": {
        "preset": "reversal_5m",
        "threshold_sigmas": [1.0, 1.5, 2.0, 2.5, 3.0],
        "description": "Magnitude-conditioned reversal (large moves only)",
    },
    "exp5_regime_conditioned": {
        "preset": "reversal_5m",
        "description": "Reversal classification conditioned on volatility regime",
    },
    "exp6_exchange_split": {
        "preset": "reversal_5m",
        "description": "Train/test split by exchange to test venue-specific patterns",
    },
}


def run_single_experiment(exp_name, config, asset_file, results_dir):
    """Run a single experiment configuration and return results."""
    print(f"\n{'='*60}")
    print(f"Running: {exp_name}")
    print(f"Config: {json.dumps({k: v for k, v in config.items() if k in ['horizon', 'window_size', 'hidden_size', 'target_mode', 'learning_rate', 'num_features']}, indent=2)}")
    print(f"{'='*60}")

    start = time.time()
    try:
        result = run_training(config, asset_files=[asset_file])
        duration = time.time() - start

        # Extract key metrics
        metrics = result.get("final_metrics", {})
        summary = {
            "experiment": exp_name,
            "config": {k: v for k, v in config.items() if k not in ["data_file"]},
            "metrics": metrics,
            "duration_seconds": duration,
            "status": "success",
        }

        # Print key results
        print(f"\nResults for {exp_name}:")
        for key in ["hit_rate", "base_rate", "lift", "profit_factor", "total_return",
                     "hit_rate_small", "hit_rate_medium", "hit_rate_large", "hit_rate_extreme",
                     "correlation", "directional_accuracy"]:
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")

    except Exception as e:
        duration = time.time() - start
        summary = {
            "experiment": exp_name,
            "config": config,
            "error": str(e),
            "duration_seconds": duration,
            "status": "failed",
        }
        print(f"FAILED: {e}")

    # Save result
    result_path = results_dir / f"{exp_name}.json"
    with open(result_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved: {result_path}")

    return summary


def run_horizon_sweep(base_preset_name, horizons, asset_file, results_dir):
    """Run reversal classification across multiple horizons."""
    all_results = []

    for horizon in horizons:
        # Create config from preset
        if base_preset_name in PRESETS:
            config = dict(PRESETS[base_preset_name])
        else:
            config = PRESETS.get("reversal_5m", {})

        config["horizon"] = horizon
        config = validate_config(config)

        exp_name = f"{base_preset_name}_h{horizon}"
        result = run_single_experiment(exp_name, config, asset_file, results_dir)
        all_results.append(result)

    # Print summary table
    print(f"\n{'='*80}")
    print(f"HORIZON SWEEP SUMMARY ({base_preset_name})")
    print(f"{'='*80}")
    print(f"{'Horizon':>8} {'Hit Rate':>10} {'Lift':>10} {'PF':>10} {'N Trades':>10}")
    print(f"{'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for r in all_results:
        if r["status"] == "success":
            m = r["metrics"]
            horizon = r["config"].get("horizon", "?")
            print(f"{horizon:>8} {m.get('hit_rate', 0):>10.4f} {m.get('lift', 0):>10.4f} "
                  f"{m.get('profit_factor', 0):>10.4f} {m.get('n_trades', 0):>10}")
        else:
            print(f"FAILED")

    return all_results


def run_regime_conditioned_analysis(config, asset_file, results_dir):
    """Run reversal experiment and analyze performance by volatility regime."""
    import numpy as np

    # Train the model
    result = run_single_experiment("regime_conditioned", config, asset_file, results_dir)

    if result["status"] != "success":
        return result

    # Load data for regime analysis
    try:
        import polars as pl
        df = pl.read_parquet(asset_file)

        # Compute close returns
        close = df["close"].to_numpy()
        log_returns = np.diff(np.log(close + 1e-10))

        # Rolling realized vol (60-bar window)
        window = 60
        rv = np.array([np.std(log_returns[max(0, i - window):i + 1]) for i in range(len(log_returns))])

        # Median vol split
        median_rv = np.median(rv[rv > 0])

        regime_metrics = {
            "median_rv": float(median_rv),
            "high_vol_fraction": float((rv > median_rv).mean()),
        }

        print(f"\nRegime analysis:")
        print(f"  Median RV: {median_rv:.6f}")
        print(f"  High-vol bars: {regime_metrics['high_vol_fraction']:.1%}")

        # Save regime info
        regime_path = results_dir / "regime_analysis.json"
        with open(regime_path, "w") as f:
            json.dump(regime_metrics, f, indent=2)

        result["regime_metrics"] = regime_metrics

    except Exception as e:
        print(f"Regime analysis failed: {e}")

    return result


def run_exchange_split_analysis(config, asset_file, results_dir):
    """Train on one exchange, test on another."""
    import numpy as np

    try:
        import polars as pl
        df = pl.read_parquet(asset_file)

        # Check if exchange column exists
        if "exchange" not in df.columns:
            print("No 'exchange' column in data — skipping exchange split")
            return None

        exchanges = df["exchange"].unique().to_list()
        print(f"\nAvailable exchanges: {exchanges}")

        if len(exchanges) < 2:
            print("Need at least 2 exchanges for split analysis")
            return None

        # For each pair, train on one, test on the other
        results = {}
        for train_ex in exchanges:
            for test_ex in exchanges:
                if train_ex == test_ex:
                    continue

                pair_name = f"train_{train_ex}_test_{test_ex}"
                print(f"\n--- {pair_name} ---")

                # Filter data
                train_df = df.filter(pl.col("exchange") == train_ex)
                test_df = df.filter(pl.col("exchange") == test_ex)

                print(f"  Train rows: {len(train_df)}, Test rows: {len(test_df)}")

                # Save temp files
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
                    train_path = f.name
                    train_df.write_parquet(train_path)

                with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
                    test_path = f.name
                    test_df.write_parquet(f.name)

                try:
                    result = run_single_experiment(
                        pair_name, config, train_path, results_dir
                    )
                    results[pair_name] = result
                except Exception as e:
                    print(f"  Failed: {e}")
                    results[pair_name] = {"status": "failed", "error": str(e)}

                # Cleanup
                import os
                os.unlink(train_path)
                os.unlink(test_path)

        # Save cross-exchange results
        cross_path = results_dir / "exchange_split_results.json"
        with open(cross_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        return results

    except Exception as e:
        print(f"Exchange split analysis failed: {e}")
        return None


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run mean-reversion experiments")
    parser.add_argument("--asset", default="data/processed/btc_training.parquet",
                        help="Path to asset data file")
    parser.add_argument("--experiments", nargs="*",
                        choices=list(EXPERIMENTS.keys()) + ["all"],
                        default=["all"],
                        help="Which experiments to run")
    parser.add_argument("--results-dir", default="results/mean_reversion",
                        help="Directory for results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    asset_file = str(PROJECT_ROOT / args.asset)
    if not os.path.exists(asset_file):
        print(f"ERROR: Asset file not found: {asset_file}")
        sys.exit(1)

    # Determine which experiments to run
    if "all" in args.experiments:
        to_run = list(EXPERIMENTS.keys())
    else:
        to_run = args.experiments

    all_summaries = []

    for exp_name in to_run:
        exp = EXPERIMENTS[exp_name]

        if "horizons" in exp:
            # Horizon sweep
            results = run_horizon_sweep(
                exp["base_preset"], exp["horizons"], asset_file, results_dir
            )
            all_summaries.extend(results)
        elif "threshold_sigmas" in exp:
            # Magnitude-conditioned sweep
            for sigma in exp["threshold_sigmas"]:
                config = dict(PRESETS.get(exp["preset"], PRESETS.get("reversal_5m", {})))
                config["move_threshold_sigma"] = sigma
                config = validate_config(config)
                sub_exp_name = f"{exp_name}_sigma{sigma}"
                result = run_single_experiment(sub_exp_name, config, asset_file, results_dir)
                all_summaries.append(result)
        elif exp_name == "exp5_regime_conditioned":
            # Regime-conditioned evaluation
            config = dict(PRESETS.get(exp["preset"], {}))
            config = validate_config(config)
            result = run_regime_conditioned_analysis(config, asset_file, results_dir)
            all_summaries.append(result)
        elif exp_name == "exp6_exchange_split":
            # Exchange-split evaluation
            config = dict(PRESETS.get(exp["preset"], {}))
            config = validate_config(config)
            result = run_exchange_split_analysis(config, asset_file, results_dir)
            if result:
                all_summaries.append(result)
        else:
            # Single experiment
            config = dict(PRESETS.get(exp["preset"], {}))
            config = validate_config(config)
            result = run_single_experiment(exp_name, config, asset_file, results_dir)
            all_summaries.append(result)

    # Save combined results
    combined_path = results_dir / "all_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_summaries, f, indent=2, default=str)
    print(f"\nAll results saved to: {combined_path}")

    # Print final summary
    print(f"\n{'='*80}")
    print("FINAL SUMMARY")
    print(f"{'='*80}")
    successful = [r for r in all_summaries if r["status"] == "success"]
    failed = [r for r in all_summaries if r["status"] == "failed"]

    print(f"Total: {len(all_summaries)} | Success: {len(successful)} | Failed: {len(failed)}")

    if successful:
        best = max(successful, key=lambda r: r["metrics"].get("hit_rate", 0))
        m = best["metrics"]
        print(f"\nBest by hit rate: {best['experiment']}")
        print(f"  Hit rate: {m.get('hit_rate', 0):.4f}")
        print(f"  Lift: {m.get('lift', 0):.4f}")
        print(f"  Profit factor: {m.get('profit_factor', 0):.4f}")


if __name__ == "__main__":
    main()
