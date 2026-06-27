#!/usr/bin/env python3
"""Analyze mean-reversion experiment results.

Reads all_results.json from the experiment runner and produces:
1. Summary table
2. Horizon sensitivity analysis
3. Feature importance comparison
"""
import json
import sys
from pathlib import Path


def load_results(results_path):
    with open(results_path) as f:
        return json.load(f)


def print_summary_table(results):
    """Print a compact summary table."""
    print(f"\n{'Experiment':<40} {'Hit Rate':>10} {'Lift':>10} {'PF':>10} {'Status':>10}")
    print("-" * 80)

    for r in results:
        name = r["experiment"][:39]
        if r["status"] == "success":
            m = r["metrics"]
            print(f"{name:<40} {m.get('hit_rate', 0):>10.4f} {m.get('lift', 0):>10.4f} "
                  f"{m.get('profit_factor', 0):>10.4f} {'OK':>10}")
        else:
            print(f"{name:<40} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'FAIL':>10}")


def analyze_horizon_sensitivity(results):
    """Group by horizon and compare."""
    horizon_data = {}
    for r in results:
        h = r.get("config", {}).get("horizon")
        if h is not None and r["status"] == "success":
            if h not in horizon_data:
                horizon_data[h] = []
            horizon_data[h].append(r)

    if not horizon_data:
        return

    print(f"\n{'='*60}")
    print("HORIZON SENSITIVITY")
    print(f"{'='*60}")
    print(f"{'Horizon':>8} {'Avg Hit Rate':>14} {'Avg Lift':>12} {'Count':>8}")
    print("-" * 42)

    for h in sorted(horizon_data.keys()):
        runs = horizon_data[h]
        avg_hr = sum(r["metrics"].get("hit_rate", 0) for r in runs) / len(runs)
        avg_lift = sum(r["metrics"].get("lift", 0) for r in runs) / len(runs)
        print(f"{h:>8} {avg_hr:>14.4f} {avg_lift:>12.4f} {len(runs):>8}")


def compare_features(results):
    """Compare experiments with vs without enhanced features."""
    basic = [r for r in results if "with_features" not in r["experiment"] and r["status"] == "success"]
    enhanced = [r for r in results if "with_features" in r["experiment"] and r["status"] == "success"]

    if not basic or not enhanced:
        return

    print(f"\n{'='*60}")
    print("FEATURE COMPARISON")
    print(f"{'='*60}")

    # Match by horizon
    basic_by_h = {r["config"].get("horizon"): r for r in basic}
    enhanced_by_h = {r["config"].get("horizon"): r for r in enhanced}

    print(f"{'Horizon':>8} {'Basic HR':>10} {'Enhanced HR':>12} {'Delta':>10}")
    print("-" * 40)

    for h in sorted(set(basic_by_h.keys()) & set(enhanced_by_h.keys())):
        b_hr = basic_by_h[h]["metrics"].get("hit_rate", 0)
        e_hr = enhanced_by_h[h]["metrics"].get("hit_rate", 0)
        delta = e_hr - b_hr
        print(f"{h:>8} {b_hr:>10.4f} {e_hr:>12.4f} {delta:>+10.4f}")


def main():
    results_path = sys.argv[1] if len(sys.argv) > 1 else "results/mean_reversion/all_results.json"

    if not Path(results_path).exists():
        print(f"Results file not found: {results_path}")
        print("Run: python scripts/run_mean_reversion_experiments.py first")
        sys.exit(1)

    results = load_results(results_path)

    print_summary_table(results)
    analyze_horizon_sensitivity(results)
    compare_features(results)


if __name__ == "__main__":
    main()
