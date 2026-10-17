#!/usr/bin/env python3
"""Certify package residual-RV6 test arrays against all phase-15 cells bitwise.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/verify_recipe.py
Uses phase-15's read-only asset loaders/config definitions, not its training
harness. No tolerance, no fixture regeneration; exit 0 requires twelve PASSes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bayesian_neural.recipe import train_residual_recipe  # noqa: E402
from scripts import phase15_decision_rule as phase15  # noqa: E402


def main() -> int:
    passed = 0
    for asset, spec in phase15.ASSET_SPECS.items():
        market, _ = phase15.phase5.load_market(spec)
        for seed in (0, 1, 2):
            result = train_residual_recipe(
                phase15.arm_config(phase15.BNN_ARMS["residual_rv6"], seed),
                market,
            )
            prediction = result.predict(market.close)
            arrays = {
                "mu": prediction.location,
                "variance": prediction.total_variance,
                "target": prediction.target,
                "end_time_ns": result.data.test.end_time_ns,
            }
            path = ROOT / "results" / "phase15" / "predictions" / (
                f"residual_rv6__{asset}__seed{seed}.npz"
            )
            with np.load(path) as reference:
                failures = [
                    key for key, value in arrays.items()
                    if not np.array_equal(value, reference[key])
                ]
            passed += not failures
            print(
                f"{asset} seed {seed}: {'FAIL' if failures else 'PASS'}"
                + (f" (different: {', '.join(failures)})" if failures else ""),
                flush=True,
            )
    print(f"{'PASS' if passed == 12 else 'FAIL'}: {passed}/12 bitwise cells")
    return 0 if passed == 12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
