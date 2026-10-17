#!/usr/bin/env python3
"""Bitwise certificate that config.canonical_vol.json reproduces phase 8.

Every published BNN number (phases 8-16, including the phase-15 leaderboard)
was measured with the canonical volatility protocol recorded in
``config.canonical_vol.json`` -- NOT with the repository defaults in
``bayesian_neural/config.py`` / ``config.example.json`` (which keep the legacy
``delayed_return`` target, ``kl_weight=0.01``, ``kl_warmup_epochs=10``,
``patience=20``, ``min_epochs=5``).  This script makes that claim checkable:
it trains the raw 6-feature winner-regime arm (the phase-15 incumbent regime;
winner-regime clip/lr ARE the config values) for seeds 0/1/2 and asserts the
test-split correlation, normalized Gaussian NLL, and raw-return CRPS equal
``results/phase8/final_comparison.json``'s ``raw_f6_winner`` BTC per-seed
rows at 0.0 tolerance (bitwise).

Data loading is exactly phase 8's: this script imports the loader helpers
(``read_parquet``, ``prepare_data``, ``base_config``, ``REGIMES``,
``train_model``, and the ``metric_view`` wiring) from
``scripts/phase8_multiscale.py`` itself rather than re-deriving them.  That
script has an ``if __name__ == "__main__"`` guard and is safe to import; the
import is read-only.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/verify_canonical_config.py
Expect roughly 10-15 s (three ~3-4 s trainings).  Exit 0 = all seeds PASS.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)
import scripts.phase8_multiscale as phase8  # noqa: E402  (read-only import)
from bayesian_neural.config import RunConfig  # noqa: E402

CONFIG_PATH = REPO_ROOT / "config.canonical_vol.json"
REFERENCE_PATH = REPO_ROOT / "results" / "phase8" / "final_comparison.json"
ARM = "raw_f6_winner"
SEEDS = (0, 1, 2)
# Bitwise: any difference at all is a wiring or environment regression.
METRICS = ("correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return")


def main() -> int:
    canonical = RunConfig.from_dict(json.loads(CONFIG_PATH.read_text()))
    wiring_reference = phase8.base_config(**phase8.REGIMES["winner"])
    if canonical.to_dict() != wiring_reference.to_dict():
        print(
            "FAIL: config.canonical_vol.json is not the phase-8 canonical "
            "winner-regime config.\n  file:     "
            f"{canonical.to_dict()}\n  expected: {wiring_reference.to_dict()}"
        )
        return 1

    reference = json.loads(REFERENCE_PATH.read_text())["configs"][ARM]["seeds"]

    # Exactly phase8.main()'s load: read_parquet + prepare_data(base_config()).
    market = phase8.read_parquet(
        phase8.DATA_PATH, exchange=phase8.EXCHANGE, symbol=phase8.SYMBOL
    )
    prepared = phase8.prepare_data(market, canonical)

    all_pass = True
    for seed in SEEDS:
        started = time.perf_counter()
        result = phase8.train_model(
            RunConfig.from_dict({**canonical.to_dict(), "seed": seed}),
            prepared,
            close=market.close,
        )
        metrics = phase2.metric_view(result.test)
        expected = reference[str(seed)]["test"]
        deltas = {
            key: metrics[key] - expected[key]
            for key in METRICS
            if metrics[key] != expected[key]
        }
        status = "PASS" if not deltas else "FAIL"
        all_pass &= not deltas
        print(
            f"seed {seed}: {status}  "
            f"corr={metrics['correlation']!r} "
            f"nll_norm={metrics['gaussian_nll_normalized']!r} "
            f"crps_raw={metrics['gaussian_crps_raw_return']!r} "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )
        if deltas:
            for key, delta in deltas.items():
                print(
                    f"  delta {key}: got {metrics[key]!r}, "
                    f"expected {expected[key]!r}, diff {delta!r}"
                )

    print(
        f"\n{'PASS' if all_pass else 'FAIL'}: {CONFIG_PATH.name} "
        f"{'reproduces' if all_pass else 'does NOT reproduce'} "
        f"{REFERENCE_PATH.relative_to(REPO_ROOT)} {ARM} per-seed rows "
        "at 0.0 tolerance (bitwise)."
    )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
