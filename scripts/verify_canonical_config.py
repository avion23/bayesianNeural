#!/usr/bin/env python3
"""Verify that config.canonical_vol.json trains cleanly and beats HAR-RV OLS on BTC."""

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

from bayesian_neural.baseline import fit_rv_ols  # noqa: E402
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import prepare_data, read_parquet  # noqa: E402
from bayesian_neural.recipe import RV6_HORIZONS  # noqa: E402
from bayesian_neural.training import train_model  # noqa: E402

CONFIG_PATH = REPO_ROOT / "config.canonical_vol.json"
DATA_PATH = REPO_ROOT / "data" / "processed" / "btc_training.parquet"
SEEDS = (0, 1, 2)


def main() -> int:
    canonical = RunConfig.from_dict(json.loads(CONFIG_PATH.read_text()))
    market = read_parquet(DATA_PATH, exchange="binance", symbol="BTC_USDT")
    prepared = prepare_data(market, canonical)
    norm_train_y = prepared.normalizer.normalize_targets(prepared.train.targets)
    norm_test_y = prepared.normalizer.normalize_targets(prepared.test.targets)
    rv6 = fit_rv_ols(
        market.close,
        horizons_bars=RV6_HORIZONS,
        anchors=prepared.train.end_bar,
        targets=norm_train_y,
    )
    rv6_nll = rv6.nll(market.close, prepared.test.end_bar, norm_test_y)

    all_pass = True
    for seed in SEEDS:
        started = time.perf_counter()
        result = train_model(
            RunConfig.from_dict({**canonical.to_dict(), "seed": seed}),
            prepared,
            close=market.close,
        )
        tm = result.test.metrics
        hm = result.har_baseline.metrics
        beats_har = (
            tm["correlation"] > hm["correlation"]
            and tm["predictive_nll_normalized"] < hm["predictive_nll_normalized"]
        )
        beats_rv6_nll = tm["predictive_nll_normalized"] < rv6_nll
        passed = beats_har and beats_rv6_nll and result.best_epoch > 1
        all_pass &= passed
        print(
            f"seed {seed}: {'PASS' if passed else 'FAIL'}  "
            f"best_ep={result.best_epoch} "
            f"corr={tm['correlation']:.4f} (HAR {hm['correlation']:.4f}) "
            f"nll={tm['predictive_nll_normalized']:.4f} (HAR {hm['predictive_nll_normalized']:.4f}, RV6 {rv6_nll:.4f}) "
            f"crps={tm['crps_raw_return']:.4f} "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
