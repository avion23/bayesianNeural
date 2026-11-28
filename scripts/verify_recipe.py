#!/usr/bin/env python3
"""Verify residual-RV6 recipe training and calibration on BTC."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import read_parquet  # noqa: E402
from bayesian_neural.evaluation import evaluate_predictions  # noqa: E402
from bayesian_neural.recipe import train_residual_recipe  # noqa: E402

CONFIG_PATH = ROOT / "config.canonical_vol.json"
DATA_PATH = ROOT / "data" / "processed" / "btc_training.parquet"


def main() -> int:
    base = RunConfig.from_dict(json.loads(CONFIG_PATH.read_text()))
    config = replace(
        base,
        input_features=10,
        rv_horizons=(),
        gk_horizons=(),
        semivariance_horizons=(),
    )
    market = read_parquet(DATA_PATH, exchange="binance", symbol="BTC_USDT")
    all_pass = True
    for seed in (0, 1, 2):
        t0 = time.perf_counter()
        result = train_residual_recipe(replace(config, seed=seed), market)
        pred = result.predict(market.close)
        metrics = evaluate_predictions(pred, result.data.normalizer, config).metrics
        ols_pred = result.rv_ols.predict(market.close, result.data.test.end_bar)
        ols_corr = float(np.corrcoef(ols_pred, pred.target)[0, 1])
        ols_nll = result.rv_ols.nll(market.close, result.data.test.end_bar, pred.target)
        ok = (
            np.isfinite(pred.location).all()
            and np.isfinite(pred.total_variance).all()
            and result.calibration is not None
            and metrics["predictive_nll_normalized"] < ols_nll
            and metrics["correlation"] >= ols_corr
        )
        all_pass &= ok
        print(
            f"seed {seed}: {'PASS' if ok else 'FAIL'}  "
            f"best_ep={result.train_result.best_epoch} "
            f"corr={metrics['correlation']:.4f} (RV6 {ols_corr:.4f}) "
            f"nll={metrics['predictive_nll_normalized']:.4f} (RV6 {ols_nll:.4f}) "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
