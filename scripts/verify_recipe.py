#!/usr/bin/env python3
"""Verify residual-RV6 recipe training and split-conformal calibration on BTC."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bayesian_neural.core import RunConfig  # noqa: E402
from bayesian_neural.engine import evaluate_predictions, train_residual_recipe  # noqa: E402
from bayesian_neural.market import read_parquet  # noqa: E402

CONFIG_PATH = ROOT / "config.canonical_vol.json"
_REPO_DATA_PATH = ROOT / "data" / "processed" / "btc_training.parquet"
DEFAULT_DATA_PATH = (
    _REPO_DATA_PATH
    if _REPO_DATA_PATH.exists()
    else Path(
        "/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/data/processed/btc_training.parquet"
    )
)
CONFORMAL_TOLERANCES: dict[float, float] = {
    0.5: 0.05,
    0.8: 0.05,
    0.95: 0.03,
}


def _conformal_coverage(
    target: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    multipliers: dict[float, float],
) -> dict[float, float]:
    abs_err = np.abs(np.asarray(target, dtype=np.float64) - mu)
    return {
        float(level): float(np.mean(abs_err <= mult * sigma))
        for level, mult in multipliers.items()
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify residual-RV6 recipe training and conformal calibration on BTC."
    )
    parser.add_argument(
        "--config",
        default=str(CONFIG_PATH),
        help="Path to RunConfig JSON (default: config.canonical_vol.json).",
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA_PATH),
        help="Path to BTC Parquet dataset.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write structured JSON verification metrics.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    base = RunConfig.from_dict(json.loads(Path(args.config).read_text()))
    config = replace(
        base,
        input_features=10,
        rv_horizons=(),
        gk_horizons=(),
        semivariance_horizons=(),
    )
    market = read_parquet(Path(args.data), exchange="binance", symbol="BTC_USDT")
    all_pass = True
    seed_records: dict[str, Any] = {}
    for seed in (0, 1, 2):
        t0 = time.perf_counter()
        result = train_residual_recipe(replace(config, seed=seed), market)
        pred = result.predict(market.close)
        metrics = evaluate_predictions(pred, result.data.normalizer, config).metrics
        ols_pred = result.rv_ols.predict(market.close, result.data.test.end_bar)
        ols_corr = float(np.corrcoef(ols_pred, pred.target)[0, 1])
        ols_nll = result.rv_ols.nll(market.close, result.data.test.end_bar, pred.target)
        assert result.calibration is not None, "calibration must not be None"
        coverages = _conformal_coverage(
            pred.target,
            result.calibration.mu,
            result.calibration.sigma,
            result.calibration.multipliers,
        )
        cov_errors = {
            level: abs(coverages[level] - level) for level in CONFORMAL_TOLERANCES
        }
        cov_ok = all(
            cov_errors[level] <= tol for level, tol in CONFORMAL_TOLERANCES.items()
        )
        for level, tol in CONFORMAL_TOLERANCES.items():
            assert cov_errors[level] <= tol, (
                f"seed {seed} conformal {int(level * 100)}% coverage "
                f"{coverages[level]:.4f} outside {level:.2f} +/- {tol:.2f}"
            )
        ok = (
            np.isfinite(pred.location).all()
            and np.isfinite(pred.total_variance).all()
            and result.calibration is not None
            and metrics["predictive_nll_normalized"] < ols_nll
            and metrics["correlation"] >= ols_corr
            and cov_ok
        )
        all_pass &= ok
        cov_str = " ".join(
            f"cov{int(level * 100)}={coverages[level]:.3f}"
            for level in sorted(CONFORMAL_TOLERANCES)
        )
        print(
            f"seed {seed}: {'PASS' if ok else 'FAIL'}  "
            f"best_ep={result.train_result.best_epoch} "
            f"corr={metrics['correlation']:.4f} (RV6 {ols_corr:.4f}) "
            f"nll={metrics['predictive_nll_normalized']:.4f} (RV6 {ols_nll:.4f}) "
            f"cal_scale={result.calibration.scale:.3f} {cov_str} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        seed_records[str(seed)] = {
            "best_epoch": int(result.train_result.best_epoch),
            "correlation": float(metrics["correlation"]),
            "rv6_correlation": ols_corr,
            "nll": float(metrics["predictive_nll_normalized"]),
            "rv6_nll": ols_nll,
            "calibration_scale": float(result.calibration.scale),
            "conformal_coverages": {
                str(int(level * 100)): coverages[level]
                for level in sorted(CONFORMAL_TOLERANCES)
            },
            "conformal_tolerances": {
                str(int(level * 100)): CONFORMAL_TOLERANCES[level]
                for level in sorted(CONFORMAL_TOLERANCES)
            },
            "pass": bool(ok),
        }

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"seeds": seed_records, "all_pass": all_pass}, indent=2)
        )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
