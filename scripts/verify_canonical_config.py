#!/usr/bin/env python3
"""Verify canonical BNN config across BTC (3 seeds) and all 4 assets vs HAR-RV, RV6, and Phase-21 OLS."""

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

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from bayesian_neural.baseline import fit_rv_ols  # noqa: E402
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import MarketSeries, prepare_data, read_parquet  # noqa: E402
from bayesian_neural.recipe import RV6_HORIZONS  # noqa: E402
from bayesian_neural.training import train_model  # noqa: E402

CONFIG_PATH = REPO_ROOT / "config.canonical_vol.json"
P21_HORIZONS = (
    5, 30, 100, 120, 150, 300, 400, 500, 800, 1300, 2000, 12000, 18000, 20000, 24000
)


def _read_csv_market(path: Path) -> MarketSeries:
    frame = pl.read_csv(path, try_parse_dates=True)
    ts = next(
        c for c in ("timestamp_ns", "timestamp", "time", "open_time") if c in frame.columns
    )
    if frame[ts].dtype == pl.String:
        frame = frame.with_columns(pl.col(ts).str.to_datetime(time_unit="us"))
    cols = (ts, "open", "high", "low", "close", "volume")
    return MarketSeries.from_mapping({c: frame[c].to_numpy() for c in cols})


def main() -> int:
    canonical = RunConfig.from_dict(json.loads(CONFIG_PATH.read_text()))
    assets = {
        "btc": read_parquet(
            REPO_ROOT / "data/processed/btc_training.parquet",
            exchange="binance",
            symbol="BTC_USDT",
        ),
        "eth": read_parquet(REPO_ROOT / "data/processed/ethusdt_training.csv.parquet"),
        "bnb": _read_csv_market(REPO_ROOT / "data/processed/bnb_training.csv"),
        "doge": _read_csv_market(REPO_ROOT / "data/processed/doge_training.csv"),
    }

    all_pass = True
    print("=== 1. BTC 3-Seed Verification (vs HAR-RV, RV6, and Phase-21 15-scale OLS) ===")
    btc_market = assets["btc"]
    btc_data = prepare_data(btc_market, canonical)
    btc_tr_y = btc_data.normalizer.normalize_targets(btc_data.train.targets)
    btc_te_y = btc_data.normalizer.normalize_targets(btc_data.test.targets)
    rv6 = fit_rv_ols(
        btc_market.close, horizons_bars=RV6_HORIZONS, anchors=btc_data.train.end_bar, targets=btc_tr_y
    )
    p21 = fit_rv_ols(
        btc_market.close, horizons_bars=P21_HORIZONS, anchors=btc_data.train.end_bar, targets=btc_tr_y
    )
    rv6_nll = rv6.nll(btc_market.close, btc_data.test.end_bar, btc_te_y)
    p21_nll = p21.nll(btc_market.close, btc_data.test.end_bar, btc_te_y)
    p21_corr = float(
        np.corrcoef(p21.predict(btc_market.close, btc_data.test.end_bar), btc_te_y)[0, 1]
    )

    seed_nlls, seed_corrs = [], []
    for seed in (0, 1, 2):
        t0 = time.perf_counter()
        res = train_model(
            RunConfig.from_dict({**canonical.to_dict(), "seed": seed}),
            btc_data,
            close=btc_market.close,
        )
        tm = res.test.metrics
        hm = res.har_baseline.metrics
        seed_nlls.append(tm["predictive_nll_normalized"])
        seed_corrs.append(tm["correlation"])
        ok = (
            res.best_epoch > 1
            and tm["predictive_nll_normalized"] < rv6_nll
            and tm["correlation"] > p21_corr
        )
        all_pass &= ok
        print(
            f"seed {seed}: {'PASS' if ok else 'FAIL'}  ep={res.best_epoch:2d} "
            f"corr={tm['correlation']:.4f} (HAR {hm['correlation']:.4f}, P21 {p21_corr:.4f}) "
            f"nll={tm['predictive_nll_normalized']:.4f} (RV6 {rv6_nll:.4f}, P21 {p21_nll:.4f}) "
            f"crps={tm['crps_raw_return']:.4f} sp={tm['total_uncertainty_error_spearman']:+.3f} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    mean_ok = float(np.mean(seed_nlls)) < p21_nll and float(np.mean(seed_corrs)) > p21_corr
    all_pass &= mean_ok
    print(
        f"BTC 3-seed mean: {'PASS' if mean_ok else 'FAIL'}  "
        f"corr={np.mean(seed_corrs):.4f} vs P21 {p21_corr:.4f} | "
        f"nll={np.mean(seed_nlls):.4f} vs P21 {p21_nll:.4f}"
    )

    print("\n=== 2. 4-Asset Pooled Verification (BTC, ETH, BNB, DOGE, seed 0) ===")
    bnn_val_nll, p21_val_nll = 0.0, 0.0
    bnn_test_nll, p21_test_nll = 0.0, 0.0
    bnn_corrs, p21_corrs = [], []
    for name, mkt in assets.items():
        d = btc_data if name == "btc" else prepare_data(mkt, canonical)
        tr_y = d.normalizer.normalize_targets(d.train.targets)
        va_y = d.normalizer.normalize_targets(d.validation.targets)
        te_y = d.normalizer.normalize_targets(d.test.targets)
        ols = fit_rv_ols(mkt.close, horizons_bars=P21_HORIZONS, anchors=d.train.end_bar, targets=tr_y)
        res = train_model(canonical, d, close=mkt.close)
        vn = res.validation.metrics["predictive_nll_normalized"]
        tn = res.test.metrics["predictive_nll_normalized"]
        tc = res.test.metrics["correlation"]
        ovn = ols.nll(mkt.close, d.validation.end_bar, va_y)
        otn = ols.nll(mkt.close, d.test.end_bar, te_y)
        otc = float(np.corrcoef(ols.predict(mkt.close, d.test.end_bar), te_y)[0, 1])
        bnn_val_nll += vn
        p21_val_nll += ovn
        bnn_test_nll += tn
        p21_test_nll += otn
        bnn_corrs.append(tc)
        p21_corrs.append(otc)
        print(
            f"  {name:4s}: BNN corr={tc:.4f} (P21 {otc:.4f}) | "
            f"val_nll={vn:.4f} (P21 {ovn:.4f}) | test_nll={tn:.4f} (P21 {otn:.4f})",
            flush=True,
        )

    pooled_ok = (
        bnn_val_nll < p21_val_nll
        and bnn_test_nll < p21_test_nll
        and float(np.mean(bnn_corrs)) > float(np.mean(p21_corrs))
    )
    all_pass &= pooled_ok
    print(
        f"4-asset summary: {'PASS' if pooled_ok else 'FAIL'}  "
        f"VAL sumNLL={bnn_val_nll:.4f} vs P21 {p21_val_nll:.4f} | "
        f"TEST sumNLL={bnn_test_nll:.4f} vs P21 {p21_test_nll:.4f} | "
        f"TEST meanCorr={np.mean(bnn_corrs):.4f} vs P21 {np.mean(p21_corrs):.4f}"
    )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
