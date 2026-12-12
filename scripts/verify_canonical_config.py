#!/usr/bin/env python3
"""Verify canonical BNN config across BTC (3 seeds) and all 4 assets vs P21 OLS and matched multiscale OLS/Ridge."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from bayesian_neural.core import BackendName, RunConfig  # noqa: E402
from bayesian_neural.core.model import _INPUT_SOFT_CLIP  # noqa: E402
from bayesian_neural.engine import TrainingResult, train_model  # noqa: E402
from bayesian_neural.market import (  # noqa: E402
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    fit_rv_ols,
    prepare_data,
    read_parquet,
    static_feature_names_for_config,
    window_feature_names_for_config,
)
from bayesian_neural.market.baseline import (  # noqa: E402
    MultiscaleVolLinear,
    fit_multiscale_vol_linear,
    select_multiscale_vol_ridge,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "config.canonical_vol.json"
DEFAULT_DATA_PATH = Path(
    "/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/data/processed/btc_training.parquet"
)
RV6_HORIZONS = (5, 30, 120, 549, 2745, 12078)
P21_HORIZONS = (5, 30, 100, 120, 150, 300, 400, 500, 800, 1300, 2000, 12000, 18000, 20000, 24000)
_LOG_TWO_PI = math.log(2.0 * math.pi)


def _read_csv_market(path: Path) -> MarketSeries:
    frame = pl.read_csv(path, try_parse_dates=True)
    ts = next(c for c in ("timestamp_ns", "timestamp", "time", "open_time") if c in frame.columns)
    if frame[ts].dtype == pl.String:
        frame = frame.with_columns(pl.col(ts).str.to_datetime(time_unit="us"))
    cols = (ts, "open", "high", "low", "close", "volume")
    return MarketSeries.from_mapping({c: frame[c].to_numpy() for c in cols})


def _resolve_config_path(raw: str) -> Path:
    candidate = Path(raw)
    if candidate.exists():
        return candidate
    in_repo = REPO_ROOT / raw
    if in_repo.exists():
        return in_repo
    raise FileNotFoundError(f"Config file not found: {raw}")


def _resolve_btc_path(raw: str) -> Path:
    candidate = Path(raw)
    if candidate.exists():
        return candidate
    in_repo = REPO_ROOT / raw
    if in_repo.exists():
        return in_repo
    raise FileNotFoundError(f"BTC data file not found: {raw}")


def _regression_metrics(
    pred_norm: np.ndarray,
    sigma_norm: np.ndarray | float,
    target_norm: np.ndarray,
    target_scale: float,
) -> dict[str, float]:
    pred = np.asarray(pred_norm, dtype=np.float64).reshape(-1)
    target = np.asarray(target_norm, dtype=np.float64).reshape(-1)
    err = target - pred
    mse_norm = float(np.mean(err * err))
    rmse_norm = math.sqrt(mse_norm)
    rmse_raw = rmse_norm * float(target_scale)
    var_target = float(np.var(target))
    r2 = 1.0 - (mse_norm / var_target) if var_target > 0.0 else 0.0
    pearson_r = (
        float(np.nan_to_num(np.corrcoef(pred, target)[0, 1]))
        if np.std(pred) > 1e-12 and np.std(target) > 1e-12
        else 0.0
    )
    spearman_rho = (
        float(np.nan_to_num(spearmanr(pred, target)[0]))
        if np.std(pred) > 1e-12 and np.std(target) > 1e-12
        else 0.0
    )
    var_arr = np.maximum(
        np.asarray(sigma_norm, dtype=np.float64) ** 2,
        np.finfo(np.float64).tiny,
    )
    nll = float(0.5 * np.mean(_LOG_TWO_PI + np.log(var_arr) + (err * err) / var_arr))
    return {
        "rmse": rmse_raw,
        "rmse_norm": rmse_norm,
        "nll": nll,
        "r": pearson_r,
        "rho": spearman_rho,
        "r2": r2,
    }


def _matched_feature_matrix(split: ExampleSplit, normalizer: Normalizer) -> np.ndarray:
    """Build matched control features: static_inputs + Johnson-asinh window summaries."""
    norm_win = normalizer.normalize_inputs(split.inputs).astype(np.float64, copy=False)
    win_skip = _INPUT_SOFT_CLIP * np.arcsinh(norm_win / _INPUT_SOFT_CLIP)
    win_mean = np.mean(win_skip, axis=1)
    win_log_rms = 0.5 * np.log(np.mean(win_skip * win_skip, axis=1) + 1e-4)
    win_latest = win_skip[:, -1, :]
    parts = [win_mean, win_log_rms, win_latest]
    if split.static_inputs is not None and split.static_inputs.shape[1] > 0:
        norm_static = normalizer.normalize_static(split.static_inputs).astype(
            np.float64, copy=False
        )
        parts.insert(0, norm_static)
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float64)


def _fit_matched_controls(
    data: PreparedData,
    config: RunConfig,
) -> tuple[MultiscaleVolLinear, MultiscaleVolLinear, np.ndarray, np.ndarray]:
    if data.train.static_inputs is None or data.train.static_inputs.shape[1] == 0:
        raise ValueError("matched controls require non-empty multiscale static_inputs")

    tr_x = _matched_feature_matrix(data.train, data.normalizer)
    va_x = _matched_feature_matrix(data.validation, data.normalizer)
    te_x = _matched_feature_matrix(data.test, data.normalizer)
    tr_y = data.normalizer.normalize_targets(data.train.targets)
    va_y = data.normalizer.normalize_targets(data.validation.targets)
    win_cols = window_feature_names_for_config(config)
    names = [
        *static_feature_names_for_config(config),
        *(f"win_mean_{col}" for col in win_cols),
        *(f"win_log_rms_{col}" for col in win_cols),
        *(f"win_latest_{col}" for col in win_cols),
    ]

    matched_ols = fit_multiscale_vol_linear(
        tr_x,
        tr_y,
        feature_names=names,
        interval_ns=data.expected_interval_ns,
    )
    matched_ridge = select_multiscale_vol_ridge(
        tr_x,
        tr_y,
        va_x,
        va_y,
        feature_names=names,
        interval_ns=data.expected_interval_ns,
    )
    return matched_ols, matched_ridge, va_x, te_x


def _format_metrics_row(label: str, m: dict[str, float]) -> str:
    return (
        f"  {label:<18s} "
        f"rmse={m['rmse']:.4f}  nll={m['nll']:.4f}  "
        f"r={m['r']:.4f}  rho={m['rho']:.4f}  R2={m['r2']:+.4f}"
    )


def _evaluate_asset(
    name: str,
    mkt: MarketSeries,
    canonical: RunConfig,
    *,
    data: PreparedData | None = None,
    seed_results: dict[int, TrainingResult] | None = None,
    seeds: tuple[int, ...] = (0,),
    backend: BackendName = "auto",
) -> dict[str, Any]:
    d = data if data is not None else prepare_data(mkt, canonical)
    scale = d.normalizer.target_scale
    tr_y = d.normalizer.normalize_targets(d.train.targets)
    va_y = d.normalizer.normalize_targets(d.validation.targets)
    te_y = d.normalizer.normalize_targets(d.test.targets)

    rv6 = fit_rv_ols(mkt.close, horizons_bars=RV6_HORIZONS, anchors=d.train.end_bar, targets=tr_y)
    p21 = fit_rv_ols(mkt.close, horizons_bars=P21_HORIZONS, anchors=d.train.end_bar, targets=tr_y)
    matched_ols, matched_ridge, va_x, te_x = _fit_matched_controls(d, canonical)

    rv6_test = _regression_metrics(
        rv6.predict(mkt.close, d.test.end_bar),
        math.sqrt(rv6.residual_variance),
        te_y,
        scale,
    )
    p21_val = _regression_metrics(
        p21.predict(mkt.close, d.validation.end_bar),
        math.sqrt(p21.residual_variance),
        va_y,
        scale,
    )
    p21_test = _regression_metrics(
        p21.predict(mkt.close, d.test.end_bar),
        math.sqrt(p21.residual_variance),
        te_y,
        scale,
    )
    ols_val = _regression_metrics(matched_ols.predict(va_x), matched_ols.residual_std, va_y, scale)
    ols_test = _regression_metrics(matched_ols.predict(te_x), matched_ols.residual_std, te_y, scale)
    ridge_val = _regression_metrics(
        matched_ridge.predict(va_x), matched_ridge.residual_std, va_y, scale
    )
    ridge_test = _regression_metrics(
        matched_ridge.predict(te_x), matched_ridge.residual_std, te_y, scale
    )

    runs: dict[int, TrainingResult] = {}
    bnn_seeds: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        if seed_results is not None and seed in seed_results:
            res = seed_results[seed]
            elapsed = res.duration_seconds
            reused = True
        else:
            t0 = time.perf_counter()
            res = train_model(
                RunConfig.from_dict({**canonical.to_dict(), "seed": seed}),
                d,
                close=mkt.close,
                backend=backend,
            )
            elapsed = time.perf_counter() - t0
            reused = False
        runs[seed] = res
        val_m = _regression_metrics(
            res.validation.predictions.location,
            np.sqrt(res.validation.predictions.total_variance),
            res.validation.predictions.target,
            scale,
        )
        test_m = _regression_metrics(
            res.test.predictions.location,
            np.sqrt(res.test.predictions.total_variance),
            res.test.predictions.target,
            scale,
        )
        bnn_seeds[seed] = {
            "best_epoch": int(res.best_epoch),
            "duration_seconds": float(elapsed),
            "reused": reused,
            "val": val_m,
            "test": test_m,
            "sp": float(res.test.metrics["total_uncertainty_error_spearman"]),
            "crps": float(res.test.metrics["crps_raw_return"]),
            "har_r": float(res.har_baseline.metrics["correlation"])
            if res.har_baseline is not None
            else None,
        }

    return {
        "asset": name,
        "data": d,
        "runs": runs,
        "n_train": len(d.train),
        "n_val": len(d.validation),
        "n_test": len(d.test),
        "static_features": int(
            0 if d.train.static_inputs is None else d.train.static_inputs.shape[1]
        ),
        "matched_features": int(va_x.shape[1]),
        "ridge_alpha": float(matched_ridge.ridge_alpha),
        "rv6_test": rv6_test,
        "p21_val": p21_val,
        "p21_test": p21_test,
        "matched_ols_val": ols_val,
        "matched_ols_test": ols_test,
        "matched_ridge_val": ridge_val,
        "matched_ridge_test": ridge_test,
        "bnn_seeds": bnn_seeds,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify canonical BNN config vs P21 OLS and matched multiscale OLS/Ridge."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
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
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "mlx", "torch"),
        help="Training backend (default: auto).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    config_path = _resolve_config_path(args.config)
    btc_path = _resolve_btc_path(args.data)
    data_dir = btc_path.resolve().parent
    canonical = RunConfig.from_dict(json.loads(config_path.read_text()))

    assets: dict[str, MarketSeries] = {
        "btc": read_parquet(btc_path, exchange="binance", symbol="BTC_USDT"),
    }
    optional_assets = (
        ("eth", data_dir / "ethusdt_training.csv.parquet", "parquet"),
        ("bnb", data_dir / "bnb_training.csv", "csv"),
        ("doge", data_dir / "doge_training.csv", "csv"),
    )
    for name, path, fmt in optional_assets:
        if path.exists():
            assets[name] = read_parquet(path) if fmt == "parquet" else _read_csv_market(path)

    all_pass = True
    print(
        f"Config: {config_path.name} (horizon={canonical.horizon}, "
        f"static={canonical.resolved_static_features}: "
        f"{len(canonical.rv_horizons)} RV + {len(canonical.gk_horizons)} GK + "
        f"{len(canonical.semivariance_horizons)} SV)"
    )
    print(
        "=== 1. BTC 3-Seed Verification (vs HAR-RV, RV6, P21 OLS, Matched OLS & Matched Ridge) ==="
    )

    btc_eval = _evaluate_asset(
        "btc",
        assets["btc"],
        canonical,
        seeds=(0, 1, 2),
        backend=args.backend,
    )
    print(
        f"Splits: train={btc_eval['n_train']} val={btc_eval['n_val']} test={btc_eval['n_test']} "
        f"| matched_features={btc_eval['matched_features']} | ridge_alpha={btc_eval['ridge_alpha']:g}"
    )
    print(_format_metrics_row("P21 close-OLS", btc_eval["p21_test"]))
    print(_format_metrics_row("Matched OLS", btc_eval["matched_ols_test"]))
    print(
        _format_metrics_row(
            f"Matched Ridge({btc_eval['ridge_alpha']:g})",
            btc_eval["matched_ridge_test"],
        )
    )

    seed_nlls, seed_corrs, seed_rmses, seed_rhos, seed_r2s = [], [], [], [], []
    rv6_nll = btc_eval["rv6_test"]["nll"]
    p21_nll = btc_eval["p21_test"]["nll"]
    p21_corr = btc_eval["p21_test"]["r"]
    for seed in (0, 1, 2):
        sr = btc_eval["bnn_seeds"][seed]
        tm = sr["test"]
        seed_nlls.append(tm["nll"])
        seed_corrs.append(tm["r"])
        seed_rmses.append(tm["rmse"])
        seed_rhos.append(tm["rho"])
        seed_r2s.append(tm["r2"])
        ok = sr["best_epoch"] > 1 and tm["nll"] < rv6_nll and tm["r"] > p21_corr
        all_pass &= ok
        print(
            f"  BNN seed {seed}: {'PASS' if ok else 'FAIL'} ep={sr['best_epoch']:2d} "
            f"rmse={tm['rmse']:.4f} nll={tm['nll']:.4f} r={tm['r']:.4f} "
            f"rho={tm['rho']:.4f} R2={tm['r2']:+.4f} sp={sr['sp']:+.3f} "
            f"({sr['duration_seconds']:.1f}s)",
            flush=True,
        )

    bnn_mean_test = {
        "rmse": float(np.mean(seed_rmses)),
        "nll": float(np.mean(seed_nlls)),
        "r": float(np.mean(seed_corrs)),
        "rho": float(np.mean(seed_rhos)),
        "r2": float(np.mean(seed_r2s)),
    }
    mean_ok = bnn_mean_test["nll"] < p21_nll and bnn_mean_test["r"] > p21_corr
    all_pass &= mean_ok
    print(_format_metrics_row("BNN 3-seed mean", bnn_mean_test))
    print(
        f"BTC legacy gate (vs P21): {'PASS' if mean_ok else 'FAIL'} | "
        f"delta_nll_vs_matched_ols={bnn_mean_test['nll'] - btc_eval['matched_ols_test']['nll']:+.4f} | "
        f"delta_nll_vs_matched_ridge={bnn_mean_test['nll'] - btc_eval['matched_ridge_test']['nll']:+.4f} | "
        f"delta_r_vs_matched_ridge={bnn_mean_test['r'] - btc_eval['matched_ridge_test']['r']:+.4f}"
    )

    print(
        f"\n=== 2. Multi-Asset Pooled Verification (seed {canonical.seed}, reusing BTC seed {canonical.seed}) ==="
    )
    pooled_assets: dict[str, dict[str, Any]] = {}
    bnn_val_nll, p21_val_nll, ols_val_nll, ridge_val_nll = 0.0, 0.0, 0.0, 0.0
    bnn_test_nll, p21_test_nll, ols_test_nll, ridge_test_nll = 0.0, 0.0, 0.0, 0.0
    bnn_corrs, p21_corrs, ols_corrs, ridge_corrs = [], [], [], []
    for name, mkt in assets.items():
        reused_from_s1 = name == "btc" and canonical.seed in btc_eval["runs"]
        if reused_from_s1:
            asset_eval = btc_eval
        else:
            asset_eval = _evaluate_asset(
                name,
                mkt,
                canonical,
                data=btc_eval["data"] if name == "btc" else None,
                seed_results=btc_eval["runs"] if name == "btc" else None,
                seeds=(canonical.seed,),
                backend=args.backend,
            )
        bnn_s = asset_eval["bnn_seeds"][canonical.seed]
        pooled_assets[name] = {
            "n_train": asset_eval["n_train"],
            "n_val": asset_eval["n_val"],
            "n_test": asset_eval["n_test"],
            "ridge_alpha": asset_eval["ridge_alpha"],
            "p21_test": asset_eval["p21_test"],
            "matched_ols_test": asset_eval["matched_ols_test"],
            "matched_ridge_test": asset_eval["matched_ridge_test"],
            "bnn_test": bnn_s["test"],
            "bnn_val": bnn_s["val"],
            "reused_from_section_1": reused_from_s1,
        }

        bnn_val_nll += bnn_s["val"]["nll"]
        p21_val_nll += asset_eval["p21_val"]["nll"]
        ols_val_nll += asset_eval["matched_ols_val"]["nll"]
        ridge_val_nll += asset_eval["matched_ridge_val"]["nll"]

        bnn_test_nll += bnn_s["test"]["nll"]
        p21_test_nll += asset_eval["p21_test"]["nll"]
        ols_test_nll += asset_eval["matched_ols_test"]["nll"]
        ridge_test_nll += asset_eval["matched_ridge_test"]["nll"]

        bnn_corrs.append(bnn_s["test"]["r"])
        p21_corrs.append(asset_eval["p21_test"]["r"])
        ols_corrs.append(asset_eval["matched_ols_test"]["r"])
        ridge_corrs.append(asset_eval["matched_ridge_test"]["r"])

        reused_tag = " [reused]" if reused_from_s1 else ""
        print(f"  [{name}]{reused_tag} (ridge_alpha={asset_eval['ridge_alpha']:g})")
        print(_format_metrics_row("  P21 close-OLS", asset_eval["p21_test"]))
        print(_format_metrics_row("  Matched OLS", asset_eval["matched_ols_test"]))
        print(_format_metrics_row("  Matched Ridge", asset_eval["matched_ridge_test"]))
        print(_format_metrics_row("  BNN", bnn_s["test"]), flush=True)

    pooled_ok = (
        bnn_val_nll < p21_val_nll
        and bnn_test_nll < p21_test_nll
        and float(np.mean(bnn_corrs)) > float(np.mean(p21_corrs))
    )
    all_pass &= pooled_ok
    print(
        f"Pooled summary ({len(assets)} assets): {'PASS' if pooled_ok else 'FAIL'}\n"
        f"  VAL  sumNLL: BNN={bnn_val_nll:.4f} | P21={p21_val_nll:.4f} | "
        f"MatchedOLS={ols_val_nll:.4f} | MatchedRidge={ridge_val_nll:.4f}\n"
        f"  TEST sumNLL: BNN={bnn_test_nll:.4f} | P21={p21_test_nll:.4f} | "
        f"MatchedOLS={ols_test_nll:.4f} | MatchedRidge={ridge_test_nll:.4f}\n"
        f"  TEST mean r: BNN={np.mean(bnn_corrs):.4f} | P21={np.mean(p21_corrs):.4f} | "
        f"MatchedOLS={np.mean(ols_corrs):.4f} | MatchedRidge={np.mean(ridge_corrs):.4f}"
    )

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config_path": str(config_path),
            "horizon": canonical.horizon,
            "static_features": btc_eval["static_features"],
            "matched_features": btc_eval["matched_features"],
            "btc_3seed": {
                "n_train": btc_eval["n_train"],
                "n_val": btc_eval["n_val"],
                "n_test": btc_eval["n_test"],
                "ridge_alpha": btc_eval["ridge_alpha"],
                "rv6_test": btc_eval["rv6_test"],
                "p21_test": btc_eval["p21_test"],
                "matched_ols_test": btc_eval["matched_ols_test"],
                "matched_ridge_test": btc_eval["matched_ridge_test"],
                "bnn_seeds": {
                    str(k): {kk: vv for kk, vv in v.items() if kk != "reused"}
                    for k, v in btc_eval["bnn_seeds"].items()
                },
                "bnn_mean_test": bnn_mean_test,
                "legacy_gate_pass": mean_ok,
            },
            "pooled_assets": pooled_assets,
            "pooled_summary": {
                "val_sum_nll": {
                    "bnn": bnn_val_nll,
                    "p21": p21_val_nll,
                    "matched_ols": ols_val_nll,
                    "matched_ridge": ridge_val_nll,
                },
                "test_sum_nll": {
                    "bnn": bnn_test_nll,
                    "p21": p21_test_nll,
                    "matched_ols": ols_test_nll,
                    "matched_ridge": ridge_test_nll,
                },
                "test_mean_r": {
                    "bnn": float(np.mean(bnn_corrs)),
                    "p21": float(np.mean(p21_corrs)),
                    "matched_ols": float(np.mean(ols_corrs)),
                    "matched_ridge": float(np.mean(ridge_corrs)),
                },
                "legacy_gate_pass": pooled_ok,
            },
            "all_pass": all_pass,
        }
        out_path.write_text(json.dumps(payload, indent=2))

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
