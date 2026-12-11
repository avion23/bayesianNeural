#!/usr/bin/env python3
"""Phase 5: cross-asset replication test of the phase-2 HAR-residual BNN recipe.

Question
--------
Phase 2 (results/phase2/har_seed_comparison.json) showed that on BTC the
HAR-residual BNN (9 input features: 6 causal OHLCV returns + 3 trailing
log-RV HAR columns; target = log-RV minus a train-only HAR-RV OLS fit added
back at evaluation) reaches test correlation 0.632 +- 0.002 vs 0.615 for
HAR-RV OLS on the log_realized_volatility target.  Does the win replicate on
other assets already present under data/processed/?

Assets
------
- ETHUSDT: data/processed/ethusdt_training.csv.parquet (1-min bars, 2017-12..2025-09)
- BNBUSDT: data/processed/bnb_training.csv            (1-min bars, 2017-12..2025-09)
- DOGEUSDT: data/processed/doge_training.csv          (1-min bars, 2019-07..2025-09)

All three pass :class:`bayesian_neural.data.MarketSeries` validation
unchanged (strict positivity, OHLC consistency, finite values, strictly
increasing timestamps) and are long enough for the canonical config
(window 61, horizon 549 -> thousands of stride-horizon examples per split),
so no reduced-horizon secondary config is needed.

Protocol per asset (identical to the BTC run)
---------------------------------------------
``read`` -> ``MarketSeries`` -> ``prepare_data`` with default ``RunConfig``
plus ``target_mode="log_realized_volatility"`` (window 61, horizon 549,
strides = horizon, splits 70/15/15, train-only robust normalization), then:

  (i)   UnconditionalGaussian (deterministic);
  (ii)  HAR-RV OLS fit on train anchors/targets only (deterministic);
  (iii) bnn_6_features / bnn_9_features / bnn_9_features_har_residual,
        3 seeds (0, 1, 2) each, winner config from phase 2:
        kl_weight=0.1, kl_warmup_epochs=0, epochs=100, patience=40,
        min_epochs=10; best epoch selected on validation NLL only.

Reuse policy: the per-asset phase-2 wiring (``phase_c`` and its helpers) is
IMPORTED unmodified from ``scripts/phase2_har_seed.py`` so every number is
produced by the exact code path that produced the BTC result.  This script
adds only: per-asset loading (parquet or CSV), strict data-quality audits,
split/regime diagnostics, per-asset win/loss comparison against the HAR
baseline, and cross-asset sign-consistency summary.

Determinism: ``train_model`` seeds python/numpy/torch from ``config.seed``
and enables deterministic algorithms; HAR features and OLS fits are
closed-form NumPy; CSV/parquet parsing is deterministic.  The script records
SHA-256 hashes of the imported sources at start and end of the run so that
concurrent edits to ``bayesian_neural/`` or ``scripts/`` during a run are
detectable.  Re-running reproduces every number.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase5_cross_asset.py
     [--assets ethusdt,bnbusdt,dogeusdt] [--output results/phase5/cross_asset.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

# Reuse the exact phase-2 BTC wiring (import, not modification).
from phase2_har_seed import (  # noqa: E402
    GRID_TRAINING,
    SEEDS,
    base_config,
    phase_c,
)

from bayesian_neural.data import MarketSeries, prepare_data, read_parquet  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "phase5"
BTC_REFERENCE_PATH = REPO_ROOT / "results" / "phase2" / "har_seed_comparison.json"

# Phase-2 winner (results/phase2/ablation_grid.json, selected on validation
# NLL): kl_weight=0.1 with kl_warmup_epochs=0.  GRID_TRAINING supplies
# epochs=100, patience=40, min_epochs=10, num_threads=8.
WINNER_OVERRIDES: dict[str, object] = {"kl_weight": 0.1, "kl_warmup_epochs": 0}

# Source files whose exact contents determine the results; hashed for
# provenance because other agents may be editing them concurrently.
PROVENANCE_FILES = (
    "scripts/phase2_har_seed.py",
    "scripts/phase5_cross_asset.py",
    "bayesian_neural/data.py",
    "bayesian_neural/baseline.py",
    "bayesian_neural/training.py",
    "bayesian_neural/evaluation.py",
    "bayesian_neural/model.py",
    "bayesian_neural/config.py",
    "bayesian_neural/probability.py",
)

ASSETS: dict[str, dict[str, Any]] = {
    "ethusdt": {
        "label": "ETHUSDT",
        "kind": "parquet",
        "path": REPO_ROOT / "data" / "processed" / "ethusdt_training.csv.parquet",
        "exchange": None,  # identity columns absent; single stream
        "symbol": None,
    },
    "bnbusdt": {
        "label": "BNBUSDT",
        "kind": "csv",
        "path": REPO_ROOT / "data" / "processed" / "bnb_training.csv",
        "exchange": None,
        "symbol": None,
    },
    "dogeusdt": {
        "label": "DOGEUSDT",
        "kind": "csv",
        "path": REPO_ROOT / "data" / "processed" / "doge_training.csv",
        "exchange": None,
        "symbol": None,
    },
}

TIMESTAMP_CANDIDATES = ("timestamp_ns", "timestamp", "time", "open_time")
OHLCV = ("open", "high", "low", "close", "volume")


# --------------------------------------------------------------------------- #
# Loading (strict; no cleaning, no loosening of validation)
# --------------------------------------------------------------------------- #
def _read_csv_market(path: Path) -> MarketSeries:
    """Read one OHLCV CSV through polars, then strict MarketSeries validation."""
    frame = pl.read_csv(path, try_parse_dates=True)
    timestamp = next(
        (name for name in TIMESTAMP_CANDIDATES if name in frame.columns), None
    )
    if timestamp is None:
        raise ValueError(
            f"CSV {path.name} lacks a timestamp column "
            f"(looked for {TIMESTAMP_CANDIDATES})"
        )
    if frame[timestamp].dtype == pl.String:
        frame = frame.with_columns(pl.col(timestamp).str.to_datetime(time_unit="us"))
    missing = [name for name in OHLCV if name not in frame.columns]
    if missing:
        raise ValueError(f"CSV {path.name} missing OHLCV columns: {missing}")
    columns = [timestamp, *OHLCV]
    return MarketSeries.from_mapping(
        {name: frame[name].to_numpy() for name in columns}
    )


def load_market(spec: dict[str, Any]) -> tuple[MarketSeries, dict[str, Any]]:
    started = time.perf_counter()
    if spec["kind"] == "parquet":
        market = read_parquet(spec["path"], exchange=spec["exchange"], symbol=spec["symbol"])
    elif spec["kind"] == "csv":
        market = _read_csv_market(spec["path"])
    else:
        raise ValueError(f"unknown asset kind {spec['kind']!r}")
    notes = {
        "source_path": str(spec["path"].relative_to(REPO_ROOT)),
        "source_kind": spec["kind"],
        "load_seconds": time.perf_counter() - started,
    }
    return market, notes


# --------------------------------------------------------------------------- #
# Data-quality audit (diagnostics only; never alters the pipeline)
# --------------------------------------------------------------------------- #
def iso(ns: int | np.integer) -> str:
    return np.datetime64(int(ns), "ns").astype("datetime64[s]").astype(str)


def audit_data_quality(
    label: str,
    market: MarketSeries,
    prepared,
    loader_notes: dict[str, Any],
    config,
) -> dict[str, Any]:
    differences = np.diff(market.timestamp_ns)
    interval = int(np.median(differences))
    gap_mask = np.abs(differences - interval) / float(interval) > config.gap_tolerance
    split_stats: dict[str, dict[str, float]] = {}
    split_times: dict[str, dict[str, str]] = {}
    for name, split in (
        ("train", prepared.train),
        ("validation", prepared.validation),
        ("test", prepared.test),
    ):
        raw = np.asarray(split.targets, dtype=np.float64)
        normalized = np.asarray(
            prepared.normalizer.normalize_targets(split.targets), dtype=np.float64
        )
        split_stats[name] = {
            "examples": int(len(split)),
            "target_mean_raw_log_rv": float(raw.mean()),
            "target_std_raw_log_rv": float(raw.std()),
            "target_std_normalized": float(normalized.std()),
            "close_start": float(market.close[int(split.start_bar[0])]),
            "close_end": float(market.close[int(split.end_bar[-1])]),
        }
        split_times[name] = {
            "first_anchor_end": iso(split.end_time_ns[0]),
            "last_anchor_end": iso(split.end_time_ns[-1]),
        }
    train_std = split_stats["train"]["target_std_raw_log_rv"]
    test_std = split_stats["test"]["target_std_raw_log_rv"]
    return {
        "label": label,
        "marketseries_validation": (
            "passed: equal-length columns >= 3, strictly increasing unique "
            "timestamps, finite OHLCV, strictly positive OHLC, non-negative "
            "volume, high >= max(open, close), low <= min(open, close)"
        ),
        **loader_notes,
        "bars": int(market.bars),
        "span_first_bar": iso(market.timestamp_ns[0]),
        "span_last_bar": iso(market.timestamp_ns[-1]),
        "median_interval_seconds": interval / 1e9,
        "timestamp_gaps_beyond_tolerance": int(gap_mask.sum()),
        "gap_tolerance": config.gap_tolerance,
        "window_size": config.window_size,
        "horizon": config.horizon,
        "sufficient_bars_for_canonical_config": bool(
            market.bars > config.window_size + config.horizon
            and len(prepared.train) > 0
            and len(prepared.validation) > 0
            and len(prepared.test) > 0
        ),
        "split_anchor_times": split_times,
        "split_target_stats": split_stats,
        "train_only_target_scale": prepared.normalizer.target_scale,
        "regime_note": (
            f"test/train raw target std ratio = {test_std / train_std:.3f} "
            "(volatility regime shift between train and test periods)"
        ),
    }


# --------------------------------------------------------------------------- #
# Comparison vs HAR baseline + cross-asset summary
# --------------------------------------------------------------------------- #
def compare_to_har(
    summary_mean_std: dict[str, dict], rows: dict[str, dict]
) -> dict[str, Any]:
    """Win/loss deltas of the HAR-residual BNN against the deterministic arms.

    ``phase_c`` keeps the deterministic HAR-RV OLS and unconditional rows in
    ``rows`` (scalar metrics, identical for every seed), while the seeded BNN
    arms are summarized as mean/std in ``summary_mean_std``.
    """
    bnn = summary_mean_std["bnn_9_features_har_residual"]
    plain9 = summary_mean_std["bnn_9_features"]
    har = rows["har_rv_ols"]
    uncond = rows["unconditional_gaussian"]
    comparison: dict[str, Any] = {}
    for split in ("validation", "test"):
        comparison[split] = {
            "har_rv_ols_correlation": har[split]["correlation"],
            "har_rv_ols_nll": har[split]["gaussian_nll_normalized"],
            "unconditional_correlation": uncond[split]["correlation"],
            "bnn_residual_corr_minus_har_corr": (
                bnn[split]["correlation"]["mean"] - har[split]["correlation"]
            ),
            "bnn_residual_nll_minus_har_nll": (
                bnn[split]["gaussian_nll_normalized"]["mean"]
                - har[split]["gaussian_nll_normalized"]
            ),
            "bnn_residual_crps_minus_har_crps": (
                bnn[split]["gaussian_crps_raw_return"]["mean"]
                - har[split]["gaussian_crps_raw_return"]
            ),
            "bnn_beats_har_correlation": bool(
                bnn[split]["correlation"]["mean"] > har[split]["correlation"]
            ),
            "bnn_beats_har_nll": bool(
                bnn[split]["gaussian_nll_normalized"]["mean"]
                < har[split]["gaussian_nll_normalized"]
            ),
            "bnn_beats_har_crps": bool(
                bnn[split]["gaussian_crps_raw_return"]["mean"]
                < har[split]["gaussian_crps_raw_return"]
            ),
            "plain_9feat_corr_minus_har_corr": (
                plain9[split]["correlation"]["mean"] - har[split]["correlation"]
            ),
        }
    return comparison


def load_btc_reference() -> dict[str, Any] | None:
    if not BTC_REFERENCE_PATH.exists():
        return None
    raw = json.loads(BTC_REFERENCE_PATH.read_text())
    summary = raw["summary_mean_std"]
    har_test = raw["rows"]["har_rv_ols"]["test"]
    uncond_test = raw["rows"]["unconditional_gaussian"]["test"]
    residual = summary["bnn_9_features_har_residual"]["test"]
    return {
        "source": str(BTC_REFERENCE_PATH.relative_to(REPO_ROOT)),
        "target_mode": "log_realized_volatility",
        "har_test_correlation": har_test["correlation"],
        "har_test_nll": har_test["gaussian_nll_normalized"],
        "unconditional_test_correlation": uncond_test["correlation"],
        "bnn_residual_test_correlation_mean": residual["correlation"]["mean"],
        "bnn_residual_test_correlation_std": residual["correlation"]["std"],
        "bnn_residual_test_nll_mean": residual["gaussian_nll_normalized"]["mean"],
        "config_template": raw["config_template"],
    }


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance() -> dict[str, Any]:
    import torch

    hashes: dict[str, str] = {}
    for relative in PROVENANCE_FILES:
        absolute = REPO_ROOT / relative
        hashes[relative] = sha256(absolute) if absolute.exists() else "MISSING"
    commit = "unknown"
    try:
        import subprocess

        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        pass
    return {
        "git_head": commit,
        "git_note": "run is uncommitted work; hashes below pin the exact sources",
        "source_sha256": hashes,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "polars": pl.__version__,
            "torch": torch.__version__,
            "KMP_DUPLICATE_LIB_OK": os.environ.get("KMP_DUPLICATE_LIB_OK", ""),
        },
        "seeds": list(SEEDS),
        "winner_overrides": dict(WINNER_OVERRIDES),
        "grid_training": dict(GRID_TRAINING),
        "batch_size": 256,
    }


# --------------------------------------------------------------------------- #
# Per-asset driver
# --------------------------------------------------------------------------- #
def run_asset(
    key: str,
    spec: dict[str, Any],
    market: MarketSeries,
    prepared,
    loader_notes: dict[str, Any],
) -> dict[str, Any]:
    label = spec["label"]
    print(f"=== {label} ===", flush=True)
    config = base_config()
    print(
        f"  splits: train={len(prepared.train)} validation={len(prepared.validation)} "
        f"test={len(prepared.test)} bars={market.bars}",
        flush=True,
    )
    quality = audit_data_quality(label, market, prepared, loader_notes, config)

    started = time.perf_counter()
    # phase_c runs the three BNN variants (3 seeds each) plus the
    # deterministic HAR-RV OLS and unconditional-Gaussian rows with the
    # identical code path used for BTC.
    comparison_result = phase_c(market, prepared, dict(WINNER_OVERRIDES))
    print(f"  phase_c done in {time.perf_counter() - started:.1f}s", flush=True)

    return {
        "asset": label,
        "config": config.to_dict(),
        "data_quality": quality,
        "har_coefficients_normalized_targets": comparison_result["har_coefficients"],
        "har_train_residual_variance_normalized": comparison_result[
            "har_train_residual_variance_normalized"
        ],
        "original_target_scale": quality["train_only_target_scale"],
        "residual_target_scale": comparison_result["residual_target_scale"],
        "summary_mean_std": comparison_result["summary_mean_std"],
        "rows_per_seed": comparison_result["rows"],
        "comparison_vs_har": compare_to_har(
            comparison_result["summary_mean_std"], comparison_result["rows"]
        ),
    }


def cross_asset_summary(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Sign consistency of the BNN-vs-HAR win across assets."""
    per_asset = {
        key: payload["comparison_vs_har"]["test"]["bnn_beats_har_correlation"]
        for key, payload in results.items()
    }
    signs = sorted(set(per_asset.values()))
    corr_deltas = {
        key: payload["comparison_vs_har"]["test"]["bnn_residual_corr_minus_har_corr"]
        for key, payload in results.items()
    }
    nll_deltas = {
        key: payload["comparison_vs_har"]["test"]["bnn_residual_nll_minus_har_nll"]
        for key, payload in results.items()
    }
    return {
        "test_bnn_beats_har_correlation_per_asset": per_asset,
        "test_corr_delta_bnn_minus_har_per_asset": corr_deltas,
        "test_nll_delta_bnn_minus_har_per_asset": nll_deltas,
        "sign_consistent_correlation": len(signs) == 1 and len(results) > 1,
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        default="ethusdt,bnbusdt,dogeusdt",
        help="comma-separated asset keys (default: all three)",
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "cross_asset.json"),
        help="output JSON path",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_start = provenance()

    results: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, str]] = {}
    for key in [item.strip() for item in args.assets.split(",") if item.strip()]:
        spec = ASSETS[key]
        stage = "load/MarketSeries-validate"
        try:
            market, loader_notes = load_market(spec)
            stage = "prepare_data/splits"
            config = base_config()
            prepared = prepare_data(market, config)
            stage = "train/evaluate"
            results[key] = run_asset(key, spec, market, prepared, loader_notes)
        except Exception as error:  # noqa: BLE001 - skipped assets must record why
            failures[key] = {
                "asset": spec["label"],
                "stage": stage,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
            print(
                f"  SKIPPED {spec['label']} at {stage}: {type(error).__name__}: {error}",
                flush=True,
            )

    document: dict[str, Any] = {
        "experiment": "phase5_cross_asset_har_residual_replication",
        "question": (
            "Does the phase-2 BTC HAR-residual BNN win (test corr 0.632 vs HAR "
            "OLS 0.615 on log_realized_volatility) replicate on other assets in "
            "data/processed/?"
        ),
        "protocol": (
            "per asset: MarketSeries validation -> prepare_data(default RunConfig, "
            "target_mode=log_realized_volatility) -> UnconditionalGaussian, HAR-RV "
            "OLS (train-only fit), and 3-seed BNN arms via phase_c imported "
            "unmodified from scripts/phase2_har_seed.py; winner config "
            "kl_weight=0.1, kl_warmup_epochs=0, epochs=100, patience=40, "
            "min_epochs=10; best epoch by validation NLL only"
        ),
        "btc_reference": load_btc_reference(),
        "provenance_at_start": provenance_start,
        "assets": results,
        "failed_assets": failures,
        "cross_asset_summary": cross_asset_summary(results),
    }

    # Verify the source files did not change mid-run (concurrent editors).
    provenance_end = provenance()
    stable = provenance_start["source_sha256"] == provenance_end["source_sha256"]
    document["provenance_stable_during_run"] = bool(stable)
    if not stable:
        document["provenance_at_end"] = provenance_end

    output_path.write_text(json.dumps(document, indent=1))
    print(f"wrote {output_path}", flush=True)

    # Console summary.
    for key, payload in results.items():
        summary = payload["summary_mean_std"]
        rows = payload["rows_per_seed"]
        label = payload["asset"]

        def fmt(arm: str, split: str, metric: str) -> str:
            entry = (
                summary[arm][split][metric]
                if arm in summary
                else rows[arm][split][metric]  # deterministic arm: scalar
            )
            if isinstance(entry, dict):
                return f"{entry['mean']:.4f}+-{entry['std']:.4f}"
            return f"{entry:.4f}"

        for split in ("validation", "test"):
            print(
                f"{label} {split}: UNCOND corr={fmt('unconditional_gaussian', split, 'correlation')} "
                f"HAR corr={fmt('har_rv_ols', split, 'correlation')} "
                f"BNN9res corr={fmt('bnn_9_features_har_residual', split, 'correlation')} | "
                f"HAR nll={fmt('har_rv_ols', split, 'gaussian_nll_normalized')} "
                f"BNN9res nll={fmt('bnn_9_features_har_residual', split, 'gaussian_nll_normalized')}",
                flush=True,
            )
    for key, failure in failures.items():
        print(f"FAILED {key}: {failure['error_type']}: {failure['error_message']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
