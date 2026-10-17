#!/usr/bin/env python3
"""Phase 12: fix best-epoch selection with a validation-tail NLL metric.

Question
--------
``train_model`` selects the best epoch by FULL-validation Gaussian NLL.  The
validation slice is a different volatility regime than test (phase 9: the
residual recipe's best epochs collapse to the near-init [1,1,2]-class
signature with a prior-like posterior; phase 11: validation-tail statistics
-- the last 25-50% of validation -- are what fix the same-cause
recalibration failures, e.g. BTC raw +0.0161 -> -0.0081 test NLL).  Phase 12
applies that fix to selection itself and measures whether it wakes the
residual recipe's variance head.

Package change (additive, default bit-identical)
------------------------------------------------
``RunConfig.selection_val_tail_fraction`` (default 1.0).  When below 1.0 the
per-epoch selection metric in ``train_model`` is ``predictive_nll`` over only
the LAST ``ceil(f * N_val)`` validation examples (chronological tail;
validation is chronologically ordered).  For f = 1.0 the sliced tensors are
the full arrays, so every selection decision is bitwise identical to the
historical path (guarded by ``tests/test_selection_tail.py``).  Reported
final validation metrics always cover the full split.

Protocol
--------
Exact phase-8 wiring.  Arms (4 assets BTC/ETH/BNB/DOGE x 3 seeds 0/1/2):

  residual_rv6  the canonical flagship recipe -- phase-8
                ``residualrv6_f10_clipfix``: residual-vs-RV6 targets (OLS on
                intercept + trailing log-RV at 61/183/549/1647/2745/12078
                bars, train-only fit), f10 inputs (6 base + log-RV at
                61/549/2745/12078), clipfix regime (gradient_clip=150,
                lr=1e-2), kl_weight=0.1, kl_warmup=0, epochs=100,
                patience=40, min_epochs=10, num_threads=1.  BTC 3-seed
                reference corr 0.6784+-0.0105 / NLL 0.9999
                (results/phase8/final_comparison.json) -- bitwise-reproduced
                first to prove the harness.
  raw_f10       raw f10, winner regime (gradient_clip=1.0, lr=3e-3) --
                secondary arm; 3-seed reference in
                results/phase10/raw_arm_check.json (``raw_f10_skip_off``:
                corr 0.3099+-0.0173 / NLL 1.2683, best epochs [5,6,7]).

Selection variants: f=1.0 (reference), PRE-REGISTERED candidate f=0.5, and
robustness f=0.25 -- the latter is run and its test split reported ONLY if
f=0.5 is sane on validation (mapped validation NLL within 2 seed-sigma of
the f=1.0 run on every asset).  Selection-side sanity lives on validation
only; the test split is read once per pre-registered arm (the one
``train_model`` pass inside each run).

PRE-REGISTERED DECISION RULE (verbatim from the work order)
    adopt f=0.5 as recommended iff
    (a) BTC residual-RV6 corr >= 0.658 (2 seed-sigma guard) and no asset's
        corr drops more than 2 seed-sigma vs the f=1.0 run,
    (b) residual arm beats its constant train-variance climatology on
        >= 3/4 assets (phase 9 baseline: 1/4),
    (c) residual sigma_cv >= 0.3 on >= 2 assets (phase 9: 0.08-0.14),
    (d) test NLL not worse than f=1.0 beyond noise on any asset.
    Otherwise: honest negative, record and keep f=1.0 default.
Operationalization: "2 seed-sigma" = 2 x std(ddof=1) over the 3 seeds of the
f=1.0 run of the same (arm, asset, metric); a drop/nll-worseness beyond that
band fails the guard.  corr/NLL are mapped to original targets (phase-2
convention, comparable across arms); climatology delta / sigma_cv are
test-side in the model's own target units, exactly the phase-9 definitions.

Outputs: results/phase12/{selection_study.json, verdict.json}.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase12_selection_study.py
     [--out results/phase12]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from scipy.stats import norm, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    predict_split,
    train_model,
)
import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)
import scripts.phase5_cross_asset as phase5  # noqa: E402  (read-only import)
import scripts.phase8_multiscale as phase8  # noqa: E402  (read-only import)

DEFAULT_OUT = REPO_ROOT / "results" / "phase12"

SEEDS = (0, 1, 2)
ASSET_KEYS = ("btc", "ethusdt", "bnbusdt", "dogeusdt")
REFERENCE_FRACTION = 1.0
CANDIDATE_FRACTION = 0.5
ROBUSTNESS_FRACTION = 0.25

# The two pre-registered arms.  residual_rv6 is the phase-8 flagship
# (residualrv6_f10_clipfix); raw_f10 is the phase-10 winner-regime reference.
ARMS: dict[str, dict[str, Any]] = {
    "residual_rv6": {
        "kind": "residual",
        "feature_set": "f10",
        "regime": "clipfix",
        "residual_baseline": "rv6",
    },
    "raw_f10": {
        "kind": "raw",
        "feature_set": "f10",
        "regime": "winner",
        "residual_baseline": None,
    },
}

# Published references for the harness proof (BTC, seed -> (corr, nll)).
BTC_RESIDUAL_RV6_SEED_REFERENCE = {
    0: (0.6819091399314234, 1.0019681124130022),
    1: (0.68671140089181, 0.9789093091137427),
    2: (0.6665706858766481, 1.018907282992165),
}
BTC_RESIDUAL_RV6_MEAN_REFERENCE = {
    "correlation": {"mean": 0.6784, "std": 0.0105},
    "gaussian_nll_normalized": {"mean": 0.9999},
}
BTC_RAW_F10_REFERENCE = {
    "source": "results/phase10/raw_arm_check.json raw_f10_skip_off",
    "best_epochs": {"0": 5, "1": 6, "2": 7},
    "correlation": {"mean": 0.30990447625081735, "std": 0.017340558811772423},
    "gaussian_nll_normalized": {
        "mean": 1.2682741129515578,
        "std": 0.04625720304561212,
    },
}

# Phase-9 context for the report (results/phase9/{summary,discrimination}.json,
# arm bnn_har_residual = residual_f9_winner): near-init best epochs and the
# variance-head failure signature the fix is supposed to wake.
PHASE9_RESIDUAL_CONTEXT = {
    "best_epochs": {
        "btc": [1, 2, 1],
        "ethusdt": [2, 1, 1],
        "bnbusdt": [2, 1, 1],
        "dogeusdt": [1, 1, 2],
    },
    "test_climatology_delta": {
        "btc": -0.01683005854014478,
        "ethusdt": 0.021057013305253298,
        "bnbusdt": 0.002470887370697413,
        "dogeusdt": 0.008121106127799297,
    },
    "assets_beating_climatology": 1,
    "sigma_cv_test_range": [0.08, 0.14],
}

DECISION_RULE_VERBATIM = (
    "adopt f=0.5 as recommended iff (a) BTC residual-RV6 corr >= 0.658 "
    "(2 seed-sigma guard) and no asset's corr drops more than 2 seed-sigma "
    "vs the f=1.0 run, (b) residual arm beats its constant train-variance "
    "climatology on >= 3/4 assets (phase 9 baseline: 1/4), (c) residual "
    "sigma_cv >= 0.3 on >= 2 assets (phase 9: 0.08-0.14), (d) test NLL not "
    "worse than f=1.0 beyond noise on any asset. Otherwise: honest negative, "
    "record and keep f=1.0 default."
)


# --------------------------------------------------------------------------- #
# Metric helpers (phase-9 definitions on the model's own target units)
# --------------------------------------------------------------------------- #
def _nll(location: np.ndarray, variance: np.ndarray, target: np.ndarray) -> float:
    return float(
        np.mean(
            0.5 * (np.log(2.0 * np.pi * variance) + (target - location) ** 2 / variance)
        )
    )


def _variance_block_for_split(
    model,
    data,
    predictions,
    batch_size: int = 256,
) -> dict[str, Any]:
    train_inputs, train_target = _normalized_tensors(data.train, data)
    train_predictions = predict_split(
        model, train_inputs, train_target, batch_size, torch.device("cpu")
    )
    climatology_variance = max(
        float(np.mean((train_predictions.target - train_predictions.location) ** 2)),
        float(np.finfo(np.float64).tiny),
    )
    location = np.asarray(predictions.location)
    total = np.asarray(predictions.total_variance)
    target = np.asarray(predictions.target)
    sigma = np.sqrt(total)
    error = target - location
    z = error / sigma
    nll = _nll(location, total, target)
    climatology_nll = _nll(location, np.full(len(target), climatology_variance), target)
    coverage = {}
    for level in (50, 80, 95):
        critical = float(norm.ppf(0.5 + level / 200.0))
        coverage[str(level)] = float(np.mean(np.abs(z) <= critical))
    sigma_mean = float(np.mean(sigma))
    sigma_std = float(np.std(sigma))
    constant = sigma_std <= 1e-12
    return {
        "n": int(len(target)),
        "nll_normalized": nll,
        "climatology_variance_normalized": climatology_variance,
        "climatology_nll": climatology_nll,
        "climatology_delta_model_minus_climatology": nll - climatology_nll,
        "sigma_cv": (sigma_std / sigma_mean) if sigma_mean > 0.0 else None,
        "spearman_sigma_abs_error": (
            None if constant else float(spearmanr(sigma, np.abs(error)).statistic)
        ),
        "mean_z_square": float(np.mean(z * z)),
        "z_std": float(np.std(z)),
        "coverage": coverage,
    }


def run_selection_arm(
    arm_name: str,
    fraction: float,
    seed: int,
    bank: "phase8.DataBank",
) -> dict[str, Any]:
    """Train one (arm, fraction, seed) run and collect every reported number.

    Mirrors ``phase8.run_arm`` exactly for the training/selection path (same
    config wiring, same residual dataset via ``DataBank.residual_vs``), then
    adds the phase-9 variance block on validation and test.
    """
    arm = ARMS[arm_name]
    spec = arm["feature_set"]
    overrides: dict[str, Any] = dict(phase8.REGIMES[arm["regime"]])
    overrides["input_features"] = len(phase8.FEATURE_SETS[spec]) + 6
    config = phase8.base_config(
        seed=seed, selection_val_tail_fraction=fraction, **overrides
    )
    if arm["kind"] == "raw":
        data = bank.raw(spec)
        har_predictions: dict[str, np.ndarray] | None = None
    else:
        data, har_predictions, _coefficients = bank.residual_vs(
            spec, phase8.FEATURE_SETS["f12"]
        )
    started = time.perf_counter()
    result = train_model(config, data, close=bank.market.close)
    row: dict[str, Any] = {
        "arm": arm_name,
        "kind": arm["kind"],
        "feature_set": spec,
        "regime": arm["regime"],
        "selection_val_tail_fraction": fraction,
        "tail_examples": int(
            np.ceil(fraction * len(data.validation))
            if fraction < 1.0
            else len(data.validation)
        ),
        "validation_examples": int(len(data.validation)),
        "seed": seed,
        "best_epoch": int(result.best_epoch),
        "duration_seconds": time.perf_counter() - started,
        "config": phase8.config_view(config),
        # Full-split validation NLL in the model's own units (unaffected by
        # the selection fraction; the final model simply differs).
        "full_validation_nll_own_units": float(
            result.validation.metrics["gaussian_nll_normalized"]
        ),
        # History's last selection metric (tail NLL when fraction < 1.0).
        "final_selection_metric": float(result.history[-1]["validation_nll"]),
    }
    for split_name in ("validation", "test"):
        if arm["kind"] == "residual":
            view = phase2.evaluate_residual_model(
                result, bank.prepared, data, har_predictions, split_name
            )
        else:
            view = phase2.metric_view(getattr(result, split_name))
        row[split_name] = view
        row[f"variance_{split_name}"] = _variance_block_for_split(
            result.model, data, getattr(result, split_name).predictions
        )
    return row


def flatten(row: dict[str, Any]) -> dict[str, float]:
    """The scalar fields the verdict aggregates, with dotted names."""
    return {
        "corr": float(row["test"]["correlation"]),
        "nll": float(row["test"]["gaussian_nll_normalized"]),
        "val_corr": float(row["validation"]["correlation"]),
        "val_nll": float(row["validation"]["gaussian_nll_normalized"]),
        "climatology_delta": float(
            row["variance_test"]["climatology_delta_model_minus_climatology"]
        ),
        "sigma_cv": float(row["variance_test"]["sigma_cv"]),
        "spearman_sigma_abs_error": float(
            row["variance_test"]["spearman_sigma_abs_error"]
        ),
        "mean_z_square": float(row["variance_test"]["mean_z_square"]),
        "coverage_50": float(row["variance_test"]["coverage"]["50"]),
        "coverage_80": float(row["variance_test"]["coverage"]["80"]),
        "coverage_95": float(row["variance_test"]["coverage"]["95"]),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_started = time.perf_counter()
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }
    decision_rule = {
        "verbatim": DECISION_RULE_VERBATIM,
        "operationalization": {
            "seed_sigma": "2 x std(ddof=1) over the 3 seeds of the f=1.0 run "
            "of the same (arm, asset, metric)",
            "corr_nll_units": "mapped to original normalized targets "
            "(phase-2 convention, comparable across arms)",
            "variance_units": "test-side, the model's own target units, "
            "phase-9 definitions",
            "f025_gate": "f=0.25 is run and its test split reported only if "
            "f=0.5 is sane on validation: mapped validation NLL within 2 "
            "seed-sigma of the f=1.0 run on every asset",
        },
    }

    # ---------------- stage 1: BTC harness reproduction ------------------- #
    print("reproduce: BTC residual_rv6 f=1.0 (phase-8 flagship) + raw_f10", flush=True)
    btc_market, btc_notes = phase5.load_market(
        {
            "label": "BTCUSDT",
            "kind": "parquet",
            "path": phase8.DATA_PATH,
            "exchange": phase8.EXCHANGE,
            "symbol": phase8.SYMBOL,
        }
    )
    btc_prepared = phase5.prepare_data(btc_market, phase8.base_config())
    btc_bank = phase8.DataBank(btc_market, btc_prepared)

    reproduction: dict[str, Any] = {"assets": {"btc": btc_notes}}
    reproduce_rows: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for arm_name in ("residual_rv6", "raw_f10"):
        rows = []
        for seed in SEEDS:
            row = run_selection_arm(arm_name, REFERENCE_FRACTION, seed, btc_bank)
            rows.append(row)
            print(
                f"  {arm_name} f=1.0 seed {seed}: best_epoch={row['best_epoch']} "
                f"test_corr={row['test']['correlation']:.4f} "
                f"test_nll={row['test']['gaussian_nll_normalized']:.4f} "
                f"({row['duration_seconds']:.1f}s)",
                flush=True,
            )
        reproduce_rows[(arm_name, REFERENCE_FRACTION)] = rows

    residual_matches = all(
        np.isclose(
            row["test"]["correlation"],
            BTC_RESIDUAL_RV6_SEED_REFERENCE[row["seed"]][0],
            atol=1e-9,
        )
        and np.isclose(
            row["test"]["gaussian_nll_normalized"],
            BTC_RESIDUAL_RV6_SEED_REFERENCE[row["seed"]][1],
            atol=1e-9,
        )
        for row in reproduce_rows[("residual_rv6", REFERENCE_FRACTION)]
    )
    reproduction["residual_rv6_f1_btc"] = {
        "per_seed_reference": {
            str(seed): {
                "correlation": BTC_RESIDUAL_RV6_SEED_REFERENCE[seed][0],
                "gaussian_nll_normalized": BTC_RESIDUAL_RV6_SEED_REFERENCE[seed][1],
            }
            for seed in SEEDS
        },
        "bitwise_matches_phase8_final_comparison": bool(residual_matches),
        "best_epochs": [
            int(row["best_epoch"])
            for row in reproduce_rows[("residual_rv6", REFERENCE_FRACTION)]
        ],
    }
    raw_rows = reproduce_rows[("raw_f10", REFERENCE_FRACTION)]
    raw_corr = np.array([row["test"]["correlation"] for row in raw_rows])
    raw_nll = np.array([row["test"]["gaussian_nll_normalized"] for row in raw_rows])
    reproduction["raw_f10_f1_btc"] = {
        "reference": BTC_RAW_F10_REFERENCE,
        "observed": {
            "best_epochs": [int(row["best_epoch"]) for row in raw_rows],
            "correlation": {
                "mean": float(raw_corr.mean()),
                "std": float(raw_corr.std(ddof=1)),
            },
            "gaussian_nll_normalized": {
                "mean": float(raw_nll.mean()),
                "std": float(raw_nll.std(ddof=1)),
            },
        },
        "matches": bool(
            all(
                row["best_epoch"] == BTC_RAW_F10_REFERENCE["best_epochs"][str(seed)]
                for row, seed in zip(raw_rows, SEEDS)
            )
            and np.isclose(
                raw_corr.mean(),
                BTC_RAW_F10_REFERENCE["correlation"]["mean"],
                atol=1e-9,
            )
            and np.isclose(
                raw_nll.mean(),
                BTC_RAW_F10_REFERENCE["gaussian_nll_normalized"]["mean"],
                atol=1e-9,
            )
        ),
    }
    if not residual_matches or not reproduction["raw_f10_f1_btc"]["matches"]:
        raise SystemExit(
            "harness reproduction FAILED: refusing to run the study on a "
            "broken harness (see reproduction block above)"
        )
    print("  reproduction OK (bitwise vs phase-8 / phase-10)", flush=True)

    # ---------------- stage 2: main study --------------------------------- #
    asset_notes: dict[str, Any] = {}
    banks: dict[str, Any] = {}
    all_rows: dict[tuple[str, str, float], list[dict[str, Any]]] = {}
    all_rows[("btc", "residual_rv6", REFERENCE_FRACTION)] = reproduce_rows[
        ("residual_rv6", REFERENCE_FRACTION)
    ]
    all_rows[("btc", "raw_f10", REFERENCE_FRACTION)] = reproduce_rows[
        ("raw_f10", REFERENCE_FRACTION)
    ]

    def study_asset(asset_key: str) -> None:
        if asset_key == "btc":
            notes = btc_notes
            bank = btc_bank
        else:
            market, notes = phase5.load_market(phase5.ASSETS[asset_key])
            bank = phase8.DataBank(
                market, phase5.prepare_data(market, phase8.base_config())
            )
        banks[asset_key] = bank
        asset_notes[asset_key] = {
            "notes": notes,
            "split_sizes": {
                "train": len(bank.prepared.train),
                "validation": len(bank.prepared.validation),
                "test": len(bank.prepared.test),
            },
        }
        print(
            f"study {asset_key}: splits "
            f"{len(bank.prepared.train)}/{len(bank.prepared.validation)}/"
            f"{len(bank.prepared.test)}",
            flush=True,
        )
        for arm_name in ARMS:
            for fraction in (REFERENCE_FRACTION, CANDIDATE_FRACTION):
                key = (asset_key, arm_name, fraction)
                if key in all_rows:
                    continue
                rows = []
                for seed in SEEDS:
                    row = run_selection_arm(arm_name, fraction, seed, bank)
                    rows.append(row)
                    flat = flatten(row)
                    print(
                        f"  {arm_name} f={fraction} seed {seed}: "
                        f"best_epoch={row['best_epoch']} "
                        f"corr={flat['corr']:.4f} nll={flat['nll']:.4f} "
                        f"sigma_cv={flat['sigma_cv']:.4f} "
                        f"clim_d={flat['climatology_delta']:+.4f} "
                        f"({row['duration_seconds']:.1f}s)",
                        flush=True,
                    )
                all_rows[key] = rows

    for asset_key in ASSET_KEYS:
        study_asset(asset_key)

    # ---------------- stage 3: f=0.25 gate (validation-side) -------------- #

    def val_nll_values(asset: str, fraction: float) -> np.ndarray:
        return np.array(
            [
                flatten(row)["val_nll"]
                for row in all_rows[(asset, "residual_rv6", fraction)]
            ]
        )

    f05_validation_sane = {}
    for asset in ASSET_KEYS:
        reference = val_nll_values(asset, REFERENCE_FRACTION)
        candidate = val_nll_values(asset, CANDIDATE_FRACTION)
        band = max(2.0 * float(reference.std(ddof=1)), 1e-12)
        f05_validation_sane[asset] = bool(
            float(candidate.mean()) <= float(reference.mean()) + band
        )
    f05_validation_sane_all = bool(all(f05_validation_sane.values()))
    print(
        f"f=0.5 validation sanity (mapped val NLL within 2 seed-sigma of f=1.0): "
        f"{f05_validation_sane} -> {'RUN' if f05_validation_sane_all else 'SKIP'} f=0.25",
        flush=True,
    )
    f025_rows: dict[str, list[dict[str, Any]]] = {}
    if f05_validation_sane_all:
        for asset_key in ASSET_KEYS:
            rows = []
            for seed in SEEDS:
                row = run_selection_arm(
                    "residual_rv6", ROBUSTNESS_FRACTION, seed, banks[asset_key]
                )
                rows.append(row)
                flat = flatten(row)
                print(
                    f"  residual_rv6 f={ROBUSTNESS_FRACTION} {asset_key} seed {seed}: "
                    f"best_epoch={row['best_epoch']} corr={flat['corr']:.4f} "
                    f"nll={flat['nll']:.4f} sigma_cv={flat['sigma_cv']:.4f} "
                    f"({row['duration_seconds']:.1f}s)",
                    flush=True,
                )
            f025_rows[asset_key] = rows
            # BUGFIX (phase-12 finisher): arm_fraction_summary reads all_rows,
            # so the robustness rows must be registered here too; without this
            # the verdict stage crashes with KeyError (asset, arm, 0.25) after
            # all training has already completed.
            all_rows[(asset_key, "residual_rv6", ROBUSTNESS_FRACTION)] = rows

    # ---------------- stage 4: verdict ------------------------------------ #
    def arm_fraction_summary(arm_name: str, fraction: float) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for asset in ASSET_KEYS:
            rows = all_rows[(asset, arm_name, fraction)]
            flat_rows = [flatten(row) for row in rows]
            summary: dict[str, Any] = {
                "best_epochs": [int(row["best_epoch"]) for row in rows],
            }
            for field in flat_rows[0]:
                values = np.array([row[field] for row in flat_rows])
                summary[field] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                }
            out[asset] = summary
        return out

    residual_f1 = arm_fraction_summary("residual_rv6", REFERENCE_FRACTION)
    residual_f05 = arm_fraction_summary("residual_rv6", CANDIDATE_FRACTION)
    raw_f1 = arm_fraction_summary("raw_f10", REFERENCE_FRACTION)
    raw_f05 = arm_fraction_summary("raw_f10", CANDIDATE_FRACTION)

    guards: dict[str, Any] = {}
    btc_guard = bool(residual_f05["btc"]["corr"]["mean"] >= 0.658)
    guards["a_btc_corr_at_least_0_658"] = {
        "observed": residual_f05["btc"]["corr"]["mean"],
        "threshold": 0.658,
        "pass": btc_guard,
    }
    corr_drop_table: dict[str, Any] = {}
    no_drop_pass = True
    for asset in ASSET_KEYS:
        reference = residual_f1[asset]["corr"]
        candidate = residual_f05[asset]["corr"]
        drop = reference["mean"] - candidate["mean"]
        band = max(2.0 * reference["std"], 1e-12)
        ok = bool(drop <= band)
        no_drop_pass = no_drop_pass and ok
        corr_drop_table[asset] = {
            "f1_mean": reference["mean"],
            "f1_std": reference["std"],
            "f05_mean": candidate["mean"],
            "drop": drop,
            "two_sigma_band": band,
            "pass": ok,
        }
    guards["a_no_asset_corr_drops_2_seed_sigma"] = {
        "per_asset": corr_drop_table,
        "pass": bool(no_drop_pass),
    }
    climatology_table: dict[str, Any] = {}
    climatology_beats = 0
    for asset in ASSET_KEYS:
        delta = residual_f05[asset]["climatology_delta"]["mean"]
        beat = bool(delta < 0.0)
        climatology_beats += int(beat)
        climatology_table[asset] = {
            "f05_climatology_delta_mean": delta,
            "f05_climatology_delta_std": residual_f05[asset]["climatology_delta"][
                "std"
            ],
            "f1_climatology_delta_mean": residual_f1[asset]["climatology_delta"][
                "mean"
            ],
            "beats_climatology": beat,
        }
    guards["b_climatology_beats_on_3_of_4"] = {
        "per_asset": climatology_table,
        "beats": climatology_beats,
        "required": 3,
        "phase9_baseline": 1,
        "pass": bool(climatology_beats >= 3),
    }
    sigma_cv_table: dict[str, Any] = {}
    sigma_cv_awake = 0
    for asset in ASSET_KEYS:
        value = residual_f05[asset]["sigma_cv"]["mean"]
        awake = bool(value >= 0.3)
        sigma_cv_awake += int(awake)
        sigma_cv_table[asset] = {
            "f05_sigma_cv_mean": value,
            "f05_sigma_cv_std": residual_f05[asset]["sigma_cv"]["std"],
            "f1_sigma_cv_mean": residual_f1[asset]["sigma_cv"]["mean"],
            "at_least_0_3": awake,
        }
    guards["c_sigma_cv_0_3_on_2_of_4"] = {
        "per_asset": sigma_cv_table,
        "awake": sigma_cv_awake,
        "required": 2,
        "phase9_range": [0.08, 0.14],
        "pass": bool(sigma_cv_awake >= 2),
    }
    nll_table: dict[str, Any] = {}
    nll_pass = True
    for asset in ASSET_KEYS:
        reference = residual_f1[asset]["nll"]
        candidate = residual_f05[asset]["nll"]
        band = max(2.0 * reference["std"], 1e-12)
        excess = candidate["mean"] - reference["mean"]
        ok = bool(excess <= band)
        nll_pass = nll_pass and ok
        nll_table[asset] = {
            "f1_mean": reference["mean"],
            "f1_std": reference["std"],
            "f05_mean": candidate["mean"],
            "excess": excess,
            "two_sigma_band": band,
            "pass": ok,
        }
    guards["d_test_nll_not_worse_beyond_noise"] = {
        "per_asset": nll_table,
        "pass": bool(nll_pass),
    }
    guard_pass = {
        "a_btc_corr": btc_guard,
        "a_no_corr_drop": bool(no_drop_pass),
        "b_climatology": bool(climatology_beats >= 3),
        "c_sigma_cv": bool(sigma_cv_awake >= 2),
        "d_nll": bool(nll_pass),
    }
    adopt = bool(all(guard_pass.values()))

    best_epoch_shift = {
        asset: {
            "f1": residual_f1[asset]["best_epochs"],
            "f05": residual_f05[asset]["best_epochs"],
            "f025": (
                [int(row["best_epoch"]) for row in f025_rows[asset]]
                if asset in f025_rows
                else None
            ),
        }
        for asset in ASSET_KEYS
    }

    verdict = {
        "experiment": "phase12_selection_study_verdict",
        "decision_rule": decision_rule,
        "adopt_f05": adopt,
        "guard_pass": guard_pass,
        "guards": guards,
        "recommendation": (
            {
                "adopt": True,
                "setting": "selection_val_tail_fraction=0.5",
                "text": "adopt f=0.5 as the recommended selection tail",
            }
            if adopt
            else {
                "adopt": False,
                "setting": "selection_val_tail_fraction=1.0 (keep the default)",
                "text": "honest negative: keep f=1.0 default",
            }
        ),
        "best_epoch_shift_residual_rv6": best_epoch_shift,
        "phase9_residual_context": PHASE9_RESIDUAL_CONTEXT,
        "f05_validation_sanity": {
            "per_asset": f05_validation_sane,
            "all_pass": f05_validation_sane_all,
            "f025_test_reported": f05_validation_sane_all,
        },
        "summaries": {
            "residual_rv6_f1": residual_f1,
            "residual_rv6_f05": residual_f05,
            "raw_f10_f1": raw_f1,
            "raw_f10_f05": raw_f05,
            "residual_rv6_f025": (
                arm_fraction_summary("residual_rv6", ROBUSTNESS_FRACTION)
                if f05_validation_sane_all and f025_rows
                else None
            ),
        },
        "wall_seconds": time.perf_counter() - overall_started,
        "environment": environment,
    }

    study = {
        "experiment": "phase12_selection_study",
        "question": (
            "does selecting the best epoch on the chronological validation "
            "tail (selection_val_tail_fraction < 1) wake the residual "
            "recipe's variance head without costing correlation or NLL?"
        ),
        "package_change": {
            "field": "RunConfig.selection_val_tail_fraction",
            "default": 1.0,
            "semantics": "per-epoch selection metric = predictive_nll over the "
            "last ceil(f * N_val) validation examples; f=1.0 is bitwise the "
            "historical full-validation selection; final reported validation "
            "metrics always cover the full split",
            "tests": "tests/test_selection_tail.py",
        },
        "arms": {
            name: {key: value for key, value in arm.items()}
            | {"wiring": WIRING_NOTES[name]}
            for name, arm in ARMS.items()
        },
        "seeds": list(SEEDS),
        "assets": list(ASSET_KEYS),
        "selection_fractions": {
            "reference": REFERENCE_FRACTION,
            "candidate": CANDIDATE_FRACTION,
            "robustness": ROBUSTNESS_FRACTION,
        },
        "reproduction": reproduction,
        "asset_notes": asset_notes,
        "runs": {
            f"{asset}/{arm_name}/f={fraction:.2f}": rows
            for (asset, arm_name, fraction), rows in sorted(
                all_rows.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])
            )
        },
        "runs_f025": {asset: rows for asset, rows in f025_rows.items()},
        "verdict_summary": {
            "adopt_f05": adopt,
            "guard_pass": guard_pass,
        },
        "wall_seconds": time.perf_counter() - overall_started,
        "environment": environment,
    }

    study_path = out_dir / "selection_study.json"
    study_path.write_text(json.dumps(phase8.sanitize(study), indent=1))
    print(f"wrote {study_path}", flush=True)
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(json.dumps(phase8.sanitize(verdict), indent=1))
    print(f"wrote {verdict_path}", flush=True)

    print(
        "\nVERDICT: "
        + ("ADOPT f=0.5" if adopt else "honest negative -- keep f=1.0 default")
        + f"  guards={guard_pass}",
        flush=True,
    )
    print(
        f"total wall time: {time.perf_counter() - overall_started:.1f}s",
        flush=True,
    )
    return 0


WIRING_NOTES = {
    "residual_rv6": (
        "phase-8 residualrv6_f10_clipfix: residual-vs-RV6 targets (train-only "
        "OLS on intercept + trailing log-RV at 61/183/549/1647/2745/12078 "
        "bars), f10 inputs, clipfix regime, kl_weight=0.1, kl_warmup=0, "
        "epochs=100, patience=40, min_epochs=10, num_threads=1"
    ),
    "raw_f10": (
        "phase-10 raw_f10_skip_off: raw f10 inputs (6 base + 4 log-RV "
        "channels), winner regime (gradient_clip=1.0, lr=3e-3), same protocol"
    ),
}

if __name__ == "__main__":
    raise SystemExit(main())
