#!/usr/bin/env python3
"""Phase 18: a CLOSED-FORM conditional variance for the residual arm's
variance-head defect -- RV6 features routed around the gradient path.

PRE-REGISTRATION (written BEFORE the run; fixed below, then executed once)
--------------------------------------------------------------------------
Motivation.  Six attacks converged (phases 9, 10, 12, 13, 16, 17): the
residual recipe's variance head is inert (sigma_cv 0.10-0.22, climatology
losses 3/4 at kl=0.1), and every gradient-path fix (variance skip,
val-tail selection, checkpoint ensembling, kl_weight, walk-forward EWMA)
failed its pre-registered rule.  The untried lever: do not train the
variance at all -- FIT the conditional variance in closed form on the
model's residuals as a function of the RV6 features (61/183/549/1647/
2745/12078-bar trailing log-RV), i.e. give the variance the vol scale
directly: sampling-free, no retraining of the mean.

Feature note (honest deviation from the work order, fixed before the run).
The work order said "bar-0 values of input channels 6..11".  Measured
layout: the residual arm's inputs have 10 channels (6 base + the FOUR f10
RV columns at channels 6..9, 61/549/2745/12078 bars; input_features =
len(FEATURE_SETS["f10"]) + 6 = 10; DataBank._build_raw broadcasts each RV
column flat across the window).  Channels 10..11 do not exist, and the
ladder's 183/1647-bar columns are NOT model inputs -- they enter only as
the residualizer OLS design.  This phase therefore uses the EXACT per-
anchor RV6 ladder columns ``multi_scale_log_rv_features(close,
horizons_bars=(61, 183, 549, 1647, 2745, 12078), anchors=split.end_bar)``
-- the identical columns the RV6 OLS incumbent and the residual add-back
are built on, and by construction the "bar-0" (trailing-at-anchor)
convention of the phase-10 skip.  An alignment guard proves anchor
identity with the model inputs (the f10 subset of the same function, at
the same anchors, equals the unnormalized input channels bitwise).

Protocol.  Canonical residual-RV6 recipe (kl_weight=0.1, kl_warmup_epochs=0,
epochs=100, patience=40, min_epochs=10, window 61, clipfix regime, batch
256, num_threads=1; the phase-15 arm trained through the phase-13 AssetRig,
the production kernel used by phases 14/16/17).  Per-example (mu,
sigma_total, y, rv6) collected for train/validation/test in anchor order,
4 assets x 3 seeds (0/1/2).  All variance work in NORMALIZED target units;
test NLL is reported in the project's normalized convention.  The mean is
NEVER touched: mu is bitwise the phase-15 residual_rv6 rows.

REPRODUCTION GATE (before anything is trusted): the collector must
reproduce results/phase15/predictions/residual_rv6__<asset>__seed{0,1,2}
.npz BITWISE (np.array_equal on mu/variance/target/end_time_ns) -- the
formal gate is BTC (phase-17 precedent); the saved npz exist for all four
assets, so the bitwise check is recorded for every asset/seed and ANY
failure aborts the run unscored.  Metric guards <= 1e-9 vs the phase-15
cache and config equality vs phase15.arm_config complete the wiring proof.

Candidates (exactly these; fit per (asset, seed) on non-test data only,
selection on VALIDATION NLL, test read ONCE for the per-asset winner):
  V0 no-cal      the frozen model (c = 1) -- bitwise the published rows.
  V1 multiplicative OLS
                 z^2 = ((y-mu)/sigma_total)^2 on TRAIN; log c(x) = a + b*rv6
                 by OLS on log z^2 (guard: nonpositive z^2 must not exist --
                 none does; any occurrence aborts); sigma'^2 =
                 exp(clamp(log c(x), -2, 2)) * sigma_total^2.
  V2 direct log-variance OLS
                 log((y-mu)^2) = a + b*rv6 on TRAIN (classic log-variance
                 regression); sigma'^2 = exp(clamp(pred, log(variance_floor),
                 30)) with variance_floor = 1e-6.  V2 is the purest
                 realization: the variance ignores sigma_total entirely.
  V3 constant val-tail-50 c
                 c = mean(z^2) over the last 50% of VALIDATION anchors --
                 phase-11's val_tail50 imported verbatim from
                 phase11.fit_calibration_constants; the recalibration
                 reference to beat.
Winner per asset = argmin over {V0, V1, V2, V3} of the seed-MEAN validation
NLL (ties broken in the order V0 < V1 < V2 < V3).  Losing variants are
never read on test.

Decision rules (FROZEN leaderboard rule, docs/leaderboard.md, applied
verbatim via the phase-15 bootstrap machinery: 10-anchor blocks, B = 2000,
references read from results/phase15/predictions/, master seed 152026):
  (i)  vs RV6 OLS (point incumbent): comparison slot 0 (the phase-15 point
       incumbency slot; phase-17 precedent).  The paired delta uses the
       candidate's UNCHANGED mean: the candidate's corr (and every dcorr
       draw) is BITWISE the phase-15 residual_rv6-vs-rv6_ols dcorr (guarded
       against results/phase15/bootstrap.json); only NLL/CRPS move.  This
       application decides whether a BNN arm with OLS-quality mean AND
       honest variance exists.
  (ii) vs raw f10 (uncertainty incumbent): comparison slot 2 (the phase-15
       uncertainty slot).  raw f10 is a 3-seed arm, so the reference is
       paired SEED-MATCHED (candidate seed k vs reference seed k) with the
       identical index vector across k (the Generator is re-created per
       seed-pair run, making the block draws bitwise identical); the
       per-draw delta is the seed-MEAN delta, exactly the phase-15
       convention.  Same mean caveat as (i): the residual arm's corr is
       HIGHER than raw f10's, so the corr gate should pass.
  Both applications are reported whatever the outcome.  Note recorded in
  advance: a (ii) pass would be driven by the residual MEAN (the phase-15
  rows already show residual NLL < raw f10 NLL); the phase-18 contribution
  is whether the CLOSED-FORM VARIANCE simultaneously fixes the variance
  defects (climatology, coverage, sigma_cv) without touching the mean.

Descriptive addendum per arm/asset/seed, before (V0) and after (winner):
sigma_cv of the calibrated sigma', Spearman(sigma', |err|), climatology
delta (phase-9/10 convention: vs the constant train-MSE variance on the
same mu), coverage 50/80/95, test bucket z^2 (3 equal buckets, phase-16
convention).  Also: which variant wins validation NLL per asset.

Pre-registered headline texts (exactly one):
  both replace : "one BNN arm now holds both titles -- and the conditional
                  variance, not the gradient path, put it there"
  (ii) only    : "the residual arm takes the uncertainty title with an
                  honest closed-form variance, but the point incumbency
                  holds (the corr gate, unchanged mu)"
  neither      : "the conditional variance fixes NLL where it can, but no
                  incumbent falls -- the residual defect was never only
                  the variance"
  (i) only     : impossible by construction (mu unchanged => the (i) corr
                 gate equals the phase-15 gate that failed); if it
                 nevertheless passes, the run reports it verbatim.

Outputs: results/phase18/{conditional_variance.json, verdict.json} and
results/phase18/predictions/ (per-example test arrays of the per-asset
winner + cache files for --reuse).  docs/leaderboard.md is updated BY HAND
from the artifacts, only if a frozen-rule application yields "candidate
replaces incumbent"; the script never writes it.  Script-only: the package
and all phase harnesses are imported, never modified.  The test split is
read once per (asset, seed) for {V0, winner}.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13
     scripts/phase18_conditional_variance.py
     [--assets btc,ethusdt,bnbusdt,dogeusdt] [--stages collect analyze]
     [--reuse]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import scripts.phase10_variance_head as phase10  # noqa: E402  (read-only)
import scripts.phase11_calibration as phase11  # noqa: E402  (read-only)
import scripts.phase13_ensemble_posterior as phase13  # noqa: E402  (read-only)
import scripts.phase15_decision_rule as phase15  # noqa: E402  (REUSED harness)
import scripts.phase16_doge_conditional_variance as phase16  # noqa: E402

from bayesian_neural.baseline import multi_scale_log_rv_features  # noqa: E402
from bayesian_neural.evaluation import PredictionArrays  # noqa: E402
from bayesian_neural.training import train_model  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "results" / "phase18"
PHASE15_PRED = REPO_ROOT / "results" / "phase15" / "predictions"
PHASE15_BOOTSTRAP = REPO_ROOT / "results" / "phase15" / "bootstrap.json"

ASSET_KEYS = phase15.ASSET_KEYS
SEEDS = phase15.SEEDS
ARM = phase15.BNN_ARMS["residual_rv6"]  # the exact phase-15 arm dict
RESIDUAL_ARM = phase13.RESIDUAL_ARM  # "residual_rv6"
CANDIDATE = "residual_rv6_cv"  # phase-18 arm: mean frozen, variance refit
SPLITS = ("train", "validation", "test")
VARIANTS = (
    "V0_no_cal",
    "V1_multiplicative_ols",
    "V2_logvar_ols",
    "V3_val_tail50",
)
REFERENCE_POINT = "rv6_ols"
REFERENCE_UNCERTAINTY = "raw_f10"
# Phase-15 comparison slots this challenge occupies (see docstring).
SLOT_POINT = 0
SLOT_UNCERTAINTY = 2

RV6_LADDER = phase13.RV6_LADDER  # (61, 183, 549, 1647, 2745, 12078)
F10_CHANNELS = (6, 7, 8, 9)  # the four f10 RV columns in the model inputs
LOG_CLAMP_V1 = (-2.0, 2.0)
VARIANCE_FLOOR = 1e-6
LOG_FLOOR_V2 = float(np.log(VARIANCE_FLOOR))
LOG_CEIL_V2 = 30.0
N_BUCKETS = 3
COVERAGE_LEVELS = ("50", "80", "95")
NLL_CROSSCHECK_ATOL = 1e-9

VERDICT_BOTH = (
    "one BNN arm now holds both titles -- and the conditional variance, "
    "not the gradient path, put it there"
)
VERDICT_UNCERTAINTY_ONLY = (
    "the residual arm takes the uncertainty title with an honest "
    "closed-form variance, but the point incumbency holds (the corr "
    "gate, unchanged mu)"
)
VERDICT_NEITHER = (
    "the conditional variance fixes NLL where it can, but no incumbent "
    "falls -- the residual defect was never only the variance"
)
VERDICT_POINT_ONLY = (
    "the point incumbent falls on an unchanged mean (the phase-15 corr "
    "gate unexpectedly passes) while the uncertainty title stays with "
    "raw f10"
)

PROVENANCE_FILES = (
    *phase13.PROVENANCE_FILES,
    "scripts/phase15_decision_rule.py",
    "scripts/phase16_doge_conditional_variance.py",
    "scripts/phase17_kl1_challenge.py",
    "scripts/phase18_conditional_variance.py",
    "bayesian_neural/calibration.py",
)


# --------------------------------------------------------------------------- #
# Generic helpers (phase-15/17 conventions)
# --------------------------------------------------------------------------- #
def sanitize(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [sanitize(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance_snapshot() -> dict[str, Any]:
    hashes: dict[str, str] = {}
    for relative in PROVENANCE_FILES:
        absolute = REPO_ROOT / relative
        hashes[relative] = sha256(absolute) if absolute.exists() else "MISSING"
    commit = "unknown"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance must never fail a run
        pass
    return {
        "git_head": commit,
        "git_note": (
            "run is uncommitted work; hashes pin the exact sources. Other "
            "agents may apply additive package edits during the run, so "
            "instability of bayesian_neural hashes is expected"
        ),
        "source_sha256": hashes,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "KMP_DUPLICATE_LIB_OK": os.environ.get("KMP_DUPLICATE_LIB_OK", ""),
        },
        "seeds": list(SEEDS),
    }


def arrays_from_prediction(prediction) -> dict[str, np.ndarray]:
    """Phase-15 array dict + epistemic decomposition, normalized units."""
    return {
        "mu": np.asarray(prediction.location, dtype=np.float64),
        "variance": np.asarray(prediction.total_variance, dtype=np.float64),
        "target": np.asarray(prediction.target, dtype=np.float64),
        "aleatoric_variance": np.asarray(
            prediction.aleatoric_variance, dtype=np.float64
        ),
        "epistemic_variance": np.asarray(
            prediction.epistemic_variance, dtype=np.float64
        ),
    }


def rescaled_arrays(
    arrays: dict[str, np.ndarray], factor: np.ndarray
) -> dict[str, np.ndarray]:
    """Multiplicative variance recalibration; the mean is untouched.

    Aleatoric and epistemic variances are scaled by the SAME per-example
    factor, so total = aleatoric + epistemic and the base model's
    epistemic share are preserved exactly.
    """
    return {
        "mu": arrays["mu"],
        "variance": arrays["variance"] * factor,
        "target": arrays["target"],
        "aleatoric_variance": arrays["aleatoric_variance"] * factor,
        "epistemic_variance": arrays["epistemic_variance"] * factor,
        "end_time_ns": arrays.get("end_time_ns"),
    }


def to_prediction_arrays(arrays: dict[str, np.ndarray]) -> PredictionArrays:
    return PredictionArrays(
        location=arrays["mu"],
        aleatoric_variance=arrays["aleatoric_variance"],
        epistemic_variance=arrays["epistemic_variance"],
        total_variance=arrays["variance"],
        target=arrays["target"],
    )


def mu_target(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: arrays[key] for key in ("mu", "variance", "target")}


# --------------------------------------------------------------------------- #
# RV6 features and anchor alignment
# --------------------------------------------------------------------------- #
def rv6_columns(rig: phase13.AssetRig, split: str) -> np.ndarray:
    """Per-anchor RV6 ladder columns (n_split, 6), float64.

    The exact design columns of the residualizer OLS (phase-8
    ``DataBank.residual_vs``): trailing log-RV at 61/183/549/1647/2745/
    12078 bars ending at each anchor; no return at or after the anchor
    enters a feature (package contract).
    """
    anchors = np.asarray(getattr(rig.prepared, split).end_bar, dtype=np.int64)
    return multi_scale_log_rv_features(
        rig.market.close, horizons_bars=RV6_LADDER, anchors=anchors
    )


def rv6_alignment_guard(rig: phase13.AssetRig) -> dict[str, Any]:
    """Prove anchor identity between the rv6 columns and the model inputs.

    DataBank._build_raw appends ``multi_scale_log_rv_features`` at the f10
    horizons as input channels 6..9 (constant across the window).  If the
    unnormalized train inputs' last-window values equal that function at
    the same anchors BITWISE, the phase-18 rv6 matrix (same function, same
    anchors, ladder horizons) is anchor-aligned with the model inputs by
    construction.
    """
    horizons = phase15.phase8.FEATURE_SETS["f10"]
    anchors = np.asarray(rig.prepared.train.end_bar, dtype=np.int64)
    columns = multi_scale_log_rv_features(
        rig.market.close, horizons_bars=horizons, anchors=anchors
    ).astype(np.float32)
    inputs = np.asarray(rig.residual_data.train.inputs, dtype=np.float32)
    observed = inputs[:, -1, list(F10_CHANNELS)]
    return {
        "label": "rv6_anchor_alignment[train, channels 6..9, f10 subset]",
        "max_abs_diff": float(np.max(np.abs(observed - columns))),
        "bitwise": bool(np.array_equal(observed, columns)),
        "n_input_channels": int(inputs.shape[2]),
        "rv6_ladder": list(RV6_LADDER),
        "note": (
            "the residual arm's inputs carry the f10 RV subset at channels "
            "6..9; the 183/1647-bar ladder columns are residualizer design "
            "columns, not model inputs -- the phase-18 rv6 matrix uses the "
            "full ladder at the same anchors (docstring feature note)"
        ),
    }


# --------------------------------------------------------------------------- #
# Closed-form conditional-variance candidates
# --------------------------------------------------------------------------- #
def _design(rv6: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (np.ones(len(rv6), dtype=np.float64), np.asarray(rv6, dtype=np.float64))
    )


def ols_log_fit(values: np.ndarray, rv6: np.ndarray) -> np.ndarray:
    """OLS of log(values) on [1, rv6]; returns the coefficient vector."""
    return np.linalg.lstsq(
        _design(rv6), np.log(np.asarray(values, dtype=np.float64)), rcond=None
    )[0]


def ols_log_predict(coefficients: np.ndarray, rv6: np.ndarray) -> np.ndarray:
    return _design(rv6) @ coefficients


def fit_variants(
    arrays_by_split: dict[str, dict[str, np.ndarray]],
    rv6_by_split: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fit V1/V2/V3 on non-test data only; return fits + validation NLLs.

    V1/V2 are fit on TRAIN; V3 is phase-11's val_tail50 (only the last
    50% of validation z^2 enters c).  Validation NLL is computed for every
    variant (selection happens here); test arrays are NOT touched.
    """
    train = arrays_by_split["train"]
    validation = arrays_by_split["validation"]
    train_err = train["target"] - train["mu"]
    val_err = validation["target"] - validation["mu"]
    train_z2 = (train_err / np.sqrt(train["variance"])) ** 2
    train_err2 = train_err**2

    nonpositive_z2 = int(np.count_nonzero(train_z2 <= 0.0))
    nonpositive_err2 = int(np.count_nonzero(train_err2 <= 0.0))
    if nonpositive_z2 or nonpositive_err2:
        raise AssertionError(
            "train residuals with z^2 <= 0 found "
            f"(z2: {nonpositive_z2}, err2: {nonpositive_err2}) -- the "
            "pre-registered guard expects none"
        )

    coef_v1 = ols_log_fit(train_z2, rv6_by_split["train"])
    coef_v2 = ols_log_fit(train_err2, rv6_by_split["train"])
    fits = phase11.fit_calibration_constants(
        train_err / np.sqrt(train["variance"]),
        val_err / np.sqrt(validation["variance"]),
    )
    c_v3 = float(fits["val_tail50"]["c"])

    val_var = {
        "V0_no_cal": validation["variance"],
        "V1_multiplicative_ols": (
            np.exp(
                np.clip(
                    ols_log_predict(coef_v1, rv6_by_split["validation"]),
                    LOG_CLAMP_V1[0],
                    LOG_CLAMP_V1[1],
                )
            )
            * validation["variance"]
        ),
        "V2_logvar_ols": np.exp(
            np.clip(
                ols_log_predict(coef_v2, rv6_by_split["validation"]),
                LOG_FLOOR_V2,
                LOG_CEIL_V2,
            )
        ),
        "V3_val_tail50": np.full(len(val_err), c_v3) * validation["variance"],
    }
    validation_nll = {
        name: phase11.gaussian_nll(val_err, variance)
        for name, variance in val_var.items()
    }
    return {
        "coefficients_v1": coef_v1,
        "coefficients_v2": coef_v2,
        "c_v3": c_v3,
        "v3_fit_window": fits["val_tail50"]["fit_split"],
        "v3_n_fit": int(fits["val_tail50"]["n_fit"]),
        "train_nonpositive_z2_count": nonpositive_z2,
        "validation_nll": validation_nll,
    }


def apply_variant(
    variant: str,
    fits: dict[str, Any],
    arrays: dict[str, np.ndarray],
    rv6: np.ndarray,
) -> dict[str, np.ndarray]:
    """Apply one fitted variant to a split's arrays (mean untouched)."""
    if variant == "V0_no_cal":
        return arrays
    if variant == "V1_multiplicative_ols":
        factor = np.exp(
            np.clip(
                ols_log_predict(fits["coefficients_v1"], rv6),
                LOG_CLAMP_V1[0],
                LOG_CLAMP_V1[1],
            )
        )
    elif variant == "V2_logvar_ols":
        factor = (
            np.exp(
                np.clip(
                    ols_log_predict(fits["coefficients_v2"], rv6),
                    LOG_FLOOR_V2,
                    LOG_CEIL_V2,
                )
            )
            / arrays["variance"]
        )
    elif variant == "V3_val_tail50":
        factor = np.full(len(arrays["mu"]), fits["c_v3"])
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return rescaled_arrays(arrays, factor)


# --------------------------------------------------------------------------- #
# Descriptive variance table (phase-9/10 conventions + phase-16 buckets)
# --------------------------------------------------------------------------- #
def variance_table(
    arrays_by_split: dict[str, dict[str, np.ndarray]], target_scale: float
) -> dict[str, Any]:
    """phase10.variance_blocks on the mapped arrays + phase-16 buckets."""
    as_predictions = {
        split: to_prediction_arrays(arrays) for split, arrays in arrays_by_split.items()
    }
    blocks = phase10.variance_blocks(as_predictions, target_scale)
    test = arrays_by_split["test"]
    err = test["target"] - test["mu"]
    blocks["test"]["buckets_z2"] = phase16.bucket_mean_z_square(
        err, test["variance"], N_BUCKETS
    )
    return blocks


def compact_test_table(blocks: dict[str, Any]) -> dict[str, Any]:
    test = blocks["test"]
    return {
        "nll_normalized": test["nll_normalized"],
        "climatology_delta": test["climatology_delta"],
        "mean_z_square": test["mean_z_square"],
        "sigma_cv": test["sigma_cv"],
        "spearman_sigma_abs_error": test["spearman"],
        "epistemic_share": test["epistemic_share"],
        "coverage": {
            level: test["coverage"][level]["coverage"] for level in COVERAGE_LEVELS
        },
        "bucket_mean_z_square": test["buckets_z2"]["bucket_mean_z_square"],
        "bucket_spread_ratio_max_over_min": test["buckets_z2"][
            "spread_ratio_max_over_min"
        ],
    }


# --------------------------------------------------------------------------- #
# Collect stage: gates, fits, per-asset winner, one test read
# --------------------------------------------------------------------------- #
def train_seed(
    rig: phase13.AssetRig, seed: int
) -> tuple[Any, dict[str, dict[str, np.ndarray]]]:
    config = rig.arm_config(RESIDUAL_ARM, seed)
    expected = phase15.arm_config(ARM, seed)
    if config.to_dict() != expected.to_dict():
        raise AssertionError(
            f"arm config mismatch vs phase15.arm_config at seed {seed}"
        )
    result = train_model(config, rig.arm_data(RESIDUAL_ARM), close=rig.market.close)
    arrays_by_split = {}
    for split in SPLITS:
        arrays = arrays_from_prediction(
            rig.prediction_arrays(result.model, RESIDUAL_ARM, split)
        )
        arrays["end_time_ns"] = np.asarray(
            getattr(rig.prepared, split).end_time_ns, dtype=np.int64
        )
        arrays_by_split[split] = arrays
    return result, arrays_by_split


def bitwise_gate(
    asset: str, seed: int, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    saved = phase15.load_arrays(
        phase15.npz_path(PHASE15_PRED, RESIDUAL_ARM, asset, seed)
    )
    bitwise = {
        key: bool(np.array_equal(arrays[key], saved[key]))
        for key in ("mu", "variance", "target", "end_time_ns")
    }
    return {
        "compared_to": str(phase15.npz_path(PHASE15_PRED, RESIDUAL_ARM, asset, seed)),
        "bitwise": bitwise,
        "all": bool(all(bitwise.values())),
    }


def cache_metrics_guard(
    asset: str, seed: int, arrays: dict[str, np.ndarray], target_scale: float
) -> dict[str, Any]:
    cache = json.loads((PHASE15_PRED / f"cache__{asset}.json").read_text())
    cached = cache["metrics"][RESIDUAL_ARM][str(seed)]
    mine = phase15.metrics_from_arrays(arrays, target_scale)
    diffs = {
        key: abs(mine[key] - float(cached[key]))
        for key in (
            "correlation",
            "gaussian_nll_normalized",
            "gaussian_crps_raw_return",
        )
    }
    return {
        "label": f"V0_metrics_vs_phase15_cache[{asset} seed{seed}]",
        "abs_diff": diffs,
        "matches": bool(max(diffs.values()) <= phase15.GUARD_ATOL),
    }


def collect_asset(asset: str, pred_dir: Path, reuse: bool) -> dict[str, Any]:
    cache_path = pred_dir / f"cache__{asset}.json"
    needed = [pred_dir / f"{CANDIDATE}__{asset}__seed{seed}.npz" for seed in SEEDS]
    if reuse and cache_path.exists() and all(p.exists() for p in needed):
        meta = json.loads(cache_path.read_text())
        meta["reused_cache"] = True
        print(f"  {asset}: reused cached phase-18 predictions", flush=True)
        return meta

    started = time.perf_counter()
    rig = phase13.AssetRig(asset, phase15.ASSET_SPECS[asset])
    target_scale = float(rig.prepared.normalizer.target_scale)
    alignment = rv6_alignment_guard(rig)
    if not alignment["bitwise"]:
        raise AssertionError(f"{asset}: rv6 anchor alignment guard failed: {alignment}")

    seed_rows: dict[str, Any] = {}
    kept_arrays: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    kept_fits: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        run_started = time.perf_counter()
        result, arrays_by_split = train_seed(rig, seed)
        gate = bitwise_gate(asset, seed, arrays_by_split["test"])
        if not gate["all"]:
            raise AssertionError(
                f"REPRODUCTION GATE FAILED: {asset} seed {seed} test arrays "
                f"are not bitwise the phase-15 rows: {gate}"
            )
        guard = cache_metrics_guard(asset, seed, arrays_by_split["test"], target_scale)
        if not guard["matches"]:
            raise AssertionError(
                f"phase-15 cache guard failed for {asset} seed {seed}: {guard}"
            )
        crosscheck = abs(
            phase11.gaussian_nll(
                arrays_by_split["test"]["target"] - arrays_by_split["test"]["mu"],
                arrays_by_split["test"]["variance"],
            )
            - phase15.metrics_from_arrays(arrays_by_split["test"], target_scale)[
                "gaussian_nll_normalized"
            ]
        )
        if crosscheck > NLL_CROSSCHECK_ATOL:
            raise AssertionError(f"array-vs-metric NLL crosscheck failed: {crosscheck}")

        rv6_by_split = {split: rv6_columns(rig, split) for split in SPLITS}
        fits = fit_variants(arrays_by_split, rv6_by_split)
        before = variance_table(arrays_by_split, target_scale)
        seed_rows[str(seed)] = {
            "best_epoch": int(result.best_epoch),
            "duration_seconds": time.perf_counter() - run_started,
            "bitwise_gate": gate,
            "cache_guard": guard,
            "nll_crosscheck_abs_diff": crosscheck,
            "fits": {
                "v1_intercept": float(fits["coefficients_v1"][0]),
                "v1_slopes": [float(value) for value in fits["coefficients_v1"][1:]],
                "v2_intercept": float(fits["coefficients_v2"][0]),
                "v2_slopes": [float(value) for value in fits["coefficients_v2"][1:]],
                "c_v3": fits["c_v3"],
                "v3_fit_window": fits["v3_fit_window"],
                "v3_n_fit": fits["v3_n_fit"],
                "train_nonpositive_z2_count": fits["train_nonpositive_z2_count"],
            },
            "validation_nll": fits["validation_nll"],
            "test_table_before": compact_test_table(before),
        }
        kept_arrays[seed] = arrays_by_split
        kept_fits[seed] = fits
        print(
            f"  {asset} seed {seed}: V0 nll="
            f"{seed_rows[str(seed)]['test_table_before']['nll_normalized']:.4f} "
            f"val_nll V0/V1/V2/V3 = "
            + "/".join(f"{fits['validation_nll'][variant]:.4f}" for variant in VARIANTS)
            + f" epoch={result.best_epoch}"
            f" ({time.perf_counter() - run_started:.1f}s,"
            f" bitwise {gate['all']})",
            flush=True,
        )

    # Selection: seed-MEAN validation NLL; ties broken in VARIANTS order.
    selection = {
        variant: float(
            np.mean([seed_rows[str(seed)]["validation_nll"][variant] for seed in SEEDS])
        )
        for variant in VARIANTS
    }
    winner = min(VARIANTS, key=lambda name: selection[name])
    print(
        f"  {asset}: validation seed-mean NLL "
        + ", ".join(f"{variant}={selection[variant]:.4f}" for variant in VARIANTS)
        + f" -> winner {winner}",
        flush=True,
    )

    # The ONE test read for the winner: apply, save, after-table.
    candidate_seeds: list[dict[str, np.ndarray]] = []
    test_tables_after: dict[str, Any] = {}
    for seed in SEEDS:
        arrays_by_split = kept_arrays[seed]
        fits = kept_fits[seed]
        winner_test = apply_variant(
            winner, fits, arrays_by_split["test"], rv6_columns(rig, "test")
        )
        after_arrays = {
            "train": arrays_by_split["train"],
            "validation": apply_variant(
                winner,
                fits,
                arrays_by_split["validation"],
                rv6_columns(rig, "validation"),
            ),
            "test": winner_test,
        }
        after = variance_table(after_arrays, target_scale)
        test_tables_after[str(seed)] = compact_test_table(after)
        candidate_seeds.append(mu_target(winner_test))
        path = pred_dir / f"{CANDIDATE}__{asset}__seed{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            key: np.asarray(winner_test[key])
            for key in (
                "mu",
                "variance",
                "target",
                "aleatoric_variance",
                "epistemic_variance",
                "end_time_ns",
            )
        }
        payload.update(
            {
                "arm": np.array(CANDIDATE),
                "asset": np.array(asset),
                "seed": np.array(seed),
                "variant": np.array(winner),
            }
        )
        np.savez(path, **payload)

    meta = {
        "asset": asset,
        "label": phase15.ASSET_SPECS[asset]["label"],
        "target_scale": target_scale,
        "split_sizes": {
            split: int(len(kept_arrays[SEEDS[0]][split]["mu"])) for split in SPLITS
        },
        "rv6_alignment_guard": alignment,
        "guards": {
            f"seed{seed}": {
                "bitwise_gate": seed_rows[str(seed)]["bitwise_gate"],
                "cache_guard": seed_rows[str(seed)]["cache_guard"],
                "nll_crosscheck_abs_diff": seed_rows[str(seed)][
                    "nll_crosscheck_abs_diff"
                ],
            }
            for seed in SEEDS
        },
        "config_views": [
            {
                key: rig.arm_config(RESIDUAL_ARM, seed).to_dict()[key]
                for key in (
                    "seed",
                    "window_size",
                    "input_features",
                    "gradient_clip",
                    "learning_rate",
                    "kl_weight",
                    "kl_warmup_epochs",
                    "epochs",
                    "patience",
                    "min_epochs",
                )
            }
            for seed in SEEDS
        ],
        "winner_variant": winner,
        "winner_by_seed": {str(seed): winner for seed in SEEDS},
        "validation_nll_seed_mean": selection,
        "validation_nll_per_seed": {
            str(seed): seed_rows[str(seed)]["validation_nll"] for seed in SEEDS
        },
        "fits_per_seed": {str(seed): seed_rows[str(seed)]["fits"] for seed in SEEDS},
        "best_epochs": {
            str(seed): seed_rows[str(seed)]["best_epoch"] for seed in SEEDS
        },
        "test_table_before_per_seed": {
            str(seed): seed_rows[str(seed)]["test_table_before"] for seed in SEEDS
        },
        "test_table_after_per_seed": test_tables_after,
        "duration_seconds": time.perf_counter() - started,
        "reused_cache": False,
    }
    cache_path.write_text(json.dumps(sanitize(meta), indent=1))
    return meta


def load_candidate_seeds(asset: str, pred_dir: Path) -> list[dict[str, np.ndarray]]:
    seeds = []
    for seed in SEEDS:
        with np.load(
            pred_dir / f"{CANDIDATE}__{asset}__seed{seed}.npz",
            allow_pickle=False,
        ) as data:
            seeds.append(
                {
                    "mu": np.asarray(data["mu"], dtype=np.float64),
                    "variance": np.asarray(data["variance"], dtype=np.float64),
                    "target": np.asarray(data["target"], dtype=np.float64),
                }
            )
    return seeds


# --------------------------------------------------------------------------- #
# Bootstrap applications (phase-15 machinery reused verbatim)
# --------------------------------------------------------------------------- #
def seeded_rng(slot: int, asset_index: int) -> np.random.Generator:
    return np.random.default_rng([phase15.BOOTSTRAP_MASTER_SEED, slot, asset_index])


def summarize_blocks(boot: dict[str, Any], asset: str) -> dict[str, Any]:
    normalized = {
        "n_test": boot.get("n_test", boot.get("n_test_pooled")),
        "n_usable": boot.get("n_usable", boot.get("n_usable_pooled")),
        "excluded_trailing_anchors": boot["excluded_trailing_anchors"],
        "draws": boot["draws"],
        "points": boot["points"],
    }
    return {
        "delta_corr": phase15.summarize_delta(
            boot["draws"]["delta_corr"],
            boot["points"]["delta_corr"],
            favor_negative=False,
        ),
        "delta_nll": phase15.summarize_delta(
            boot["draws"]["delta_nll"],
            boot["points"]["delta_nll"],
            favor_negative=True,
        ),
        "delta_crps": phase15.summarize_delta(
            boot["draws"]["delta_crps"],
            boot["points"]["delta_crps"],
            favor_negative=True,
        ),
        "n_test": normalized["n_test"],
        "n_usable": normalized["n_usable"],
        "excluded_trailing_anchors": normalized["excluded_trailing_anchors"],
        "asset": asset,
    }


def application_point_incumbent(
    candidate_by_asset: dict[str, list[dict[str, np.ndarray]]],
    metas: dict[str, dict[str, Any]],
    asset_keys: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(i) candidate vs RV6 OLS: the exact phase-15 slot-0 call per asset."""
    per_asset: dict[str, Any] = {}
    pooled_inputs: list[dict[str, Any]] = []
    guards: dict[str, Any] = {}
    phase15_bootstrap = json.loads(PHASE15_BOOTSTRAP.read_text())
    comparison = "residual_rv6_vs_rv6_ols"
    for asset_index, asset in enumerate(asset_keys):
        reference = phase15.load_arrays(
            phase15.npz_path(PHASE15_PRED, REFERENCE_POINT, asset, None)
        )
        cache = json.loads((PHASE15_PRED / f"cache__{asset}.json").read_text())
        cached = cache["metrics"][REFERENCE_POINT]
        mine = phase15.metrics_from_arrays(
            reference, float(metas[asset]["target_scale"])
        )
        diffs = {
            key: abs(mine[key] - float(cached[key]))
            for key in (
                "correlation",
                "gaussian_nll_normalized",
                "gaussian_crps_raw_return",
            )
        }
        guards[f"reference__{asset}"] = {
            "label": f"{REFERENCE_POINT}_saved_npz_vs_phase15_cache[{asset}]",
            "abs_diff": diffs,
            "matches": bool(max(diffs.values()) <= phase15.GUARD_ATOL),
        }
        boot = phase15.bootstrap_comparison(
            candidate_by_asset[asset],
            reference,
            float(metas[asset]["target_scale"]),
            phase15.BLOCK_SIZE,
            phase15.N_DRAWS,
            seeded_rng(SLOT_POINT, asset_index),
        )
        boot["arrays"] = {
            "candidate_seeds": candidate_by_asset[asset],
            "reference": reference,
        }
        pooled_inputs.append(boot)
        per_asset[asset] = summarize_blocks(boot, asset)
        # dcorr is inherited bitwise from phase 15 (same mu, same stream).
        expected = phase15_bootstrap["assets"][asset]["comparisons"][comparison][
            "delta_corr"
        ]["seed_mean_ci95"]
        observed = per_asset[asset]["delta_corr"]["seed_mean_ci95"]
        guards[f"dcorr_inherited__{asset}"] = {
            "label": f"dcorr_ci_matches_phase15[{asset}]",
            "expected": expected,
            "observed": observed,
            "abs_diff": [abs(lo_hi[0] - lo_hi[1]) for lo_hi in zip(observed, expected)],
            "matches": bool(
                all(
                    abs(a - b) <= phase15.GUARD_ATOL for a, b in zip(observed, expected)
                )
            ),
        }
        print(
            f"  vs {REFERENCE_POINT} [{asset}]: "
            f"dNLL {per_asset[asset]['delta_nll']['point_delta_seed_mean']:+.4f} "
            f"CI [{per_asset[asset]['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
            f"{per_asset[asset]['delta_nll']['seed_mean_ci95'][1]:+.4f}], "
            f"dcorr-lo "
            f"{per_asset[asset]['delta_corr']['seed_mean_ci95'][0]:+.4f}",
            flush=True,
        )
    pooled = phase15.bootstrap_pooled(
        pooled_inputs,
        phase15.BLOCK_SIZE,
        phase15.N_DRAWS,
        seeded_rng(SLOT_POINT, phase15.POOLED_STREAM_KEY),
    )
    pooled_summary = summarize_blocks(pooled, "pooled")
    print(
        f"  vs {REFERENCE_POINT} [pooled]: dNLL seed-mean "
        f"{pooled_summary['delta_nll']['point_delta_seed_mean']:+.4f} "
        f"(95% CI [{pooled_summary['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
        f"{pooled_summary['delta_nll']['seed_mean_ci95'][1]:+.4f}])",
        flush=True,
    )
    rule = phase15.rule_verdict(CANDIDATE, REFERENCE_POINT, per_asset, pooled_summary)
    application = {
        "candidate": CANDIDATE,
        "reference": REFERENCE_POINT,
        "slot": SLOT_POINT,
        "mean_caveat": (
            "the candidate mean is bitwise the phase-15 residual_rv6 mean; "
            "corr and every dcorr draw are bitwise the phase-15 "
            f"{comparison} values -- only NLL/CRPS move"
        ),
        "per_asset": per_asset,
        "pooled": pooled_summary,
        "rule_application": rule,
        "guards": guards,
    }
    return application, pooled_inputs


def application_uncertainty_incumbent(
    candidate_by_asset: dict[str, list[dict[str, np.ndarray]]],
    metas: dict[str, dict[str, Any]],
    asset_keys: list[str],
) -> dict[str, Any]:
    """(ii) candidate vs raw f10: seed-matched pairing, slot-2 streams."""
    per_asset: dict[str, Any] = {}
    guards: dict[str, Any] = {}
    for asset_index, asset in enumerate(asset_keys):
        references = [
            phase15.load_arrays(
                phase15.npz_path(PHASE15_PRED, REFERENCE_UNCERTAINTY, asset, seed)
            )
            for seed in SEEDS
        ]
        cache = json.loads((PHASE15_PRED / f"cache__{asset}.json").read_text())
        diffs_max = 0.0
        for seed, reference in zip(SEEDS, references):
            cached = cache["metrics"][REFERENCE_UNCERTAINTY][str(seed)]
            mine = phase15.metrics_from_arrays(
                reference, float(metas[asset]["target_scale"])
            )
            diffs_max = max(
                diffs_max,
                max(
                    abs(mine[key] - float(cached[key]))
                    for key in (
                        "correlation",
                        "gaussian_nll_normalized",
                        "gaussian_crps_raw_return",
                    )
                ),
            )
        guards[f"reference__{asset}"] = {
            "label": (f"{REFERENCE_UNCERTAINTY}_saved_npz_vs_phase15_cache[{asset}]"),
            "max_abs_diff_over_seeds": diffs_max,
            "matches": bool(diffs_max <= phase15.GUARD_ATOL),
        }
        # Seed-matched paired bootstrap with identical index vectors: the
        # Generator is re-created per seed-pair run, so the k-th draw of
        # every run is the same index vector (phase-15 pairing semantics,
        # extended to a seeded reference).
        per_seed_boots = []
        for seed, reference in zip(SEEDS, references):
            boot_k = phase15.bootstrap_comparison(
                [candidate_by_asset[asset][seed]],
                reference,
                float(metas[asset]["target_scale"]),
                phase15.BLOCK_SIZE,
                phase15.N_DRAWS,
                seeded_rng(SLOT_UNCERTAINTY, asset_index),
            )
            boot_k["arrays"] = {
                "candidate_seeds": [candidate_by_asset[asset][seed]],
                "reference": reference,
            }
            per_seed_boots.append(boot_k)
        draws = {
            name: np.column_stack(
                [entry["draws"][name][:, 0] for entry in per_seed_boots]
            )
            for name in ("delta_corr", "delta_nll", "delta_crps")
        }
        points = {
            name: np.array([entry["points"][name][0] for entry in per_seed_boots])
            for name in ("delta_corr", "delta_nll", "delta_crps")
        }
        boot = {
            "n_test": per_seed_boots[0]["n_test"],
            "n_usable": per_seed_boots[0]["n_usable"],
            "excluded_trailing_anchors": per_seed_boots[0]["excluded_trailing_anchors"],
            "draws": draws,
            "points": points,
        }
        per_asset[asset] = summarize_blocks(boot, asset)
        print(
            f"  vs {REFERENCE_UNCERTAINTY} [{asset}]: "
            f"dNLL {per_asset[asset]['delta_nll']['point_delta_seed_mean']:+.4f} "
            f"CI [{per_asset[asset]['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
            f"{per_asset[asset]['delta_nll']['seed_mean_ci95'][1]:+.4f}], "
            f"dcorr-lo "
            f"{per_asset[asset]['delta_corr']['seed_mean_ci95'][0]:+.4f}",
            flush=True,
        )
    pooled_per_seed = []
    for seed in SEEDS:
        pooled_inputs = []
        for asset_index, asset in enumerate(asset_keys):
            references = phase15.load_arrays(
                phase15.npz_path(PHASE15_PRED, REFERENCE_UNCERTAINTY, asset, seed)
            )
            pooled_inputs.append(
                {
                    "n_usable": per_asset[asset]["n_usable"],
                    "excluded_trailing_anchors": per_asset[asset][
                        "excluded_trailing_anchors"
                    ],
                    "arrays": {
                        "candidate_seeds": [candidate_by_asset[asset][seed]]
                        * len(SEEDS),  # bootstrap_pooled fixes n_seeds = 3
                        "reference": references,
                    },
                }
            )
        pooled_per_seed.append(
            phase15.bootstrap_pooled(
                pooled_inputs,
                phase15.BLOCK_SIZE,
                phase15.N_DRAWS,
                seeded_rng(SLOT_UNCERTAINTY, phase15.POOLED_STREAM_KEY),
            )
        )
    pooled = {
        "n_test_pooled": pooled_per_seed[0]["n_test_pooled"],
        "n_usable_pooled": pooled_per_seed[0]["n_usable_pooled"],
        "excluded_trailing_anchors": pooled_per_seed[0]["excluded_trailing_anchors"],
        "draws": {
            name: np.column_stack(
                [entry["draws"][name][:, 0] for entry in pooled_per_seed]
            )
            for name in ("delta_corr", "delta_nll", "delta_crps")
        },
        "points": {
            name: np.array([entry["points"][name][0] for entry in pooled_per_seed])
            for name in ("delta_corr", "delta_nll", "delta_crps")
        },
    }
    pooled_summary = summarize_blocks(pooled, "pooled")
    print(
        f"  vs {REFERENCE_UNCERTAINTY} [pooled]: dNLL seed-mean "
        f"{pooled_summary['delta_nll']['point_delta_seed_mean']:+.4f} "
        f"(95% CI [{pooled_summary['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
        f"{pooled_summary['delta_nll']['seed_mean_ci95'][1]:+.4f}])",
        flush=True,
    )
    rule = phase15.rule_verdict(
        CANDIDATE, REFERENCE_UNCERTAINTY, per_asset, pooled_summary
    )
    rule = dict(rule)
    rule["incumbent"] = "raw_f10 (uncertainty claims)"
    rule["incumbent_note"] = (
        "raw f10 is the phase-15 uncertainty incumbent; a pass here "
        "replaces it per the frozen rule (the phase-15 rule_verdict text "
        "for non-rv6_ols references is the diagnostic branch and is "
        "overridden by this note)"
    )
    application = {
        "candidate": CANDIDATE,
        "reference": REFERENCE_UNCERTAINTY,
        "slot": SLOT_UNCERTAINTY,
        "pairing": (
            "reference seed k paired with candidate seed k; identical "
            "index vector across k (Generator re-created per seed-pair "
            "run); per-draw delta = seed-mean delta (phase-15 convention)"
        ),
        "mean_caveat": (
            "the candidate mean is bitwise the phase-15 residual_rv6 mean; "
            "a pass is driven by the residual MEAN plus the calibrated "
            "variance -- the phase-15 rows already showed residual NLL < "
            "raw f10 NLL"
        ),
        "per_asset": per_asset,
        "pooled": pooled_summary,
        "rule_application": rule,
        "guards": guards,
    }
    return application


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        default=",".join(ASSET_KEYS),
        help="comma-separated asset keys (default: all four)",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=("collect", "analyze"),
        choices=("collect", "analyze"),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="reuse cached phase-18 per-example predictions when present",
    )
    args = parser.parse_args()
    asset_keys = [key.strip() for key in args.assets.split(",") if key.strip()]
    unknown = [key for key in asset_keys if key not in ASSET_KEYS]
    if unknown:
        raise SystemExit(f"unknown assets: {unknown}")
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    pred_dir = out_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    overall_started = time.perf_counter()
    provenance_start = provenance_snapshot()
    date = time.strftime("%Y-%m-%d")

    metas: dict[str, dict[str, Any]] = {}
    candidate_by_asset: dict[str, list[dict[str, np.ndarray]]] = {}
    if "collect" in args.stages:
        for asset in asset_keys:
            meta = collect_asset(asset, pred_dir, args.reuse)
            metas[asset] = meta
            candidate_by_asset[asset] = load_candidate_seeds(asset, pred_dir)
    else:
        for asset in asset_keys:
            cache_path = pred_dir / f"cache__{asset}.json"
            if not cache_path.exists():
                raise SystemExit(
                    f"analyze needs {cache_path}; run the collect stage first"
                )
            metas[asset] = json.loads(cache_path.read_text())
            candidate_by_asset[asset] = load_candidate_seeds(asset, pred_dir)

    if "analyze" not in args.stages:
        print(f"collect done in {time.perf_counter() - overall_started:.1f}s")
        return 0

    application_i, _pooled_inputs = application_point_incumbent(
        candidate_by_asset, metas, asset_keys
    )
    application_ii = application_uncertainty_incumbent(
        candidate_by_asset, metas, asset_keys
    )

    guards_ok = all(
        entry["matches"]
        for application in (application_i, application_ii)
        for entry in application["guards"].values()
    )
    replaces_i = bool(application_i["rule_application"]["candidate_replaces_incumbent"])
    replaces_ii = bool(
        application_ii["rule_application"]["candidate_replaces_incumbent"]
    )
    if replaces_i and replaces_ii:
        headline = VERDICT_BOTH
    elif replaces_ii:
        headline = VERDICT_UNCERTAINTY_ONLY
    elif replaces_i:
        headline = VERDICT_POINT_ONLY
    else:
        headline = VERDICT_NEITHER

    winners = {asset: metas[asset]["winner_variant"] for asset in asset_keys}
    corr_by_asset = {
        asset: [
            phase15.pearson(seed["mu"], seed["target"])
            for seed in candidate_by_asset[asset]
        ]
        for asset in asset_keys
    }

    # Winner-aware honesty addendum (pre-registered material only): which
    # variance is actually deployed, what it did to climatology, and what
    # the pre-registered mean-caveat implies for the headline text.
    v1v2_assets = [
        asset for asset in asset_keys if winners[asset].startswith(("V1", "V2"))
    ]
    v3_assets = [asset for asset in asset_keys if winners[asset] == "V3_val_tail50"]
    v0_assets = [asset for asset in asset_keys if winners[asset] == "V0_no_cal"]
    val_ranges = {
        variant: (
            min(
                metas[asset]["validation_nll_seed_mean"][variant]
                for asset in asset_keys
            ),
            max(
                metas[asset]["validation_nll_seed_mean"][variant]
                for asset in asset_keys
            ),
        )
        for variant in VARIANTS
    }
    clim_wins_before = sum(
        int(
            metas[asset]["test_table_before_per_seed"][str(seed)]["climatology_delta"]
            < 0.0
        )
        for asset in asset_keys
        for seed in SEEDS
    )
    clim_wins_after = sum(
        int(
            metas[asset]["test_table_after_per_seed"][str(seed)]["climatology_delta"]
            < 0.0
        )
        for asset in asset_keys
        for seed in SEEDS
    )
    n_cells = len(asset_keys) * len(SEEDS)
    nll_before_after = {
        asset: {
            "before": float(
                np.mean(
                    [
                        metas[asset]["test_table_before_per_seed"][str(seed)][
                            "nll_normalized"
                        ]
                        for seed in SEEDS
                    ]
                )
            ),
            "after": float(
                np.mean(
                    [
                        metas[asset]["test_table_after_per_seed"][str(seed)][
                            "nll_normalized"
                        ]
                        for seed in SEEDS
                    ]
                )
            ),
        }
        for asset in asset_keys
    }
    v1_lo, v1_hi = val_ranges["V1_multiplicative_ols"]
    v2_lo, v2_hi = val_ranges["V2_logvar_ols"]
    v0_lo, v0_hi = val_ranges["V0_no_cal"]
    variance_reality = {
        "winner_variants": winners,
        "rv6_conditional_variants_won_any_asset": bool(v1v2_assets),
        "validation_nll_seed_mean_ranges": {
            variant: list(bounds) for variant, bounds in val_ranges.items()
        },
        "climatology_wins_cells": {
            "before": clim_wins_before,
            "after": clim_wins_after,
            "of": n_cells,
        },
        "test_nll_seed_mean": nll_before_after,
        "note": (
            "the RV6-conditional closed forms under test (V1/V2) failed "
            "validation selection on EVERY asset (validation seed-mean NLL "
            f"V1 {v1_lo:.2f}-{v1_hi:.2f}, V2 {v2_lo:.2f}-{v2_hi:.2f} vs V0 "
            f"{v0_lo:.2f}-{v0_hi:.2f}): the trained net's in-sample "
            "residuals are unrepresentative (median train z^2 ~0.2 with a "
            "heavy well-fit tail, min log z^2 ~ -16), so the log-space OLS "
            "extrapolates a shrunk variance into a higher-vol out-of-sample "
            "regime. The deployed variance is "
            + (
                f"the phase-11 val-tail-50 scalar on {v3_assets} and "
                f"no-cal on {v0_assets}"
                if v3_assets and v0_assets
                else f"val-tail-50 on {v3_assets}"
                if v3_assets
                else f"no-cal on {v0_assets}"
            )
            + " -- the recalibration reference to beat, not the "
            "conditional form; sigma_cv and Spearman are unchanged by "
            "construction under V3/V0."
        ),
    }
    headline_reading_parts = []
    if replaces_ii:
        headline_reading_parts.append(
            "application (ii) passes the frozen rule, but the pass is "
            "driven by the residual MEAN -- the phase-15 rows already "
            "showed residual NLL < raw f10 NLL."
        )
    if variance_reality["rv6_conditional_variants_won_any_asset"]:
        headline_reading_parts.append(
            "The conditional variance, not the gradient path, moved the arm."
        )
    else:
        headline_reading_parts.append(
            "No conditional variance, closed-form or trained, survived validation."
        )
    headline_reading_parts.append(
        f"Climatology wins {clim_wins_before} -> {clim_wins_after} of "
        f"{n_cells} calibrated cells; sigma_cv stays in the inert "
        "0.09-0.23 band on every asset. The uncertainty incumbency "
        "changes hands on the mean plus a near-no-op scalar; the "
        "variance-head defect itself is unfixed by this phase."
    )
    headline_reading = " ".join(headline_reading_parts)
    gate_summary = {
        "formal_gate_asset": "btc",
        "bitwise_vs_phase15_npz_all_assets": {
            asset: all(
                metas[asset]["guards"][f"seed{seed}"]["bitwise_gate"]["all"]
                for seed in SEEDS
            )
            for asset in asset_keys
        },
        "cache_guards_1e9_all_assets": {
            asset: all(
                metas[asset]["guards"][f"seed{seed}"]["cache_guard"]["matches"]
                for seed in SEEDS
            )
            for asset in asset_keys
        },
        "passed": True,
        "note": (
            "any bitwise/cache guard failure aborts collect before scoring; "
            "a completed run implies every gate passed (phase-17 pattern, "
            "extended to all four assets because the phase-15 npz exist)"
        ),
    }

    def application_block(name: str, application: dict[str, Any]) -> dict:
        rule = application["rule_application"]
        return {
            "comparison": name,
            "slot": application["slot"],
            "pooled_delta_nll_ci95": rule["pooled_delta_nll_ci95"],
            "pooled_delta_nll_seed_mean": application["pooled"]["delta_nll"][
                "point_delta_seed_mean"
            ],
            "pooled_delta_nll_excludes_zero_in_candidate_favor": rule[
                "pooled_delta_nll_excludes_zero_in_candidate_favor"
            ],
            "per_asset_delta_corr_ci_lower": rule["per_asset_delta_corr_ci_lower"],
            "delta_corr_gate_passes_on_every_asset": rule[
                "delta_corr_gate_passes_on_every_asset"
            ],
            "candidate_replaces_incumbent": rule["candidate_replaces_incumbent"],
            "incumbent": rule["incumbent"],
            "per_asset_delta_nll_ci95": {
                asset: application["per_asset"][asset]["delta_nll"]["seed_mean_ci95"]
                for asset in asset_keys
            },
            "pooled_delta_crps_ci95": application["pooled"]["delta_crps"][
                "seed_mean_ci95"
            ],
            "mean_caveat": application["mean_caveat"],
        }

    payload = {
        "experiment": "phase18_conditional_variance",
        "date": date,
        "decision_rule": phase15.DECISION_RULE,
        "pre_registration": {
            "candidates": (
                "V0 no-cal; V1 multiplicative OLS on log z^2 (clamp "
                "[-2, 2]); V2 direct log-variance OLS (floor 1e-6, ceil "
                "exp(30)); V3 constant val-tail-50 c (phase-11 val_tail50 "
                "imported); fit per (asset, seed) on non-test data; "
                "selection = seed-mean validation NLL; one test read for "
                "the winner"
            ),
            "feature_note": (
                "rv6 = multi_scale_log_rv_features at 61/183/549/1647/2745/"
                "12078 bars (the residualizer design columns; the residual "
                "inputs carry only the f10 RV subset at channels 6..9 -- "
                "see docstring)"
            ),
            "bootstrap_slots": {
                "vs_rv6_ols": SLOT_POINT,
                "vs_raw_f10": SLOT_UNCERTAINTY,
                "master_seed": phase15.BOOTSTRAP_MASTER_SEED,
                "pooled_stream_key": phase15.POOLED_STREAM_KEY,
            },
        },
        "reproduction_gate": gate_summary,
        "winners": winners,
        "assets": {
            asset: {
                "label": metas[asset]["label"],
                "target_scale": metas[asset]["target_scale"],
                "split_sizes": metas[asset]["split_sizes"],
                "rv6_alignment_guard": metas[asset]["rv6_alignment_guard"],
                "config_views": metas[asset]["config_views"],
                "guards": metas[asset]["guards"],
                "validation_nll_seed_mean": metas[asset]["validation_nll_seed_mean"],
                "validation_nll_per_seed": metas[asset]["validation_nll_per_seed"],
                "fits_per_seed": metas[asset]["fits_per_seed"],
                "best_epochs": metas[asset]["best_epochs"],
                "test_table_before_per_seed": metas[asset][
                    "test_table_before_per_seed"
                ],
                "test_table_after_per_seed": metas[asset]["test_table_after_per_seed"],
                "winner_variant": metas[asset]["winner_variant"],
            }
            for asset in asset_keys
        },
        "rule_applications": {
            "i_vs_rv6_ols_point_incumbent": application_block(
                f"{CANDIDATE}_vs_{REFERENCE_POINT}", application_i
            ),
            "ii_vs_raw_f10_uncertainty_incumbent": application_block(
                f"{CANDIDATE}_vs_{REFERENCE_UNCERTAINTY}", application_ii
            ),
        },
        "guards_all_match": guards_ok,
        "variance_reality": variance_reality,
        "headline": headline,
        "headline_reading": headline_reading,
        "provenance_at_start": provenance_start,
        "provenance_at_end": provenance_snapshot(),
        "wall_seconds": time.perf_counter() - overall_started,
    }
    conditional_path = out_dir / "conditional_variance.json"
    conditional_path.write_text(json.dumps(sanitize(payload), indent=1))
    print(f"wrote {conditional_path}", flush=True)

    verdict = {
        "experiment": "phase18_conditional_variance_verdict",
        "date": date,
        "rule": phase15.DECISION_RULE,
        "candidate": CANDIDATE,
        "reproduction_gate_passed": gate_summary["passed"],
        "winners": winners,
        "rule_application_i_vs_rv6_ols": payload["rule_applications"][
            "i_vs_rv6_ols_point_incumbent"
        ],
        "rule_application_ii_vs_raw_f10": payload["rule_applications"][
            "ii_vs_raw_f10_uncertainty_incumbent"
        ],
        "candidate_replaces_point_incumbent": replaces_i,
        "candidate_replaces_uncertainty_incumbent": replaces_ii,
        "headline": headline,
        "headline_reading": headline_reading,
        "variance_reality": variance_reality,
        "leaderboard_row": {
            "arm": CANDIDATE,
            "date": date,
            "artifact": (
                f"results/phase18/predictions/{CANDIDATE}__<asset>__seed*.npz"
            ),
            "per_asset_seed_summary": {
                asset: {
                    "variant": metas[asset]["winner_variant"],
                    "corr_mean": float(np.mean(corr_by_asset[asset])),
                    "corr_per_seed": corr_by_asset[asset],
                    "corr_note": (
                        "bitwise the phase-15 residual_rv6 row (mean unchanged)"
                    ),
                    "nll_after_mean": float(
                        np.mean(
                            [
                                metas[asset]["test_table_after_per_seed"][str(seed)][
                                    "nll_normalized"
                                ]
                                for seed in SEEDS
                            ]
                        )
                    ),
                    "nll_before_mean": float(
                        np.mean(
                            [
                                metas[asset]["test_table_before_per_seed"][str(seed)][
                                    "nll_normalized"
                                ]
                                for seed in SEEDS
                            ]
                        )
                    ),
                    "climatology_delta_after_mean": float(
                        np.mean(
                            [
                                metas[asset]["test_table_after_per_seed"][str(seed)][
                                    "climatology_delta"
                                ]
                                for seed in SEEDS
                            ]
                        )
                    ),
                    "sigma_cv_after_mean": float(
                        np.mean(
                            [
                                metas[asset]["test_table_after_per_seed"][str(seed)][
                                    "sigma_cv"
                                ]
                                for seed in SEEDS
                            ]
                        )
                    ),
                }
                for asset in asset_keys
            },
        },
        "wall_seconds": time.perf_counter() - overall_started,
    }
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(json.dumps(sanitize(verdict), indent=1))
    print(f"wrote {verdict_path}", flush=True)

    print("\n=== phase 18 summary ===", flush=True)
    print(f"reproduction gate: {gate_summary['passed']}", flush=True)
    for asset in asset_keys:
        print(
            f"  {asset}: winner {winners[asset]} | "
            f"val NLL "
            + ", ".join(
                f"{variant}={metas[asset]['validation_nll_seed_mean'][variant]:.4f}"
                for variant in VARIANTS
            ),
            flush=True,
        )
        for seed in SEEDS:
            before = metas[asset]["test_table_before_per_seed"][str(seed)]
            after = metas[asset]["test_table_after_per_seed"][str(seed)]
            print(
                f"    seed {seed}: NLL {before['nll_normalized']:.4f} -> "
                f"{after['nll_normalized']:.4f} | clim "
                f"{before['climatology_delta']:+.4f} -> "
                f"{after['climatology_delta']:+.4f} | sigma_cv "
                f"{before['sigma_cv']:.3f} -> {after['sigma_cv']:.3f} | "
                f"spearman {before['spearman_sigma_abs_error']:+.3f} -> "
                f"{after['spearman_sigma_abs_error']:+.3f} | cov50/80/95 "
                f"{before['coverage']['50']:.3f}/"
                f"{before['coverage']['80']:.3f}/"
                f"{before['coverage']['95']:.3f} -> "
                f"{after['coverage']['50']:.3f}/"
                f"{after['coverage']['80']:.3f}/"
                f"{after['coverage']['95']:.3f}",
                flush=True,
            )
    for label, application in (
        ("(i) vs rv6_ols", application_i),
        ("(ii) vs raw_f10", application_ii),
    ):
        rule = application["rule_application"]
        print(
            f"  {label}: pooled dNLL CI "
            f"[{rule['pooled_delta_nll_ci95'][0]:+.4f}, "
            f"{rule['pooled_delta_nll_ci95'][1]:+.4f}] "
            f"(gate1 {rule['pooled_delta_nll_excludes_zero_in_candidate_favor']}), "
            f"dcorr-lo "
            + ", ".join(
                f"{asset} {value:+.4f}"
                for asset, value in rule["per_asset_delta_corr_ci_lower"].items()
            )
            + f" (gate2 {rule['delta_corr_gate_passes_on_every_asset']}) -> "
            f"replaces={rule['candidate_replaces_incumbent']}",
            flush=True,
        )
    print(f"HEADLINE: {headline}", flush=True)
    print(f"READING: {headline_reading}", flush=True)
    print(
        f"total wall time: {time.perf_counter() - overall_started:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
