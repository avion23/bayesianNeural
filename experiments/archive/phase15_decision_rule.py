#!/usr/bin/env python3
"""Phase 15: pre-registered decision rule, paired block-bootstrap CIs, frozen leaderboard.

Question
--------
Phases 8-11 settled the project's headline claims from point estimates over
3 seeds with no uncertainty quantification: "residual-RV6 ties RV6 OLS on
points" (test corr 0.6784 +- 0.0105 vs the OLS 0.6900) and "the raw arms'
per-example sigma carries real uncertainty information" (vs a constant
climatology).  This phase freezes a replacement rule BEFORE looking at any
interval, wires the standing claims through it, and lands the first rows of
the project leaderboard (docs/leaderboard.md, created by this script).

Decision rule (FROZEN, verbatim; pre-registered in docs/leaderboard.md)
-----------------------------------------------------------------------
A candidate replaces the incumbent iff: the pooled 10-anchor-block
bootstrap 95% CI on delta-NLL excludes zero in the candidate's favor AND
the delta-corr CI lower bound is above -0.01 on every asset.  Incumbents:
RV6 OLS for point forecasts; raw f10 for uncertainty claims.  Every future
phase lands one pre-registered row; no grid test reads.

Protocol
--------
Canonical phase-8 wiring throughout (window 61, horizon 549, strides =
horizon, train-only robust normalization, kl_weight=0.1,
kl_warmup_epochs=0, epochs=100, patience=40, min_epochs=10, num_threads=1,
batch 256; configs built by ``phase8.base_config`` + ``phase8.REGIMES``):

  Arms, 4 assets (BTC/ETH/BNB/DOGE) x 3 seeds for the BNN arms:
    residual_rv6  phase-8 ``residualrv6_f10_clipfix`` (the flagship:
                  phase-2 residual recipe on the RV6 OLS baseline, f10
                  inputs, clipfix regime);
    raw_f10       phase-10 ``raw_f10_skip_off`` (raw f10, winner regime) --
                  the uncertainty incumbent;
    raw_f6        phase-8 ``raw_f6_winner`` (the raw 6-feature reference);
    rv6_ols       closed-form OLS on intercept + trailing log-RV at
                  61/183/549/1647/2745/12078 bars, train-only fit on
                  normalized train targets with the constant train
                  residual variance (point-forecast incumbent; the exact
                  ``phase8.fit_rv_ols`` construction);
    har3_ols      the same with HAR's 549/2745/12078-bar columns;
    climatology   ``UnconditionalGaussian`` fit on the normalized train
                  targets (constant mean and variance; the uncertainty
                  straw man), the phase-2/9 convention.

  Per-example TEST predictions (mu, sigma_total^2, target, anchor end time)
  are collected for every (arm, asset, seed) and written to
  results/phase15/predictions/ -- nothing under results/ stored per-example
  arrays before this phase.  Deterministic reference arms are saved once
  per asset (no seed dimension).

Paired block bootstrap
----------------------
Test anchors are cut into consecutive blocks of 10 (10 x 549 one-minute
bars ~ 3.8 days); a trailing remainder of < 10 anchors is excluded from
the resampling (its size is recorded).  Each resample draws
``n_blocks`` block starts with replacement and concatenates the 10-anchor
blocks into an index vector.  The SAME index vector is applied to the
candidate and the reference (that is the pairing) and to all 3 seeds; the
delta recorded per draw is the seed-MEAN delta, so the reported CI is the
CI of the seed-mean delta (per-seed point deltas and per-seed CIs are
reported alongside -- both are stated everywhere).  B = 2000 resamples;
the RNG is a fixed NumPy Generator seeded per (comparison, asset) from a
master seed, so every interval is reproducible independently of run order.

Deltas are candidate - reference for Pearson correlation, Gaussian NLL
(normalized target units) and CRPS -- per-asset CRPS deltas in raw-return
units, the POOLED CRPS delta in NORMALIZED target units (raw-unit CRPS
deltas are unit-incoherent across assets: averaging them weights the
widest-scale asset most; CRPS is positively homogeneous, so a raw-unit
CRPS value is the normalized-unit value times the asset's target_scale),
recomputed from the per-example arrays with the same formulas as the
package metrics (a per-run guard compares the array-derived metrics
against the exact phase-2/8 package metric path; agreement to <= 1e-9 is
required).

Pooling across assets: for each pooled draw, every asset INDEPENDENTLY
draws its own block starts from its own block grid; the per-asset
resampled index vectors are CONCATENATED into one pooled anchor multiset
(the concatenation happens on indices, before any metric is computed), and
the pooled delta is computed on that multiset: losses as the pooled mean
difference -- NLL and pooled CRPS both in normalized target units,
so the pooled loss deltas are unit-coherent across assets -- correlation
as ONE Pearson correlation over the pooled (per-asset-normalized) (mu,
target) pairs.  Pooling therefore weights each asset by its resampled
anchor count (equal counts per draw) and evaluates a cross-asset
standardized-units correlation.

Comparisons (candidate vs reference), per asset + pooled:
  residual_rv6 vs rv6_ols     the "tie on points" claim, quantified;
  residual_rv6 vs har3_ols    flagship vs the classic linear baseline;
  raw_f10 vs climatology      the uncertainty claim;
  raw_f6 vs rv6_ols           the bare raw arm against the linear ceiling.

Outputs: results/phase15/{bootstrap.json, leaderboard_rows.json,
predictions/} plus docs/leaderboard.md (frozen rule + first table).

Verdict semantics: the rule decides REPLACEMENT of the incumbent.  It is
evaluated for every comparison; only `residual_rv6 vs rv6_ols` can move the
point-forecast incumbency, and `raw_f10 vs climatology` answers whether the
uncertainty claim survives (climatology is a straw man, not an incumbent).

Determinism: ``train_model`` seeds python/numpy/torch from config.seed and
enables deterministic algorithms; every reference fit is closed-form NumPy;
the bootstrap is a fixed-seed Generator.  Source hashes are recorded at
start and end: other agents concurrently apply default-bit-identical edits
to the package, so hashes may move while numbers must not.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase15_decision_rule.py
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)
import scripts.phase5_cross_asset as phase5  # noqa: E402  (read-only import)
import scripts.phase8_multiscale as phase8  # noqa: E402  (read-only import)

from bayesian_neural.baseline import (  # noqa: E402
    UnconditionalGaussian,
    fit_unconditional_gaussian,
    multi_scale_log_rv_features,
)
from bayesian_neural.data import ExampleSplit, prepare_data  # noqa: E402
from bayesian_neural.probability import gaussian_crps_numpy  # noqa: E402
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    predict_split,
    train_model,
)

DEFAULT_OUT = REPO_ROOT / "results" / "phase15"
DEFAULT_DOC = REPO_ROOT / "docs" / "leaderboard.md"

ASSET_KEYS = ("btc", "ethusdt", "bnbusdt", "dogeusdt")
SEEDS = phase8.SEEDS
CPU = torch.device("cpu")

BLOCK_SIZE = 10
N_DRAWS = 2000
BOOTSTRAP_MASTER_SEED = 152026
# Third seed-stream component for the pooled bootstrap (must be a
# non-negative uint32; per-asset streams use the asset index instead).
POOLED_STREAM_KEY = 999
GUARD_ATOL = 1e-9

# BNN arms (kind/feature_set/regime chosen exactly as in phase 11) plus the
# closed-form reference arms (deterministic, seed-free).
BNN_ARMS: dict[str, dict[str, Any]] = {
    "residual_rv6": {
        "kind": "residual",
        "feature_set": "f10",
        "regime": "clipfix",
        "residual_baseline": "rv6",
        "wiring": (
            "phase-8 residualrv6_f10_clipfix: phase-2 residual recipe on "
            "the RV6 OLS baseline (61/183/549/1647/2745/12078-bar trailing "
            "log-RV, train-only OLS), f10 augmented inputs, clipfix regime"
        ),
    },
    "raw_f10": {
        "kind": "raw",
        "feature_set": "f10",
        "regime": "winner",
        "wiring": (
            "phase-10 raw_f10_skip_off: raw f10 (4 appended trailing "
            "log-RV columns), winner regime (clip=1.0, lr=3e-3)"
        ),
    },
    "raw_f6": {
        "kind": "raw",
        "feature_set": "f6",
        "regime": "winner",
        "wiring": "phase-8 raw_f6_winner: raw 6-feature BNN, winner regime",
    },
}
REFERENCE_ARMS: dict[str, dict[str, Any]] = {
    "rv6_ols": {
        "horizons": phase8.FEATURE_SETS["f12"],
        "wiring": (
            "phase-8 fit_rv_ols: intercept + trailing log-RV at the 6 RV6 "
            "horizons, train-only lstsq on normalized train targets, "
            "constant train residual variance"
        ),
    },
    "har3_ols": {
        "horizons": phase8.FEATURE_SETS["f9"],
        "wiring": (
            "phase-8 fit_rv_ols at HAR's horizons (549/2745/12078 bars); "
            "bitwise-equal to the phase-2 HAR-RV OLS by the phase-8 wiring "
            "guard"
        ),
    },
    "climatology": {
        "wiring": (
            "UnconditionalGaussian fit on normalized train targets "
            "(constant mean and variance), evaluated on the test anchors"
        ),
    },
}
ARM_ORDER = ("residual_rv6", "raw_f10", "raw_f6", "rv6_ols", "har3_ols", "climatology")

# (candidate, reference) in evaluation order; the pooled RNG stream is
# keyed by this index, so reordering would change the draws.
COMPARISONS: tuple[tuple[str, str], ...] = (
    ("residual_rv6", "rv6_ols"),
    ("residual_rv6", "har3_ols"),
    ("raw_f10", "climatology"),
    ("raw_f6", "rv6_ols"),
)

DECISION_RULE = (
    "A candidate replaces the incumbent iff: the pooled 10-anchor-block "
    "bootstrap 95% CI on delta-NLL excludes zero in the candidate's favor "
    "AND the delta-corr CI lower bound is above -0.01 on every asset. "
    "Incumbents: RV6 OLS for point forecasts; raw f10 for uncertainty "
    "claims. Every future phase lands one pre-registered row; no grid test "
    "reads."
)

# Published BTC wiring proof (results/phase8/final_comparison.json
# configs[*].seeds[*].test mapped rows; results/phase8/feature_grid.json
# linear_probes).  The BTC collect stage must reproduce these.
PUBLISHED_BTC: dict[str, dict[str, float]] = {
    "raw_f6": {
        "correlation_mean": 0.43561404984274116,
        "gaussian_nll_normalized_mean": 1.1951399795616353,
    },
    "residual_rv6": {
        "correlation_mean": 0.6783970755666272,
        "correlation_std": 0.010519650536369813,
        "gaussian_nll_normalized_mean": 0.9999282348396367,
    },
    "rv6_ols": {
        "correlation": 0.6899708075065536,
        "gaussian_nll_normalized": 0.9726151918348255,
        "gaussian_crps_raw_return": 0.40476798217515986,
    },
}

ASSET_SPECS: dict[str, dict[str, Any]] = {
    "btc": {
        "label": "BTCUSDT",
        "kind": "parquet",
        "path": phase8.DATA_PATH,
        "exchange": phase8.EXCHANGE,
        "symbol": phase8.SYMBOL,
    },
    **phase5.ASSETS,
}

PROVENANCE_FILES = (
    "scripts/phase2_har_seed.py",
    "scripts/phase5_cross_asset.py",
    "scripts/phase8_multiscale.py",
    "scripts/phase15_decision_rule.py",
    "bayesian_neural/data.py",
    "bayesian_neural/baseline.py",
    "bayesian_neural/training.py",
    "bayesian_neural/evaluation.py",
    "bayesian_neural/model.py",
    "bayesian_neural/config.py",
    "bayesian_neural/probability.py",
)

LOG_2PI = float(np.log(2.0 * np.pi))


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def sanitize(value: Any) -> Any:
    """Convert numpy scalars/arrays and tuples to plain JSON types."""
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
        hashes[relative] = (
            sha256(absolute) if absolute.exists() else "MISSING"
        )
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
            "agents may apply default-bit-identical package edits during "
            "the run, so instability of bayesian_neural hashes is expected"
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


# --------------------------------------------------------------------------- #
# Metrics from per-example arrays (identical formulas to the package path)
# --------------------------------------------------------------------------- #
def nll_per_example(
    mu: np.ndarray, variance: np.ndarray, target: np.ndarray
) -> np.ndarray:
    return 0.5 * (LOG_2PI + np.log(variance) + (target - mu) ** 2 / variance)


def crps_per_example(
    mu: np.ndarray,
    variance: np.ndarray,
    target: np.ndarray,
    target_scale: float,
) -> np.ndarray:
    return gaussian_crps_numpy(
        mu * target_scale,
        np.sqrt(variance) * target_scale,
        target * target_scale,
    )


def pearson(mu: np.ndarray, target: np.ndarray) -> float:
    if np.std(mu) <= 1e-12 or np.std(target) <= 1e-12:
        return 0.0
    return float(np.corrcoef(mu, target)[0, 1])


def metrics_from_arrays(
    arrays: dict[str, np.ndarray], target_scale: float
) -> dict[str, float]:
    return {
        "correlation": pearson(arrays["mu"], arrays["target"]),
        "gaussian_nll_normalized": float(
            np.mean(
                nll_per_example(
                    arrays["mu"], arrays["variance"], arrays["target"]
                )
            )
        ),
        "gaussian_crps_raw_return": float(
            np.mean(
                crps_per_example(
                    arrays["mu"],
                    arrays["variance"],
                    arrays["target"],
                    target_scale,
                )
            )
        ),
    }


def metric_guard(
    mine: dict[str, float], package: dict[str, float], label: str
) -> dict[str, Any]:
    diffs = {
        key: abs(mine[key] - float(package[key]))
        for key in ("correlation", "gaussian_nll_normalized",
                    "gaussian_crps_raw_return")
    }
    return {
        "label": label,
        "abs_diff": diffs,
        "matches": bool(max(diffs.values()) <= GUARD_ATOL),
    }


# --------------------------------------------------------------------------- #
# Deterministic reference arms
# --------------------------------------------------------------------------- #
def rv_ols_arrays(
    market, prepared, horizons: tuple[int, ...]
) -> dict[str, dict[str, np.ndarray]]:
    """Per-example arrays for the phase-8 ``fit_rv_ols`` construction.

    Same steps as ``phase8.fit_rv_ols``: lstsq of intercept + trailing
    log-RV columns on the normalized train targets, constant train residual
    variance, evaluation on the identical normalized anchors.  The metric
    guard against ``phase8.fit_rv_ols``'s own rows proves the equivalence.
    """

    def design(split: ExampleSplit) -> np.ndarray:
        columns = multi_scale_log_rv_features(
            market.close, horizons_bars=horizons, anchors=split.end_bar
        )
        return np.column_stack(
            (np.ones(len(columns), dtype=np.float64), columns)
        )

    train_target = np.asarray(
        prepared.normalizer.normalize_targets(prepared.train.targets),
        dtype=np.float64,
    )
    train_design = design(prepared.train)
    coefficients = np.linalg.lstsq(train_design, train_target, rcond=None)[0]
    variance = max(
        float(np.var(train_target - train_design @ coefficients)),
        np.finfo(np.float64).tiny,
    )
    out: dict[str, dict[str, np.ndarray]] = {}
    for split_name in ("validation", "test"):
        split = getattr(prepared, split_name)
        target = np.asarray(
            prepared.normalizer.normalize_targets(split.targets),
            dtype=np.float64,
        )
        out[split_name] = {
            "mu": design(split) @ coefficients,
            "variance": np.full(len(target), variance),
            "target": target,
            "end_time_ns": np.asarray(split.end_time_ns, dtype=np.int64),
        }
    return out


def climatology_arrays(prepared, gaussian: UnconditionalGaussian):
    test = prepared.test
    target = np.asarray(
        prepared.normalizer.normalize_targets(test.targets), dtype=np.float64
    )
    return {
        "mu": np.full(len(target), float(gaussian.mean)),
        "variance": np.full(len(target), float(gaussian.variance)),
        "target": target,
        "end_time_ns": np.asarray(test.end_time_ns, dtype=np.int64),
    }


# --------------------------------------------------------------------------- #
# BNN arm collection (test split per-example arrays)
# --------------------------------------------------------------------------- #
def arm_config(arm: dict[str, Any], seed: int):
    overrides: dict[str, Any] = dict(phase8.REGIMES[arm["regime"]])
    overrides["input_features"] = len(phase8.FEATURE_SETS[arm["feature_set"]]) + 6
    return phase8.base_config(seed=seed, **overrides)


def collect_bnn_test_arrays(
    result, bank: phase8.DataBank, arm: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Per-example TEST arrays in original normalized target units."""
    if arm["kind"] == "raw":
        data = bank.raw(arm["feature_set"])
        inputs, target = _normalized_tensors(data.test, data)
        predictions = predict_split(
            result.model, inputs, target, phase8.BATCH_SIZE, CPU
        )
        return {
            "mu": predictions.location.astype(np.float64),
            "variance": predictions.total_variance.astype(np.float64),
            "target": predictions.target.astype(np.float64),
            "end_time_ns": np.asarray(data.test.end_time_ns, dtype=np.int64),
        }
    residual_data, rv6_predictions, _ = bank.residual_vs(
        arm["feature_set"], phase8.FEATURE_SETS["f12"]
    )
    original = bank.prepared.test
    inputs, _ = _normalized_tensors(residual_data.test, residual_data)
    target = np.asarray(
        bank.prepared.normalizer.normalize_targets(original.targets),
        dtype=np.float32,
    )
    predictions = predict_split(
        result.model, inputs, torch.from_numpy(target), phase8.BATCH_SIZE, CPU
    )
    scale = (
        residual_data.normalizer.target_scale
        / bank.prepared.normalizer.target_scale
    )
    return {
        "mu": rv6_predictions["test"] + predictions.location * scale,
        "variance": predictions.total_variance * scale**2,
        "target": target.astype(np.float64),
        "end_time_ns": np.asarray(original.end_time_ns, dtype=np.int64),
    }


def package_test_metrics(
    result, bank: phase8.DataBank, arm: dict[str, Any]
) -> dict[str, float]:
    """The exact phase-2/8 metric path for the same run (the guard target)."""
    if arm["kind"] == "raw":
        return {key: float(result.test.metrics[key]) for key in (
            "correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return"
        )}
    residual_data, rv6_predictions, _ = bank.residual_vs(
        arm["feature_set"], phase8.FEATURE_SETS["f12"]
    )
    mapped = phase2.evaluate_residual_model(
        result, bank.prepared, residual_data, rv6_predictions, "test"
    )
    return {key: float(mapped[key]) for key in (
        "correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return"
    )}


def npz_path(pred_dir: Path, arm: str, asset: str, seed: int | None) -> Path:
    suffix = "" if seed is None else f"__seed{seed}"
    return pred_dir / f"{arm}__{asset}{suffix}.npz"


def save_arrays(
    path: Path,
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    payload.update(
        {key: np.array(value) for key, value in meta.items()}
    )
    np.savez(path, **payload)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {
            key: np.asarray(data[key])
            for key in ("mu", "variance", "target", "end_time_ns")
        }


# --------------------------------------------------------------------------- #
# Collect stage
# --------------------------------------------------------------------------- #
def collect_asset(
    asset_key: str, pred_dir: Path, reuse: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train/collect every arm on one asset; returns (arrays, meta).

    arrays maps arm -> dict for references and (arm, seed) tuples for BNN
    arms.  meta carries guards, metrics, split sizes and loader notes; it
    is cached to predictions/cache__{asset}.json so --reuse can rebuild
    the analysis without retraining.
    """
    cache_path = pred_dir / f"cache__{asset_key}.json"
    needed = [npz_path(pred_dir, arm, asset_key, seed)
              for arm in BNN_ARMS for seed in SEEDS]
    needed += [npz_path(pred_dir, arm, asset_key, None) for arm in REFERENCE_ARMS]
    if reuse and cache_path.exists() and all(path.exists() for path in needed):
        meta = json.loads(cache_path.read_text())
        arrays: dict[Any, dict[str, np.ndarray]] = {}
        for arm in BNN_ARMS:
            for seed in SEEDS:
                arrays[(arm, seed)] = load_arrays(
                    npz_path(pred_dir, arm, asset_key, seed)
                )
        for arm in REFERENCE_ARMS:
            arrays[arm] = load_arrays(npz_path(pred_dir, arm, asset_key, None))
        meta["reused_cache"] = True
        print(f"  {asset_key}: reused cached predictions", flush=True)
        return arrays, meta

    spec = ASSET_SPECS[asset_key]
    started = time.perf_counter()
    market, loader_notes = phase5.load_market(spec)
    prepared = prepare_data(market, phase8.base_config())
    bank = phase8.DataBank(market, prepared)
    target_scale = float(prepared.normalizer.target_scale)
    print(
        f"  {asset_key}: splits train={len(prepared.train)} "
        f"validation={len(prepared.validation)} test={len(prepared.test)} "
        f"(loaded in {time.perf_counter() - started:.1f}s)",
        flush=True,
    )

    arrays = {}
    guards: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    # Deterministic references (guard: mine vs the exact package path).
    for arm_name, arm in REFERENCE_ARMS.items():
        if arm_name == "climatology":
            gaussian = fit_unconditional_gaussian(
                np.asarray(
                    prepared.normalizer.normalize_targets(prepared.train.targets),
                    dtype=np.float64,
                )
            )
            test_arrays = climatology_arrays(prepared, gaussian)
            unconditional = phase2.evaluate_unconditional(prepared)
            package = {
                key: float(unconditional["test"][key])
                for key in ("correlation", "gaussian_nll_normalized",
                            "gaussian_crps_raw_return")
            }
        else:
            arrays_by_split = rv_ols_arrays(market, prepared, arm["horizons"])
            test_arrays = arrays_by_split["test"]
            package_rows = phase8.fit_rv_ols(
                market.close, arm["horizons"], prepared
            )
            package = {
                key: float(package_rows["rows"]["test"][key])
                for key in ("correlation", "gaussian_nll_normalized",
                            "gaussian_crps_raw_return")
            }
        mine = metrics_from_arrays(test_arrays, target_scale)
        arrays[arm_name] = test_arrays
        guards[arm_name] = metric_guard(mine, package, arm_name)
        metrics[arm_name] = mine
        save_arrays(
            npz_path(pred_dir, arm_name, asset_key, None),
            test_arrays,
            {"arm": arm_name, "asset": asset_key, "seed": "deterministic"},
        )
        print(
            f"  {arm_name}: corr={mine['correlation']:.4f} "
            f"nll={mine['gaussian_nll_normalized']:.4f} "
            f"crps={mine['gaussian_crps_raw_return']:.4f} "
            f"(guard {guards[arm_name]['matches']})",
            flush=True,
        )

    # BNN arms x seeds (guard: arrays vs the exact phase-2/8 metric path).
    for arm_name, arm in BNN_ARMS.items():
        for seed in SEEDS:
            started = time.perf_counter()
            config = arm_config(arm, seed)
            if arm["kind"] == "raw":
                result = train_model(
                    config, bank.raw(arm["feature_set"]),
                    close=bank.market.close,
                )
            else:
                residual_data, _rv6_predictions, _ = bank.residual_vs(
                    arm["feature_set"], phase8.FEATURE_SETS["f12"]
                )
                result = train_model(
                    config, residual_data, close=bank.market.close
                )
            test_arrays = collect_bnn_test_arrays(result, bank, arm)
            mine = metrics_from_arrays(test_arrays, target_scale)
            package = package_test_metrics(result, bank, arm)
            arrays[(arm_name, seed)] = test_arrays
            key = f"{arm_name}__seed{seed}"
            guards[key] = metric_guard(mine, package, key)
            guards[key]["best_epoch"] = int(result.best_epoch)
            metrics.setdefault(arm_name, {})[str(seed)] = mine
            save_arrays(
                npz_path(pred_dir, arm_name, asset_key, seed),
                test_arrays,
                {
                    "arm": arm_name,
                    "asset": asset_key,
                    "seed": seed,
                    "best_epoch": int(result.best_epoch),
                },
            )
            print(
                f"  {arm_name} seed {seed}: corr={mine['correlation']:.4f} "
                f"nll={mine['gaussian_nll_normalized']:.4f} "
                f"crps={mine['gaussian_crps_raw_return']:.4f} "
                f"epoch={result.best_epoch} "
                f"({time.perf_counter() - started:.1f}s, "
                f"guard {guards[key]['matches']})",
                flush=True,
            )

    meta = {
        "asset": asset_key,
        "label": spec["label"],
        "loader_notes": loader_notes,
        "target_scale": target_scale,
        "split_sizes": {
            name: int(len(getattr(prepared, name)))
            for name in ("train", "validation", "test")
        },
        "guards": guards,
        "metrics": metrics,
        "reused_cache": False,
    }
    cache_path.write_text(json.dumps(sanitize(meta), indent=1))
    return arrays, meta


# --------------------------------------------------------------------------- #
# Paired block bootstrap
# --------------------------------------------------------------------------- #
def draw_indices(n_usable: int, block_size: int, rng: np.random.Generator):
    n_blocks = n_usable // block_size
    starts = rng.integers(0, n_blocks, size=n_blocks)
    offsets = np.arange(block_size)
    return (starts[:, None] * block_size + offsets[None, :]).reshape(-1)


def bootstrap_comparison(
    candidate_seeds: list[dict[str, np.ndarray]],
    reference: dict[str, np.ndarray],
    target_scale: float,
    block_size: int,
    n_draws: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Paired block bootstrap for one (comparison, asset).

    Every draw uses one shared index vector across candidate/reference and
    seeds; deltas are candidate - reference.  Returns per-draw delta
    matrices (n_draws, n_seeds) and the point deltas.
    """
    n = len(reference["target"])
    n_usable = (n // block_size) * block_size
    remainder = n - n_usable

    ref_nll = nll_per_example(
        reference["mu"], reference["variance"], reference["target"]
    )[:n_usable]
    ref_crps = crps_per_example(
        reference["mu"],
        reference["variance"],
        reference["target"],
        target_scale,
    )[:n_usable]
    ref_mu = reference["mu"][:n_usable]
    ref_target = reference["target"][:n_usable]

    cand_nll = np.stack(
        [
            nll_per_example(c["mu"], c["variance"], c["target"])[:n_usable]
            for c in candidate_seeds
        ]
    )
    cand_crps = np.stack(
        [
            crps_per_example(
                c["mu"], c["variance"], c["target"], target_scale
            )[:n_usable]
            for c in candidate_seeds
        ]
    )
    cand_mu = [c["mu"][:n_usable] for c in candidate_seeds]
    cand_target = [c["target"][:n_usable] for c in candidate_seeds]
    n_seeds = len(candidate_seeds)

    d_corr = np.empty((n_draws, n_seeds))
    d_nll = np.empty((n_draws, n_seeds))
    d_crps = np.empty((n_draws, n_seeds))
    for draw in range(n_draws):
        idx = draw_indices(n_usable, block_size, rng)
        ref_mu_b = ref_mu[idx]
        ref_target_b = ref_target[idx]
        ref_corr_b = pearson(ref_mu_b, ref_target_b)
        ref_nll_mean_b = float(ref_nll[idx].mean())
        ref_crps_mean_b = float(ref_crps[idx].mean())
        for seed in range(n_seeds):
            d_corr[draw, seed] = (
                pearson(cand_mu[seed][idx], cand_target[seed][idx])
                - ref_corr_b
            )
            d_nll[draw, seed] = (
                float(cand_nll[seed][idx].mean()) - ref_nll_mean_b
            )
            d_crps[draw, seed] = (
                float(cand_crps[seed][idx].mean()) - ref_crps_mean_b
            )

    point_corr = np.array(
        [
            pearson(cand_mu[s], cand_target[s]) - pearson(ref_mu, ref_target)
            for s in range(n_seeds)
        ]
    )
    point_nll = np.array(
        [
            float(cand_nll[s].mean() - ref_nll.mean())
            for s in range(n_seeds)
        ]
    )
    point_crps = np.array(
        [
            float(cand_crps[s].mean() - ref_crps.mean())
            for s in range(n_seeds)
        ]
    )
    return {
        "n_test": n,
        "n_usable": n_usable,
        "excluded_trailing_anchors": remainder,
        "n_blocks": n_usable // block_size,
        "draws": {"delta_corr": d_corr, "delta_nll": d_nll, "delta_crps": d_crps},
        "points": {
            "delta_corr": point_corr,
            "delta_nll": point_nll,
            "delta_crps": point_crps,
        },
    }


def bootstrap_pooled(
    per_asset: list[dict[str, Any]],
    block_size: int,
    n_draws: int,
    rng: np.random.Generator,
    *,
    synchronized: bool = False,
) -> dict[str, Any]:
    """Pooled bootstrap: concatenate per-asset resampled index vectors.

    Each draw gives every asset its own fresh block resample; the per-asset
    index vectors are concatenated (with the asset's anchor offset) into
    one pooled multiset; the pooled delta is candidate - reference on that
    multiset (losses: pooled mean difference; correlation: one Pearson over
    the concatenated pairs).  The per-draw delta is again the seed-mean.

    Units: pooled NLL and pooled CRPS are computed in NORMALIZED target
    units so the pooled loss deltas are unit-coherent across assets
    (per-asset deltas from :func:`bootstrap_comparison` keep raw-return
    CRPS units).  The per-example arrays are already normalized, and CRPS
    is positively homogeneous, so the normalized-unit CRPS is exactly
    ``crps_per_example(..., target_scale=1.0)``.  Pooled delta-CRPS values
    are therefore NOT comparable with the per-asset raw-unit ones (they
    differ by each asset's target_scale weighting).

    ``synchronized=True`` is an internal kernel switch: callers must first
    align complete calendar bins via :func:`bootstrap_pooled_synchronized`.
    """
    if synchronized and len({entry["n_usable"] for entry in per_asset}) != 1:
        raise ValueError("synchronized kernel requires equal calendar-aligned lengths")
    n_seeds = len(SEEDS)
    assets: list[dict[str, Any]] = []
    total_usable = 0
    excluded = 0
    for bootstrap in per_asset:
        usable = bootstrap["n_usable"]
        total_usable += usable
        excluded += bootstrap["excluded_trailing_anchors"]
        reference = bootstrap["arrays"]["reference"]
        candidate_seeds = bootstrap["arrays"]["candidate_seeds"]
        assets.append(
            {
                "ref_mu": reference["mu"][:usable],
                "ref_target": reference["target"][:usable],
                "ref_nll": nll_per_example(
                    reference["mu"], reference["variance"],
                    reference["target"],
                )[:usable],
                # Normalized target units for the pooled delta (scale 1.0
                # on the already-normalized arrays); the per-asset pass
                # keeps raw-return units by multiplying by target_scale.
                "ref_crps": crps_per_example(
                    reference["mu"], reference["variance"],
                    reference["target"], 1.0,
                )[:usable],
                "cand_mu": [c["mu"][:usable] for c in candidate_seeds],
                "cand_target": [c["target"][:usable] for c in candidate_seeds],
                "cand_nll": np.stack(
                    [
                        nll_per_example(
                            c["mu"], c["variance"], c["target"]
                        )[:usable]
                        for c in candidate_seeds
                    ]
                ),
                "cand_crps": np.stack(
                    [
                        crps_per_example(
                            c["mu"], c["variance"], c["target"], 1.0
                        )[:usable]
                        for c in candidate_seeds
                    ]
                ),
                "usable": usable,
            }
        )
    offsets = np.cumsum([0] + [entry["usable"] for entry in assets][:-1])
    del offsets  # pooling slices each asset with its own local chunk

    d_corr = np.empty((n_draws, n_seeds))
    d_nll = np.empty((n_draws, n_seeds))
    d_crps = np.empty((n_draws, n_seeds))
    for draw in range(n_draws):
        if synchronized:
            shared = draw_indices(assets[0]["usable"], block_size, rng)
            local_chunks = [shared] * len(assets)
        else:
            local_chunks = [
                draw_indices(entry["usable"], block_size, rng) for entry in assets
            ]
        ref_mu_pool = [
            entry["ref_mu"][chunk]
            for entry, chunk in zip(assets, local_chunks)
        ]
        ref_target_pool = [
            entry["ref_target"][chunk]
            for entry, chunk in zip(assets, local_chunks)
        ]
        cand_mu_pool = [
            [entry["cand_mu"][seed][chunk] for entry, chunk in
             zip(assets, local_chunks)]
            for seed in range(n_seeds)
        ]
        cand_target_pool = [
            [entry["cand_target"][seed][chunk] for entry, chunk in
             zip(assets, local_chunks)]
            for seed in range(n_seeds)
        ]
        ref_nll_sum = sum(
            float(entry["ref_nll"][chunk].sum())
            for entry, chunk in zip(assets, local_chunks)
        )
        ref_crps_sum = sum(
            float(entry["ref_crps"][chunk].sum())
            for entry, chunk in zip(assets, local_chunks)
        )
        ref_corr = pearson(
            np.concatenate(ref_mu_pool), np.concatenate(ref_target_pool)
        )
        for seed in range(n_seeds):
            cand_nll_sum = sum(
                float(entry["cand_nll"][seed][chunk].sum())
                for entry, chunk in zip(assets, local_chunks)
            )
            cand_crps_sum = sum(
                float(entry["cand_crps"][seed][chunk].sum())
                for entry, chunk in zip(assets, local_chunks)
            )
            d_corr[draw, seed] = (
                pearson(
                    np.concatenate(cand_mu_pool[seed]),
                    np.concatenate(cand_target_pool[seed]),
                )
                - ref_corr
            )
            d_nll[draw, seed] = (cand_nll_sum - ref_nll_sum) / total_usable
            d_crps[draw, seed] = (cand_crps_sum - ref_crps_sum) / total_usable

    # Point deltas on the full usable test sets, pooled the same way.
    ref_corr_point = pearson(
        np.concatenate([entry["ref_mu"] for entry in assets]),
        np.concatenate([entry["ref_target"] for entry in assets]),
    )
    ref_nll_total = sum(float(entry["ref_nll"].sum()) for entry in assets)
    ref_crps_total = sum(float(entry["ref_crps"].sum()) for entry in assets)
    point_corr = np.array(
        [
            pearson(
                np.concatenate([entry["cand_mu"][seed] for entry in assets]),
                np.concatenate(
                    [entry["cand_target"][seed] for entry in assets]
                ),
            )
            - ref_corr_point
            for seed in range(n_seeds)
        ]
    )
    point_nll = np.array(
        [
            (
                sum(float(entry["cand_nll"][seed].sum()) for entry in assets)
                - ref_nll_total
            )
            / total_usable
            for seed in range(n_seeds)
        ]
    )
    point_crps = np.array(
        [
            (
                sum(float(entry["cand_crps"][seed].sum()) for entry in assets)
                - ref_crps_total
            )
            / total_usable
            for seed in range(n_seeds)
        ]
    )
    return {
        "n_test_pooled": total_usable + excluded,
        "n_usable_pooled": total_usable,
        "excluded_trailing_anchors": excluded,
        "draws": {"delta_corr": d_corr, "delta_nll": d_nll, "delta_crps": d_crps},
        "points": {
            "delta_corr": point_corr,
            "delta_nll": point_nll,
            "delta_crps": point_crps,
        },
    }


def bootstrap_pooled_synchronized(
    per_asset: list[dict[str, Any]],
    block_size: int,
    n_draws: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Prospective only: share calendar-block draws across all assets.

    Future uncertainty statements must pre-register synchronized pooling;
    recorded rows keep independent pooling with the dependence caveat
    (see docs/leaderboard.md).

    Saved phase-15 anchors are NOT aligned: BTC/ETH and BTC/DOGE have no
    identical end_time_ns, despite overlapping dates. Bin on the UTC Unix
    epoch grid with width block_size * anchor cadence (10 * 549 minutes
    for phase 15). Retain only bins containing block_size anchors in EVERY
    asset. This excludes partial boundary bins and non-common exposure;
    gaps/irregular cadence are rejected rather than silently interpolated.
    Within each selected bin keep each asset's own chronological anchors.
    Loss deltas are computed per asset on the same drawn bins then pooled
    with equal anchor weights; correlation retains the historical pooled
    Pearson estimand, not an average of asset correlations.
    """
    if not per_asset or block_size < 1:
        raise ValueError("need assets and a positive block_size")
    calendars = []
    cadence = None
    common = None
    for entry in per_asset:
        arrays = entry["arrays"]
        times = np.asarray(arrays["reference"]["end_time_ns"], dtype=np.int64)
        diffs = np.diff(times)
        if len(diffs) == 0 or diffs[0] <= 0 or not np.all(diffs == diffs[0]):
            raise ValueError("synchronized pooling requires regular increasing anchors")
        if cadence is None:
            cadence = int(diffs[0])
        if not np.all(diffs == cadence):
            raise ValueError("assets must have the same anchor cadence")
        for candidate in arrays["candidate_seeds"]:
            if not np.array_equal(candidate["end_time_ns"], times):
                raise ValueError("candidate/reference timestamps must match within asset")
        bins = times // (block_size * cadence)
        ids, counts = np.unique(bins, return_counts=True)
        complete = ids[counts == block_size]
        common = complete if common is None else np.intersect1d(common, complete)
        calendars.append((times, bins))
    if common is None or len(common) < 2:
        raise ValueError("need at least two common complete calendar bins")
    aligned = []
    for entry, (times, bins) in zip(per_asset, calendars):
        idx = np.flatnonzero(np.isin(bins, common))
        arrays = entry["arrays"]
        # Only numeric prediction fields are needed by bootstrap_pooled.
        def subset(prediction):
            return {key: prediction[key][idx] for key in ("mu", "variance", "target")}
        aligned.append({
            "n_usable": len(idx),
            "excluded_trailing_anchors": len(times) - len(idx),
            "arrays": {
                "reference": subset(arrays["reference"]),
                "candidate_seeds": [subset(c) for c in arrays["candidate_seeds"]],
            },
        })
    result = bootstrap_pooled(aligned, block_size, n_draws, rng, synchronized=True)
    result["calendar_alignment"] = {
        "grid_origin_ns": 0,
        "bin_width_ns": block_size * cadence,
        "common_complete_bins": common.tolist(),
        "excluded_anchors_per_asset": [e["excluded_trailing_anchors"] for e in aligned],
    }
    return result


def selfcheck_synchronized_pooling() -> dict[str, float]:
    """Deterministic synthetic positively correlated loss check; writes nothing."""
    rng = np.random.default_rng(905)
    block_size, n_blocks, n_draws = 4, 80, 1000
    shared = rng.normal(size=n_blocks)
    per_asset = []
    for asset_index in range(2):
        target = rng.normal(size=block_size * n_blocks)
        reference = {"mu": target * 0.2, "variance": np.ones(len(target)),
                     "target": target,
                     "end_time_ns": np.arange(len(target), dtype=np.int64) * 10 + asset_index * 3}
        # The same block-level shock drives both assets' Gaussian loss changes.
        loss = np.repeat(1.0 + 0.4 * shared + 0.05 * rng.normal(size=n_blocks), block_size)
        candidate = dict(reference, mu=target + np.sqrt(2 * np.maximum(loss, 0.01)))
        per_asset.append({"n_usable": len(target), "excluded_trailing_anchors": 0,
                          "arrays": {"reference": reference,
                                     "candidate_seeds": [candidate] * len(SEEDS)}})
    independent = bootstrap_pooled(per_asset, block_size, n_draws, np.random.default_rng(17))
    synchronized = bootstrap_pooled_synchronized(
        per_asset, block_size, n_draws, np.random.default_rng(17)
    )
    repeat = bootstrap_pooled_synchronized(
        per_asset, block_size, n_draws, np.random.default_rng(17)
    )
    for metric in synchronized["draws"]:
        assert np.array_equal(synchronized["draws"][metric], repeat["draws"][metric])
    ind = independent["draws"]["delta_nll"].mean(axis=1)
    sync = synchronized["draws"]["delta_nll"].mean(axis=1)
    ind_width = float(np.diff(np.percentile(ind, [2.5, 97.5]))[0])
    sync_width = float(np.diff(np.percentile(sync, [2.5, 97.5]))[0])
    assert sync_width > ind_width
    assert sync.var() > ind.var()
    return {"independent_ci_width": ind_width, "synchronized_ci_width": sync_width,
            "variance_ratio": float(sync.var() / ind.var())}


def summarize_delta(
    draws: np.ndarray, points: np.ndarray, favor_negative: bool
) -> dict[str, Any]:
    """Summaries for one delta metric.

    Reports the per-seed point deltas (mean and std over seeds), the
    seed-MEAN delta and its bootstrap CI (percentiles of the per-draw
    seed-averaged delta), and the per-seed CIs -- both levels stated.
    """
    seed_mean_draws = draws.mean(axis=1)
    ci = np.percentile(seed_mean_draws, [2.5, 97.5])
    per_seed_ci = np.percentile(draws, [2.5, 97.5], axis=0)
    if favor_negative:
        favor_mean = float(np.mean(seed_mean_draws < 0.0))
        favor_seeds = [float(np.mean(draws[:, s] < 0.0)) for s in range(draws.shape[1])]
    else:
        favor_mean = float(np.mean(seed_mean_draws > 0.0))
        favor_seeds = [float(np.mean(draws[:, s] > 0.0)) for s in range(draws.shape[1])]
    return {
        "point_delta_per_seed": points.tolist(),
        "point_delta_seed_mean": float(points.mean()),
        "point_delta_seed_std": float(points.std(ddof=1)) if len(points) > 1 else 0.0,
        "seed_mean_ci95": [float(ci[0]), float(ci[1])],
        "per_seed_ci95": [[float(lo), float(hi)] for lo, hi in per_seed_ci.T],
        "fraction_favoring_candidate_seed_mean_draws": favor_mean,
        "fraction_favoring_candidate_per_seed": favor_seeds,
        "n_draws": int(draws.shape[0]),
    }


def run_bootstrap(
    arrays_by_asset: dict[str, dict[Any, dict[str, np.ndarray]]],
    target_scales: dict[str, float],
    asset_keys: list[str],
    pooling: str = "independent",
) -> dict[str, Any]:
    if pooling not in ("independent", "synchronized"):
        raise ValueError(f"unknown pooling: {pooling}")
    comparisons: dict[str, Any] = {}
    rule_applications: dict[str, Any] = {}
    for comp_index, (candidate, reference) in enumerate(COMPARISONS):
        per_asset_results: dict[str, Any] = {}
        pooled_inputs = []
        for asset_index, asset in enumerate(asset_keys):
            arrays = arrays_by_asset[asset]
            scale = target_scales[asset]
            candidate_seeds = [arrays[(candidate, seed)] for seed in SEEDS]
            rng = np.random.default_rng(
                [BOOTSTRAP_MASTER_SEED, comp_index, asset_index]
            )
            bootstrap = bootstrap_comparison(
                candidate_seeds,
                arrays[reference],
                scale,
                BLOCK_SIZE,
                N_DRAWS,
                rng,
            )
            # Keep the raw arrays for the pooled pass (dropped afterwards).
            bootstrap["arrays"] = {
                "candidate_seeds": candidate_seeds,
                "reference": arrays[reference],
            }
            pooled_inputs.append(bootstrap)
            per_asset_results[asset] = {
                "delta_corr": summarize_delta(
                    bootstrap["draws"]["delta_corr"],
                    bootstrap["points"]["delta_corr"],
                    favor_negative=False,
                ),
                "delta_nll": summarize_delta(
                    bootstrap["draws"]["delta_nll"],
                    bootstrap["points"]["delta_nll"],
                    favor_negative=True,
                ),
                "delta_crps": summarize_delta(
                    bootstrap["draws"]["delta_crps"],
                    bootstrap["points"]["delta_crps"],
                    favor_negative=True,
                ),
            }
            print(
                f"  {candidate} vs {reference} [{asset}]: "
                f"dNLL seed-mean {per_asset_results[asset]['delta_nll']['point_delta_seed_mean']:+.4f} "
                f"CI [{per_asset_results[asset]['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
                f"{per_asset_results[asset]['delta_nll']['seed_mean_ci95'][1]:+.4f}]",
                flush=True,
            )
        rng = np.random.default_rng(
            [BOOTSTRAP_MASTER_SEED, comp_index, POOLED_STREAM_KEY]
        )
        pool = bootstrap_pooled_synchronized if pooling == "synchronized" else bootstrap_pooled
        pooled = pool(pooled_inputs, BLOCK_SIZE, N_DRAWS, rng)
        pooled_summary = {
            "delta_corr": summarize_delta(
                pooled["draws"]["delta_corr"],
                pooled["points"]["delta_corr"],
                favor_negative=False,
            ),
            "delta_nll": summarize_delta(
                pooled["draws"]["delta_nll"],
                pooled["points"]["delta_nll"],
                favor_negative=True,
            ),
            "delta_crps": summarize_delta(
                pooled["draws"]["delta_crps"],
                pooled["points"]["delta_crps"],
                favor_negative=True,
            ),
        }
        print(
            f"  {candidate} vs {reference} [pooled]: "
            f"dNLL CI [{pooled_summary['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
            f"{pooled_summary['delta_nll']['seed_mean_ci95'][1]:+.4f}]",
            flush=True,
        )
        name = f"{candidate}_vs_{reference}"
        comparisons[name] = {
            "candidate": candidate,
            "reference": reference,
            "per_asset": per_asset_results,
            "pooled": pooled_summary,
            **({"calendar_alignment": pooled["calendar_alignment"]}
               if pooling == "synchronized" else {}),
        }
        rule_applications[name] = rule_verdict(
            candidate, reference, per_asset_results, pooled_summary
        )
    return {"comparisons": comparisons, "rule_applications": rule_applications}


# --------------------------------------------------------------------------- #
# Frozen decision rule
# --------------------------------------------------------------------------- #
def rule_verdict(
    candidate: str,
    reference: str,
    per_asset: dict[str, Any],
    pooled: dict[str, Any],
) -> dict[str, Any]:
    nll_ci = pooled["delta_nll"]["seed_mean_ci95"]
    excludes_zero_in_favor = bool(nll_ci[1] < 0.0)
    corr_lowers = {
        asset: per_asset[asset]["delta_corr"]["seed_mean_ci95"][0]
        for asset in per_asset
    }
    corr_gate = bool(all(value > -0.01 for value in corr_lowers.values()))
    return {
        "rule": DECISION_RULE,
        "pooled_delta_nll_ci95": nll_ci,
        "pooled_delta_nll_excludes_zero_in_candidate_favor": excludes_zero_in_favor,
        "per_asset_delta_corr_ci_lower": corr_lowers,
        "delta_corr_gate_passes_on_every_asset": corr_gate,
        "candidate_replaces_incumbent": bool(
            excludes_zero_in_favor and corr_gate
        ),
        "incumbent": (
            "rv6_ols (point forecasts)"
            if reference == "rv6_ols"
            else (
                "n/a -- climatology is the uncertainty straw man, not an "
                "incumbent; a pass certifies the raw_f10 uncertainty claim"
            )
            if reference == "climatology"
            else "n/a (diagnostic comparison; the rule is evaluated for "
            "reporting only)",
        ),
        "note": (
            "delta = candidate - reference; 'in the candidate's favor' for "
            "NLL/CRPS means the CI lies below zero, for correlation above "
            "zero. The -0.01 correlation guard uses per-asset seed-mean CIs."
        ),
    }


# --------------------------------------------------------------------------- #
# Leaderboard rows + frozen document
# --------------------------------------------------------------------------- #
def fmt_ci(bounds: list[float], digits: int = 4) -> str:
    return f"[{bounds[0]:+.{digits}f}, {bounds[1]:+.{digits}f}]"


def leaderboard_rows(
    metas: dict[str, dict[str, Any]],
    bootstrap: dict[str, Any],
    date: str,
    asset_keys: list[str],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for asset in asset_keys:
        meta = metas[asset]
        metrics = meta["metrics"]
        for arm in ARM_ORDER:
            entry: dict[str, Any] = {
                "arm": arm,
                "asset": asset,
                "kind": "bnn" if arm in BNN_ARMS else "deterministic_reference",
                "date": date,
                "artifact": (
                    f"results/phase15/predictions/{arm}__{asset}__seed*.npz"
                    if arm in BNN_ARMS
                    else f"results/phase15/predictions/{arm}__{asset}.npz"
                ),
            }
            if arm in BNN_ARMS:
                per_seed = metrics[arm]
                for metric in (
                    "correlation",
                    "gaussian_nll_normalized",
                    "gaussian_crps_raw_return",
                ):
                    values = np.array(
                        [per_seed[str(seed)][metric] for seed in SEEDS]
                    )
                    entry[metric] = {
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)),
                        "per_seed": values.tolist(),
                    }
            else:
                for metric in (
                    "correlation",
                    "gaussian_nll_normalized",
                    "gaussian_crps_raw_return",
                ):
                    entry[metric] = {"value": float(metrics[arm][metric])}
            for name, comparison in bootstrap["comparisons"].items():
                if comparison["candidate"] != arm:
                    continue
                application = bootstrap["rule_applications"][name]
                entry.setdefault("bootstrap_ci", {})[name] = {
                    "pooled_delta_nll_ci95": application[
                        "pooled_delta_nll_ci95"
                    ],
                    "per_asset_delta_corr_ci_lower": application[
                        "per_asset_delta_corr_ci_lower"
                    ][asset],
                }
            rows.append(entry)
    return {
        "experiment": "phase15_leaderboard_rows",
        "date": date,
        "decision_rule": DECISION_RULE,
        "incumbents": {
            "point_forecasts": "rv6_ols",
            "uncertainty_claims": "raw_f10",
        },
        "rows": rows,
        "rule_applications": bootstrap["rule_applications"],
        "claims": claim_verdicts(bootstrap),
    }


def claim_verdicts(bootstrap: dict[str, Any]) -> dict[str, Any]:
    """The two standing claims, honestly quantified."""
    tie = bootstrap["rule_applications"]["residual_rv6_vs_rv6_ols"]
    uncertainty = bootstrap["rule_applications"]["raw_f10_vs_climatology"]
    tie_d = bootstrap["comparisons"]["residual_rv6_vs_rv6_ols"]
    unc_d = bootstrap["comparisons"]["raw_f10_vs_climatology"]
    tie_nll = tie_d["pooled"]["delta_nll"]["point_delta_seed_mean"]
    tie_corr = tie_d["pooled"]["delta_corr"]["point_delta_seed_mean"]
    unc_nll = unc_d["pooled"]["delta_nll"]["point_delta_seed_mean"]
    nll_gate = tie["pooled_delta_nll_excludes_zero_in_candidate_favor"]
    corr_gate = tie["delta_corr_gate_passes_on_every_asset"]
    if tie["candidate_replaces_incumbent"]:
        tie_reading = (
            "Both gates pass: residual_rv6 replaces rv6_ols as the point "
            "incumbent."
        )
    elif not nll_gate and not corr_gate:
        tie_reading = (
            "Both gates fail: the pooled delta-NLL CI does not exclude "
            "zero in the candidate's favor AND the delta-corr gate fails "
            "on at least one asset, so the 'tie' cannot be claimed as a "
            "win -- the point incumbent is unchanged."
        )
    elif not nll_gate:
        tie_reading = (
            "The pooled delta-NLL CI does not exclude zero in the "
            "candidate's favor, but the delta-corr gate passes; the rule "
            "says the incumbent stays."
        )
    else:
        tie_reading = (
            "The pooled delta-NLL CI excludes zero in the OLS's favor "
            "(the BNN is measurably WORSE on points), so the 'tie' claim "
            "is dead and rv6_ols stays the point incumbent."
        )
    return {
        "residual_rv6_ties_rv6_ols_on_points": {
            "verdict": (
                "SURVIVES" if tie["candidate_replaces_incumbent"] else "FAILS"
            ),
            "pooled_seed_mean_delta_nll": tie_nll,
            "pooled_seed_mean_delta_corr": tie_corr,
            "pooled_delta_nll_ci95": tie["pooled_delta_nll_ci95"],
            "per_asset_delta_corr_ci_lower": tie[
                "per_asset_delta_corr_ci_lower"
            ],
            "pooled_delta_nll_excludes_zero_in_candidate_favor": nll_gate,
            "delta_corr_gate_passes_on_every_asset": corr_gate,
            "reading": tie_reading,
        },
        "raw_f10_beats_climatology_on_uncertainty": {
            "verdict": (
                "SURVIVES" if uncertainty["candidate_replaces_incumbent"]
                else "FAILS"
            ),
            "pooled_seed_mean_delta_nll": unc_nll,
            "pooled_delta_nll_ci95": uncertainty["pooled_delta_nll_ci95"],
            "per_asset_delta_corr_ci_lower": uncertainty[
                "per_asset_delta_corr_ci_lower"
            ],
            "per_asset_delta_nll_ci95": {
                asset: bootstrap["comparisons"]["raw_f10_vs_climatology"][
                    "per_asset"
                ][asset]["delta_nll"]["seed_mean_ci95"]
                for asset in bootstrap["comparisons"][
                    "raw_f10_vs_climatology"
                ]["per_asset"]
            },
            "pooled_delta_nll_excludes_zero_in_candidate_favor": uncertainty[
                "pooled_delta_nll_excludes_zero_in_candidate_favor"
            ],
            "delta_corr_gate_passes_on_every_asset": uncertainty[
                "delta_corr_gate_passes_on_every_asset"
            ],
            "reading": (
                "The rule is evaluated against the climatology straw man "
                "(not an incumbency change): pass = the per-example sigma "
                "carries real uncertainty information beyond a constant "
                "train-variance Gaussian. The pooled pass can be carried "
                "by a subset of assets; per-asset delta-NLL CIs above say "
                "exactly where the sigma beats the climatology."
            ),
        },
    }


def write_leaderboard_doc(
    doc_path: Path,
    metas: dict[str, dict[str, Any]],
    bootstrap: dict[str, Any],
    rows: dict[str, Any],
    reproduction: dict[str, Any],
    asset_keys: list[str],
    environment: dict[str, Any],
    wall_seconds: float,
    pooling: str = "independent",
) -> None:
    date = rows["date"]
    lines: list[str] = []
    lines.append("# Leaderboard (FROZEN pre-registration)")
    lines.append("")
    lines.append(
        "This file is the project's pre-registered decision record. The "
        "rule below was frozen before the first bootstrap intervals were "
        "computed (phase 15); later phases append rows and never re-read "
        "grid tests into the decision."
    )
    lines.append("")
    lines.append("## Decision rule (verbatim, frozen)")
    lines.append("")
    lines.append(f"> {DECISION_RULE}")
    lines.append("")
    lines.append(
        "Mechanics: 10-anchor blocks of consecutive test anchors "
        "(10 x 549 one-minute bars ~ 3.8 days), B = 2000 paired resamples, "
        "deltas = candidate - reference; the CI is the percentile interval "
        "of the per-draw seed-mean delta (per-seed CIs are in "
        "results/phase15/bootstrap.json). Pooling concatenates per-asset "
        "resampled block indices into one anchor multiset per draw. "
        "'In the candidate's favor' for NLL/CRPS = CI below zero; the "
        "correlation gate uses per-asset delta-corr CI lower bounds."
    )
    lines.append("")
    if pooling == "synchronized":
        lines.append(
            "PROSPECTIVE ONLY: pooled CIs use synchronized UTC-epoch calendar "
            "bins on common complete exposure, not the historical independent "
            "asset resampling. Future uncertainty statements must pre-register "
            "this pooling choice; recorded rows are unchanged (dependence "
            "caveat: docs/leaderboard.md). See bootstrap.json for alignment."
        )
        lines.append("")
    lines.append("## Leaderboard")
    lines.append("")
    lines.append(
        "Seed-mean +- seed-std over seeds 0/1/2 (deterministic references: "
        "single value). NLL in normalized target units, CRPS in raw-return "
        "units."
    )
    lines.append("")
    lines.append("| arm | asset | corr | NLL | CRPS | delta-CIs (as candidate) | date | artifact |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in rows["rows"]:
        if row["kind"] == "bnn":
            corr = f"{row['correlation']['mean']:.4f} +- {row['correlation']['std']:.4f}"
            nll = f"{row['gaussian_nll_normalized']['mean']:.4f} +- {row['gaussian_nll_normalized']['std']:.4f}"
            crps = (
                f"{row['gaussian_crps_raw_return']['mean']:.4f} +- "
                f"{row['gaussian_crps_raw_return']['std']:.4f}"
            )
        else:
            corr = f"{row['correlation']['value']:.4f}"
            nll = f"{row['gaussian_nll_normalized']['value']:.4f}"
            crps = f"{row['gaussian_crps_raw_return']['value']:.4f}"
        ci_bits = []
        for name, entry in row.get("bootstrap_ci", {}).items():
            ci_bits.append(
                f"{name}: dNLL {fmt_ci(entry['pooled_delta_nll_ci95'])}, "
                f"dcorr-lo (this asset) {entry['per_asset_delta_corr_ci_lower']:+.4f}"
            )
        ci_text = "<br>".join(ci_bits) if ci_bits else "-"
        lines.append(
            f"| {row['arm']} | {row['asset']} | {corr} | {nll} | {crps} | "
            f"{ci_text} | {row['date']} | `{row['artifact']}` |"
        )
    lines.append("")
    lines.append("## Comparison intervals (pooled + per asset)")
    lines.append("")
    for name, comparison in bootstrap["comparisons"].items():
        pooled = comparison["pooled"]
        lines.append(f"### {name.replace('_', ' ')}")
        lines.append("")
        lines.append(
            f"- pooled: dNLL seed-mean "
            f"{pooled['delta_nll']['point_delta_seed_mean']:+.4f} "
            f"(95% CI {fmt_ci(pooled['delta_nll']['seed_mean_ci95'])}), "
            f"P[favors candidate] "
            f"{pooled['delta_nll']['fraction_favoring_candidate_seed_mean_draws']:.3f}; "
            f"dcorr seed-mean "
            f"{pooled['delta_corr']['point_delta_seed_mean']:+.4f} "
            f"(95% CI {fmt_ci(pooled['delta_corr']['seed_mean_ci95'])}); "
            f"dCRPS (normalized units) seed-mean "
            f"{pooled['delta_crps']['point_delta_seed_mean']:+.4f} "
            f"(95% CI {fmt_ci(pooled['delta_crps']['seed_mean_ci95'])})"
        )
        for asset in asset_keys:
            block = comparison["per_asset"][asset]
            lines.append(
                f"- {asset}: dNLL "
                f"{block['delta_nll']['point_delta_seed_mean']:+.4f} "
                f"(95% CI {fmt_ci(block['delta_nll']['seed_mean_ci95'])}), "
                f"dcorr "
                f"{block['delta_corr']['point_delta_seed_mean']:+.4f} "
                f"(95% CI {fmt_ci(block['delta_corr']['seed_mean_ci95'])})"
            )
        lines.append("")
    lines.append("## Standing claims through the rule")
    lines.append("")
    claims = rows["claims"]
    tie = claims["residual_rv6_ties_rv6_ols_on_points"]
    lines.append(
        f"1. \"residual-RV6 ties RV6 OLS on points\" -> **{tie['verdict']}**. "
        f"Pooled seed-mean dNLL {tie['pooled_seed_mean_delta_nll']:+.4f} "
        f"(95% CI {fmt_ci(tie['pooled_delta_nll_ci95'])}), pooled dcorr "
        f"{tie['pooled_seed_mean_delta_corr']:+.4f} "
        f"(NLL gate in candidate's favor: "
        f"{tie['pooled_delta_nll_excludes_zero_in_candidate_favor']}; "
        f"delta-corr gate on every asset: "
        f"{tie['delta_corr_gate_passes_on_every_asset']}). "
        + tie["reading"]
    )
    lines.append("")
    unc = claims["raw_f10_beats_climatology_on_uncertainty"]
    unc_gate = all(
        v > -0.01 for v in unc["per_asset_delta_corr_ci_lower"].values()
    )

    def asset_nll_verdict(ci: list[float]) -> str:
        if ci[1] < 0.0:
            return "FAVORS"
        if ci[0] > 0.0:
            return "DISFAVORS"
        return "COVERS 0"

    per_asset_text = ", ".join(
        f"{asset} {asset_nll_verdict(ci)} ({fmt_ci(ci)})"
        for asset, ci in unc["per_asset_delta_nll_ci95"].items()
    )
    lines.append(
        f"2. \"raw f10's per-example sigma beats climatology\" -> "
        f"**{unc['verdict']}** by the pooled rule (dNLL CI "
        f"{fmt_ci(unc['pooled_delta_nll_ci95'])}, corr gate {unc_gate}), "
        f"but the pass is NOT uniform: per-asset delta-NLL CIs -- "
        f"{per_asset_text}. " + unc["reading"]
    )
    lines.append("")
    lines.append("## Incumbents after phase 15")
    lines.append("")
    point = bootstrap["rule_applications"]["residual_rv6_vs_rv6_ols"]
    lines.append(
        f"- Point forecasts: rv6_ols "
        f"(replacement attempted by residual_rv6 -> "
        f"{'replaced' if point['candidate_replaces_incumbent'] else 'incumbent holds'})."
    )
    lines.append(
        "- Uncertainty claims: raw_f10 (the phase-15 evidence is the "
        "climatology comparison above; the incumbency is unchanged by "
        "construction here)."
    )
    lines.append("")
    lines.append("## Wiring proof (BTC reproduction gate)")
    lines.append("")
    if "btc" in asset_keys:
        for arm in ("raw_f6", "residual_rv6", "rv6_ols"):
            block = reproduction[arm]
            lines.append(
                f"- {arm}: {block['statement']} (all matched: "
                f"{block['all_matched']})."
            )
    else:
        lines.append(
            "- BTC not part of this run; the reproduction gate lives in "
            "results/phase15/bootstrap.json of the full run."
        )
    lines.append("")
    guards_ok = all(
        guard["matches"]
        for meta in metas.values()
        for guard in meta["guards"].values()
    )
    lines.append(
        f"Array-vs-package metric guards: all matched = {guards_ok} "
        f"(tolerance {GUARD_ATOL:g}); per-cell diffs in "
        "results/phase15/predictions/cache__*.json."
    )
    lines.append("")
    lines.append(
        f"Run: {date}, seeds {list(SEEDS)}, B = {N_DRAWS} draws, "
        f"block = {BLOCK_SIZE} anchors, wall {wall_seconds:.0f}s, "
        f"numpy {environment['numpy']}, torch {environment['torch']}."
    )
    lines.append("")
    doc_path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", default=",".join(ASSET_KEYS),
        help="comma-separated asset keys (default: all four)",
    )
    parser.add_argument(
        "--stages", nargs="+", default=("collect", "analyze"),
        choices=("collect", "analyze"),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--selfcheck", action="store_true", help="synthetic check only; no output files")
    parser.add_argument(
        "--pooling", choices=("independent", "synchronized"), default="independent",
        help=("synchronized: prospective only — future uncertainty statements must "
              "pre-register synchronized pooling; recorded rows keep independent pooling "
              "with the dependence caveat (see docs/leaderboard.md)"),
    )
    parser.add_argument(
        "--reuse", action="store_true",
        help="reuse cached per-example predictions when present",
    )
    args = parser.parse_args()
    if args.selfcheck:
        print(json.dumps(selfcheck_synchronized_pooling(), sort_keys=True))
        return 0
    asset_keys = [key.strip() for key in args.assets.split(",") if key.strip()]
    unknown = [key for key in asset_keys if key not in ASSET_SPECS]
    if unknown:
        raise SystemExit(f"unknown assets: {unknown}")
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    doc_path = args.doc if args.doc.is_absolute() else REPO_ROOT / args.doc
    if args.pooling == "synchronized" and (
        out_dir.resolve().is_relative_to(DEFAULT_OUT.resolve())
        or doc_path.resolve() == DEFAULT_DOC.resolve()
    ):
        parser.error("prospective synchronized runs require separate --out and --doc paths")
    pred_dir = out_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    overall_started = time.perf_counter()
    provenance_start = provenance_snapshot()

    metas: dict[str, dict[str, Any]] = {}
    arrays_by_asset: dict[str, dict[Any, dict[str, np.ndarray]]] = {}
    if "collect" in args.stages:
        for asset in asset_keys:
            arrays, meta = collect_asset(asset, pred_dir, args.reuse)
            metas[asset] = meta
            arrays_by_asset[asset] = arrays
    else:
        for asset in asset_keys:
            cache_path = pred_dir / f"cache__{asset}.json"
            if not cache_path.exists():
                raise SystemExit(
                    f"analyze needs {cache_path}; run the collect stage first"
                )
            metas[asset] = json.loads(cache_path.read_text())
            arrays: dict[Any, dict[str, np.ndarray]] = {}
            for arm in BNN_ARMS:
                for seed in SEEDS:
                    arrays[(arm, seed)] = load_arrays(
                        npz_path(pred_dir, arm, asset, seed)
                    )
            for arm in REFERENCE_ARMS:
                arrays[arm] = load_arrays(
                    npz_path(pred_dir, arm, asset, None)
                )
            arrays_by_asset[asset] = arrays

    if "analyze" not in args.stages:
        print(f"collect done in {time.perf_counter() - overall_started:.1f}s")
        return 0

    target_scales = {
        asset: metas[asset]["target_scale"] for asset in asset_keys
    }
    print("bootstrap:", flush=True)
    bootstrap = run_bootstrap(arrays_by_asset, target_scales, asset_keys, args.pooling)

    # BTC reproduction gate (published per-seed/mean values).
    reproduction: dict[str, Any] = {}
    if "btc" in metas:
        btc_metrics = metas["btc"]["metrics"]

        def per_seed_mean(arm: str, metric: str) -> float:
            return float(
                np.mean([btc_metrics[arm][str(s)][metric] for s in SEEDS])
            )

        def per_seed_std(arm: str, metric: str) -> float:
            return float(
                np.std([btc_metrics[arm][str(s)][metric] for s in SEEDS],
                       ddof=1)
            )

        reproduction["raw_f6"] = {
            "statement": (
                "raw f6 3-seed mean corr/NLL vs published "
                f"({PUBLISHED_BTC['raw_f6']['correlation_mean']:.4f}/"
                f"{PUBLISHED_BTC['raw_f6']['gaussian_nll_normalized_mean']:.4f})"
            ),
            "corr": {
                "observed": per_seed_mean("raw_f6", "correlation"),
                "published": PUBLISHED_BTC["raw_f6"]["correlation_mean"],
            },
            "nll": {
                "observed": per_seed_mean(
                    "raw_f6", "gaussian_nll_normalized"
                ),
                "published": PUBLISHED_BTC["raw_f6"][
                    "gaussian_nll_normalized_mean"
                ],
            },
        }
        reproduction["raw_f6"]["all_matched"] = bool(
            abs(
                reproduction["raw_f6"]["corr"]["observed"]
                - reproduction["raw_f6"]["corr"]["published"]
            )
            <= GUARD_ATOL
            and abs(
                reproduction["raw_f6"]["nll"]["observed"]
                - reproduction["raw_f6"]["nll"]["published"]
            )
            <= GUARD_ATOL
        )
        reproduction["residual_rv6"] = {
            "statement": (
                "residual-RV6 3-seed mean corr/NLL (and corr std) vs "
                "published (0.6784 +- 0.0105 / 0.9999)"
            ),
            "corr": {
                "observed": per_seed_mean("residual_rv6", "correlation"),
                "published": PUBLISHED_BTC["residual_rv6"]["correlation_mean"],
            },
            "corr_std": {
                "observed": per_seed_std("residual_rv6", "correlation"),
                "published": PUBLISHED_BTC["residual_rv6"]["correlation_std"],
            },
            "nll": {
                "observed": per_seed_mean(
                    "residual_rv6", "gaussian_nll_normalized"
                ),
                "published": PUBLISHED_BTC["residual_rv6"][
                    "gaussian_nll_normalized_mean"
                ],
            },
        }
        reproduction["residual_rv6"]["all_matched"] = bool(
            all(
                abs(entry["observed"] - entry["published"]) <= GUARD_ATOL
                for entry in (
                    reproduction["residual_rv6"]["corr"],
                    reproduction["residual_rv6"]["corr_std"],
                    reproduction["residual_rv6"]["nll"],
                )
            )
        )
        reproduction["rv6_ols"] = {
            "statement": (
                "RV6 OLS corr/NLL/CRPS vs the phase-8 linear probe "
                "(0.6900/0.9726/0.4048)"
            ),
            "corr": {
                "observed": btc_metrics["rv6_ols"]["correlation"],
                "published": PUBLISHED_BTC["rv6_ols"]["correlation"],
            },
            "nll": {
                "observed": btc_metrics["rv6_ols"]["gaussian_nll_normalized"],
                "published": PUBLISHED_BTC["rv6_ols"][
                    "gaussian_nll_normalized"
                ],
            },
            "crps": {
                "observed": btc_metrics["rv6_ols"][
                    "gaussian_crps_raw_return"
                ],
                "published": PUBLISHED_BTC["rv6_ols"][
                    "gaussian_crps_raw_return"
                ],
            },
        }
        reproduction["rv6_ols"]["all_matched"] = bool(
            all(
                abs(entry["observed"] - entry["published"]) <= GUARD_ATOL
                for entry in reproduction["rv6_ols"].values()
                if isinstance(entry, dict) and "observed" in entry
            )
        )

    date = time.strftime("%Y-%m-%d")
    bootstrap_payload = {
        "experiment": "phase15_paired_block_bootstrap",
        "decision_rule": DECISION_RULE,
        "protocol": {
            "block_size_anchors": BLOCK_SIZE,
            "block_span_bars": BLOCK_SIZE * phase8.base_config().horizon,
            "block_span_note": (
                "10 x 549 one-minute bars ~ 3.8 days; the trailing "
                "remainder (< 10 anchors) is excluded per asset"
            ),
            "n_draws": N_DRAWS,
            "master_seed": BOOTSTRAP_MASTER_SEED,
            "rng_note": (
                "per-(comparison, asset) Generator seeded as "
                "[master_seed, comparison_index, asset_index]; pooled uses "
                f"the sentinel {POOLED_STREAM_KEY}; the same index vector "
                "is applied to candidate, reference and all seeds (pairing)"
            ),
            "pooling": (
                "synchronized UTC-epoch calendar bins; same resampled bin indices "
                "across assets; common complete bins only (prospective)"
                if args.pooling == "synchronized" else
                "per draw, each asset independently draws its own blocks; "
                "the per-asset resampled index vectors are concatenated "
                "into one pooled anchor multiset; pooled losses are the "
                "pooled mean difference (NLL and CRPS both in normalized "
                "target units -- per-asset CRPS deltas stay in raw-return "
                "units, so pooled and per-asset delta-CRPS differ by the "
                "assets' target_scale weighting) and pooled correlation is "
                "one Pearson over the concatenated per-asset-normalized pairs"
            ),
            "seed_handling": (
                "per-seed point deltas and CIs are reported; the headline "
                "CI is the percentile interval of the per-draw seed-mean "
                "delta (same block indices across seeds)"
            ),
            "arms": {**BNN_ARMS, **REFERENCE_ARMS},
            "comparisons": [
                {"candidate": c, "reference": r} for c, r in COMPARISONS
            ],
        },
        "assets": {
            asset: {
                "label": metas[asset]["label"],
                "split_sizes": metas[asset]["split_sizes"],
                "guards": metas[asset]["guards"],
                "per_arm_metrics": metas[asset]["metrics"],
                "comparisons": {
                    name: {
                        "candidate": block["candidate"],
                        "reference": block["reference"],
                        **block["per_asset"][asset],
                    }
                    for name, block in bootstrap["comparisons"].items()
                },
            }
            for asset in asset_keys
        },
        "pooled": {
            name: {
                "candidate": block["candidate"],
                "reference": block["reference"],
                **block["pooled"],
                **({"calendar_alignment": block["calendar_alignment"]}
                   if args.pooling == "synchronized" else {}),
            }
            for name, block in bootstrap["comparisons"].items()
        },
        "rule_applications": bootstrap["rule_applications"],
        "btc_reproduction_gate": reproduction,
        "provenance_at_start": provenance_start,
        "provenance_at_end": provenance_snapshot(),
        "wall_seconds": time.perf_counter() - overall_started,
    }
    bootstrap_path = out_dir / "bootstrap.json"
    bootstrap_path.write_text(json.dumps(sanitize(bootstrap_payload), indent=1))
    print(f"wrote {bootstrap_path}", flush=True)

    rows = leaderboard_rows(metas, bootstrap, date, asset_keys)
    rows["btc_reproduction_gate"] = reproduction
    rows_path = out_dir / "leaderboard_rows.json"
    rows_path.write_text(json.dumps(sanitize(rows), indent=1))
    print(f"wrote {rows_path}", flush=True)

    write_leaderboard_doc(
        doc_path,
        metas,
        bootstrap,
        rows,
        reproduction,
        asset_keys,
        provenance_start["environment"],
        time.perf_counter() - overall_started,
        args.pooling,
    )
    print(f"wrote {doc_path}", flush=True)

    claims = rows["claims"]
    print(
        "verdicts: "
        f"tie-claim {claims['residual_rv6_ties_rv6_ols_on_points']['verdict']}, "
        f"uncertainty-claim "
        f"{claims['raw_f10_beats_climatology_on_uncertainty']['verdict']}",
        flush=True,
    )
    print(
        f"total wall time: {time.perf_counter() - overall_started:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
