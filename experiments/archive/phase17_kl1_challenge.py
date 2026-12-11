#!/usr/bin/env python3
"""Phase 17: the ONE pre-registered leaderboard challenge -- residual-RV6 at
kl_weight=1.0, scored by the frozen replacement rule against RV6 OLS.

PRE-REGISTRATION (written BEFORE the run; fixed below, then executed once)
--------------------------------------------------------------------------
Motivation. Phase 14 (results/phase14/summary.json) flagged exactly one
candidate that reached the point incumbent's numbers: residual-RV6 retrained
at kl_weight=1.0 reached BTC corr 0.6899 / NLL 0.9660 vs the incumbent RV6
OLS 0.6900 / 0.9726 -- a nominal tie/better that phase 15's rule never
scored (phase 15 scored only the canonical kl=0.1 arm).  This phase is the
single pre-registered challenge that hope earned: ONE row, no grid, one
test read.

Candidate (single arm, fixed before the run):
    residual_rv6_kl1 = the exact phase-8/15 residual-RV6 recipe with the
    single switch kl_weight: 0.1 -> 1.0.  Everything else is the canonical
    phase-8/15 wiring, unchanged: window 61, horizon 549, f10 augmented
    inputs, clipfix regime (gradient_clip=150, lr=1e-2), kl_warmup_epochs=0,
    epochs=100, patience=40, min_epochs=10, batch 256, num_threads=1;
    RV6 = trailing log-RV at 61/183/549/1647/2745/12078 bars with a
    train-only OLS residualizer (phase8 fit_rv_ols construction via the
    phase-13 AssetRig, the production kernel used by phases 14/16);
    predictions mapped back to original normalized targets by the phase-10
    bitwise path.  The kl=1.0 config is built as
    override_config(rig.arm_config("residual_rv6", seed), kl_weight=1.0) --
    the identical call phase 14 used for its kl=1.0 cells.

Protocol: 4 assets (BTC/ETH/BNB/DOGE) x 3 seeds (0, 1, 2) = 12 trainings,
one arm, no grid.  Reference = the SAVED phase-15 RV6 OLS test predictions
results/phase15/predictions/rv6_ols__<asset>.npz, loaded read-only (the
reference is never refit).  Deltas = candidate - reference.

Decision rule (FROZEN, verbatim, docs/leaderboard.md):
    "A candidate replaces the incumbent iff: the pooled 10-anchor-block
    bootstrap 95% CI on delta-NLL excludes zero in the candidate's favor
    AND the delta-corr CI lower bound is above -0.01 on every asset."
    Incumbent for points: RV6 OLS.  Applied once, to this one comparison.

REPRODUCTION GATE (must pass FIRST, before any kl=1.0 number is trusted):
the only difference between the candidate and the scored phase-15 arm is
kl_weight, so the OFF switch (kl_weight=0.1) must reproduce the phase-15
residual_rv6 BTC per-seed rows BITWISE: per-example test arrays (mu,
variance, target, end_time_ns) equal (np.array_equal) to
results/phase15/predictions/residual_rv6__btc__seed{0,1,2}.npz, and the
per-seed corr/NLL/CRPS within 1e-9 of the cached phase-15 rows
(results/phase15/predictions/cache__btc.json) and of the phase-14
canonical-column per-seed values.  If the gate fails, the kl=1.0 numbers
are NOT scored; the run stops with an honest gate failure.

Bootstrap: pooled 10-anchor-block paired bootstrap, B = 2000, byte-identical
conventions to phase 15 (REUSED functions, not copies:
phase15.bootstrap_comparison / bootstrap_pooled / summarize_delta /
rule_verdict; block = 10 anchors; per-(comparison, asset) Generator seeded
[master, comp_index, asset_index] with master = phase15.BOOTSTRAP_MASTER_SEED
and comp_index = 0 -- the point-incumbency comparison slot in phase 15, the
same slot this challenge occupies; pooled stream sentinel
phase15.POOLED_STREAM_KEY; the same index vector is applied to candidate,
reference and all 3 seeds; the headline CI is the percentile interval of the
per-draw seed-mean delta).

Descriptive addendum (NOT gating, recorded for context): epistemic share,
sigma_cv, coverage 50/80/95 and climatology delta of the kl=1.0 arm
(test split, phase-9/10 definitions via phase10.variance_blocks) compared
against the kl=0.1 rows in results/phase14/summary.json (identical to the
phase-15 canonical column) and against phase-14's own kl=1.0 rows.

Pre-registered verdict texts (exactly one):
  win : "incumbent falls -- RV6 OLS replaced by residual-RV6(kl=1.0) on points"
  loss: "honest negative -- the kl=1.0 hope dies with a CI"
Reported with the pooled delta-NLL CI and the per-asset delta-corr CI lower
bounds, whatever the outcome.

Outputs: results/phase17/{challenge.json, verdict.json} and
results/phase17/predictions/ (per-example test arrays of the kl=1.0 arm +
cache files for --reuse).  docs/leaderboard.md is updated by hand from the
artifacts (the script never writes it).  Script-only: the package and all
phase harnesses are imported, never modified; a single test read per arm.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase17_kl1_challenge.py
     [--assets btc,ethusdt,bnbusdt,dogeusdt]
     [--stages reproduce collect analyze] [--reuse]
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

import scripts.phase15_decision_rule as phase15  # noqa: E402  (REUSED harness)
import scripts.phase10_variance_head as phase10  # noqa: E402  (read-only)
import scripts.phase13_ensemble_posterior as phase13  # noqa: E402  (read-only)

from bayesian_neural.config import override_config  # noqa: E402
from bayesian_neural.training import train_model  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "results" / "phase17"
PHASE15_PRED = REPO_ROOT / "results" / "phase15" / "predictions"
PHASE14_SUMMARY = REPO_ROOT / "results" / "phase14" / "summary.json"

ASSET_KEYS = phase15.ASSET_KEYS
SEEDS = phase15.SEEDS
ARM = phase15.BNN_ARMS["residual_rv6"]  # the exact phase-15 arm dict
CANDIDATE = "residual_rv6_kl1"
REFERENCE = "rv6_ols"
KL_CANONICAL = 0.1
KL_CANDIDATE = 1.0
# Comparison slot 0 in phase 15 is (residual_rv6, rv6_ols) -- the point
# incumbency comparison this challenge occupies; the bootstrap RNG streams
# reuse that slot so the block draws follow the same convention.
COMPARISON_INDEX = 0
DESC_KEYS = ("epistemic_share", "sigma_cv", "climatology_delta")
# phase-9/14 coverage convention (string keys in the variance block)
COVERAGE_LEVELS = ("50", "80", "95")

VERDICT_WIN = (
    "incumbent falls -- RV6 OLS replaced by residual-RV6(kl=1.0) on points"
)
VERDICT_LOSS = "honest negative -- the kl=1.0 hope dies with a CI"

PROVENANCE_FILES = (
    "scripts/phase2_har_seed.py",
    "scripts/phase5_cross_asset.py",
    "scripts/phase8_multiscale.py",
    "scripts/phase9_uncertainty_audit.py",
    "scripts/phase10_variance_head.py",
    "scripts/phase13_ensemble_posterior.py",
    "scripts/phase15_decision_rule.py",
    "scripts/phase17_kl1_challenge.py",
    "bayesian_neural/data.py",
    "bayesian_neural/baseline.py",
    "bayesian_neural/training.py",
    "bayesian_neural/evaluation.py",
    "bayesian_neural/model.py",
    "bayesian_neural/config.py",
    "bayesian_neural/probability.py",
)


# --------------------------------------------------------------------------- #
# Generic helpers (phase-15 conventions)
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
    """Phase-15 array dict (+ the epistemic decomposition) from a
    PredictionArrays object mapped by the phase-10/13 bitwise path."""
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
        "end_time_ns": None,  # filled by the caller (kept out of metrics)
    }


def candidate_config(rig: phase13.AssetRig, seed: int):
    """kl=1.0 config: the phase-14 call, exactly (single switch vs kl=0.1)."""
    return override_config(
        rig.arm_config(phase13.RESIDUAL_ARM, seed), kl_weight=KL_CANDIDATE
    )


def reference_guard(
    asset: str, reference: dict[str, np.ndarray], target_scale: float
) -> dict[str, Any]:
    """The saved reference must be the phase-15 RV6 OLS arrays (<=1e-9 vs the
    cached phase-15 metric rows computed from those same arrays)."""
    cache_path = PHASE15_PRED / f"cache__{asset}.json"
    cached = json.loads(cache_path.read_text())["metrics"][REFERENCE]
    mine = phase15.metrics_from_arrays(reference, target_scale)
    diffs = {
        key: abs(mine[key] - float(cached[key]))
        for key in ("correlation", "gaussian_nll_normalized",
                    "gaussian_crps_raw_return")
    }
    return {
        "label": f"{REFERENCE}_saved_npz_vs_phase15_cache[{asset}]",
        "abs_diff": diffs,
        "matches": bool(max(diffs.values()) <= phase15.GUARD_ATOL),
    }


def summarize_seeds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/std over seed rows for every numeric leaf; structure preserved."""

    def walk(items: list[Any]) -> Any:
        first = items[0]
        if isinstance(first, dict):
            return {key: walk([item[key] for item in items]) for key in first}
        values = np.asarray([float(item) for item in items], dtype=np.float64)
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "per_seed": values.tolist(),
        }

    return walk(rows)


# --------------------------------------------------------------------------- #
# Stage: reproduction gate (BTC, kl=0.1 must be bitwise the phase-15 arm)
# --------------------------------------------------------------------------- #
def stage_reproduce() -> dict[str, Any]:
    print("reproduction gate: BTC residual_rv6 at kl_weight=0.1 "
          "(the OFF switch) vs the saved phase-15 predictions", flush=True)
    rig = phase13.AssetRig("btc", phase15.ASSET_SPECS["btc"])
    target_scale = float(rig.prepared.normalizer.target_scale)
    per_seed: dict[str, Any] = {}
    cache = json.loads((PHASE15_PRED / "cache__btc.json").read_text())
    cached_metrics = cache["metrics"]["residual_rv6"]
    phase14 = json.loads(PHASE14_SUMMARY.read_text())
    canonical = phase14["canonical_column_reproduction"]
    wiring_config_equal = True
    all_bitwise = True
    for seed in SEEDS:
        started = time.perf_counter()
        config_kl0 = rig.arm_config(phase13.RESIDUAL_ARM, seed)
        # The kl=0.1 config must equal the phase-15 arm config bit-for-bit.
        expected = phase15.arm_config(ARM, seed)
        wiring_config_equal &= (
            config_kl0.to_dict() == expected.to_dict()
        )
        result = train_model(config_kl0, rig.arm_data(phase13.RESIDUAL_ARM),
                             close=rig.market.close)
        test_pred = rig.prediction_arrays(
            result.model, phase13.RESIDUAL_ARM, "test"
        )
        arrays = arrays_from_prediction(test_pred)
        arrays["end_time_ns"] = np.asarray(
            rig.prepared.test.end_time_ns, dtype=np.int64
        )
        saved_path = phase15.npz_path(
            PHASE15_PRED, "residual_rv6", "btc", seed
        )
        saved = phase15.load_arrays(saved_path)
        bitwise = {
            key: bool(np.array_equal(arrays[key], saved[key]))
            for key in ("mu", "variance", "target", "end_time_ns")
        }
        mine = phase15.metrics_from_arrays(arrays, target_scale)
        package = phase15.package_test_metrics(result, rig.bank, ARM)
        guard = phase15.metric_guard(mine, package,
                                     f"repro_residual_rv6__seed{seed}")
        seed_entry = {
            "bitwise_vs_phase15_npz": bitwise,
            "bitwise_all": bool(all(bitwise.values())),
            "metrics": mine,
            "package_guard": guard,
            "vs_phase15_cache": {
                key: abs(mine[key] - float(cached_metrics[str(seed)][key]))
                for key in ("correlation", "gaussian_nll_normalized",
                            "gaussian_crps_raw_return")
            },
            "vs_phase14_canonical": {},
            "best_epoch": int(result.best_epoch),
            "duration_seconds": time.perf_counter() - started,
        }
        for key in ("correlation", "gaussian_nll_normalized",
                    "gaussian_crps_raw_return"):
            seed_entry["vs_phase15_cache"][key] = float(
                seed_entry["vs_phase15_cache"][key]
            )
            expected14 = canonical[f"residual_rv6_kl0p1_seed{seed}"][key][
                "expected"
            ]
            seed_entry["vs_phase14_canonical"][key] = {
                "expected": float(expected14),
                "abs_diff": float(abs(mine[key] - float(expected14))),
            }
        all_bitwise &= seed_entry["bitwise_all"]
        per_seed[f"seed{seed}"] = seed_entry
        print(
            f"  seed {seed}: corr={mine['correlation']:.4f} "
            f"nll={mine['gaussian_nll_normalized']:.4f} "
            f"bitwise={seed_entry['bitwise_all']} "
            f"guard={guard['matches']} "
            f"({seed_entry['duration_seconds']:.1f}s)",
            flush=True,
        )
    cache_guards_ok = all(
        abs(entry["vs_phase15_cache"][key]) <= phase15.GUARD_ATOL
        for entry in per_seed.values()
        for key in ("correlation", "gaussian_nll_normalized",
                    "gaussian_crps_raw_return")
    )
    phase14_guards_ok = all(
        entry["vs_phase14_canonical"][key]["abs_diff"] <= phase15.GUARD_ATOL
        for entry in per_seed.values()
        for key in ("correlation", "gaussian_nll_normalized",
                    "gaussian_crps_raw_return")
    )
    passed = bool(
        all_bitwise and cache_guards_ok and phase14_guards_ok
        and wiring_config_equal
    )
    gate = {
        "asset": "btc",
        "kl_weight": KL_CANONICAL,
        "compared_to": [
            "results/phase15/predictions/residual_rv6__btc__seed*.npz",
            "results/phase15/predictions/cache__btc.json",
            "results/phase14/summary.json canonical_column_reproduction",
        ],
        "bitwise_arrays_all_seeds": bool(all_bitwise),
        "metric_guard_1e9_vs_phase15_cache": bool(cache_guards_ok),
        "metric_guard_1e9_vs_phase14_canonical": bool(phase14_guards_ok),
        "kl0p1_config_equals_phase15_arm_config": bool(wiring_config_equal),
        "passed": passed,
        "per_seed": per_seed,
        "note": (
            "the candidate differs from the scored phase-15 arm ONLY by "
            "kl_weight; a bitwise kl=0.1 reproduction proves the harness "
            "before any kl=1.0 number is trusted"
        ),
    }
    print(f"reproduction gate passed: {passed}", flush=True)
    return gate


# --------------------------------------------------------------------------- #
# Stage: candidate collection (kl=1.0, 4 assets x 3 seeds)
# --------------------------------------------------------------------------- #
def collect_asset(asset: str, pred_dir: Path, reuse: bool):
    cache_path = pred_dir / f"cache__{asset}.json"
    needed = [
        pred_dir / f"{CANDIDATE}__{asset}__seed{seed}.npz" for seed in SEEDS
    ]
    if reuse and cache_path.exists() and all(p.exists() for p in needed):
        meta = json.loads(cache_path.read_text())
        candidate_seeds = []
        for seed in SEEDS:
            with np.load(needed[seed], allow_pickle=False) as data:
                candidate_seeds.append(
                    {
                        "mu": np.asarray(data["mu"]),
                        "variance": np.asarray(data["variance"]),
                        "target": np.asarray(data["target"]),
                    }
                )
        meta["reused_cache"] = True
        print(f"  {asset}: reused cached kl=1.0 predictions", flush=True)
        return candidate_seeds, meta

    started = time.perf_counter()
    rig = phase13.AssetRig(asset, phase15.ASSET_SPECS[asset])
    target_scale = float(rig.prepared.normalizer.target_scale)
    phase14 = json.loads(PHASE14_SUMMARY.read_text())
    candidate_seeds: list[dict[str, np.ndarray]] = []
    per_seed_rows: list[dict[str, float]] = []
    guards: dict[str, Any] = {}
    variance_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        run_started = time.perf_counter()
        config = candidate_config(rig, seed)
        result = train_model(config, rig.arm_data(phase13.RESIDUAL_ARM),
                             close=rig.market.close)
        arrays_by_split = {
            split: rig.prediction_arrays(
                result.model, phase13.RESIDUAL_ARM, split
            )
            for split in phase13.SPLIT_NAMES
        }
        test_pred = arrays_by_split["test"]
        arrays = arrays_from_prediction(test_pred)
        arrays["end_time_ns"] = np.asarray(
            rig.prepared.test.end_time_ns, dtype=np.int64
        )
        mine = phase15.metrics_from_arrays(arrays, target_scale)
        package = phase15.package_test_metrics(result, rig.bank, ARM)
        guard = phase15.metric_guard(mine, package,
                                     label=f"{CANDIDATE}__{asset}__seed{seed}")
        guards[f"{CANDIDATE}__{asset}__seed{seed}"] = guard
        variance = phase10.variance_blocks(
            arrays_by_split, target_scale
        )["test"]
        variance_rows.append(
            {
                key: variance[key]
                for key in ("nll_normalized", *DESC_KEYS)
            }
            | {
                "coverage": {
                    level: variance["coverage"][level]["coverage"]
                    for level in COVERAGE_LEVELS
                }
            }
        )
        per_seed_rows.append(
            {
                "correlation": mine["correlation"],
                "gaussian_nll_normalized": mine["gaussian_nll_normalized"],
                "gaussian_crps_raw_return": mine["gaussian_crps_raw_return"],
            }
        )
        path = pred_dir / f"{CANDIDATE}__{asset}__seed{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            key: np.asarray(arrays[key])
            for key in ("mu", "variance", "target", "aleatoric_variance",
                        "epistemic_variance", "end_time_ns")
        }
        payload.update(
            {
                "arm": np.array(CANDIDATE),
                "asset": np.array(asset),
                "seed": np.array(seed),
                "kl_weight": np.array(KL_CANDIDATE),
                "best_epoch": np.array(int(result.best_epoch)),
            }
        )
        np.savez(path, **payload)
        candidate_seeds.append(
            {key: arrays[key] for key in ("mu", "variance", "target")}
        )
        test = variance
        print(
            f"  {asset} seed {seed}: corr={mine['correlation']:.4f} "
            f"nll={mine['gaussian_nll_normalized']:.4f} "
            f"crps={mine['gaussian_crps_raw_return']:.4f} "
            f"epi={test['epistemic_share']:.3f} "
            f"sigma_cv={test['sigma_cv']:.4f} "
            f"clim={test['climatology_delta']:+.4f} "
            f"cov50/80/95="
            f"{test['coverage']['50']['coverage']:.3f}/"
            f"{test['coverage']['80']['coverage']:.3f}/"
            f"{test['coverage']['95']['coverage']:.3f} "
            f"epoch={result.best_epoch} "
            f"({time.perf_counter() - run_started:.1f}s, "
            f"guard {guard['matches']})",
            flush=True,
        )
    kl0p1 = phase14["table"]["residual_rv6"][asset]["kl_0.1"]
    kl1p0_phase14 = phase14["table"]["residual_rv6"][asset]["kl_1.0"]
    summary = summarize_seeds(per_seed_rows)
    variance_summary = summarize_seeds(variance_rows)
    addendum = {
        "kl1_this_run": {
            "epistemic_share": variance_summary["epistemic_share"],
            "sigma_cv": variance_summary["sigma_cv"],
            "climatology_delta": variance_summary["climatology_delta"],
            "coverage": {
                level: variance_summary["coverage"][level]
                for level in COVERAGE_LEVELS
            },
        },
        "kl0p1_phase14_row": {
            key: {
                "mean": float(kl0p1[key]["mean"]),
                "std": float(kl0p1[key]["std"]),
            }
            for key in ("epistemic_share", "sigma_cv", "climatology_delta")
        }
        | {
            "coverage": {
                level: {
                    "mean": float(kl0p1["coverage"][level]["mean"]),
                    "std": float(kl0p1["coverage"][level]["std"]),
                }
                for level in COVERAGE_LEVELS
            }
        },
        "kl1p0_phase14_row": {
            key: {
                "mean": float(kl1p0_phase14[key]["mean"]),
                "std": float(kl1p0_phase14[key]["std"]),
            }
            for key in ("epistemic_share", "sigma_cv", "climatology_delta")
        }
        | {
            "coverage": {
                level: {
                    "mean": float(kl1p0_phase14["coverage"][level]["mean"]),
                    "std": float(kl1p0_phase14["coverage"][level]["std"]),
                }
                for level in COVERAGE_LEVELS
            }
        },
        "kl1_minus_kl0p1": {
            key: float(
                variance_summary[key]["mean"] - float(kl0p1[key]["mean"])
            )
            for key in DESC_KEYS
        }
        | {
            f"coverage_{level}": float(
                variance_summary["coverage"][level]["mean"]
                - float(kl0p1["coverage"][level]["mean"])
            )
            for level in COVERAGE_LEVELS
        },
    }
    meta = {
        "asset": asset,
        "kl_weight": KL_CANDIDATE,
        "target_scale": target_scale,
        "split_sizes": {
            name: int(len(getattr(rig.prepared, name)))
            for name in phase13.SPLIT_NAMES
        },
        "config_views": [
            {
                key: config.to_dict()[key]
                for key in ("seed", "window_size", "input_features",
                            "gradient_clip", "learning_rate", "kl_weight",
                            "kl_warmup_epochs", "epochs", "patience",
                            "min_epochs")
            }
            for config in (
                candidate_config(rig, seed) for seed in SEEDS
            )
        ],
        "guards": guards,
        "metrics_per_seed": {
            str(seed): row for seed, row in zip(SEEDS, per_seed_rows)
        },
        "metrics_seed_summary": summary,
        "variance_test_per_seed": variance_rows,
        "descriptive_addendum": addendum,
        "duration_seconds": time.perf_counter() - started,
        "reused_cache": False,
    }
    cache_path.write_text(json.dumps(sanitize(meta), indent=1))
    return candidate_seeds, meta


# --------------------------------------------------------------------------- #
# Stage: bootstrap + frozen rule (REUSES the phase-15 functions verbatim)
# --------------------------------------------------------------------------- #
def run_analysis(
    arrays_by_asset: dict[str, list[dict[str, np.ndarray]]],
    metas: dict[str, dict[str, Any]],
    asset_keys: list[str],
) -> dict[str, Any]:
    print("bootstrap: residual_rv6_kl1 vs rv6_ols (saved), "
          "phase-15 conventions", flush=True)
    per_asset_results: dict[str, Any] = {}
    pooled_inputs = []
    guards = {}
    for asset_index, asset in enumerate(asset_keys):
        reference = phase15.load_arrays(
            phase15.npz_path(PHASE15_PRED, REFERENCE, asset, None)
        )
        target_scale = float(metas[asset]["target_scale"])
        guards[f"reference__{asset}"] = reference_guard(
            asset, reference, target_scale
        )
        rng = np.random.default_rng(
            [phase15.BOOTSTRAP_MASTER_SEED, COMPARISON_INDEX, asset_index]
        )
        bootstrap = phase15.bootstrap_comparison(
            arrays_by_asset[asset],
            reference,
            target_scale,
            phase15.BLOCK_SIZE,
            phase15.N_DRAWS,
            rng,
        )
        bootstrap["arrays"] = {
            "candidate_seeds": arrays_by_asset[asset],
            "reference": reference,
        }
        pooled_inputs.append((bootstrap, target_scale))
        per_asset_results[asset] = {
            "delta_corr": phase15.summarize_delta(
                bootstrap["draws"]["delta_corr"],
                bootstrap["points"]["delta_corr"],
                favor_negative=False,
            ),
            "delta_nll": phase15.summarize_delta(
                bootstrap["draws"]["delta_nll"],
                bootstrap["points"]["delta_nll"],
                favor_negative=True,
            ),
            "delta_crps": phase15.summarize_delta(
                bootstrap["draws"]["delta_crps"],
                bootstrap["points"]["delta_crps"],
                favor_negative=True,
            ),
        }
        print(
            f"  [{asset}]: dNLL seed-mean "
            f"{per_asset_results[asset]['delta_nll']['point_delta_seed_mean']:+.4f} "
            f"CI [{per_asset_results[asset]['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
            f"{per_asset_results[asset]['delta_nll']['seed_mean_ci95'][1]:+.4f}], "
            f"dcorr-lo "
            f"{per_asset_results[asset]['delta_corr']['seed_mean_ci95'][0]:+.4f}",
            flush=True,
        )
    rng = np.random.default_rng(
        [phase15.BOOTSTRAP_MASTER_SEED, COMPARISON_INDEX,
         phase15.POOLED_STREAM_KEY]
    )
    pooled = phase15.bootstrap_pooled(
        pooled_inputs, phase15.BLOCK_SIZE, phase15.N_DRAWS, rng
    )
    pooled_summary = {
        "delta_corr": phase15.summarize_delta(
            pooled["draws"]["delta_corr"], pooled["points"]["delta_corr"],
            favor_negative=False,
        ),
        "delta_nll": phase15.summarize_delta(
            pooled["draws"]["delta_nll"], pooled["points"]["delta_nll"],
            favor_negative=True,
        ),
        "delta_crps": phase15.summarize_delta(
            pooled["draws"]["delta_crps"], pooled["points"]["delta_crps"],
            favor_negative=True,
        ),
    }
    print(
        f"  [pooled]: dNLL seed-mean "
        f"{pooled_summary['delta_nll']['point_delta_seed_mean']:+.4f} "
        f"(95% CI [{pooled_summary['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
        f"{pooled_summary['delta_nll']['seed_mean_ci95'][1]:+.4f}])",
        flush=True,
    )
    rule = phase15.rule_verdict(
        CANDIDATE, REFERENCE, per_asset_results, pooled_summary
    )
    return {
        "candidate": CANDIDATE,
        "reference": REFERENCE,
        "per_asset": per_asset_results,
        "pooled": pooled_summary,
        "rule_application": rule,
        "reference_guards": guards,
        "bootstrap_protocol": {
            "block_size_anchors": phase15.BLOCK_SIZE,
            "n_draws": phase15.N_DRAWS,
            "master_seed": phase15.BOOTSTRAP_MASTER_SEED,
            "comparison_index": COMPARISON_INDEX,
            "pooled_stream_key": phase15.POOLED_STREAM_KEY,
            "functions_reused": (
                "phase15.bootstrap_comparison / bootstrap_pooled / "
                "summarize_delta / rule_verdict (imported, not copied)"
            ),
        },
    }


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
        "--stages", nargs="+", default=("reproduce", "collect", "analyze"),
        choices=("reproduce", "collect", "analyze"),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--reuse", action="store_true",
        help="reuse cached kl=1.0 per-example predictions when present",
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

    gate: dict[str, Any] | None = None
    if "reproduce" in args.stages:
        gate = stage_reproduce()
    else:
        print("reproduce stage skipped (--stages); gate not re-checked",
              flush=True)

    metas: dict[str, dict[str, Any]] = {}
    arrays_by_asset: dict[str, list[dict[str, np.ndarray]]] = {}
    if "collect" in args.stages:
        if gate is not None and not gate["passed"]:
            print(
                "REPRODUCTION GATE FAILED -- the kl=1.0 arm is NOT scored; "
                "collect/analyze refuse to run (honest gate failure).",
                flush=True,
            )
            payload = {
                "experiment": "phase17_kl1_challenge",
                "date": time.strftime("%Y-%m-%d"),
                "decision_rule": phase15.DECISION_RULE,
                "reproduction_gate": gate,
                "scored": False,
                "verdict_text": (
                    "gate failure -- the kl=0.1 OFF switch did not "
                    "reproduce the phase-15 rows; no kl=1.0 claim is made"
                ),
                "provenance_at_start": provenance_start,
                "provenance_at_end": provenance_snapshot(),
                "wall_seconds": time.perf_counter() - overall_started,
            }
            (out_dir / "challenge.json").write_text(
                json.dumps(sanitize(payload), indent=1)
            )
            (out_dir / "verdict.json").write_text(
                json.dumps(sanitize(payload), indent=1)
            )
            return 1
        for asset in asset_keys:
            candidate_seeds, meta = collect_asset(asset, pred_dir, args.reuse)
            arrays_by_asset[asset] = candidate_seeds
            metas[asset] = meta
    else:
        for asset in asset_keys:
            cache_path = pred_dir / f"cache__{asset}.json"
            if not cache_path.exists():
                raise SystemExit(
                    f"analyze needs {cache_path}; run the collect stage first"
                )
            metas[asset] = json.loads(cache_path.read_text())
            arrays_by_asset[asset] = []
            for seed in SEEDS:
                with np.load(
                    pred_dir / f"{CANDIDATE}__{asset}__seed{seed}.npz",
                    allow_pickle=False,
                ) as data:
                    arrays_by_asset[asset].append(
                        {
                            "mu": np.asarray(data["mu"]),
                            "variance": np.asarray(data["variance"]),
                            "target": np.asarray(data["target"]),
                        }
                    )

    if "analyze" not in args.stages:
        print(f"collect done in {time.perf_counter() - overall_started:.1f}s")
        return 0

    comparison = run_analysis(arrays_by_asset, metas, asset_keys)
    rule = comparison["rule_application"]
    replaces = bool(rule["candidate_replaces_incumbent"])

    # ---- pre-registered verdict text, with the numbers --------------------
    nll_ci = rule["pooled_delta_nll_ci95"]
    corr_lowers = rule["per_asset_delta_corr_ci_lower"]
    corr_text = ", ".join(
        f"{asset} {value:+.4f}" for asset, value in corr_lowers.items()
    )
    base = VERDICT_WIN if replaces else VERDICT_LOSS
    verdict_text = (
        f"{base}: pooled dNLL seed-mean "
        f"{comparison['pooled']['delta_nll']['point_delta_seed_mean']:+.4f} "
        f"(95% CI [{nll_ci[0]:+.4f}, {nll_ci[1]:+.4f}], "
        f"NLL gate {rule['pooled_delta_nll_excludes_zero_in_candidate_favor']}); "
        f"per-asset dcorr CI lower bounds {corr_text} "
        f"(corr gate {rule['delta_corr_gate_passes_on_every_asset']})."
    )

    date = time.strftime("%Y-%m-%d")
    leaderboard_row = {
        "arm": CANDIDATE,
        "candidate_vs": REFERENCE,
        "date": date,
        "artifact": f"results/phase17/predictions/{CANDIDATE}__<asset>__seed*.npz",
        "per_asset_seed_summary": {
            asset: {
                "corr": metas[asset]["metrics_seed_summary"]["correlation"],
                "nll": metas[asset]["metrics_seed_summary"][
                    "gaussian_nll_normalized"
                ],
                "crps": metas[asset]["metrics_seed_summary"][
                    "gaussian_crps_raw_return"
                ],
            }
            for asset in asset_keys
        },
        "pooled_delta_nll_ci95": nll_ci,
        "per_asset_delta_corr_ci_lower": corr_lowers,
        "nll_gate": rule["pooled_delta_nll_excludes_zero_in_candidate_favor"],
        "corr_gate": rule["delta_corr_gate_passes_on_every_asset"],
        "candidate_replaces_incumbent": replaces,
    }
    challenge = {
        "experiment": "phase17_kl1_challenge",
        "date": date,
        "decision_rule": phase15.DECISION_RULE,
        "pre_registration": {
            "candidate": (
                "residual-RV6 recipe (exact phase-8/15 wiring) with the "
                "single switch kl_weight 0.1 -> 1.0; window 61; RV6 = "
                "trailing log-RV at 61/183/549/1647/2745/12078 bars, "
                "train-only OLS residualizer; kl_warmup_epochs=0, "
                "epochs=100, patience=40, min_epochs=10; clipfix regime"
            ),
            "single_arm": True,
            "assets": list(asset_keys),
            "seeds": list(SEEDS),
            "reference": (
                "saved phase-15 RV6 OLS predictions "
                "results/phase15/predictions/rv6_ols__<asset>.npz "
                "(loaded read-only, never refit)"
            ),
            "one_row_no_grid_one_test_read": True,
            "reproduction_gate_first": (
                "kl_weight=0.1 must reproduce the phase-15 residual_rv6 BTC "
                "per-seed rows bitwise before kl=1.0 numbers are trusted"
            ),
        },
        "reproduction_gate": gate,
        "assets": {
            asset: {
                "label": phase15.ASSET_SPECS[asset]["label"],
                "kl_weight": KL_CANDIDATE,
                "target_scale": metas[asset]["target_scale"],
                "split_sizes": metas[asset]["split_sizes"],
                "config_views": metas[asset]["config_views"],
                "guards": {
                    f"{CANDIDATE}__seed{seed}": metas[asset]["guards"][
                        f"{CANDIDATE}__{asset}__seed{seed}"
                    ]
                    for seed in SEEDS
                } if metas[asset].get("guards") else {},
                "metrics_per_seed": metas[asset]["metrics_per_seed"],
                "metrics_seed_summary": metas[asset]["metrics_seed_summary"],
                "variance_test_per_seed": metas[asset][
                    "variance_test_per_seed"
                ],
                "descriptive_addendum": metas[asset]["descriptive_addendum"],
            }
            for asset in asset_keys
        },
        "comparison": comparison,
        "leaderboard_row": leaderboard_row,
        "verdict_text": verdict_text,
        "provenance_at_start": provenance_start,
        "provenance_at_end": provenance_snapshot(),
        "wall_seconds": time.perf_counter() - overall_started,
    }
    challenge_path = out_dir / "challenge.json"
    challenge_path.write_text(json.dumps(sanitize(challenge), indent=1))
    print(f"wrote {challenge_path}", flush=True)

    verdict = {
        "experiment": "phase17_kl1_challenge",
        "date": date,
        "rule": phase15.DECISION_RULE,
        "candidate": CANDIDATE,
        "incumbent": "rv6_ols (point forecasts)",
        "reproduction_gate_passed": (
            bool(gate["passed"]) if gate is not None else "not re-run"
        ),
        "pooled_delta_nll_seed_mean": comparison["pooled"]["delta_nll"][
            "point_delta_seed_mean"
        ],
        "pooled_delta_nll_ci95": nll_ci,
        "pooled_delta_nll_excludes_zero_in_candidate_favor": rule[
            "pooled_delta_nll_excludes_zero_in_candidate_favor"
        ],
        "per_asset_delta_corr_ci_lower": corr_lowers,
        "delta_corr_gate_passes_on_every_asset": rule[
            "delta_corr_gate_passes_on_every_asset"
        ],
        "candidate_replaces_incumbent": replaces,
        "verdict_text": verdict_text,
        "leaderboard_row": leaderboard_row,
        "wall_seconds": time.perf_counter() - overall_started,
    }
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(json.dumps(sanitize(verdict), indent=1))
    print(f"wrote {verdict_path}", flush=True)
    print(f"VERDICT: {verdict_text}", flush=True)
    print(
        f"total wall time: {time.perf_counter() - overall_started:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
