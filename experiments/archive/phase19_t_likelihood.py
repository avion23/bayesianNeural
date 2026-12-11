#!/usr/bin/env python3
"""Phase 19: in-training Student-t NLL on the canonical arms -- the LAST
untested likelihood lever.

PRE-REGISTRATION (written BEFORE the run; fixed below, then executed once)
--------------------------------------------------------------------------
Motivation. Phase 11 measured the POST-HOC t reweighting of the same
predictions (scipy t fit on validation z) at <= 0.03 nats per arm/asset
(results/phase11/{tails.json,verdict.json}, q3 t_moment_gain in
[-0.015, +0.029]) -- worthless.  But in-training t was never tried: it is a
different lever, because the loss enters the GRADIENT.  Under the Gaussian
NLL the mean gradient is (mu - y)/sigma^2 (unbounded in the outlier);
under the t NLL it is (nu+1)(mu - y)/(nu*s^2 + (mu-y)^2) -- bounded, so
outliers are down-weighted while the bulk gets a steeper effective scale.
In-training t therefore changes the gradient weighting of tails and,
through the shared trunk, possibly the mean and sigma themselves.

Candidate parameterization (pre-registered, exact)
--------------------------------------------------
Predictive law t_nu(mu, s) with location mu = the model's mean and scale

    s^2 = sigma^2 * (nu - 2) / nu,          (nu > 2 required)

so the t's VARIANCE equals the model's sigma^2 (Var[t_nu] = s^2 nu/(nu-2)).
Log density, stated explicitly:

    log p(y) = lgamma((nu+1)/2) - lgamma(nu/2) - 0.5*log(nu*pi) - log(s)
               - ((nu+1)/2) * log(1 + (1/nu) * ((y - mu)/s)^2)

Training loss = mean(-log p).  Grid: nu in {4, 8}.  Wiring guard: float64
elementwise -log p agrees with scipy.stats.t.logpdf to <= 1e-9 at nu = 4/8
(asserted at start; measured ~1e-15).

Mechanism (script-only; the package is imported, never modified)
----------------------------------------------------------------
``bayesian_neural.training.train_epoch`` calls the module-level name
``gaussian_nll(output.mean, output.total_variance, batch_target)``, resolved
in the ``bayesian_neural.training`` namespace at call time.  For each
candidate run this script monkeypatches THAT name with the t NLL above,
calls ``train_model`` unchanged, and restores the original in a ``finally``
block (asserted).  Selection during training stays the package's VALIDATION
GAUSSIAN NLL (``predictive_nll``, untouched): the best epoch of a t-run is
chosen by the same criterion as every published row.  Reported
validation/test metrics are the GAUSSIAN formula on the trained
(mu, sigma^2) -- identical formulas to phases 8-17 -- so every number below
is directly comparable with the published nu=inf rows.

Reproduction gate FIRST (must pass before any t number is trusted)
------------------------------------------------------------------
The harness at nu = inf (plain Gaussian path, no patch) must reproduce the
published BTC rows:
  a) residual-RV6: per-example TEST arrays (mu, variance, target,
     end_time_ns) BITWISE equal to
     results/phase15/predictions/residual_rv6__btc__seed{0,1,2}.npz, and
     per-seed corr/NLL/CRPS within 1e-9 of results/phase15 predictions
     cache__btc.json and of the phase-13 single_best rows;
  b) raw f10 (winner regime): 3-seed MEANS of corr/NLL/CRPS within 1e-9 of
     results/phase10/raw_arm_check.json arms.raw_f10_skip_off.point_test
     (bitwise agreement with the phase-15 raw_f10 npz is recorded as
     context, not gating).
A gate failure stops the run with an honest gate failure; nothing is scored.

Grid (pre-registered exactly)
-----------------------------
arms {residual_rv6 (phase-8 residualrv6_f10_clipfix), raw_f10 (phase-10
raw_f10_skip_off, winner regime)} x nu {4, 8} x 4 assets
(BTC/ETH/BNB/DOGE) x 3 seeds (0,1,2) = 48 trainings, plus the nu=inf BTC
gate rows (6 trainings).  Canonical wiring throughout (window 61, horizon
549, f10 inputs, kl_weight=0.1, kl_warmup_epochs=0, epochs=100, patience=40,
min_epochs=10, batch 256, num_threads=1; residual: clipfix regime + RV6 OLS
residualizer; raw: winner regime).  Published nu=inf reference rows per
arm/asset/seed come from results/phase13/ensemble_posterior.json
runs[arm][asset][seed].variants.single_best (the canonical
validation-selected checkpoint; phase 13's verify stage proved that path
1e-9-equal to the published phase-8/phase-10 rows), cross-checked against
the results/phase14/summary.json kl_0.1 seed means.  Other assets' nu=inf
rows are NOT retrained.

Descriptive verdict rules (pre-registered)
------------------------------------------
For each (arm, nu, asset), with per-seed TEST Gaussian NLLs:
  gain[s]      = nll_inf[s] - nll_t[s]        (positive = t better)
  beyond_noise := mean(gain) > 2 * std(nll_inf, ddof=1)
                  (the nu=inf seed-noise band; the paired per-seed version
                  mean(gain) > 2 * std(gain, ddof=1) is recorded as context)
  coverage     : total_abs_error = sum_l |cov_l - nominal_l| over
                  l in {50, 80, 95}; "improved" iff the candidate's total
                  is smaller than nu=inf's; "without NLL harm" iff
                  mean(nll_t) <= mean(nll_inf) + 2 * std(nll_inf, ddof=1).
Descriptive pass: some (arm, nu) is beyond_noise on >= 2 of 4 assets.
Frozen-rule application ONLY if some (arm, nu) passes that descriptive bar
("beats the nu=inf rows materially"): apply the FROZEN leaderboard rule
verbatim (phase-15 bootstrap functions, byte-identical conventions:
10-anchor blocks, B = 2000, paired index vectors, seed-mean CIs) against
the arm's OWN incumbent reference -- saved phase-15 RV6 OLS predictions for
residual_rv6 (comparison slot 0) and the saved phase-18 residual_rv6_cv
uncertainty seat for raw_f10 (comparison slot 2, seed-matched). Climatology
remains a diagnostic only. The outcome is reported here and in
verdict.json only; docs/leaderboard.md is never written by this script (the
main session lands a row if one ever passes).  Expected honest negative.

Outputs: results/phase19/{t_likelihood.json, verdict.json} and
results/phase19/predictions/ (candidate per-example test arrays + cache
files for --reuse).  Deterministic: train_model seeds python/numpy/torch
from config.seed and enables deterministic algorithms; the t NLL is a pure
function of (mean, variance, target).

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase19_t_likelihood.py
     [--assets btc,ethusdt,bnbusdt,dogeusdt]
     [--stages reproduce collect analyze] [--reuse]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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

import bayesian_neural.training as btraining  # noqa: E402
from bayesian_neural.probability import gaussian_nll as _package_gaussian_nll  # noqa: E402
from bayesian_neural.training import train_model  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "results" / "phase19"
PHASE15_PRED = REPO_ROOT / "results" / "phase15" / "predictions"
PHASE18_PRED = REPO_ROOT / "results" / "phase18" / "predictions"
PHASE13_JSON = REPO_ROOT / "results" / "phase13" / "ensemble_posterior.json"
PHASE14_SUMMARY = REPO_ROOT / "results" / "phase14" / "summary.json"
PHASE10_RAW_CHECK = REPO_ROOT / "results" / "phase10" / "raw_arm_check.json"

ASSET_KEYS = phase15.ASSET_KEYS
SEEDS = phase15.SEEDS
# The two canonical arms, exactly as phase 15 scored them.
ARMS: dict[str, dict[str, Any]] = {
    "residual_rv6": phase15.BNN_ARMS["residual_rv6"],
    "raw_f10": phase15.BNN_ARMS["raw_f10"],
}
ARM_ORDER = ("residual_rv6", "raw_f10")
NUS = (4.0, 8.0)
NU_INF = math.inf
COVERAGE_LEVELS = ("50", "80", "95")
NOMINAL_COVERAGE = {"50": 0.5, "80": 0.8, "95": 0.95}
# Pre-registered verdict constants.
NOISE_SIGMAS = 2.0
ASSET_TARGET = 2  # of 4 assets for the descriptive NLL pass
GUARD_ATOL = phase15.GUARD_ATOL  # 1e-9

# Phase 18 replaced the uncertainty seat with residual_rv6_cv (val-tail-c
# on ETH/BNB/DOGE, V0 on BTC); the point seat remains rv6_ols. Preserve the
# phase-15 RNG slots, NOT its obsolete raw_f10 -> climatology promotion
# target. That target is diagnostic only; phase 19 had no material pairs,
# so its recorded verdict was unaffected (frozen_rule_applied=false).
COMPARISON_SLOTS: dict[str, tuple[int, str]] = {}
for _index, (_candidate, _reference) in enumerate(phase15.COMPARISONS):
    if _candidate == "residual_rv6" and _reference == "rv6_ols":
        COMPARISON_SLOTS["residual_rv6"] = (_index, _reference)
    if _candidate == "raw_f10" and _reference == "climatology":
        COMPARISON_SLOTS["raw_f10"] = (_index, "residual_rv6_cv")

PROVENANCE_FILES = (
    "scripts/phase2_har_seed.py",
    "scripts/phase5_cross_asset.py",
    "scripts/phase8_multiscale.py",
    "scripts/phase10_variance_head.py",
    "scripts/phase13_ensemble_posterior.py",
    "scripts/phase15_decision_rule.py",
    "scripts/phase19_t_likelihood.py",
    "bayesian_neural/data.py",
    "bayesian_neural/baseline.py",
    "bayesian_neural/training.py",
    "bayesian_neural/evaluation.py",
    "bayesian_neural/model.py",
    "bayesian_neural/config.py",
    "bayesian_neural/probability.py",
)

# The unpatched training loss; every patched run restores exactly this.
ORIGINAL_GAUSSIAN_NLL = btraining.gaussian_nll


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


def nu_label(nu: float) -> str:
    return "inf" if math.isinf(nu) else f"nu{int(nu)}"


def candidate_name(arm: str, nu: float) -> str:
    return f"{arm}__t_{nu_label(nu)}"


def npz_save_path(pred_dir: Path, arm: str, nu: float, asset: str, seed: int) -> Path:
    return pred_dir / f"{arm}__t_{nu_label(nu)}__{asset}__seed{seed}.npz"


# --------------------------------------------------------------------------- #
# The Student-t NLL and the monkeypatch machinery
# --------------------------------------------------------------------------- #
def student_t_nll_factory(nu: float):
    """Mean negative log density of t_nu(mu, s) with s^2 = sigma^2 (nu-2)/nu.

    Differentiable torch implementation of the pre-registered log density
    (module docstring); the t's variance equals the model's sigma^2.
    """
    if not nu > 2.0:
        raise ValueError(f"Student-t NLL needs nu > 2 for finite variance; got {nu}")
    log_norm = (
        math.lgamma(0.5 * (nu + 1.0))
        - math.lgamma(0.5 * nu)
        - 0.5 * math.log(nu * math.pi)
    )
    tail_exponent = 0.5 * (nu + 1.0)

    def t_nll(mean: torch.Tensor, variance: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        scale_sq = variance * ((nu - 2.0) / nu)
        scale_sq = scale_sq.clamp_min(torch.finfo(scale_sq.dtype).tiny)
        z_sq = (target - mean).square() / scale_sq
        log_p = (
            log_norm
            - 0.5 * torch.log(scale_sq)
            - tail_exponent * torch.log1p(z_sq / nu)
        )
        return -log_p.mean()

    return t_nll


def patch_wiring_guard() -> dict[str, Any]:
    """Pre-registered guards on the patch target and the t formula."""
    identity_ok = bool(ORIGINAL_GAUSSIAN_NLL is _package_gaussian_nll)
    globals_ok = bool(
        btraining.train_epoch.__globals__ is btraining.__dict__
    )
    # float64 elementwise agreement with scipy (the analytic ground truth).
    from scipy.stats import t as t_distribution

    generator = np.random.default_rng(19)
    mean = torch.tensor(generator.normal(size=256), dtype=torch.float64)
    variance = torch.tensor(
        generator.uniform(0.05, 2.0, size=256), dtype=torch.float64
    )
    target = torch.tensor(generator.normal(size=256), dtype=torch.float64)
    scipy_diffs: dict[str, float] = {}
    for nu in NUS:
        scale_sq = variance * ((nu - 2.0) / nu)
        reference = -torch.tensor(
            t_distribution.logpdf(
                target.numpy(), df=nu, loc=mean.numpy(),
                scale=np.sqrt(scale_sq.numpy()),
            )
        )
        mine = -(
            (
                math.lgamma(0.5 * (nu + 1.0))
                - math.lgamma(0.5 * nu)
                - 0.5 * math.log(nu * math.pi)
            )
            - 0.5 * torch.log(scale_sq)
            - 0.5 * (nu + 1.0) * torch.log1p(
                (target - mean).square() / scale_sq / nu
            )
        )
        scipy_diffs[nu_label(nu)] = float((reference - mine).abs().max())
    # Gradient flows and stays finite at a 5-sigma outlier (float32 path).
    mean32 = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    loss = student_t_nll_factory(4.0)(
        mean32,
        torch.ones(1, dtype=torch.float32),
        torch.tensor([5.0], dtype=torch.float32),
    )
    loss.backward()
    grad_finite = bool(torch.isfinite(mean32.grad).all())
    scipy_ok = bool(max(scipy_diffs.values()) <= 1e-9)
    return {
        "patch_target_is_package_gaussian_nll": identity_ok,
        "train_epoch_resolves_training_module_globals": globals_ok,
        "scipy_logpdf_max_abs_diff": scipy_diffs,
        "scipy_guard_1e9_passes": scipy_ok,
        "outlier_gradient_finite": grad_finite,
        "passed": bool(identity_ok and globals_ok and scipy_ok and grad_finite),
    }


def train_with_likelihood(nu: float, config, data, close):
    """train_model with the training loss swapped to the t NLL when finite nu.

    The patch replaces ONLY the module-level ``gaussian_nll`` name in
    ``bayesian_neural.training`` for the duration of the call; selection
    (``predictive_nll``) and all reported metrics stay Gaussian.  The
    original is restored in ``finally`` and the restore is asserted.
    """
    if math.isinf(nu):
        return train_model(config, data, close=close), False
    patched_nll = student_t_nll_factory(nu)
    btraining.gaussian_nll = patched_nll
    try:
        assert btraining.gaussian_nll is patched_nll
        result = train_model(config, data, close=close)
        return result, True
    finally:
        btraining.gaussian_nll = ORIGINAL_GAUSSIAN_NLL
        assert btraining.gaussian_nll is ORIGINAL_GAUSSIAN_NLL


def arrays_from_prediction(prediction, end_time_ns: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "mu": np.asarray(prediction.location, dtype=np.float64),
        "variance": np.asarray(prediction.total_variance, dtype=np.float64),
        "target": np.asarray(prediction.target, dtype=np.float64),
        "end_time_ns": np.asarray(end_time_ns, dtype=np.int64),
    }


# --------------------------------------------------------------------------- #
# Stage: reproduction gate (BTC, nu = inf, plain Gaussian path)
# --------------------------------------------------------------------------- #
def stage_reproduce() -> dict[str, Any]:
    print(
        "reproduction gate: BTC nu=inf (plain Gaussian path) vs the "
        "published phase-15 / phase-10 rows",
        flush=True,
    )
    guard = patch_wiring_guard()
    rig = phase13.AssetRig("btc", phase15.ASSET_SPECS["btc"])
    target_scale = float(rig.prepared.normalizer.target_scale)
    cache = json.loads((PHASE15_PRED / "cache__btc.json").read_text())
    raw_check = json.loads(PHASE10_RAW_CHECK.read_text())["arms"][
        "raw_f10_skip_off"
    ]["point_test"]
    published13 = json.loads(PHASE13_JSON.read_text())["runs"]

    per_seed: dict[str, Any] = {}
    wiring_config_equal = True
    raw_means = {key: [] for key in (
        "correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return"
    )}
    for arm_name in ARM_ORDER:
        arm = ARMS[arm_name]
        for seed in SEEDS:
            started = time.perf_counter()
            config = rig.arm_config(arm_name, seed)
            expected = phase15.arm_config(arm, seed)
            wiring_config_equal &= config.to_dict() == expected.to_dict()
            result, patched = train_with_likelihood(
                NU_INF, config, rig.arm_data(arm_name), rig.market.close
            )
            assert not patched  # the nu=inf path must be the plain Gaussian
            test_prediction = rig.prediction_arrays(result.model, arm_name, "test")
            arrays = arrays_from_prediction(
                test_prediction, rig.prepared.test.end_time_ns
            )
            saved = phase15.load_arrays(
                phase15.npz_path(PHASE15_PRED, arm_name, "btc", seed)
            )
            bitwise = {
                key: bool(np.array_equal(arrays[key], saved[key]))
                for key in ("mu", "variance", "target", "end_time_ns")
            }
            mine = phase15.metrics_from_arrays(arrays, target_scale)
            package = phase15.package_test_metrics(result, rig.bank, arm)
            metric_guard = phase15.metric_guard(
                mine, package, f"repro_{arm_name}__seed{seed}"
            )
            cache_diffs = {
                key: float(abs(mine[key] - float(
                    cache["metrics"][arm_name][str(seed)][key]
                )))
                for key in (
                    "correlation", "gaussian_nll_normalized",
                    "gaussian_crps_raw_return",
                )
            }
            point13 = published13[arm_name]["btc"][str(seed)]["variants"][
                "single_best"
            ]["point_test"]
            p13_diffs = {
                key: float(abs(mine[key] - float(point13[key])))
                for key in (
                    "correlation", "gaussian_nll_normalized",
                    "gaussian_crps_raw_return",
                )
            }
            if arm_name == "raw_f10":
                for key in raw_means:
                    raw_means[key].append(mine[key])
            per_seed[f"{arm_name}__seed{seed}"] = {
                "bitwise_vs_phase15_npz": bitwise,
                "bitwise_all": bool(all(bitwise.values())),
                "metrics": mine,
                "package_guard": metric_guard,
                "abs_diff_vs_phase15_cache": cache_diffs,
                "abs_diff_vs_phase13_single_best": p13_diffs,
                "best_epoch": int(result.best_epoch),
                "duration_seconds": time.perf_counter() - started,
            }
            print(
                f"  {arm_name} seed {seed}: corr={mine['correlation']:.4f} "
                f"nll={mine['gaussian_nll_normalized']:.4f} "
                f"bitwise={per_seed[f'{arm_name}__seed{seed}']['bitwise_all']} "
                f"({per_seed[f'{arm_name}__seed{seed}']['duration_seconds']:.1f}s)",
                flush=True,
            )

    residual_seeds = [
        entry for name, entry in per_seed.items() if name.startswith("residual")
    ]
    raw_seeds = [
        entry for name, entry in per_seed.items() if name.startswith("raw_f10")
    ]
    residual_bitwise = all(entry["bitwise_all"] for entry in residual_seeds)
    residual_cache_ok = all(
        max(entry["abs_diff_vs_phase15_cache"].values()) <= GUARD_ATOL
        for entry in residual_seeds
    )
    residual_p13_ok = all(
        max(entry["abs_diff_vs_phase13_single_best"].values()) <= GUARD_ATOL
        for entry in residual_seeds
    )
    raw_mean_diffs = {
        key: float(abs(float(np.mean(raw_means[key])) - float(
            raw_check[key]["mean"]
        )))
        for key in raw_means
    }
    raw_means_ok = max(raw_mean_diffs.values()) <= GUARD_ATOL
    raw_bitwise_context = all(entry["bitwise_all"] for entry in raw_seeds)
    package_guards_ok = all(
        entry["package_guard"]["matches"] for entry in per_seed.values()
    )
    passed = bool(
        guard["passed"]
        and wiring_config_equal
        and residual_bitwise
        and residual_cache_ok
        and residual_p13_ok
        and raw_means_ok
        and package_guards_ok
    )
    return {
        "asset": "btc",
        "nu": "inf (plain Gaussian path, no patch)",
        "patch_wiring_guard": guard,
        "compared_to": [
            "results/phase15/predictions/residual_rv6__btc__seed*.npz (bitwise)",
            "results/phase15/predictions/cache__btc.json (1e-9)",
            "results/phase13/ensemble_posterior.json single_best (1e-9)",
            "results/phase10/raw_arm_check.json raw_f10_skip_off 3-seed means (1e-9)",
        ],
        "config_equals_phase15_arm_config": bool(wiring_config_equal),
        "residual_bitwise_all_seeds": bool(residual_bitwise),
        "residual_cache_1e9": bool(residual_cache_ok),
        "residual_phase13_1e9": bool(residual_p13_ok),
        "raw_f10_3seed_mean_abs_diff_vs_phase10": raw_mean_diffs,
        "raw_f10_3seed_means_1e9": bool(raw_means_ok),
        "raw_f10_bitwise_vs_phase15_npz_context": bool(raw_bitwise_context),
        "package_metric_guards_1e9": bool(package_guards_ok),
        "passed": passed,
        "per_seed": per_seed,
        "note": (
            "the t candidate differs from the canonical arm ONLY by the "
            "training-loss monkeypatch; a bitwise nu=inf reproduction proves "
            "the harness before any t number is trusted"
        ),
    }


# --------------------------------------------------------------------------- #
# Stage: candidate collection (arms x nu x assets x seeds)
# --------------------------------------------------------------------------- #
def collect_asset(asset: str, pred_dir: Path, reuse: bool) -> dict[str, Any]:
    cache_path = pred_dir / f"cache__{asset}.json"
    needed = [
        npz_save_path(pred_dir, arm, nu, asset, seed)
        for arm in ARM_ORDER
        for nu in NUS
        for seed in SEEDS
    ]
    if reuse and cache_path.exists() and all(path.exists() for path in needed):
        meta = json.loads(cache_path.read_text())
        meta["reused_cache"] = True
        print(f"  {asset}: reused cached t predictions", flush=True)
        return meta

    started = time.perf_counter()
    rig = phase13.AssetRig(asset, phase15.ASSET_SPECS[asset])
    target_scale = float(rig.prepared.normalizer.target_scale)
    arms: dict[str, Any] = {}
    for arm_name in ARM_ORDER:
        arm = ARMS[arm_name]
        nu_rows: dict[str, Any] = {}
        for nu in NUS:
            per_seed: dict[str, Any] = {}
            for seed in SEEDS:
                run_started = time.perf_counter()
                config = rig.arm_config(arm_name, seed)
                result, patched = train_with_likelihood(
                    nu, config, rig.arm_data(arm_name), rig.market.close
                )
                assert patched  # candidate runs must run under the patch
                arrays_by_split = {
                    split: rig.prediction_arrays(result.model, arm_name, split)
                    for split in ("train", "validation", "test")
                }
                test_arrays = arrays_from_prediction(
                    arrays_by_split["test"], rig.prepared.test.end_time_ns
                )
                mine = phase15.metrics_from_arrays(test_arrays, target_scale)
                package = phase15.package_test_metrics(result, rig.bank, arm)
                metric_guard = phase15.metric_guard(
                    mine, package, f"{candidate_name(arm_name, nu)}__{asset}__seed{seed}"
                )
                variance = phase10.variance_blocks(
                    arrays_by_split, target_scale
                )["test"]
                row = {
                    "correlation": mine["correlation"],
                    "gaussian_nll_normalized": mine["gaussian_nll_normalized"],
                    "gaussian_crps_raw_return": mine["gaussian_crps_raw_return"],
                    "climatology_delta": variance["climatology_delta"],
                    "mean_z_square": variance["mean_z_square"],
                    "sigma_cv": variance["sigma_cv"],
                    "epistemic_share": variance["epistemic_share"],
                    "coverage": {
                        level: variance["coverage"][level]["coverage"]
                        for level in COVERAGE_LEVELS
                    },
                    "best_epoch": int(result.best_epoch),
                    "guard_matches": bool(metric_guard["matches"]),
                    "duration_seconds": time.perf_counter() - run_started,
                }
                per_seed[str(seed)] = row
                path = npz_save_path(pred_dir, arm_name, nu, asset, seed)
                payload = {
                    key: np.asarray(test_arrays[key])
                    for key in ("mu", "variance", "target", "end_time_ns")
                }
                payload.update(
                    {
                        "aleatoric_variance": np.asarray(
                            arrays_by_split["test"].aleatoric_variance,
                            dtype=np.float64,
                        ),
                        "epistemic_variance": np.asarray(
                            arrays_by_split["test"].epistemic_variance,
                            dtype=np.float64,
                        ),
                        "arm": np.array(arm_name),
                        "nu": np.array(nu),
                        "asset": np.array(asset),
                        "seed": np.array(seed),
                        "best_epoch": np.array(int(result.best_epoch)),
                    }
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, **payload)
                print(
                    f"  {candidate_name(arm_name, nu)} {asset} seed {seed}: "
                    f"corr={row['correlation']:.4f} "
                    f"nll={row['gaussian_nll_normalized']:.4f} "
                    f"sigma_cv={row['sigma_cv']:.3f} "
                    f"clim={row['climatology_delta']:+.4f} "
                    f"cov50/80/95="
                    f"{row['coverage']['50']:.3f}/"
                    f"{row['coverage']['80']:.3f}/"
                    f"{row['coverage']['95']:.3f} "
                    f"z2={row['mean_z_square']:.3f} "
                    f"epoch={row['best_epoch']} "
                    f"({row['duration_seconds']:.1f}s, "
                    f"guard {metric_guard['matches']})",
                    flush=True,
                )
            nu_rows[nu_label(nu)] = per_seed
        arms[arm_name] = nu_rows
    meta = {
        "asset": asset,
        "label": phase15.ASSET_SPECS[asset]["label"],
        "target_scale": target_scale,
        "split_sizes": {
            name: int(len(getattr(rig.prepared, name)))
            for name in ("train", "validation", "test")
        },
        "arms": arms,
        "duration_seconds": time.perf_counter() - started,
        "reused_cache": False,
    }
    cache_path.write_text(json.dumps(sanitize(meta), indent=1))
    return meta


# --------------------------------------------------------------------------- #
# Stage: analysis -- deltas vs published nu=inf rows, verdict rules, and the
# conditional frozen-rule application (phase-15 functions, verbatim)
# --------------------------------------------------------------------------- #
def published_single_best() -> dict[str, Any]:
    """Published nu=inf per-seed rows: phase-13 single_best (canonical)."""
    runs = json.loads(PHASE13_JSON.read_text())["runs"]
    out: dict[str, Any] = {}
    for arm_name in ARM_ORDER:
        out[arm_name] = {}
        for asset in ASSET_KEYS:
            out[arm_name][asset] = {}
            for seed in SEEDS:
                variant = runs[arm_name][asset][str(seed)]["variants"][
                    "single_best"
                ]
                out[arm_name][asset][str(seed)] = {
                    "correlation": float(variant["point_test"]["correlation"]),
                    "gaussian_nll_normalized": float(
                        variant["point_test"]["gaussian_nll_normalized"]
                    ),
                    "gaussian_crps_raw_return": float(
                        variant["point_test"]["gaussian_crps_raw_return"]
                    ),
                    "climatology_delta": float(
                        variant["variance_test"]["climatology_delta"]
                    ),
                    "mean_z_square": float(
                        variant["variance_test"]["mean_z_square"]
                    ),
                    "sigma_cv": float(variant["variance_test"]["sigma_cv"]),
                    "coverage": {
                        level: float(variant["coverage_test"][level])
                        for level in COVERAGE_LEVELS
                    },
                }
    return out


def phase14_crosscheck(inf_rows: dict[str, Any]) -> dict[str, Any]:
    """Published phase-14 kl_0.1 seed means vs the phase-13 rows' means."""
    table = json.loads(PHASE14_SUMMARY.read_text())["table"]
    diffs: dict[str, Any] = {}
    for arm_name in ARM_ORDER:
        for asset in ASSET_KEYS:
            phase14_row = table[arm_name][asset]["kl_0.1"]
            nlls = [
                inf_rows[arm_name][asset][str(seed)]["gaussian_nll_normalized"]
                for seed in SEEDS
            ]
            covs = {
                level: float(np.mean([
                    inf_rows[arm_name][asset][str(seed)]["coverage"][level]
                    for seed in SEEDS
                ]))
                for level in COVERAGE_LEVELS
            }
            diffs[f"{arm_name}__{asset}"] = {
                "nll_mean_abs_diff": float(
                    abs(float(np.mean(nlls)) - float(phase14_row["nll"]["mean"]))
                ),
                "coverage_abs_diff": {
                    level: float(
                        abs(covs[level] - float(
                            phase14_row["coverage"][level]["mean"]
                        ))
                    )
                    for level in COVERAGE_LEVELS
                },
            }
    return diffs


def seed_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "per_seed": [float(value) for value in array],
    }


def compare_to_published(
    candidate_rows: dict[str, dict[str, Any]],
    inf_rows: dict[str, Any],
) -> dict[str, Any]:
    """Per (arm, nu, asset): deltas, noise gates, coverage gates."""
    comparison: dict[str, Any] = {}
    for arm_name in ARM_ORDER:
        nu_blocks: dict[str, Any] = {}
        for nu in NUS:
            per_asset: dict[str, Any] = {}
            nu_rows = candidate_rows[arm_name][nu_label(nu)]
            for asset in ASSET_KEYS:
                cand = {
                    key: [nu_rows[asset][str(seed)][key] for seed in SEEDS]
                    for key in (
                        "correlation", "gaussian_nll_normalized",
                        "gaussian_crps_raw_return", "climatology_delta",
                        "mean_z_square", "sigma_cv",
                    )
                }
                inf = {
                    key: [inf_rows[arm_name][asset][str(seed)][key] for seed in SEEDS]
                    for key in (
                        "correlation", "gaussian_nll_normalized",
                        "gaussian_crps_raw_return", "climatology_delta",
                        "mean_z_square", "sigma_cv",
                    )
                }
                cand_cov = {
                    level: [
                        nu_rows[asset][str(seed)]["coverage"][level]
                        for seed in SEEDS
                    ]
                    for level in COVERAGE_LEVELS
                }
                inf_cov = {
                    level: [
                        inf_rows[arm_name][asset][str(seed)]["coverage"][level]
                        for seed in SEEDS
                    ]
                    for level in COVERAGE_LEVELS
                }
                nll_gain = [
                    inf["gaussian_nll_normalized"][index]
                    - cand["gaussian_nll_normalized"][index]
                    for index in range(len(SEEDS))
                ]
                nll_inf_summary = seed_summary(inf["gaussian_nll_normalized"])
                noise_band = NOISE_SIGMAS * nll_inf_summary["std"]
                seed_mean_gain = float(np.mean(nll_gain))
                paired_gain = seed_summary(nll_gain)
                coverage_error = {}
                for tag, covs in (("candidate", cand_cov), ("nu_inf", inf_cov)):
                    per_seed_error = [
                        sum(
                            abs(covs[level][index] - NOMINAL_COVERAGE[level])
                            for level in COVERAGE_LEVELS
                        )
                        for index in range(len(SEEDS))
                    ]
                    coverage_error[tag] = seed_summary(per_seed_error)
                nll_candidate_summary = seed_summary(
                    cand["gaussian_nll_normalized"]
                )
                per_asset[asset] = {
                    "candidate_seed_summary": {
                        key: seed_summary(cand[key])
                        for key in (
                            "correlation", "gaussian_nll_normalized",
                            "gaussian_crps_raw_return", "climatology_delta",
                            "mean_z_square", "sigma_cv",
                        )
                    },
                    "nu_inf_published_seed_summary": {
                        key: seed_summary(inf[key])
                        for key in (
                            "correlation", "gaussian_nll_normalized",
                            "gaussian_crps_raw_return", "climatology_delta",
                            "mean_z_square", "sigma_cv",
                        )
                    },
                    "delta_seed_mean": {
                        # candidate - published (positive = t larger)
                        key: float(
                            np.mean(cand[key]) - np.mean(inf[key])
                        )
                        for key in (
                            "correlation", "gaussian_nll_normalized",
                            "gaussian_crps_raw_return", "climatology_delta",
                            "mean_z_square", "sigma_cv",
                        )
                    },
                    "nll_gain_vs_inf": {
                        "per_seed": paired_gain["per_seed"],
                        "seed_mean_gain": seed_mean_gain,
                        "nu_inf_seed_std": nll_inf_summary["std"],
                        "noise_band_2x": noise_band,
                        "beyond_noise": bool(seed_mean_gain > noise_band),
                        "paired_seed_mean_gain": paired_gain["mean"],
                        "paired_gain_seed_std": paired_gain["std"],
                        "paired_beyond_noise_context": bool(
                            paired_gain["mean"]
                            > NOISE_SIGMAS * paired_gain["std"]
                        ),
                    },
                    "coverage": {
                        "candidate_total_abs_error": coverage_error["candidate"],
                        "nu_inf_total_abs_error": coverage_error["nu_inf"],
                        "improved": bool(
                            coverage_error["candidate"]["mean"]
                            < coverage_error["nu_inf"]["mean"]
                        ),
                        "per_level_mean": {
                            level: {
                                "candidate": float(np.mean(cand_cov[level])),
                                "nu_inf": float(np.mean(inf_cov[level])),
                            }
                            for level in COVERAGE_LEVELS
                        },
                    },
                    "nll_not_harmed": bool(
                        nll_candidate_summary["mean"]
                        <= nll_inf_summary["mean"] + noise_band
                    ),
                    "coverage_improved_without_nll_harm": bool(
                        coverage_error["candidate"]["mean"]
                        < coverage_error["nu_inf"]["mean"]
                        and nll_candidate_summary["mean"]
                        <= nll_inf_summary["mean"] + noise_band
                    ),
                }
            nu_blocks[nu_label(nu)] = per_asset
        comparison[arm_name] = nu_blocks
    return comparison


def descriptive_verdicts(comparison: dict[str, Any]) -> dict[str, Any]:
    verdicts: dict[str, Any] = {}
    material_pairs: list[str] = []
    for arm_name in ARM_ORDER:
        for nu in NUS:
            block = comparison[arm_name][nu_label(nu)]
            beyond = [
                asset for asset in ASSET_KEYS if block[asset][
                    "nll_gain_vs_inf"
                ]["beyond_noise"]
            ]
            coverage = [
                asset for asset in ASSET_KEYS if block[asset][
                    "coverage_improved_without_nll_harm"
                ]
            ]
            pair = f"{arm_name}__{nu_label(nu)}"
            verdicts[pair] = {
                "assets_beyond_noise": beyond,
                "n_beyond_noise": len(beyond),
                "descriptive_nll_pass": bool(len(beyond) >= ASSET_TARGET),
                "assets_coverage_improved_without_harm": coverage,
                "n_coverage_improved_without_harm": len(coverage),
            }
            if len(beyond) >= ASSET_TARGET:
                material_pairs.append(pair)
    return {
        "rule": (
            "descriptive pass iff some (arm, nu) beats the published nu=inf "
            f"test NLL by more than {NOISE_SIGMAS:g}x the nu=inf seed-std on "
            f">= {ASSET_TARGET} of 4 assets; the frozen rule is applied only "
            "to such pairs"
        ),
        "per_pair": verdicts,
        "material_pairs": material_pairs,
        "any_material": bool(material_pairs),
    }


def reference_guard(
    asset: str, reference_name: str, reference: dict[str, np.ndarray],
    target_scale: float,
) -> dict[str, Any]:
    cache = json.loads((PHASE15_PRED / f"cache__{asset}.json").read_text())
    cached = cache["metrics"][reference_name]
    mine = phase15.metrics_from_arrays(reference, target_scale)
    diffs = {
        key: abs(mine[key] - float(cached[key]))
        for key in (
            "correlation", "gaussian_nll_normalized",
            "gaussian_crps_raw_return",
        )
    }
    return {
        "label": f"{reference_name}_saved_npz_vs_phase15_cache[{asset}]",
        "abs_diff": diffs,
        "matches": bool(max(diffs.values()) <= GUARD_ATOL),
    }


def combine_seed_matched(boots: list[dict[str, Any]]) -> dict[str, Any]:
    """Select seed k's delta against reference k; all runs share RNG indices."""
    result = dict(boots[0])
    for section in ("draws", "points"):
        result[section] = {
            metric: np.stack(
                [boot[section][metric][..., k] for k, boot in enumerate(boots)], axis=-1
            )
            for metric in boots[0][section]
        }
    return result


def uncertainty_seat_reference(asset: str, seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load the actual phase-18 seat, not a newly fitted calibration.

    Files: results/phase18/predictions/residual_rv6_cv__<asset>__seed<k>.npz;
    cache__<asset>.json records the validation-selected variant and c_v3.
    """
    path = phase15.npz_path(PHASE18_PRED, "residual_rv6_cv", asset, seed)
    reference = phase15.load_arrays(path)
    cache = json.loads((PHASE18_PRED / f"cache__{asset}.json").read_text())
    original = phase15.load_arrays(phase15.npz_path(PHASE15_PRED, "residual_rv6", asset, seed))
    variant = cache["winner_variant"]
    if variant not in ("V0_no_cal", "V3_val_tail50"):
        raise ValueError(f"unexpected recorded phase-18 seat variant: {variant}")
    factor = 1.0 if variant == "V0_no_cal" else float(cache["fits_per_seed"][str(seed)]["c_v3"])
    matches = all(np.array_equal(reference[key], original[key])
                  for key in ("mu", "target", "end_time_ns"))
    matches = matches and np.array_equal(reference["variance"], original["variance"] * factor)
    if not matches:
        raise ValueError(f"recorded uncertainty seat mismatch: {path}")
    return reference, {"label": str(path.relative_to(REPO_ROOT)),
                       "variant": variant, "matches": True}


def apply_frozen_rule(
    pair: str, candidate_seed_arrays: dict[str, list[dict[str, np.ndarray]]],
    target_scales: dict[str, float], asset_keys: list[str],
) -> dict[str, Any]:
    """The frozen leaderboard rule, phase-15 functions verbatim.

    The candidate (t arm) is scored against ITS OWN incumbent reference
    (residual_rv6 -> rv6_ols; raw_f10 -> phase-18 residual_rv6_cv) with the
    bootstrap conventions: comparison slot, master seed, block size, draws,
    pooling sentinel.
    """
    arm_name = pair.split("__")[0]
    comp_index, reference_name = COMPARISON_SLOTS[arm_name]
    print(
        f"frozen rule: {pair} vs {reference_name} (phase-15 conventions, "
        f"comparison slot {comp_index})",
        flush=True,
    )
    per_asset: dict[str, Any] = {}
    pooled_inputs: list[dict[str, Any]] = []
    pooled_by_seed: list[list[dict[str, Any]]] = [[] for _ in SEEDS]
    guards: dict[str, Any] = {}
    for asset_index, asset in enumerate(asset_keys):
        target_scale = target_scales[asset]
        if reference_name == "residual_rv6_cv":
            references = []
            for seed in SEEDS:
                reference, guard = uncertainty_seat_reference(asset, seed)
                references.append(reference)
                guards[f"{reference_name}__{asset}__seed{seed}"] = guard
        else:
            reference = phase15.load_arrays(
                phase15.npz_path(PHASE15_PRED, reference_name, asset, None)
            )
            references = [reference]
            guards[f"{reference_name}__{asset}"] = reference_guard(
                asset, reference_name, reference, target_scale
            )
        boots = []
        for k, reference in enumerate(references):
            for candidate in candidate_seed_arrays[asset]:
                if not np.array_equal(candidate["end_time_ns"], reference["end_time_ns"]):
                    raise ValueError(f"candidate/seat anchor mismatch: {asset}")
            boot = phase15.bootstrap_comparison(
                candidate_seed_arrays[asset], reference, target_scale,
                phase15.BLOCK_SIZE, phase15.N_DRAWS,
                np.random.default_rng([phase15.BOOTSTRAP_MASTER_SEED, comp_index, asset_index]),
            )
            boot["arrays"] = {"candidate_seeds": candidate_seed_arrays[asset], "reference": reference}
            boots.append(boot)
            if reference_name == "residual_rv6_cv":
                pooled_by_seed[k].append(boot)
            else:
                pooled_inputs.append(boot)
        bootstrap = combine_seed_matched(boots) if len(boots) > 1 else boots[0]
        per_asset[asset] = {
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
            f"{per_asset[asset]['delta_nll']['point_delta_seed_mean']:+.4f} "
            f"CI [{per_asset[asset]['delta_nll']['seed_mean_ci95'][0]:+.4f}, "
            f"{per_asset[asset]['delta_nll']['seed_mean_ci95'][1]:+.4f}]",
            flush=True,
        )
    groups = pooled_by_seed if reference_name == "residual_rv6_cv" else [pooled_inputs]
    pooled_boots = [phase15.bootstrap_pooled(
        group, phase15.BLOCK_SIZE, phase15.N_DRAWS,
        np.random.default_rng([phase15.BOOTSTRAP_MASTER_SEED, comp_index, phase15.POOLED_STREAM_KEY]),
    ) for group in groups]
    pooled = combine_seed_matched(pooled_boots) if len(pooled_boots) > 1 else pooled_boots[0]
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
    rule = phase15.rule_verdict(
        pair, reference_name, per_asset, pooled_summary
    )
    return {
        "pair": pair,
        "arm": arm_name,
        "reference": reference_name,
        "comparison_slot": comp_index,
        "per_asset": per_asset,
        "pooled": pooled_summary,
        "rule_application": rule,
        "reference_guards": guards,
        "bootstrap_protocol": {
            "block_size_anchors": phase15.BLOCK_SIZE,
            "n_draws": phase15.N_DRAWS,
            "master_seed": phase15.BOOTSTRAP_MASTER_SEED,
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
        help="reuse cached t per-example predictions when present",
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
    if "collect" in args.stages:
        if gate is not None and not gate["passed"]:
            print(
                "REPRODUCTION GATE FAILED -- no t number is scored; "
                "collect/analyze refuse to run (honest gate failure).",
                flush=True,
            )
            payload = {
                "experiment": "phase19_t_likelihood",
                "date": time.strftime("%Y-%m-%d"),
                "reproduction_gate": gate,
                "scored": False,
                "verdict_text": (
                    "gate failure -- the nu=inf plain-Gaussian harness did "
                    "not reproduce the published BTC rows; no in-training-t "
                    "claim is made"
                ),
                "provenance_at_start": provenance_start,
                "provenance_at_end": provenance_snapshot(),
                "wall_seconds": time.perf_counter() - overall_started,
            }
            for name in ("t_likelihood.json", "verdict.json"):
                (out_dir / name).write_text(
                    json.dumps(sanitize(payload), indent=1)
                )
            return 1
        for asset in asset_keys:
            metas[asset] = collect_asset(asset, pred_dir, args.reuse)
    elif "analyze" in args.stages:
        for asset in asset_keys:
            cache_path = pred_dir / f"cache__{asset}.json"
            if not cache_path.exists():
                raise SystemExit(
                    f"analyze needs {cache_path}; run the collect stage first"
                )
            metas[asset] = json.loads(cache_path.read_text())

    if "analyze" not in args.stages:
        print(f"collect done in {time.perf_counter() - overall_started:.1f}s")
        return 0

    # ---- deltas vs the published nu=inf rows ------------------------------
    inf_rows = published_single_best()
    crosscheck = phase14_crosscheck(inf_rows)
    candidate_rows: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for arm_name in ARM_ORDER:
        for nu in NUS:
            for asset in asset_keys:
                candidate_rows.setdefault(arm_name, {}).setdefault(
                    nu_label(nu), {}
                )[asset] = metas[asset]["arms"][arm_name][nu_label(nu)]
    grid: dict[str, Any] = {}
    for arm_name in ARM_ORDER:
        for nu in NUS:
            grid[candidate_name(arm_name, nu)] = {
                asset: {
                    "per_seed": candidate_rows[arm_name][nu_label(nu)][asset],
                    "seed_summary": {
                        key: seed_summary([
                            candidate_rows[arm_name][nu_label(nu)][asset][
                                str(seed)
                            ][key]
                            for seed in SEEDS
                        ])
                        for key in (
                            "correlation", "gaussian_nll_normalized",
                            "gaussian_crps_raw_return", "climatology_delta",
                            "mean_z_square", "sigma_cv",
                        )
                    },
                    "published_nu_inf": inf_rows[arm_name][asset],
                }
                for asset in asset_keys
            }
    # Restrict the comparison to the assets actually run.
    comparison_input = {
        arm_name: {
            nu_label(nu): {
                asset: candidate_rows[arm_name][nu_label(nu)][asset]
                for asset in asset_keys
            }
            for nu in NUS
        }
        for arm_name in ARM_ORDER
    }
    comparison = compare_to_published(comparison_input, inf_rows)
    for arm_name in ARM_ORDER:
        for nu in NUS:
            for asset in asset_keys:
                block = comparison[arm_name][nu_label(nu)][asset]
                cand_nll = block["candidate_seed_summary"][
                    "gaussian_nll_normalized"
                ]["mean"]
                inf_nll = block["nu_inf_published_seed_summary"][
                    "gaussian_nll_normalized"
                ]["mean"]
                gain = block["nll_gain_vs_inf"]["seed_mean_gain"]
                band = block["nll_gain_vs_inf"]["noise_band_2x"]
                beyond = block["nll_gain_vs_inf"]["beyond_noise"]
                print(
                    f"  {candidate_name(arm_name, nu)} {asset}: "
                    f"NLL {cand_nll:.4f} vs inf {inf_nll:.4f} "
                    f"(gain {gain:+.4f}, band {band:.4f}, "
                    f"beyond={beyond}), "
                    f"cov_imp_wo_harm="
                    f"{block['coverage_improved_without_nll_harm']}",
                    flush=True,
                )
    descriptive = descriptive_verdicts(comparison)

    # ---- frozen-rule application, ONLY for material pairs -----------------
    applications: dict[str, Any] = {}
    if descriptive["any_material"]:
        for pair in descriptive["material_pairs"]:
            arm_name, nu_text = pair.split("__")
            nu = NU_INF if nu_text == "inf" else float(nu_text[2:])
            candidate_seed_arrays: dict[str, list[dict[str, np.ndarray]]] = {}
            for asset in asset_keys:
                seeds = []
                for seed in SEEDS:
                    with np.load(
                        npz_save_path(pred_dir, arm_name, nu, asset, seed),
                        allow_pickle=False,
                    ) as data:
                        seeds.append(
                            {
                                "mu": np.asarray(data["mu"]),
                                "variance": np.asarray(data["variance"]),
                                "target": np.asarray(data["target"]),
                            }
                        )
                candidate_seed_arrays[asset] = seeds
            applications[pair] = apply_frozen_rule(
                pair,
                candidate_seed_arrays,
                {asset: float(metas[asset]["target_scale"]) for asset in asset_keys},
                asset_keys,
            )
    else:
        print(
            "frozen rule NOT applied: no (arm, nu) beats the nu=inf rows "
            f"beyond seed noise on >= {ASSET_TARGET}/4 assets",
            flush=True,
        )

    # ---- verdict text (pre-registered shapes) -----------------------------
    best_pair, best_block = max(
        (
            (pair, block)
            for pair, block in descriptive["per_pair"].items()
        ),
        key=lambda item: item[1]["n_beyond_noise"],
    )
    if descriptive["any_material"]:
        rule_bits = []
        for pair, application in applications.items():
            rule = application["rule_application"]
            rule_bits.append(
                f"{pair} vs {application['reference']}: "
                f"replaces_incumbent="
                f"{rule['candidate_replaces_incumbent']}, pooled dNLL CI "
                f"[{rule['pooled_delta_nll_ci95'][0]:+.4f}, "
                f"{rule['pooled_delta_nll_ci95'][1]:+.4f}]"
            )
        verdict_text = (
            f"descriptive signal -- in-training t beats the nu=inf rows "
            f"beyond seed noise on {best_block['n_beyond_noise']}/4 assets "
            f"for {best_pair} ({', '.join(best_block['assets_beyond_noise'])}); "
            f"frozen rule: {'; '.join(rule_bits)}."
        )
    else:
        verdict_text = (
            "honest negative -- in-training Student-t NLL (nu=4/8) never "
            "beats the published nu=inf test NLL beyond the seed-noise band "
            f"(2 x seed-std) on more than {best_block['n_beyond_noise']}/4 "
            f"assets (best: {best_pair}"
            + (
                f" on {', '.join(best_block['assets_beyond_noise'])}"
                if best_block["assets_beyond_noise"]
                else " on no asset"
            )
            + "); coverage moves without NLL harm on "
            f"{best_block['n_coverage_improved_without_harm']}/4 assets at "
            "best. The post-hoc t verdict (phase 11, <= 0.03 nats) now "
            "extends to in-training: the tail likelihood question is closed."
        )

    date = time.strftime("%Y-%m-%d")
    payload = {
        "experiment": "phase19_t_likelihood",
        "date": date,
        "question": (
            "does IN-TRAINING Student-t NLL (nu=4/8, variance-matched "
            "scale s^2 = sigma^2 (nu-2)/nu) improve the canonical arms "
            "where the post-hoc t (phase 11, <= 0.03 nats) did not?"
        ),
        "pre_registration": {
            "parameterization": (
                "t_nu(mu, s) with s^2 = sigma^2 * (nu-2)/nu so the t's "
                "variance equals the model's sigma^2 (nu > 2); log p(y) = "
                "lgamma((nu+1)/2) - lgamma(nu/2) - 0.5*log(nu*pi) - log(s) "
                "- ((nu+1)/2)*log(1 + (1/nu)*((y-mu)/s)^2); training loss = "
                "mean(-log p); grid nu in {4, 8}"
            ),
            "mechanism": (
                "monkeypatch of the module-level bayesian_neural.training."
                "gaussian_nll name during each candidate train_model call "
                "(train_epoch resolves it at call time); restored after "
                "every run; the package file is never modified"
            ),
            "selection_discipline": (
                "best-epoch selection stays the package's validation "
                "Gaussian NLL (predictive_nll, untouched); all reported "
                "validation/test metrics are the Gaussian formula on the "
                "trained (mu, sigma^2), comparable with every published row"
            ),
            "grid": (
                "arms {residual_rv6, raw_f10} x nu {4, 8} x 4 assets x "
                "3 seeds + the nu=inf BTC gate; other assets' nu=inf rows "
                "come from the published artifacts"
            ),
            "published_reference": (
                "results/phase13/ensemble_posterior.json variants."
                "single_best per arm/asset/seed (canonical validation-"
                "selected checkpoint), cross-checked against "
                "results/phase14/summary.json kl_0.1 seed means"
            ),
            "verdict_rules": (
                "NLL beyond noise: mean per-seed gain > 2 x nu=inf seed-std "
                "on >= 2/4 assets for either nu; coverage improved without "
                "NLL harm tracked per asset; frozen rule applied ONLY to "
                "material pairs, vs the arm's own incumbent reference"
            ),
            "leaderboard_note": (
                "docs/leaderboard.md is never written by this script; the "
                "main session lands a row if the frozen rule ever passes"
            ),
        },
        "reproduction_gate": gate,
        "published_reference_crosscheck_phase14": crosscheck,
        "grid": grid,
        "comparison_vs_published_nu_inf": comparison,
        "descriptive_verdicts": descriptive,
        "frozen_rule_applications": (
            applications
            if applications
            else {
                "applied": False,
                "reason": (
                    "no (arm, nu) beat the nu=inf rows beyond seed noise on "
                    f">= {ASSET_TARGET}/4 assets"
                ),
            }
        ),
        "verdict_text": verdict_text,
        "provenance_at_start": provenance_start,
        "provenance_at_end": provenance_snapshot(),
        "wall_seconds": time.perf_counter() - overall_started,
    }
    payload_path = out_dir / "t_likelihood.json"
    payload_path.write_text(json.dumps(sanitize(payload), indent=1))
    print(f"wrote {payload_path}", flush=True)

    guards_ok = all(
        row["guard_matches"]
        for asset in asset_keys
        for arm_name in ARM_ORDER
        for nu in NUS
        for row in metas[asset]["arms"][arm_name][nu_label(nu)].values()
    )
    verdict = {
        "experiment": "phase19_t_likelihood",
        "date": date,
        "reproduction_gate_passed": (
            bool(gate["passed"]) if gate is not None else "not re-run"
        ),
        "all_package_metric_guards_1e9": bool(guards_ok),
        "descriptive_rule": descriptive["rule"],
        "per_pair": descriptive["per_pair"],
        "material_pairs": descriptive["material_pairs"],
        "frozen_rule_applied": bool(applications),
        "frozen_rule_outcome": {
            pair: {
                "reference": application["reference"],
                "candidate_replaces_incumbent": application["rule_application"][
                    "candidate_replaces_incumbent"
                ],
                "pooled_delta_nll_ci95": application["rule_application"][
                    "pooled_delta_nll_ci95"
                ],
                "per_asset_delta_corr_ci_lower": application[
                    "rule_application"
                ]["per_asset_delta_corr_ci_lower"],
            }
            for pair, application in applications.items()
        },
        "verdict_text": verdict_text,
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
