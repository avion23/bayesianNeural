#!/usr/bin/env python3
"""Phase 13: a moment-matched checkpoint-ensemble posterior (sampling-free).

Question
--------
Phases 9-10 found the residual recipe's "posterior" is not trajectory-based:
best-epoch selection lands at epochs 1-2, the posterior std stays at
0.985-0.997x the prior, sigma_cv is 0.08-0.14, and the arm loses to a constant
train-variance climatology on 3/4 assets.  The loss is
``NLL + kl_weight * KL / N`` (training.py) with canonical ``kl_weight=0.1``,
so the trained objective is q proportional to p(D|w) p(w)^0.1 -- a 10x-widened
prior that pins the epistemic variance near its initialization.  This phase
asks whether the TRAINING TRAJECTORY itself contains honest epistemic
information that single-checkpoint selection discards.

Idea under test (pre-registered)
--------------------------------
``BayesianLinear.forward_moments`` propagates ARBITRARY per-weight (mu, sigma)
pairs exactly through the network, so a moment-matched checkpoint ensemble
needs zero new math and zero sampling: for every weight and bias tensor,

    ensemble_mu  = mean_k(mu_k)
    ensemble_std = sqrt(mean_k(mu_k^2) - ensemble_mu^2)     (population spread)

and the ensemble is encoded into the ordinary model as
``weight_mu = ensemble_mu``, ``weight_rho = inverse_softplus(ensemble_std -
std_floor)`` (because ``posterior_std = variance_floor + softplus(rho)``;
``std_floor = config.variance_floor = 1e-6``, guarded/clamped to stay strictly
above the floor).  The normal forward then propagates the ensemble moments
exactly.  NOTE: the analytical KL of this ensemble posterior is NOT the
per-checkpoint KL and is not comparable to anything reported so far -- all
epistemic metrics below are reported WITHOUT a KL claim.

Protocol
--------
Arms (phase-8/10 wiring, imported unmodified): residual-RV6
(``residualrv6_f10_clipfix``: f10 inputs, 6-column RV-ladder residualization,
clipfix regime) and raw f10 winner-regime (skip off).  4 assets x 3 seeds,
kl_weight=0.1, kl_warmup_epochs=0, epochs=100, patience=40, min_epochs=10,
batch 256, num_threads=1.  A script-side epoch loop REUSES the production
kernel (``train_epoch``, ``_optimizer``, ``kl_weight_for_epoch``,
``predict_split`` imported from ``bayesian_neural.training``; phase-9 trace
precedent) and deep-copies the CPU state dict every epoch.

Candidates (pre-registered): moment-matched ensemble of the LAST 10 epochs
(k=10, primary) and LAST 3 epochs (k=3, robustness) -- this removes best-epoch
selection entirely for the candidates.  References: (a) the recipe's usual
validation-NLL single-best checkpoint, (b) the final-epoch checkpoint.

Metrics per arm/asset/seed/variant: test correlation (guard: BTC residual
corr >= 0.658), NLL, sigma_cv, Spearman(sigma, |err|), climatology delta
(residual phase-9 baseline loses 3/4; target >= 3/4 wins), coverage 50/80/95,
epistemic share, and posterior-std/prior ratio (the ensemble should show REAL
trajectory-based epistemic, not the 0.99x-init-prior of the recipe).

Pre-registered verdict rule
---------------------------
The ensemble posterior is recommended (as a reporting-time construct,
script-level; nothing in the package changes) iff the k=10 ensemble on the
residual-RV6 arm beats the single-best reference on climatology wins
(>= 3/4 assets with seed-mean test climatology_delta < 0, and strictly more
winning assets than the single-best reference) AND sigma_cv >= 0.3 on >= 2
assets, without violating the correlation guard on any asset (BTC residual:
seed-mean corr >= 0.658 absolute; every asset: seed-mean corr >= single-best
mean - 2 x single-best seed-std).  Otherwise: honest negative with numbers.

Determinism: the trace loop seeds python/numpy/torch from ``config.seed`` and
enables deterministic algorithms exactly as ``train_model`` does, and reuses
the production ``train_epoch``/``predict_split``; the verify stage asserts
per-seed bitwise agreement (1e-9) with the published phase-8 rows (raw f6
winner and residual-RV6) and with the phase-10 raw-f10 3-seed summary, which
also proves trace-vs-train_model faithfulness.  Script-only: the package is
only imported, never modified.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase13_ensemble_posterior.py
     [--stages verify main] [--out results/phase13]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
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
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)
import scripts.phase5_cross_asset as phase5  # noqa: E402  (read-only import)
import scripts.phase8_multiscale as phase8  # noqa: E402  (read-only import)
import scripts.phase10_variance_head as phase10  # noqa: E402  (read-only)
import phase9_uncertainty_audit as phase9  # noqa: E402  (read-only import)

from bayesian_neural.data import prepare_data  # noqa: E402
from bayesian_neural.evaluation import (  # noqa: E402
    PredictionArrays,
    evaluate_predictions,
    predictive_nll,
)
from bayesian_neural.probability import inverse_softplus  # noqa: E402
from bayesian_neural.progress import clone_state_dict  # noqa: E402
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    _optimizer,
    build_model,
    kl_weight_for_epoch,
    predict_split,
    train_epoch,
)

DEFAULT_OUT = REPO_ROOT / "results" / "phase13"
BATCH_SIZE = phase8.BATCH_SIZE
SEEDS = phase8.SEEDS
SPLIT_NAMES = ("train", "validation", "test")
ASSET_KEYS = ("btc", "ethusdt", "bnbusdt", "dogeusdt")

RESIDUAL_ARM = phase10.RESIDUAL_ARM  # "residual_rv6"
RAW_ARM = phase10.RAW_F10_ARM  # "raw_f10"
ARMS = {
    RESIDUAL_ARM: phase10.ARMS[RESIDUAL_ARM],
    RAW_ARM: phase10.ARMS[RAW_ARM],
}
RV6_LADDER = phase10.RV6_LADDER

ENSEMBLE_K_PRIMARY = 10
ENSEMBLE_K_ROBUSTNESS = 3
VARIANTS = ("single_best", "final_epoch", "ensemble_last3", "ensemble_last10")
STD_FLOOR_TINY = 1e-12

# Pre-registered thresholds (see module docstring; fixed before the run).
BTC_RESIDUAL_CORR_GUARD = 0.658
SIGMA_CV_TARGET = 0.3
SIGMA_CV_ASSET_TARGET = 2
CLIMATOLOGY_WIN_TARGET = 3  # of 4 assets, residual arm
CORR_GUARD_SEED_SIGMAS = 2.0

POINT_KEYS = (
    "correlation",
    "gaussian_nll_normalized",
    "gaussian_crps_raw_return",
)
VARIANCE_KEYS = (
    "nll_normalized",
    "climatology_nll",
    "climatology_delta",
    "mean_z_square",
    "mean_sigma_normalized",
    "sigma_cv",
    "spearman",
    "epistemic_share",
)

PROVENANCE_FILES = phase10.PROVENANCE_FILES


# --------------------------------------------------------------------------- #
# Provenance and JSON plumbing (phase-10 conventions)
# --------------------------------------------------------------------------- #
def sanitize(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [sanitize(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float):
        return float(value)
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance_snapshot() -> dict[str, str]:
    return {
        relative: (
            sha256(REPO_ROOT / relative)
            if (REPO_ROOT / relative).exists()
            else "MISSING"
        )
        for relative in PROVENANCE_FILES
    }


def environment() -> dict[str, Any]:
    commit = "unknown"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance is best-effort
        pass
    return {
        "git_head": commit,
        "git_note": "run is uncommitted work; hashes pin the exact sources",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(sanitize(payload), indent=1))
    print(f"wrote {path}", flush=True)


# --------------------------------------------------------------------------- #
# Ensemble math: moment-match k checkpoints into one exact (mu, sigma) model
# --------------------------------------------------------------------------- #
def inverse_softplus_tensor(values: torch.Tensor) -> torch.Tensor:
    """Elementwise :func:`bayesian_neural.probability.inverse_softplus`.

    Same piecewise formula (identity above 20, else log(expm1(x))), evaluated
    in float64 to avoid the float32 expm1 overflow above x ~ 88 and cast back.
    Equality with the scalar package function is asserted by
    ``inverse_softplus_wiring_guard`` in the verify stage.
    """
    x = values.detach().double()
    return torch.where(x > 20.0, x, torch.log(torch.expm1(x))).to(values.dtype)


def inverse_softplus_wiring_guard() -> dict[str, Any]:
    """Assert the vectorized inverse-softplus equals the package scalar."""
    sample = torch.tensor(
        [1e-12, 1e-6, 1e-3, 0.05, 0.1, 1.0, 5.0, 19.9, 20.0, 20.1, 40.0, 90.0],
        dtype=torch.float64,
    )
    vectorized = inverse_softplus_tensor(sample)
    scalar = torch.tensor(
        [inverse_softplus(float(value)) for value in sample], dtype=torch.float64
    )
    matches = bool(torch.equal(vectorized, scalar))
    if not matches:
        raise AssertionError(
            "inverse_softplus_tensor disagrees with "
            f"bayesian_neural.probability.inverse_softplus: {sample}"
        )
    return {"sample_values": sample.tolist(), "bitwise_equal": matches}


def moment_matched_ensemble_state(
    checkpoints: list[dict[str, torch.Tensor]], std_floor: float
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Encode the checkpoint ensemble as ONE exact (mu, sigma) state dict.

    For every weight/bias tensor: mean over checkpoints and population spread
    ``sqrt(E[w^2] - E[w]^2)``.  The spread is encoded as
    ``rho = inverse_softplus(std - std_floor)`` because
    ``BayesianLinear.posterior_std = std_floor + softplus(rho)``; std is
    clamped to stay strictly above ``std_floor`` so rho is finite.  Buffers
    (prior_std, architecture_version) must be identical across checkpoints
    and are copied.  NOTE: this encodes the ensemble's FIRST TWO MOMENTS, not
    its analytical KL -- no KL claim is made anywhere for ensembles.
    """
    reference = checkpoints[-1]
    state: dict[str, torch.Tensor] = {}
    std_values: list[float] = []
    relative_spread: list[float] = []
    for name, tensor in reference.items():
        if name.endswith(("weight_rho", "bias_rho")):
            continue  # ensemble rhos are computed from the mu spread below
        stack = torch.stack(
            [checkpoint[name].double() for checkpoint in checkpoints], dim=0
        )
        if name.endswith(("weight_mu", "bias_mu")):
            mean = stack.mean(dim=0)
            second_moment = stack.square().mean(dim=0)
            std = (second_moment - mean.square()).clamp_min(0.0).sqrt()
            guarded = std.clamp_min(std_floor + STD_FLOOR_TINY)
            state[name] = mean.to(tensor.dtype)
            state[name.removesuffix("_mu") + "_rho"] = inverse_softplus_tensor(guarded)
            std_values.extend(std.reshape(-1).tolist())
            mean_abs = mean.abs().reshape(-1).clamp_min(1e-12)
            relative_spread.extend((std.reshape(-1) / mean_abs).tolist())
        else:
            for checkpoint in checkpoints:
                if not torch.equal(checkpoint[name], reference[name]):
                    raise AssertionError(
                        f"checkpoint buffer {name} is not constant across the "
                        "ensemble; the moment-matched encoding assumes shared "
                        "priors and architecture"
                    )
            state[name] = reference[name].clone()
    diagnostics = {
        "k": len(checkpoints),
        "mean_weight_std": float(np.mean(std_values)),
        "min_weight_std": float(np.min(std_values)),
        "max_weight_std": float(np.max(std_values)),
        "median_relative_spread_std_over_abs_mu": float(np.median(relative_spread)),
    }
    return state, diagnostics


# --------------------------------------------------------------------------- #
# Traced training loop: bitwise-faithful train_model replica that keeps EVERY
# epoch's state dict (phase-9 trace precedent; production kernel imported)
# --------------------------------------------------------------------------- #
def traced_checkpoint_run(config, data) -> dict[str, Any]:
    started = time.perf_counter()
    device = torch.device("cpu")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    if previous_threads != config.num_threads:
        torch.set_num_threads(config.num_threads)
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        validation_inputs, validation_target = _normalized_tensors(
            data.validation, data
        )
        model = build_model(config).to(device)
        optimizer = _optimizer(model, config)
        validation_nll_by_epoch: list[float] = []
        kl_weight_by_epoch: list[float] = []
        checkpoints: list[dict[str, torch.Tensor]] = []
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        for epoch in range(1, config.epochs + 1):
            train_epoch(
                model, train_inputs, train_target, optimizer, config, epoch, device
            )
            model.reset_clamp_stats()
            validation_predictions = predict_split(
                model,
                validation_inputs,
                validation_target,
                config.batch_size,
                device,
            )
            validation_nll = predictive_nll(validation_predictions)
            validation_nll_by_epoch.append(validation_nll)
            kl_weight_by_epoch.append(float(kl_weight_for_epoch(config, epoch)))
            checkpoints.append(clone_state_dict(model.state_dict()))
            if validation_nll < best_metric:
                best_metric = validation_nll
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
            if epoch >= config.min_epochs and stale >= config.patience:
                break
        return {
            "checkpoints": checkpoints,
            "validation_nll_by_epoch": validation_nll_by_epoch,
            "kl_weight_by_epoch": kl_weight_by_epoch,
            "best_epoch": best_epoch,
            "final_epoch": len(validation_nll_by_epoch),
            "duration_seconds": time.perf_counter() - started,
        }
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)


# --------------------------------------------------------------------------- #
# Per-asset data bank (mirrors the phase-10 rig; models passed explicitly)
# --------------------------------------------------------------------------- #
class AssetRig:
    """Loaded asset + the phase-8 DataBank views the two arms need."""

    def __init__(self, asset_key: str, spec: dict[str, Any]) -> None:
        started = time.perf_counter()
        self.key = asset_key
        self.label = spec["label"]
        self.market, self.loader_notes = phase5.load_market(spec)
        self.prepared = prepare_data(self.market, phase8.base_config())
        self.bank = phase8.DataBank(self.market, self.prepared)
        residual_data, rv6_predictions, rv6_coefficients = self.bank.residual_vs(
            "f10", RV6_LADDER
        )
        self.residual_data = residual_data
        self.rv6_predictions = rv6_predictions
        self.rv6_coefficients = rv6_coefficients
        print(
            f"  {self.label}: splits "
            f"{len(self.prepared.train)}/{len(self.prepared.validation)}/"
            f"{len(self.prepared.test)}, rv6 ols coeffs "
            f"{np.round(rv6_coefficients, 4).tolist()} "
            f"(loaded in {time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    def arm_config(self, arm_name: str, seed: int):
        arm = ARMS[arm_name]
        overrides: dict[str, Any] = dict(phase8.REGIMES[arm["regime"]])
        overrides["input_features"] = len(phase8.FEATURE_SETS[arm["feature_set"]]) + 6
        return phase8.base_config(seed=seed, **overrides)

    def arm_data(self, arm_name: str):
        arm = ARMS[arm_name]
        if arm["kind"] == "raw":
            return self.bank.raw(arm["feature_set"])
        return self.residual_data

    def prediction_arrays(
        self,
        model,
        arm_name: str,
        split_name: str,
        data=None,
    ) -> PredictionArrays:
        """Split arrays in ORIGINAL normalized target units.

        Residual arms mirror ``phase2.evaluate_residual_model`` element for
        element (RV6 OLS prediction added back, variances rescaled by
        scale**2) -- the phase-10 harness proved this path bitwise-equal to
        the canonical one.  Raw arms predict directly on the arm's own
        normalized tensors.  ``data`` overrides the arm's dataset (used by
        the raw-f6 wiring check, which evaluates on the f6 dataset).
        """
        if ARMS[arm_name]["kind"] == "residual":
            original = getattr(self.prepared, split_name)
            residual_split = getattr(self.residual_data, split_name)
            inputs, _ = _normalized_tensors(residual_split, self.residual_data)
            target = np.asarray(
                self.prepared.normalizer.normalize_targets(original.targets)
            )
            predictions = predict_split(
                model,
                inputs,
                torch.from_numpy(target.astype(np.float32)),
                BATCH_SIZE,
                torch.device("cpu"),
            )
            scale = (
                self.residual_data.normalizer.target_scale
                / self.prepared.normalizer.target_scale
            )
            return PredictionArrays(
                location=self.rv6_predictions[split_name]
                + predictions.location * scale,
                aleatoric_variance=predictions.aleatoric_variance * scale**2,
                epistemic_variance=predictions.epistemic_variance * scale**2,
                total_variance=predictions.total_variance * scale**2,
                target=target,
            )
        data = data if data is not None else self.arm_data(arm_name)
        inputs, target = _normalized_tensors(getattr(data, split_name), data)
        return predict_split(model, inputs, target, BATCH_SIZE, torch.device("cpu"))

    def point_rows(self, model, arm_name: str, config, data=None) -> dict[str, dict]:
        normalizer = (
            self.prepared.normalizer
            if ARMS[arm_name]["kind"] == "residual"
            else (data if data is not None else self.arm_data(arm_name)).normalizer
        )
        return {
            split: phase2.metric_view(
                evaluate_predictions(
                    self.prediction_arrays(model, arm_name, split, data=data),
                    normalizer,
                    config,
                )
            )
            for split in ("validation", "test")
        }


# --------------------------------------------------------------------------- #
# Per-run driver: one traced run -> four evaluated posterior variants
# --------------------------------------------------------------------------- #
def evaluate_state(
    rig: AssetRig,
    arm_name: str,
    config,
    state: dict[str, torch.Tensor],
    label: str,
) -> dict[str, Any]:
    scratch = build_model(config)
    scratch.load_state_dict(state, strict=True)
    scratch.validate()
    arrays = {
        split: rig.prediction_arrays(scratch, arm_name, split) for split in SPLIT_NAMES
    }
    variance = phase10.variance_blocks(arrays, rig.prepared.normalizer.target_scale)
    diagnostics = scratch.diagnostics()
    scratch.cpu()
    return {
        "label": label,
        "point": rig.point_rows(scratch, arm_name, config),
        "variance": variance,
        "posterior_std_prior_ratio": float(
            diagnostics["mean_posterior_std"] / config.prior_std
        ),
        "mean_posterior_std": float(diagnostics["mean_posterior_std"]),
    }


def variant_view(variant: dict[str, Any]) -> dict[str, Any]:
    """Compact projection of one evaluated variant (no deciles)."""
    test = variant["variance"]["test"]
    return {
        "point_test": {key: variant["point"]["test"][key] for key in POINT_KEYS},
        "validation_nll": float(
            variant["point"]["validation"]["gaussian_nll_normalized"]
        ),
        "variance_test": {key: test[key] for key in VARIANCE_KEYS},
        "coverage_test": {
            level: test["coverage"][level]["coverage"] for level in ("50", "80", "95")
        },
        "posterior_std_prior_ratio": variant["posterior_std_prior_ratio"],
        "mean_posterior_std": variant["mean_posterior_std"],
    }


def run_traced_arm(rig: AssetRig, arm_name: str, seed: int) -> dict[str, Any]:
    label = f"{rig.key}/{arm_name}/seed{seed}"
    started = time.perf_counter()
    config = rig.arm_config(arm_name, seed)
    data = rig.arm_data(arm_name)
    trace = traced_checkpoint_run(config, data)
    checkpoints = trace["checkpoints"]
    variants: dict[str, Any] = {}
    ensemble_meta: dict[str, Any] = {}
    states: dict[str, dict[str, torch.Tensor]] = {
        "single_best": checkpoints[trace["best_epoch"] - 1],
        "final_epoch": checkpoints[-1],
    }
    for k in (ENSEMBLE_K_ROBUSTNESS, ENSEMBLE_K_PRIMARY):
        subset = checkpoints[-k:] if len(checkpoints) >= k else checkpoints
        state, meta = moment_matched_ensemble_state(subset, config.variance_floor)
        name = f"ensemble_last{k}"
        states[name] = state
        meta["epochs"] = list(
            range(trace["final_epoch"] - len(subset) + 1, trace["final_epoch"] + 1)
        )
        meta["posterior_std_prior_ratio"] = float(
            np.mean([meta["mean_weight_std"]]) / config.prior_std
        )
        ensemble_meta[name] = meta
    for name, state in states.items():
        variants[name] = variant_view(
            evaluate_state(rig, arm_name, config, state, name)
        )
    row = {
        "asset": rig.key,
        "arm": arm_name,
        "seed": int(seed),
        "config": {
            key: config.to_dict()[key]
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
        },
        "best_epoch": trace["best_epoch"],
        "final_epoch": trace["final_epoch"],
        "validation_nll_by_epoch": trace["validation_nll_by_epoch"],
        "kl_weight_by_epoch": trace["kl_weight_by_epoch"],
        "traced_seconds": trace["duration_seconds"],
        "duration_seconds": time.perf_counter() - started,
        "ensemble": ensemble_meta,
        "variants": variants,
    }
    ens10 = variants["ensemble_last10"]["variance_test"]
    best = variants["single_best"]["variance_test"]
    print(
        f"  {label}: best_epoch={row['best_epoch']} final={row['final_epoch']} "
        f"best[corr={variants['single_best']['point_test']['correlation']:.4f} "
        f"clim={best['climatology_delta']:+.4f} "
        f"ratio={variants['single_best']['posterior_std_prior_ratio']:.3f}] "
        f"ens10[corr={variants['ensemble_last10']['point_test']['correlation']:.4f} "
        f"nll={ens10['nll_normalized']:.4f} "
        f"clim={ens10['climatology_delta']:+.4f} "
        f"sigma_cv={ens10['sigma_cv']:.3f} "
        f"epi={ens10['epistemic_share']:.3f} "
        f"ratio={variants['ensemble_last10']['posterior_std_prior_ratio']:.3f}] "
        f"({row['duration_seconds']:.1f}s)",
        flush=True,
    )
    return row


# --------------------------------------------------------------------------- #
# Aggregation (phase-10 seed walk)
# --------------------------------------------------------------------------- #
def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/std over seed rows for every numeric leaf; structure preserved."""

    def walk(items: list[Any]) -> Any:
        first = items[0]
        if isinstance(first, dict):
            return {key: walk([item[key] for item in items]) for key in first}
        if (
            isinstance(first, (list, tuple))
            or first is None
            or isinstance(first, (str, bool))
        ):
            return first
        values = np.asarray([float(item) for item in items], dtype=np.float64)
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }

    return walk(rows)


def aggregate(arm_rows: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    return {
        asset: {
            variant: summarize([rows[seed]["variants"][variant] for seed in SEEDS])
            for variant in VARIANTS
        }
        for asset, rows in arm_rows.items()
    }


# --------------------------------------------------------------------------- #
# Pre-registered verdict
# --------------------------------------------------------------------------- #
PRE_REGISTERED_RULE = (
    "Recommend the k=10 moment-matched checkpoint-ensemble posterior (as a "
    "reporting-time construct, script-level) iff, on the residual-RV6 arm: "
    "(1) climatology wins >= 3/4 assets, where an asset wins when the "
    "seed-mean test climatology_delta < 0, AND strictly more winning assets "
    "than the single-best reference; (2) seed-mean test sigma_cv >= 0.3 on "
    ">= 2 assets; (3) the correlation guard holds on EVERY asset: BTC "
    "residual seed-mean corr >= 0.658 (absolute pre-registered floor) and "
    "seed-mean corr >= single_best mean - 2 * single_best seed-std "
    "everywhere.  Otherwise: honest negative with numbers.  k=3 is reported "
    "under the same mechanics as robustness only."
)


def climatology_wins(arm_agg: dict[str, Any], variant: str) -> dict[str, Any]:
    winning = [
        asset
        for asset in ASSET_KEYS
        if arm_agg[asset][variant]["variance_test"]["climatology_delta"]["mean"] < 0.0
    ]
    return {"wins": len(winning), "assets": winning, "of": len(ASSET_KEYS)}


def sigma_cv_assets_above_target(arm_agg: dict[str, Any], variant: str) -> list[str]:
    return [
        asset
        for asset in ASSET_KEYS
        if arm_agg[asset][variant]["variance_test"]["sigma_cv"]["mean"]
        >= SIGMA_CV_TARGET
    ]


def corr_guards(arm_agg: dict[str, Any], variant: str, arm_name: str) -> dict[str, Any]:
    guards: dict[str, Any] = {}
    for asset in ASSET_KEYS:
        candidate = arm_agg[asset][variant]["point_test"]["correlation"]
        reference = arm_agg[asset]["single_best"]["point_test"]["correlation"]
        floor = reference["mean"] - CORR_GUARD_SEED_SIGMAS * reference["std"]
        entry: dict[str, Any] = {
            "candidate_mean": candidate["mean"],
            "within_2_seed_sigma_floor": floor,
            "within_2_seed_sigma_pass": bool(candidate["mean"] >= floor),
        }
        if asset == "btc" and arm_name == RESIDUAL_ARM:
            entry["btc_absolute_floor"] = BTC_RESIDUAL_CORR_GUARD
            entry["btc_absolute_pass"] = bool(
                candidate["mean"] >= BTC_RESIDUAL_CORR_GUARD
            )
        guards[asset] = entry
    guards["all_pass"] = bool(
        all(
            guards[asset]["within_2_seed_sigma_pass"]
            and guards[asset].get("btc_absolute_pass", True)
            for asset in ASSET_KEYS
        )
    )
    return guards


def arm_verdict(arm_agg: dict[str, Any], arm_name: str) -> dict[str, Any]:
    block = {
        "climatology_wins": {
            variant: climatology_wins(arm_agg, variant) for variant in VARIANTS
        },
        "sigma_cv_assets_above_target": {
            variant: {
                "assets": sigma_cv_assets_above_target(arm_agg, variant),
                "count": len(sigma_cv_assets_above_target(arm_agg, variant)),
                "target": SIGMA_CV_TARGET,
            }
            for variant in VARIANTS
        },
        "corr_guards": {
            variant: corr_guards(arm_agg, variant, arm_name) for variant in VARIANTS
        },
    }
    ens = "ensemble_last10"
    wins = block["climatology_wins"][ens]
    reference_wins = block["climatology_wins"]["single_best"]
    sigma_cv_count = block["sigma_cv_assets_above_target"][ens]["count"]
    guards_pass = block["corr_guards"][ens]["all_pass"]
    criteria = {
        "climatology_wins_ge_target": bool(wins["wins"] >= CLIMATOLOGY_WIN_TARGET),
        "beats_single_best_wins": bool(wins["wins"] > reference_wins["wins"]),
        "sigma_cv_on_enough_assets": bool(sigma_cv_count >= SIGMA_CV_ASSET_TARGET),
        "corr_guards_all_pass": bool(guards_pass),
    }
    block["pre_registered_criteria_k10"] = criteria
    block["recommended_k10"] = bool(all(criteria.values()))
    # Robustness variant under the same mechanics (context, not the gate).
    wins3 = block["climatology_wins"]["ensemble_last3"]
    criteria3 = {
        "climatology_wins_ge_target": bool(wins3["wins"] >= CLIMATOLOGY_WIN_TARGET),
        "beats_single_best_wins": bool(wins3["wins"] > reference_wins["wins"]),
        "sigma_cv_on_enough_assets": bool(
            block["sigma_cv_assets_above_target"]["ensemble_last3"]["count"]
            >= SIGMA_CV_ASSET_TARGET
        ),
        "corr_guards_all_pass": block["corr_guards"]["ensemble_last3"]["all_pass"],
    }
    block["pre_registered_criteria_k3_robustness"] = criteria3
    block["recommended_k3_robustness"] = bool(all(criteria3.values()))
    return block


def trajectory_epistemic_check(aggregates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Is the ensemble spread real trajectory-based epistemic (not ~0.99x prior)?"""
    per_arm: dict[str, Any] = {}
    for arm_name, arm_agg in aggregates.items():
        entries = {}
        for variant in ("single_best", "final_epoch", "ensemble_last10"):
            ratios = [
                arm_agg[asset][variant]["posterior_std_prior_ratio"]["mean"]
                for asset in ASSET_KEYS
            ]
            entries[variant] = {
                "mean_over_assets": float(np.mean(ratios)),
                "per_asset": {
                    asset: arm_agg[asset][variant]["posterior_std_prior_ratio"]["mean"]
                    for asset in ASSET_KEYS
                },
            }
        ens_ratio = entries["ensemble_last10"]["mean_over_assets"]
        best_ratio = entries["single_best"]["mean_over_assets"]
        per_arm[arm_name] = {
            "posterior_std_prior_ratio": entries,
            "ensemble_below_single_best": bool(ens_ratio < best_ratio),
            # Descriptive flag (NOT part of the pre-registered gate): the
            # phase-9 near-init band is 0.985-0.997; material trajectory
            # spread should sit clearly below it.
            "ensemble_ratio_below_0p9": bool(ens_ratio < 0.9),
            "reading": (
                f"ensemble posterior std is {ens_ratio:.4f}x the prior "
                f"(single-best reference {best_ratio:.4f}x); the phase-9 "
                "near-init band is 0.985-0.997x"
            ),
        }
    return per_arm


# --------------------------------------------------------------------------- #
# Stage: verify (bitwise harness proof; BTC runs double as the BTC arms)
# --------------------------------------------------------------------------- #
PHASE8_FINAL = REPO_ROOT / "results" / "phase8" / "final_comparison.json"
PHASE10_RAW = REPO_ROOT / "results" / "phase10" / "raw_arm_check.json"
BITWISE_TOLERANCE = 1e-9


def _reference_scalar(value: Any) -> float:
    """Unwrap a {mean, std} seed-summary leaf (phase-10 summaries) to a float."""
    if isinstance(value, dict) and "mean" in value:
        return float(value["mean"])
    return float(value)


def check_row(observed: dict[str, float], expected: dict[str, float]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for key in ("correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return"):
        difference = abs(float(observed[key]) - _reference_scalar(expected[key]))
        checks[key] = {
            "expected": _reference_scalar(expected[key]),
            "observed": float(observed[key]),
            "abs_diff": difference,
            "matches": bool(difference <= BITWISE_TOLERANCE),
        }
    return checks


def stage_verify() -> tuple[dict[str, Any], dict[str, dict[int, dict[str, Any]]]]:
    """Reproduce the published references bitwise with the trace harness.

    raw_f6_winner and residual-RV6 per-seed rows vs results/phase8/
    final_comparison.json; raw f10 winner-regime (skip off) 3-seed mean/std
    vs results/phase10/raw_arm_check.json raw_f10_skip_off.  The residual and
    raw-f10 BTC runs are reused as the BTC arms of the main stage.
    """
    published8 = json.loads(PHASE8_FINAL.read_text())
    published10 = json.loads(PHASE10_RAW.read_text())
    rig = AssetRig("btc", phase9.ASSET_SPECS["btc"])
    reproduction: dict[str, Any] = {
        "inverse_softplus_wiring_guard": inverse_softplus_wiring_guard(),
        "tolerance": BITWISE_TOLERANCE,
    }
    arm_rows: dict[str, dict[int, dict[str, Any]]] = {
        RESIDUAL_ARM: {},
        RAW_ARM: {},
    }

    # (1) raw f6 winner: 3 seeds, per-seed bitwise vs phase-8 (raw path proof;
    # a different arm from the phase-13 arms, kept as a pure wiring check).
    raw6_rows = published8["configs"]["raw_f6_winner"]["seeds"]
    raw6_data = rig.bank.raw("f6")
    for seed in SEEDS:
        raw6_config = phase8.base_config(
            seed=seed,
            **phase8.REGIMES["winner"],
            input_features=len(phase8.FEATURE_SETS["f6"]) + 6,
        )
        trace = traced_checkpoint_run(raw6_config, raw6_data)
        best_model = build_model(raw6_config)
        best_model.load_state_dict(
            trace["checkpoints"][trace["best_epoch"] - 1], strict=True
        )
        observed = rig.point_rows(best_model, RAW_ARM, raw6_config, data=raw6_data)[
            "test"
        ]
        checks = check_row(observed, raw6_rows[str(seed)]["test"])
        reproduction[f"raw_f6_winner_seed{seed}"] = checks
        assert all(check["matches"] for check in checks.values()), (
            f"raw f6 winner seed {seed} reproduction failed: {checks}"
        )
        print(
            f"  verify raw_f6_winner seed {seed}: corr="
            f"{observed['correlation']:.6f} nll="
            f"{observed['gaussian_nll_normalized']:.6f} (bitwise OK)",
            flush=True,
        )

    # (2) residual-RV6: per-seed bitwise vs phase-8; doubles as the BTC arm.
    residual_rows = published8["configs"]["residualrv6_f10_clipfix"]["seeds"]
    for seed in SEEDS:
        row = run_traced_arm(rig, RESIDUAL_ARM, seed)
        arm_rows[RESIDUAL_ARM][seed] = row
        checks = check_row(
            row["variants"]["single_best"]["point_test"],
            residual_rows[str(seed)]["test"],
        )
        reproduction[f"{RESIDUAL_ARM}_seed{seed}"] = checks
        assert all(check["matches"] for check in checks.values()), (
            f"residual-RV6 seed {seed} reproduction failed: {checks}"
        )
        print(
            f"  verify {RESIDUAL_ARM} seed {seed}: corr="
            f"{row['variants']['single_best']['point_test']['correlation']:.6f} "
            "(bitwise vs phase-8 OK)",
            flush=True,
        )

    # (3) raw f10 winner-regime (skip off): 3-seed mean/std vs phase-10;
    # doubles as the BTC raw arm.
    reference = published10["arms"]["raw_f10_skip_off"]
    for seed in SEEDS:
        row = run_traced_arm(rig, RAW_ARM, seed)
        arm_rows[RAW_ARM][seed] = row
        if row["best_epoch"] != reference["best_epochs"][str(seed)]:
            raise AssertionError(
                f"raw f10 seed {seed} best epoch {row['best_epoch']} != "
                f"phase-10 reference {reference['best_epochs'][str(seed)]}"
            )
    summary = summarize(
        [
            {
                "point_test": arm_rows[RAW_ARM][seed]["variants"]["single_best"][
                    "point_test"
                ]
            }
            for seed in SEEDS
        ]
    )["point_test"]
    observed_mean = {
        key: float(summary[key]["mean"])
        for key in (
            "correlation",
            "gaussian_nll_normalized",
            "gaussian_crps_raw_return",
        )
    }
    checks = check_row(observed_mean, reference["point_test"])
    reproduction[f"{RAW_ARM}_3seed_mean"] = checks
    assert all(check["matches"] for check in checks.values()), (
        f"raw f10 3-seed reproduction failed: {checks}"
    )
    print(
        f"  verify {RAW_ARM} 3 seeds: corr={observed_mean['correlation']:.6f} "
        "(3-seed mean vs phase-10 OK)",
        flush=True,
    )

    mean3 = {
        "raw_f6_winner": {
            key: float(
                np.mean(
                    [
                        reproduction[f"raw_f6_winner_seed{seed}"][key]["observed"]
                        for seed in SEEDS
                    ]
                )
            )
            for key in ("correlation", "gaussian_nll_normalized")
        },
        "published_3seed_reference": {
            "raw_f6_winner": {"correlation": 0.4356, "gaussian_nll_normalized": 1.1951},
            "residual_rv6": {
                "correlation": 0.6784,
                "correlation_std": 0.0105,
                "gaussian_nll_normalized": 0.9999,
            },
        },
    }
    reproduction["seed_mean_summary"] = mean3
    reproduction["harness_reproduces_references"] = True
    return reproduction, arm_rows


# --------------------------------------------------------------------------- #
# Stage: main (4 assets x 3 seeds x 2 arms, four posterior variants each)
# --------------------------------------------------------------------------- #
def stage_main(
    arm_rows: dict[str, dict[int, dict[str, Any]]],
    reproduction: dict[str, Any],
) -> dict[str, Any]:
    """arm_rows carries the verify-stage BTC rows keyed [arm_name][seed];
    this stage fills the other assets and organizes [arm][asset][seed]."""
    specs = {
        "btc": phase9.ASSET_SPECS["btc"],
        **{key: phase5.ASSETS[key] for key in ("ethusdt", "bnbusdt", "dogeusdt")},
    }
    by_asset: dict[str, dict[str, dict[int, dict[str, Any]]]] = {
        arm_name: {asset: {} for asset in ASSET_KEYS}
        for arm_name in (RESIDUAL_ARM, RAW_ARM)
    }
    for arm_name in (RESIDUAL_ARM, RAW_ARM):
        for seed, row in arm_rows[arm_name].items():
            by_asset[arm_name]["btc"][seed] = row
    for asset_key in ASSET_KEYS:
        if all(
            len(by_asset[arm_name][asset_key]) == len(SEEDS)
            for arm_name in (RESIDUAL_ARM, RAW_ARM)
        ):
            continue  # already complete (BTC from the verify stage)
        rig = AssetRig(asset_key, specs[asset_key])
        for arm_name in (RESIDUAL_ARM, RAW_ARM):
            for seed in SEEDS:
                if seed in by_asset[arm_name][asset_key]:
                    continue
                by_asset[arm_name][asset_key][seed] = run_traced_arm(
                    rig, arm_name, seed
                )

    runs: dict[str, Any] = {}
    for arm_name in (RESIDUAL_ARM, RAW_ARM):
        runs[arm_name] = {}
        for asset_key in ASSET_KEYS:
            runs[arm_name][asset_key] = {
                str(seed): {
                    "best_epoch": by_asset[arm_name][asset_key][seed]["best_epoch"],
                    "final_epoch": by_asset[arm_name][asset_key][seed]["final_epoch"],
                    "traced_seconds": by_asset[arm_name][asset_key][seed][
                        "traced_seconds"
                    ],
                    "ensemble": by_asset[arm_name][asset_key][seed]["ensemble"],
                    "variants": by_asset[arm_name][asset_key][seed]["variants"],
                }
                for seed in SEEDS
            }

    aggregates = {
        arm_name: aggregate(by_asset[arm_name]) for arm_name in (RESIDUAL_ARM, RAW_ARM)
    }
    verdicts = {
        arm_name: arm_verdict(aggregates[arm_name], arm_name)
        for arm_name in (RESIDUAL_ARM, RAW_ARM)
    }
    payload = {
        "experiment": "phase13_ensemble_posterior",
        "question": (
            "Does a moment-matched checkpoint ensemble (mean + spread of the "
            "last epochs, propagated exactly through forward_moments, no "
            "sampling) give an honest, trajectory-based epistemic posterior "
            "where single-best selection gives a prior-anchored one?"
        ),
        "math_note": (
            "forward_moments propagates arbitrary (mu, sigma) weights exactly, "
            "so the ensemble is encoded as weight_mu = checkpoint mean and "
            "weight_rho = inverse_softplus(checkpoint spread - variance_floor). "
            "The ensemble's analytical KL is NOT the per-checkpoint KL; all "
            "epistemic metrics are reported WITHOUT a KL claim."
        ),
        "pre_registered": {
            "candidates": (
                "ensemble of the LAST 10 epochs (k=10, primary) and LAST 3 "
                "(k=3, robustness); references: validation-NLL single-best "
                "checkpoint (the recipe's usual selection) and final epoch"
            ),
            "verdict_rule": PRE_REGISTERED_RULE,
            "thresholds": {
                "btc_residual_corr_guard": BTC_RESIDUAL_CORR_GUARD,
                "sigma_cv_target": SIGMA_CV_TARGET,
                "sigma_cv_asset_target": SIGMA_CV_ASSET_TARGET,
                "climatology_win_target": CLIMATOLOGY_WIN_TARGET,
                "corr_guard_seed_sigmas": CORR_GUARD_SEED_SIGMAS,
            },
        },
        "reference_reproduction": reproduction,
        "arms": {name: ARMS[name] for name in (RESIDUAL_ARM, RAW_ARM)},
        "rv6_ladder_horizons": list(RV6_LADDER),
        "assets": list(ASSET_KEYS),
        "seeds": list(SEEDS),
        "runs": runs,
        "aggregates": aggregates,
        "verdicts": verdicts,
    }
    return payload


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=("verify", "main"),
        choices=("verify", "main"),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    overall = time.perf_counter()
    provenance_start = provenance_snapshot()
    environment_block = environment()

    reproduction: dict[str, Any] | None = None
    arm_rows: dict[str, dict[int, dict[str, Any]]] = {
        RESIDUAL_ARM: {},
        RAW_ARM: {},
    }
    if "verify" in args.stages:
        started = time.perf_counter()
        reproduction, arm_rows = stage_verify()
        print(f"verify done in {time.perf_counter() - started:.1f}s", flush=True)

    if "main" in args.stages:
        started = time.perf_counter()
        if reproduction is None:
            reproduction, arm_rows = stage_verify()
        payload = stage_main(arm_rows, reproduction)
        payload["environment"] = environment_block
        payload["provenance_at_start"] = provenance_start
        payload["provenance_at_end"] = provenance_snapshot()
        payload["provenance_stable_during_run"] = bool(
            payload["provenance_at_start"] == payload["provenance_at_end"]
        )
        write_json(out_dir / "ensemble_posterior.json", payload)

        verdict_payload = {
            "experiment": "phase13_verdict",
            "pre_registered_rule": PRE_REGISTERED_RULE,
            "residual_rv6": payload["verdicts"][RESIDUAL_ARM],
            "raw_f10_context_same_mechanics": payload["verdicts"][RAW_ARM],
            "trajectory_epistemic_check": trajectory_epistemic_check(
                payload["aggregates"]
            ),
            "kl_note": (
                "The moment-matched ensemble posterior's analytical KL is not "
                "the per-checkpoint KL and is deliberately not reported; "
                "epistemic claims here rest on coverage/discrimination/"
                "climatology numbers only."
            ),
            "recommended": payload["verdicts"][RESIDUAL_ARM]["recommended_k10"],
            "verdict_text": (
                (
                    "RECOMMENDED (reporting-time construct): the k=10 "
                    "moment-matched checkpoint ensemble meets the "
                    "pre-registered rule on the residual-RV6 arm."
                )
                if payload["verdicts"][RESIDUAL_ARM]["recommended_k10"]
                else (
                    "HONEST NEGATIVE: the k=10 moment-matched checkpoint "
                    "ensemble does NOT meet the pre-registered rule on the "
                    "residual-RV6 arm; see per-criterion numbers."
                )
            ),
            "environment": environment_block,
        }
        write_json(out_dir / "verdict.json", verdict_payload)
        print(f"main done in {time.perf_counter() - started:.1f}s", flush=True)

    print(f"total wall time: {time.perf_counter() - overall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
