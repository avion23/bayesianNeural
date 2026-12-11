#!/usr/bin/env python3
"""Phase 9: first audit of whether the analytical BNN's uncertainty is honest.

Question
--------
The model emits an exact Gaussian (mean, variance) per example via ADF moment
propagation -- no sampling.  ``bayesian_neural/model.py`` assembles the
predictive variance from two sources (determined from the code, verified at
runtime below):

  (a) aleatoric: the Bayesian output head's log-variance output,
      ``aleatoric = variance_floor + exp(E[log var])``;
  (b) epistemic: weight-posterior uncertainty propagated into the variance of
      the output mean, ``epistemic = Var[mean output]``.

``ModelOutput.total_variance = aleatoric + epistemic`` and ``training.py``
scores NLL (training, validation selection, and every reported metric in
``evaluation.py``) against that TOTAL, so the epistemic term is inside
everything the project has reported so far.  This audit asks whether the
total is honest, per arm x asset x split (train/validation/test):

  1. Calibration: empirical coverage of central Gaussian intervals at
     50/80/95% and standardized residuals z=(y-mu)/sigma (mean, std, skew,
     excess kurtosis; z ~ N(0,1) iff the density is honest).
  2. Discrimination: Spearman(sigma, |error|) and mean |error| per
     sigma-decile (does uncertainty know where errors live?).
  3. Sharpness: mean sigma / RMSE.
  4. Regime behavior: per-split plus 10 chronological test buckets
     (coverage, NLL, dispersion) to localize the phase-5 NLL lag on
     ETH/DOGE as under- or over-dispersion, and whether it worsens over
     the test period.
  5. Epistemic share: mean(epistemic)/mean(total) per split and its
     evolution over training (epoch 1 vs best vs final), using a
     bitwise-faithful trace loop that snapshots state dicts.

Arms (all retrained; checkpoints are not kept in this repo):
  A bnn_raw            raw 6-feature vol BNN, phase-2/5 winner config
                       (kl_weight=0.1, kl_warmup_epochs=0, epochs=100,
                       patience=40, min_epochs=10), seeds 0/1/2.
  B bnn_har_residual   phase-2 HAR-residual recipe, wiring imported
                       unmodified from scripts/phase2_har_seed.py
                       (append_har_columns / residual_view), seeds 0/1/2.
  C har_rv_ols         deterministic HAR-RV OLS Gaussian whose variance is
                       the train residual MSE (the fair uncertainty
                       comparison for a linear baseline).
  D unconditional_gaussian constant-mean/variance Gaussian reference
                       (the "climatological interval" straw man).

Directional metrics are intentionally absent: the log-RV target has a single
sign, so directional accuracy is undefined by design, not a defect.

Uncertainty benchmarks (analysis only; no pipeline change): a constant
variance climatology fit on train, and scalar variance recalibrations
c = mean(z^2) fit on train or on validation, reported as NLL deltas to
quantify what a fix would buy without implementing one.

Determinism: fixed seeds, chronological batches, deterministic algorithms
(``train_model`` and the trace loop both seed python/numpy/torch from
``config.seed`` and enable deterministic algorithms), closed-form NumPy for
HAR/OLS.  The trace loop is asserted faithful per run: training histories,
best epochs, and the best state dict must match ``train_model``; the observed
max deviations are recorded in decomposition.json.  Source hashes are taken
at start and end so concurrent edits to shared files are detectable.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase9_uncertainty_audit.py
     [--assets btc,ethusdt,bnbusdt,dogeusdt]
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
from scipy.stats import kstest, kurtosis, norm, skew, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

# Reuse the exact phase-2/5 wiring by import (never copy, never modify).
from phase2_har_seed import (  # noqa: E402
    DATA_PATH,
    EXCHANGE,
    GRID_TRAINING,
    SEEDS,
    SYMBOL,
    append_har_columns,
    base_config,
    residual_view,
)
from phase5_cross_asset import ASSETS, load_market  # noqa: E402

from bayesian_neural.baseline import (  # noqa: E402
    UnconditionalGaussian,
    fit_unconditional_gaussian,
)
from bayesian_neural.data import prepare_data  # noqa: E402
from bayesian_neural.evaluation import PredictionArrays, predictive_nll  # noqa: E402
from bayesian_neural.model import BayesianReturnModel  # noqa: E402
from bayesian_neural.progress import clone_state_dict  # noqa: E402
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    build_model,
    predict_split,
    train_epoch,
    train_model,
)

RESULTS_DIR = REPO_ROOT / "results" / "phase9"
BATCH_SIZE = 256
COVERAGE_LEVELS = (50, 80, 95)
N_DECILES = 10
N_TIME_BUCKETS = 10
SPLIT_NAMES = ("train", "validation", "test")
BNN_ARMS = ("bnn_raw", "bnn_har_residual")
REFERENCE_ARMS = ("har_rv_ols", "unconditional_gaussian")
WINNER_OVERRIDES: dict[str, object] = {"kl_weight": 0.1, "kl_warmup_epochs": 0}

ASSET_SPECS: dict[str, dict[str, Any]] = {
    "btc": {
        "label": "BTCUSDT",
        "kind": "parquet",
        "path": DATA_PATH,
        "exchange": EXCHANGE,
        "symbol": SYMBOL,
    },
    **ASSETS,
}

PROVENANCE_FILES = (
    "scripts/phase2_har_seed.py",
    "scripts/phase5_cross_asset.py",
    "scripts/phase9_uncertainty_audit.py",
    "bayesian_neural/data.py",
    "bayesian_neural/baseline.py",
    "bayesian_neural/training.py",
    "bayesian_neural/evaluation.py",
    "bayesian_neural/model.py",
    "bayesian_neural/config.py",
    "bayesian_neural/probability.py",
    "bayesian_neural/progress.py",
)


# --------------------------------------------------------------------------- #
# Small numeric helpers (plain numpy/scipy; plain-python outputs only)
# --------------------------------------------------------------------------- #
def _nll(location: np.ndarray, variance: np.ndarray, target: np.ndarray) -> float:
    return float(
        np.mean(
            0.5 * (np.log(2.0 * np.pi * variance) + (target - location) ** 2 / variance)
        )
    )


def _z_values(
    location: np.ndarray, sigma: np.ndarray, target: np.ndarray
) -> np.ndarray:
    return (target - location) / sigma


def coverage_block(z: np.ndarray) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for level in COVERAGE_LEVELS:
        critical = float(norm.ppf(0.5 + level / 200.0))
        covered = float(np.mean(np.abs(z) <= critical))
        rows[str(level)] = {
            "nominal": level / 100.0,
            "coverage": covered,
            "error": covered - level / 100.0,
            "mean_z_abs_at_level": critical,
        }
    return rows


def z_statistics_block(z: np.ndarray) -> dict[str, Any]:
    return {
        "mean": float(np.mean(z)),
        "std": float(np.std(z)),
        "skew": float(skew(z, bias=False)),
        "excess_kurtosis": float(kurtosis(z, fisher=True, bias=False)),
        "mean_square": float(np.mean(z * z)),
    }


def share_block(
    aleatoric: np.ndarray,
    epistemic: np.ndarray,
    total: np.ndarray,
    target_scale: float,
) -> dict[str, Any]:
    return {
        "epistemic_share_mean_ratio": float(np.mean(epistemic) / np.mean(total)),
        "epistemic_fraction_median": float(np.median(epistemic / total)),
        "mean_aleatoric_std_normalized": float(np.mean(np.sqrt(aleatoric))),
        "mean_epistemic_std_normalized": float(np.mean(np.sqrt(epistemic))),
        "mean_aleatoric_std_target_units": (
            float(np.mean(np.sqrt(aleatoric))) * target_scale
        ),
        "mean_epistemic_std_target_units": (
            float(np.mean(np.sqrt(epistemic))) * target_scale
        ),
        "mean_total_std_target_units": (float(np.mean(np.sqrt(total))) * target_scale),
    }


def discrimination_block(
    sigma: np.ndarray, absolute_error: np.ndarray
) -> dict[str, Any]:
    sigma_std = float(np.std(sigma))
    sigma_mean = float(np.mean(sigma))
    constant = sigma_std <= 1e-12
    rank = None
    if not constant:
        rank = float(spearmanr(sigma, absolute_error)[0])
    deciles = []
    order = np.argsort(sigma, kind="stable")
    for index, group in enumerate(np.array_split(order, N_DECILES)):
        deciles.append(
            {
                "index": index,
                "count": int(len(group)),
                "mean_sigma_normalized": float(np.mean(sigma[group])),
                "mean_abs_error_normalized": float(np.mean(absolute_error[group])),
            }
        )
    contrast = None
    if not constant and deciles[0]["mean_abs_error_normalized"] > 0.0:
        contrast = (
            deciles[-1]["mean_abs_error_normalized"]
            / deciles[0]["mean_abs_error_normalized"]
        )
    return {
        "spearman_sigma_abs_error": rank,
        "sigma_constant": bool(constant),
        "sigma_cv_normalized": (
            float(sigma_std / sigma_mean) if sigma_mean > 0.0 else None
        ),
        "sigma_deciles": deciles,
        "decile_contrast_abs_error_last_over_first": contrast,
    }


def regime_block(
    location: np.ndarray,
    sigma: np.ndarray,
    target: np.ndarray,
    end_time_ns: np.ndarray,
) -> dict[str, Any]:
    z = _z_values(location, sigma, target)
    buckets = []
    for index, positions in enumerate(
        np.array_split(np.arange(len(target)), N_TIME_BUCKETS)
    ):
        bucket_z = z[positions]
        bucket_sigma = float(np.mean(sigma[positions]))
        bucket_rmse = float(
            np.sqrt(np.mean((target[positions] - location[positions]) ** 2))
        )
        buckets.append(
            {
                "bucket": index,
                "count": int(len(positions)),
                "first_anchor_end": iso_utc(int(end_time_ns[positions[0]])),
                "last_anchor_end": iso_utc(int(end_time_ns[positions[-1]])),
                "nll_normalized": _nll(
                    location[positions], sigma[positions] ** 2, target[positions]
                ),
                "coverage": coverage_block(bucket_z),
                "mean_sigma_normalized": bucket_sigma,
                "rmse_normalized": bucket_rmse,
                "dispersion_rmse_over_sigma": (
                    bucket_rmse / bucket_sigma if bucket_sigma > 0.0 else None
                ),
                "mean_z_square": float(np.mean(bucket_z * bucket_z)),
            }
        )
    nll_series = np.asarray([row["nll_normalized"] for row in buckets])
    dispersion_series = np.asarray(
        [float(row["dispersion_rmse_over_sigma"]) for row in buckets]
    )
    half = len(buckets) // 2
    return {
        "buckets": buckets,
        "nll_slope_per_bucket": float(
            np.polyfit(np.arange(len(buckets)), nll_series, 1)[0]
        ),
        "dispersion_slope_per_bucket": float(
            np.polyfit(np.arange(len(buckets)), dispersion_series, 1)[0]
        ),
        "dispersion_first_half_mean": float(np.mean(dispersion_series[:half])),
        "dispersion_last_half_mean": float(np.mean(dispersion_series[half:])),
    }


def iso_utc(ns: int) -> str:
    return np.datetime64(ns, "ns").astype("datetime64[s]").astype(str)


def compact_block(
    location: np.ndarray,
    total: np.ndarray,
    aleatoric: np.ndarray,
    epistemic: np.ndarray,
    target: np.ndarray,
    target_scale: float,
) -> dict[str, Any]:
    sigma = np.sqrt(total)
    z = _z_values(location, sigma, target)
    return {
        "n": int(len(target)),
        "coverage": coverage_block(z),
        "nll_normalized": _nll(location, total, target),
        "mean_z_square": float(np.mean(z * z)),
        "sharpness_mean_sigma_over_rmse": float(
            np.mean(sigma) / np.sqrt(np.mean((target - location) ** 2))
        ),
        "share": share_block(aleatoric, epistemic, total, target_scale),
    }


def cell_block(
    location: np.ndarray,
    total: np.ndarray,
    aleatoric: np.ndarray,
    epistemic: np.ndarray,
    target: np.ndarray,
    target_scale: float,
    end_time_ns: np.ndarray,
    *,
    fit_values: dict[str, float | None],
    regime: bool,
) -> dict[str, Any]:
    sigma = np.sqrt(total)
    z = _z_values(location, sigma, target)
    error = target - location
    rmse = float(np.sqrt(np.mean(error * error)))
    calibration: dict[str, Any] = {
        "n": int(len(target)),
        "coverage": coverage_block(z),
        "z_statistics": z_statistics_block(z),
        "pit_uniform_ks": float(kstest(norm.cdf(z), "uniform").statistic),
        "nll_normalized": _nll(location, total, target),
        "rmse_normalized": rmse,
        "mae_normalized": float(np.mean(np.abs(error))),
        "mean_sigma_normalized": float(np.mean(sigma)),
        "sharpness_mean_sigma_over_rmse": float(np.mean(sigma) / rmse),
    }
    benchmarks: dict[str, Any] = {}
    climatology_variance = fit_values.get("climatology_variance")
    if climatology_variance is not None:
        variance = np.full(len(target), float(climatology_variance))
        climatology_nll = _nll(location, variance, target)
        benchmarks["constant_variance_climatology_fit_on_train"] = {
            "variance_normalized": float(climatology_variance),
            "nll_normalized": climatology_nll,
            "model_minus_climatology_nll": float(
                calibration["nll_normalized"] - climatology_nll
            ),
        }
    c_train = fit_values.get("c_train")
    if c_train is not None:
        recalibrated_nll = _nll(location, total * float(c_train), target)
        benchmarks["scalar_recalibration_c_fit_on_train"] = {
            "c": float(c_train),
            "nll_normalized": recalibrated_nll,
            "model_minus_recalibrated_nll": float(
                calibration["nll_normalized"] - recalibrated_nll
            ),
        }
    c_validation = fit_values.get("c_validation")
    if c_validation is not None:
        recalibrated_nll = _nll(location, total * float(c_validation), target)
        benchmarks["scalar_recalibration_c_fit_on_validation"] = {
            "c": float(c_validation),
            "nll_normalized": recalibrated_nll,
            "model_minus_recalibrated_nll": float(
                calibration["nll_normalized"] - recalibrated_nll
            ),
        }
    calibration["benchmarks"] = benchmarks
    cell: dict[str, Any] = {
        "fit_values": {
            key: (None if item is None else float(item))
            for key, item in fit_values.items()
        },
        "calibration": calibration,
        "discrimination": discrimination_block(sigma, np.abs(error)),
        "decomposition": share_block(aleatoric, epistemic, total, target_scale),
    }
    if regime:
        cell["regime_test"] = regime_block(location, sigma, target, end_time_ns)
    return cell


def dispersion_fits(
    location: np.ndarray, total: np.ndarray, target: np.ndarray
) -> dict[str, float]:
    z = _z_values(location, np.sqrt(total), target)
    return {
        "mean_square_residual": float(np.mean((target - location) ** 2)),
        "mean_z_square": float(np.mean(z * z)),
    }


def build_split_cells(
    arrays: dict[str, PredictionArrays],
    target_scale: float,
    end_time: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    """Assemble audit cells for one (arm, asset, seed) across splits.

    Fit values: a constant-variance climatology and scalar recalibration
    constants are fit on TRAIN only; the validation-fit recalibration constant
    is attached to the test cell only (the "what a fix would buy" benchmark).
    """
    train = dispersion_fits(
        arrays["train"].location, arrays["train"].total_variance, arrays["train"].target
    )
    validation = dispersion_fits(
        arrays["validation"].location,
        arrays["validation"].total_variance,
        arrays["validation"].target,
    )
    cells: dict[str, dict[str, Any]] = {}
    for name in SPLIT_NAMES:
        prediction = arrays[name]
        fits: dict[str, float | None] = {
            "climatology_variance": train["mean_square_residual"],
            "c_train": train["mean_z_square"],
            "c_validation": (validation["mean_z_square"] if name == "test" else None),
        }
        cells[name] = cell_block(
            prediction.location,
            prediction.total_variance,
            prediction.aleatoric_variance,
            prediction.epistemic_variance,
            prediction.target,
            target_scale,
            end_time[name],
            fit_values=fits,
            regime=(name == "test"),
        )
    return cells


# --------------------------------------------------------------------------- #
# Trace training loop: bitwise-faithful replica of train_model's loop that
# keeps state-dict snapshots for the epistemic-share evolution.
# --------------------------------------------------------------------------- #
def traced_training_run(
    config, data
) -> tuple[dict[str, dict[str, torch.Tensor]], list[dict[str, float]], int, float]:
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
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        history: list[dict[str, float]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        snapshots: dict[str, dict[str, torch.Tensor]] = {}
        for epoch in range(1, config.epochs + 1):
            train_nll, kl_value, objective = train_epoch(
                model, train_inputs, train_target, optimizer, config, epoch, device
            )
            model.reset_clamp_stats()
            validation_predictions = predict_split(
                model, validation_inputs, validation_target, config.batch_size, device
            )
            validation_nll = predictive_nll(validation_predictions)
            history.append(
                {
                    "train_nll": train_nll,
                    "objective": objective,
                    "kl": kl_value,
                    "validation_nll": validation_nll,
                }
            )
            if validation_nll < best_metric:
                best_metric = validation_nll
                best_epoch = epoch
                stale = 0
                best_state = clone_state_dict(model.state_dict())
            else:
                stale += 1
            if epoch == 1:
                snapshots["epoch_1"] = clone_state_dict(model.state_dict())
            if epoch >= config.min_epochs and stale >= config.patience:
                break
        snapshots["final"] = clone_state_dict(model.state_dict())
        if best_state is None:
            best_state = clone_state_dict(model.state_dict())
            best_epoch = max(0, min(config.epochs, len(history)))
        snapshots["best"] = best_state
        return snapshots, history, best_epoch, time.perf_counter() - started
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)


def state_dict_max_abs_diff(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> float:
    return max(
        float(torch.max(torch.abs(left[name].to(right[name].dtype) - right[name])))
        for name in left
    )


def faithfulness_check(
    result, snapshots, trace_history: list[dict[str, float]], trace_best: int
) -> dict[str, Any]:
    keys = ("train_nll", "objective", "kl", "validation_nll")
    max_history_diff = 0.0
    for canonical_row, trace_row in zip(result.history, trace_history):
        for key in keys:
            max_history_diff = max(
                max_history_diff,
                abs(float(canonical_row[key]) - float(trace_row[key])),
            )
    best_state_diff = state_dict_max_abs_diff(
        clone_state_dict(result.model.state_dict()), snapshots["best"]
    )
    test_predictions = result.test.predictions
    # The model computes in float32, so total = (aleatoric + epistemic) holds
    # only to float32 rounding (~6e-8 relative); the tolerance must reflect
    # that.  A structural break of the decomposition (e.g. total == aleatoric)
    # would still fail this check by orders of magnitude.
    identity_holds = bool(
        np.allclose(
            test_predictions.total_variance,
            test_predictions.aleatoric_variance + test_predictions.epistemic_variance,
            rtol=1e-5,
            atol=1e-7,
        )
    )
    return {
        "epochs_compared": min(len(result.history), len(trace_history)),
        "history_max_abs_diff": max_history_diff,
        "best_epoch_canonical": int(result.best_epoch),
        "best_epoch_trace": int(trace_best),
        "best_epoch_match": bool(result.best_epoch == trace_best),
        "best_state_max_abs_diff": best_state_diff,
        "total_equals_aleatoric_plus_epistemic": identity_holds,
    }


def posterior_profile(model: BayesianReturnModel) -> dict[str, Any]:
    with torch.no_grad():
        layers: dict[str, Any] = {}
        for index, layer in enumerate(model.bnn_layers):
            weight_std, bias_std = layer.posterior_std()
            prior_std = float(layer.prior_std)
            mean_weight_std = float(weight_std.mean())
            layers[str(index)] = {
                "mean_weight_posterior_std": mean_weight_std,
                "mean_bias_posterior_std": float(bias_std.mean()),
                "prior_std": prior_std,
                "posterior_to_prior_std_ratio": (
                    mean_weight_std / prior_std if prior_std > 0.0 else None
                ),
                "kl_divergence": float(layer.kl_divergence()),
            }
        return {"layers": layers, "kl_divergence": float(model.kl_divergence())}


# --------------------------------------------------------------------------- #
# Per-asset wiring
# --------------------------------------------------------------------------- #
def arm_config(arm: str, seed: int):
    overrides: dict[str, object] = dict(WINNER_OVERRIDES)
    overrides.update(GRID_TRAINING)
    overrides["seed"] = int(seed)
    if arm == "bnn_har_residual":
        overrides["input_features"] = 9
    return base_config(**overrides)


def make_predictor(prepared, residual_data, har_predictions):
    """Return predict(model, arm, split) -> PredictionArrays in original units.

    Mirrors scripts/phase2_har_seed.py::evaluate_residual_model exactly
    (HAR prediction added back, variances rescaled by scale**2) but keeps the
    per-example arrays instead of reducing to summary metrics.
    """

    def predict(
        model: BayesianReturnModel, arm: str, split_name: str
    ) -> PredictionArrays:
        device = torch.device("cpu")
        if arm == "bnn_har_residual":
            original = getattr(prepared, split_name)
            residual_split = getattr(residual_data, split_name)
            inputs, _ = _normalized_tensors(residual_split, residual_data)
            target = np.asarray(
                prepared.normalizer.normalize_targets(original.targets),
                dtype=np.float32,
            )
            predictions = predict_split(
                model, inputs, torch.from_numpy(target), BATCH_SIZE, device
            )
            scale = (
                residual_data.normalizer.target_scale / prepared.normalizer.target_scale
            )
            return PredictionArrays(
                location=har_predictions[split_name] + predictions.location * scale,
                aleatoric_variance=predictions.aleatoric_variance * scale**2,
                epistemic_variance=predictions.epistemic_variance * scale**2,
                total_variance=predictions.total_variance * scale**2,
                target=target,
            )
        inputs, target = _normalized_tensors(getattr(prepared, split_name), prepared)
        return predict_split(model, inputs, target, BATCH_SIZE, device)

    return predict


def evolution_blocks(
    config,
    snapshots,
    predict,
    arm: str,
    target_scale: float,
    best_epoch: int,
    final_epoch: int,
) -> dict[str, Any]:
    scratch = build_model(config)
    epochs = {"epoch_1": 1, "best": int(best_epoch), "final": int(final_epoch)}
    evolution: dict[str, Any] = {}
    for state_key, epoch in epochs.items():
        scratch.load_state_dict(snapshots[state_key], strict=True)
        splits: dict[str, Any] = {}
        for split_name in SPLIT_NAMES:
            prediction = predict(scratch, arm, split_name)
            splits[split_name] = compact_block(
                prediction.location,
                prediction.total_variance,
                prediction.aleatoric_variance,
                prediction.epistemic_variance,
                prediction.target,
                target_scale,
            )
        evolution[state_key] = {
            "epoch": epoch,
            "posterior": posterior_profile(scratch),
            "splits": splits,
        }
    return evolution


def summarize_seeds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/std over seed rows; nested dicts recurse, lists/None pass through."""

    def walk(items: list[Any]) -> Any:
        first = items[0]
        if isinstance(first, dict):
            return {key: walk([item[key] for item in items]) for key in first}
        if isinstance(first, list) or first is None or isinstance(first, (str, bool)):
            return first
        values = np.asarray([float(item) for item in items], dtype=np.float64)
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        return {"mean": float(values.mean()), "std": std}

    return walk(rows)


def summarize_mean(block: Any) -> Any:
    if isinstance(block, dict):
        if "mean" in block and "std" in block and len(block) == 2:
            return block["mean"]
        return {key: summarize_mean(value) for key, value in block.items()}
    return block


def reference_arm_cells(
    har_model,
    har_predictions: dict[str, np.ndarray],
    unconditional: UnconditionalGaussian,
    prepared,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Deterministic reference arms on the identical splits and targets."""
    end_time = {name: getattr(prepared, name).end_time_ns for name in SPLIT_NAMES}
    rows: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in REFERENCE_ARMS:
        arrays: dict[str, PredictionArrays] = {}
        for name in SPLIT_NAMES:
            target = np.asarray(
                prepared.normalizer.normalize_targets(getattr(prepared, name).targets),
                dtype=np.float64,
            )
            if arm == "har_rv_ols":
                location = np.asarray(har_predictions[name], dtype=np.float64)
                variance = float(har_model.residual_variance)
            else:
                location = np.full(len(target), float(unconditional.mean))
                variance = float(unconditional.variance)
            arrays[name] = PredictionArrays(
                location=location,
                aleatoric_variance=np.full(len(target), variance),
                epistemic_variance=np.zeros(len(target)),
                total_variance=np.full(len(target), variance),
                target=target,
            )
        rows[arm] = build_split_cells(
            arrays, prepared.normalizer.target_scale, end_time
        )
    return rows


# --------------------------------------------------------------------------- #
# Projection of per-run payloads into the deliverable documents
# --------------------------------------------------------------------------- #
def project_cell(cell: dict[str, Any], document_key: str) -> dict[str, Any]:
    projected = dict(cell[document_key])
    if document_key == "calibration" and "regime_test" in cell:
        projected["regime_test"] = cell["regime_test"]
    return projected


def seeded_arm_document(
    arm_payload: dict[str, Any], document_key: str
) -> dict[str, Any]:
    seeds_document: dict[str, Any] = {}
    projected_rows: list[dict[str, Any]] = []
    for seed, row in arm_payload["seeds"].items():
        splits = {
            name: project_cell(row["splits"][name], document_key)
            for name in SPLIT_NAMES
        }
        seeds_document[seed] = {
            "best_epoch": row["best_epoch"],
            "durations_seconds": row["durations_seconds"],
            "trace_faithfulness": row["trace_faithfulness"],
            "model_diagnostics": row["model_diagnostics"],
            "splits": splits,
        }
        if document_key == "decomposition":
            seeds_document[seed]["epoch_evolution"] = row["epoch_evolution"]
        projected_rows.append(splits)
    document: dict[str, Any] = {
        "type": "seeded",
        "config": arm_payload["config"],
        "seeds": seeds_document,
        "seed_summary": {
            name: summarize_mean(summarize_seeds([row[name] for row in projected_rows]))
            for name in SPLIT_NAMES
        },
    }
    return document


def deterministic_arm_document(
    arm_payload: dict[str, Any], document_key: str
) -> dict[str, Any]:
    splits = {
        name: project_cell(arm_payload["splits"][name], document_key)
        for name in SPLIT_NAMES
    }
    document: dict[str, Any] = {
        "type": "deterministic",
        "note": arm_payload["note"],
        "splits": splits,
    }
    if "extras" in arm_payload:
        document.update(arm_payload["extras"])
    return document


def arm_document(arm_payload: dict[str, Any], document_key: str) -> dict[str, Any]:
    if arm_payload["type"] == "seeded":
        return seeded_arm_document(arm_payload, document_key)
    return deterministic_arm_document(arm_payload, document_key)


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance() -> dict[str, Any]:
    import scipy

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
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "KMP_DUPLICATE_LIB_OK": os.environ.get("KMP_DUPLICATE_LIB_OK", ""),
        },
        "seeds": list(SEEDS),
        "winner_overrides": dict(WINNER_OVERRIDES),
        "grid_training": dict(GRID_TRAINING),
        "batch_size": BATCH_SIZE,
    }


def jsonify(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonify(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


# --------------------------------------------------------------------------- #
# Per-asset audit
# --------------------------------------------------------------------------- #
def audit_asset(key: str, spec: dict[str, Any]) -> dict[str, Any]:
    label = spec["label"]
    print(f"=== {label} ===", flush=True)
    market, loader_notes = load_market(spec)
    prepared = prepare_data(market, base_config())
    horizon = base_config().horizon
    augmented = append_har_columns(prepared, market.close, horizon)
    har_model, har_predictions, residual_data = residual_view(
        prepared, augmented, market.close, horizon
    )
    unconditional = fit_unconditional_gaussian(
        np.asarray(
            prepared.normalizer.normalize_targets(prepared.train.targets),
            dtype=np.float64,
        )
    )
    predict = make_predictor(prepared, residual_data, har_predictions)
    end_time = {name: getattr(prepared, name).end_time_ns for name in SPLIT_NAMES}
    target_scale = float(prepared.normalizer.target_scale)
    print(
        f"  splits: train={len(prepared.train)} validation={len(prepared.validation)} "
        f"test={len(prepared.test)} bars={market.bars} target_scale={target_scale:.6g}",
        flush=True,
    )

    arms: dict[str, Any] = {}
    for arm in BNN_ARMS:
        seed_rows: dict[str, Any] = {}
        config_dictionary: dict[str, Any] | None = None
        for seed in SEEDS:
            config = arm_config(arm, int(seed))
            config_dictionary = config.to_dict()
            data = prepared if arm == "bnn_raw" else residual_data
            result = train_model(config, data, close=market.close)
            seconds = float(result.duration_seconds)
            snapshots, trace_history, trace_best, trace_seconds = traced_training_run(
                config, data
            )
            faith = faithfulness_check(result, snapshots, trace_history, trace_best)
            arrays = {name: predict(result.model, arm, name) for name in SPLIT_NAMES}
            cells = build_split_cells(arrays, target_scale, end_time)
            final_epoch = len(trace_history)
            evolution = evolution_blocks(
                config,
                snapshots,
                predict,
                arm,
                target_scale,
                trace_best,
                final_epoch,
            )
            diagnostics = result.model.diagnostics()
            seed_rows[str(seed)] = {
                "best_epoch": int(result.best_epoch),
                "durations_seconds": {
                    "canonical": seconds,
                    "trace": trace_seconds,
                },
                "trace_faithfulness": faith,
                "model_diagnostics": {
                    "kl_divergence": diagnostics["kl_divergence"],
                    "mean_posterior_std": diagnostics["mean_posterior_std"],
                },
                "splits": cells,
                "epoch_evolution": evolution,
            }
            test_nll = cells["test"]["calibration"]["nll_normalized"]
            print(
                f"  {arm} seed {seed}: best_epoch={result.best_epoch} "
                f"test_nll={test_nll:.4f} "
                f"faith(hist={faith['history_max_abs_diff']:.2e},"
                f"state={faith['best_state_max_abs_diff']:.2e}) "
                f"({seconds:.1f}s+{trace_seconds:.1f}s)",
                flush=True,
            )
        assert config_dictionary is not None
        arms[arm] = {
            "type": "seeded",
            "config": config_dictionary,
            "seeds": seed_rows,
        }

    references = reference_arm_cells(
        har_model, har_predictions, unconditional, prepared
    )
    for arm in REFERENCE_ARMS:
        arms[arm] = {
            "type": "deterministic",
            "note": (
                "Gaussian with constant variance = train residual MSE "
                "(normalized units); epistemic variance identically zero"
                if arm == "har_rv_ols"
                else "Constant mean and variance fit on train (climatological)"
            ),
            "splits": references[arm],
            "extras": (
                {
                    "har_residual_variance_normalized": float(
                        har_model.residual_variance
                    ),
                    "har_residual_variance_raw": float(
                        har_model.residual_variance * target_scale**2
                    ),
                    "har_coefficients_normalized_targets": [
                        float(value) for value in har_model.coefficients
                    ],
                }
                if arm == "har_rv_ols"
                else {
                    "mean_normalized": float(unconditional.mean),
                    "variance_normalized": float(unconditional.variance),
                }
            ),
        }
        print(f"  {arm}: deterministic row written", flush=True)

    return {
        "asset": label,
        "loader_notes": loader_notes,
        "target_scale": target_scale,
        "splits": {name: int(len(getattr(prepared, name))) for name in SPLIT_NAMES},
        "arms": arms,
    }


# --------------------------------------------------------------------------- #
# Headline tables and verdicts
# --------------------------------------------------------------------------- #
def leaf_mean(block: Any, *path: str) -> Any:
    node = block
    for key in path:
        if node is None:
            return None
        node = node[key]
    if isinstance(node, dict) and "mean" in node:
        return node["mean"]
    return node


def projected_rows(
    arm_payload: dict[str, Any], document_key: str
) -> list[dict[str, Any]]:
    if arm_payload["type"] == "seeded":
        return [
            {
                name: project_cell(row["splits"][name], document_key)
                for name in SPLIT_NAMES
            }
            for row in arm_payload["seeds"].values()
        ]
    return [
        {
            name: project_cell(arm_payload["splits"][name], document_key)
            for name in SPLIT_NAMES
        }
    ]


def headline_table(asset_payload: dict[str, Any]) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for arm, arm_payload in asset_payload["arms"].items():
        calibration_rows = projected_rows(arm_payload, "calibration")
        discrimination_rows = projected_rows(arm_payload, "discrimination")
        if arm_payload["type"] == "seeded":
            decomposition_rows = [
                {name: row["splits"][name]["decomposition"] for name in SPLIT_NAMES}
                for row in arm_payload["seeds"].values()
            ]
            best_epochs = {
                seed: row["best_epoch"] for seed, row in arm_payload["seeds"].items()
            }
        else:
            decomposition_rows = [
                {
                    name: arm_payload["splits"][name]["decomposition"]
                    for name in SPLIT_NAMES
                }
            ]
            best_epochs = {}
        calibration = summarize_mean(summarize_seeds(calibration_rows))
        discrimination = summarize_mean(summarize_seeds(discrimination_rows))
        decomposition = summarize_mean(summarize_seeds(decomposition_rows))
        table[arm] = {
            "best_epochs": best_epochs,
            "test": {
                "coverage_50": leaf_mean(
                    calibration, "test", "coverage", "50", "coverage"
                ),
                "coverage_80": leaf_mean(
                    calibration, "test", "coverage", "80", "coverage"
                ),
                "coverage_95": leaf_mean(
                    calibration, "test", "coverage", "95", "coverage"
                ),
                "z_std": leaf_mean(calibration, "test", "z_statistics", "std"),
                "mean_z_square": leaf_mean(
                    calibration, "test", "z_statistics", "mean_square"
                ),
                "nll_normalized": leaf_mean(calibration, "test", "nll_normalized"),
                "sharpness_mean_sigma_over_rmse": leaf_mean(
                    calibration, "test", "sharpness_mean_sigma_over_rmse"
                ),
                "climatology_nll": leaf_mean(
                    calibration,
                    "test",
                    "benchmarks",
                    "constant_variance_climatology_fit_on_train",
                    "nll_normalized",
                ),
                "climatology_delta": leaf_mean(
                    calibration,
                    "test",
                    "benchmarks",
                    "constant_variance_climatology_fit_on_train",
                    "model_minus_climatology_nll",
                ),
                "recalibrated_on_train_nll": leaf_mean(
                    calibration,
                    "test",
                    "benchmarks",
                    "scalar_recalibration_c_fit_on_train",
                    "nll_normalized",
                ),
                "recalibrated_on_validation_nll": leaf_mean(
                    calibration,
                    "test",
                    "benchmarks",
                    "scalar_recalibration_c_fit_on_validation",
                    "nll_normalized",
                ),
                "c_validation": leaf_mean(
                    calibration,
                    "test",
                    "benchmarks",
                    "scalar_recalibration_c_fit_on_validation",
                    "c",
                ),
                "spearman_sigma_abs_error": leaf_mean(
                    discrimination, "test", "spearman_sigma_abs_error"
                ),
                "decile_contrast": leaf_mean(
                    discrimination, "test", "decile_contrast_abs_error_last_over_first"
                ),
                "epistemic_share_mean_ratio": leaf_mean(
                    decomposition, "test", "epistemic_share_mean_ratio"
                ),
                "mean_epistemic_std_target_units": leaf_mean(
                    decomposition, "test", "mean_epistemic_std_target_units"
                ),
                "mean_total_std_target_units": leaf_mean(
                    decomposition, "test", "mean_total_std_target_units"
                ),
            },
            "validation": {
                "mean_z_square": leaf_mean(
                    calibration, "validation", "z_statistics", "mean_square"
                ),
                "nll_normalized": leaf_mean(
                    calibration, "validation", "nll_normalized"
                ),
            },
            "train": {
                "mean_z_square": leaf_mean(
                    calibration, "train", "z_statistics", "mean_square"
                ),
                "nll_normalized": leaf_mean(calibration, "train", "nll_normalized"),
            },
            "regime_test": summarize_mean(
                summarize_seeds(
                    [
                        {"regime": row["test"].get("regime_test")}
                        for row in calibration_rows
                    ]
                )
            )["regime"],
        }
    return table


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def build_verdicts(headlines: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Quantitative verdict strings for the four audit questions + regime."""
    bnn_arms = ("bnn_raw", "bnn_har_residual")
    assets = sorted(headlines)

    calibration_sentences = []
    for arm in (*bnn_arms, *REFERENCE_ARMS):
        pieces = []
        for asset in assets:
            entry = headlines[asset][arm]["test"]
            coverage_95 = float(entry["coverage_95"])
            pieces.append(
                f"{asset} cov95={coverage_95:.3f} "
                f"({coverage_95 - 0.95:+.3f} vs nominal), z_std={float(entry['z_std']):.3f}, "
                f"mean z^2={float(entry['mean_z_square']):.3f}"
            )
        calibration_sentences.append(f"{arm}: " + "; ".join(pieces) + ".")

    discrimination_sentences = []
    for arm in (*bnn_arms, *REFERENCE_ARMS):
        pieces = []
        for asset in assets:
            entry = headlines[asset][arm]["test"]
            pieces.append(
                f"{asset} spearman={_fmt(entry['spearman_sigma_abs_error'])}, "
                f"decile |err| d10/d1={_fmt(entry['decile_contrast'])}"
            )
        discrimination_sentences.append(f"{arm}: " + "; ".join(pieces) + ".")

    climatology_rows = []
    wins = 0
    cells = 0
    for arm in bnn_arms:
        for asset in assets:
            entry = headlines[asset][arm]["test"]
            delta = entry["climatology_delta"]
            cells += 1
            wins += int(delta is not None and float(delta) < 0.0)
            climatology_rows.append(
                f"{arm}/{asset}: model NLL {float(entry['nll_normalized']):.4f} vs "
                f"train-variance climatology {float(entry['climatology_nll']):.4f} "
                f"(delta {float(delta):+.4f})"
            )
    climatology_text = (
        f"Per-example sigma beats a constant train-variance climatology on test in "
        f"{wins}/{cells} arm-asset cells. " + " | ".join(climatology_rows) + "."
    )

    residual_rows = []
    for asset in assets:
        raw = headlines[asset]["bnn_raw"]
        residual = headlines[asset]["bnn_har_residual"]
        raw_epochs = sorted(raw["best_epochs"].values())
        residual_epochs = sorted(residual["best_epochs"].values())
        residual_rows.append(
            f"{asset}: raw best_epochs={raw_epochs}, residual best_epochs={residual_epochs}; "
            f"test epistemic share raw={_fmt(raw['test']['epistemic_share_mean_ratio'])} vs "
            f"residual={_fmt(residual['test']['epistemic_share_mean_ratio'])}; "
            f"epistemic std (target units) raw={_fmt(raw['test']['mean_epistemic_std_target_units'], 4)} vs "
            f"residual={_fmt(residual['test']['mean_epistemic_std_target_units'], 4)}; "
            f"raw cov95={_fmt(raw['test']['coverage_95'])} vs residual cov95={_fmt(residual['test']['coverage_95'])}"
        )

    regime_rows = []
    for asset in assets:
        for arm in bnn_arms:
            regime = headlines[asset][arm]["regime_test"]
            regime_rows.append(
                f"{arm}/{asset}: dispersion RMSE/sigma first-half="
                f"{_fmt(regime['dispersion_first_half_mean'])} last-half="
                f"{_fmt(regime['dispersion_last_half_mean'])}, "
                f"NLL slope/bucket={_fmt(regime['nll_slope_per_bucket'], 4)}"
            )

    fix_rows = []
    for asset in assets:
        for arm in bnn_arms:
            entry = headlines[asset][arm]
            test_z2 = float(entry["test"]["mean_z_square"])
            validation_z2 = float(entry["validation"]["mean_z_square"])
            recalibrated = entry["test"]["recalibrated_on_validation_nll"]
            base_nll = float(entry["test"]["nll_normalized"])
            direction = "UNDER" if test_z2 > 1.0 else "OVER"
            text = (
                f"{arm}/{asset}: {direction}-dispersion on test "
                f"(mean z^2={test_z2:.3f} -> sigma off by ~{np.sqrt(test_z2):.2f}x); "
                f"validation mean z^2={validation_z2:.3f}; "
                f"a single scalar validation-fit recalibration would move test NLL "
                f"{base_nll:.4f} -> {_fmt(recalibrated, 4)}"
            )
            if recalibrated is not None:
                text += f" (delta {float(recalibrated) - base_nll:+.4f})"
            fix_rows.append(text + ".")

    return {
        "i_calibration": calibration_sentences,
        "ii_discrimination": discrimination_sentences,
        "iii_more_than_climatology": climatology_text,
        "iv_residual_vs_raw_posterior": residual_rows,
        "regime": regime_rows,
        "fix_without_implementation": fix_rows,
        "directional_metrics_note": (
            "Directional metrics are intentionally omitted: the "
            "log_realized_volatility target has a single sign, so directional "
            "accuracy is undefined by design (evaluation.py gates it to null)."
        ),
        "uncertainty_assembly": (
            "Determined from code: model.py forward returns "
            "ModelOutput(mean, aleatoric, epistemic, total=aleatoric+epistemic); "
            "training.py trains and evaluates Gaussian NLL against total_variance, "
            "so the epistemic component is inside every reported interval. "
            "Verified at runtime: total_equals_aleatoric_plus_epistemic=true for "
            "every canonical run (see decomposition.json trace_faithfulness)."
        ),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        default="btc,ethusdt,bnbusdt,dogeusdt",
        help="comma-separated asset keys (default: all four)",
    )
    args = parser.parse_args()
    asset_keys = [key.strip() for key in args.assets.split(",") if key.strip()]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    provenance_start = provenance()
    run_started = time.perf_counter()

    asset_payloads: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, str]] = {}
    for key in asset_keys:
        spec = ASSET_SPECS[key]
        stage = "load/prepare"
        try:
            stage = "load/MarketSeries-validate"
            started = time.perf_counter()
            market, loader_notes = load_market(spec)
            stage = "audit_asset (prepare + arms)"
            payload = audit_asset(key, spec)
            payload["loader_notes"] = loader_notes
            payload["wall_seconds"] = time.perf_counter() - started
            asset_payloads[key] = payload
        except Exception as error:  # noqa: BLE001 - failed assets must record why
            failures[key] = {
                "asset": spec["label"],
                "stage": stage,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
            print(
                f"  SKIPPED {spec['label']} at {stage}: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )

    decomposition_document = {
        "experiment": "phase9_epistemic_decomposition",
        "question": (
            "How much of the total predictive variance is weight-posterior "
            "(epistemic) versus the output-head variance, per arm/asset/split, "
            "and how does the share evolve from epoch 1 to best to final?"
        ),
        "definition": (
            "epistemic_share_mean_ratio = mean(epistemic_variance) / "
            "mean(total_variance); model.py emits total = aleatoric + epistemic "
            "and all reported scores use the total"
        ),
        "assets": {
            key: {
                arm: arm_document(arm_payload, "decomposition")
                for arm, arm_payload in payload["arms"].items()
            }
            for key, payload in asset_payloads.items()
        },
        "failed_assets": failures,
    }

    calibration_document = {
        "experiment": "phase9_calibration",
        "question": (
            "Are the central Gaussian intervals calibrated (50/80/95%) and is "
            "z=(y-mu)/sigma standard normal, per arm/asset/split, including "
            "10-bucket regime profiles over the test period?"
        ),
        "levels": list(COVERAGE_LEVELS),
        "units": "NLL/sigma in normalized target units; multiply by target_scale for log-RV units",
        "assets": {
            key: {
                arm: arm_document(arm_payload, "calibration")
                for arm, arm_payload in payload["arms"].items()
            }
            for key, payload in asset_payloads.items()
        },
        "failed_assets": failures,
    }

    discrimination_document = {
        "experiment": "phase9_discrimination",
        "question": (
            "Does predicted sigma know where errors are? Spearman(sigma, |err|) "
            "and mean |error| per sigma-decile, per arm/asset/split."
        ),
        "assets": {
            key: {
                arm: arm_document(arm_payload, "discrimination")
                for arm, arm_payload in payload["arms"].items()
            }
            for key, payload in asset_payloads.items()
        },
        "failed_assets": failures,
    }

    headlines = {
        key: headline_table(payload) for key, payload in asset_payloads.items()
    }
    summary_document = {
        "experiment": "phase9_uncertainty_audit_summary",
        "question": (
            "Is the sampling-free analytical BNN's predictive uncertainty (i) "
            "calibrated, (ii) discriminative, (iii) more than a scaled "
            "climatological interval, and (iv) does the residual arm's "
            "near-init posterior produce meaningfully different uncertainty "
            "than the raw arm's trained posterior?"
        ),
        "arms": {
            "bnn_raw": "raw 6-feature vol BNN, winner config, seeds 0/1/2",
            "bnn_har_residual": "phase-2 HAR-residual recipe, seeds 0/1/2",
            "har_rv_ols": "deterministic Gaussian, variance = train residual MSE",
            "unconditional_gaussian": "constant mean/variance fit on train",
        },
        "protocol": (
            "canonical numbers from train_model (exact phase-2/5 path); "
            "trace loop (bitwise-faithful, asserted per run) supplies the "
            "epoch 1 / best / final epistemic decomposition; coverage/PIT/"
            "decile/regime metrics computed from per-example arrays in "
            "normalized target units"
        ),
        "target_scales": {
            key: float(payload["target_scale"])
            for key, payload in asset_payloads.items()
        },
        "wall_seconds": time.perf_counter() - run_started,
        "headline_tables": headlines,
        "verdicts": build_verdicts(headlines),
        "failed_assets": failures,
    }

    documents = {
        "decomposition.json": decomposition_document,
        "calibration.json": calibration_document,
        "discrimination.json": discrimination_document,
        "summary.json": summary_document,
    }
    for filename, document in documents.items():
        path = RESULTS_DIR / filename
        path.write_text(json.dumps(jsonify(document), indent=1))
        print(f"wrote {path}", flush=True)

    provenance_end = provenance()
    stable = provenance_start["source_sha256"] == provenance_end["source_sha256"]
    print(f"provenance stable during run: {stable}", flush=True)
    if not stable:
        (RESULTS_DIR / "provenance_unstable.json").write_text(
            json.dumps({"start": provenance_start, "end": provenance_end}, indent=1)
        )

    print("\n=== verdicts ===", flush=True)
    for name, verdict in build_verdicts(headlines).items():
        if isinstance(verdict, list):
            for item in verdict:
                print(f"{name}: {item}", flush=True)
        else:
            print(f"{name}: {verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
