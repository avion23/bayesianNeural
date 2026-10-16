#!/usr/bin/env python3
"""Phase 7: corrected retry of the informative-prior "concept unit" experiment.

Why a retry (phase-4 post-mortem)
---------------------------------
Phase 4 (results/phase4/prior_means_comparison.json) was an honest null with a
diagnosed mechanism, not a mystery:

1. Saturation. ``mu0 = +/-1.0`` on 183 input coordinates produced projections
   onto robust-normalized windows with std ~22, so |proj| > 5 (the even NPN's
   flat asymptote, reached for |z| > ~2.15) for ~66% of train windows.
   Saturated units carry no signal to layer 2 and degenerate into learned
   biases, which makes "concept" == "random control" by construction.
2. Weak pull. With ``kl_weight = 0.1`` and ``N = 5007`` train examples the
   loss is ``NLL + beta * KL / N``, so the per-weight pull coefficient on a
   prior mean is ``beta / N / sigma0^2``; with ``sigma0 = 0.01`` that is only
   ~0.2 and posterior means drifted 0.70 away from mu0 (measured).

Both failures are addressed here, and the design is informed by the phase-3
unit census (results/phase3/{census,poles}.json): trained layer-1 weights
spread their mass across ALL 61 lags and all channels (max ~20% of the row
norm per channel) - real vol features are averages, so a dense across-window
mask with an O(1) projection is the right geometry; only the scale was wrong.

Idea A - scaled synthetic concept (fixes saturation)
----------------------------------------------------
Same channel mask as phase 4: channels {high, low, close} log returns x all
61 window rows (row-major flatten, column = row*9 + channel). ``mu0 = c *
signs`` with the free constant ``c`` calibrated ONCE per framing so the
projection ``w0 . x`` on normalized TRAIN windows has std ~1.0 (median |proj|
~0.7 for a roughly Gaussian projection) - O(1), far from the >5 saturation
zone. The achieved projection statistics are measured and recorded. The pull
strength is swept via the prior std ``sigma0`` on the mask: sigma0 in
{0.01, 0.003, 0.001} gives pull ~ {0.2, 2.2, 20}; the best sigma0 is selected
on validation NLL and only that arm's test deltas are treated as confirmatory.
Control arm: identical mask, identical |c|, identical sigma0, signs from a
different seed (a different random linear functional). Because the NPN
activation is even, units respond to |proj|; the sign PATTERN selects which
functional is computed, and that is exactly what the control randomizes.

Idea B - self-distillation prior (pull into a known-good basin)
---------------------------------------------------------------
The purest form of "prebias the network into a basin we know is good": train
a from-scratch teacher (seed s), then use ITS trained ``weight_mu`` for
layers 0 and 1 as the prior mean ``mu0`` (no mask, all weights) for a fresh
student trained from the identical init (same seed s), with ``sigma0 in
{0.01, 0.003}`` on all those weights. Arms:
  (i)   scratch reference   (phase-4 arm A; the paired baseline; the teacher
        runs ARE this arm - same config and seeds, deterministic)
  (ii)  self-distillation    (teacher = same seed's scratch run)
  (iii) cross-seed distill.  (teacher = a DIFFERENT seed's scratch run; tests
        whether the basin is shared across seeds - the census says layer 1
        collapses to ~1 effective feature, so basins may be seed-specific)
  (iv)  shuffled control     (teacher weights with per-layer signs permuted:
        same magnitude distribution, destroyed direction)
Question B: does an informative prior at a good basin improve fit/calibration
or only speed early convergence? Best-epoch and the epoch-1/3/5 validation-NLL
trajectories are recorded for every arm.

Selection discipline
--------------------
All tuning (c calibration, sigma0 choice, arm choice) uses validation NLL
only; test is reported for the chosen arms and paired deltas. Seeds 0/1/2 are
paired: ``train_model`` seeds torch before building the model, so arms within
a seed start from identical initial weights and the prior is the only
difference. The residual framing (strong setting) runs first and everything
is saved incrementally; the raw framing (weak setting, phase-2 test corr
~0.44) is optional and covers idea A only.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase7_prior_retry.py
     (--skip-raw restricts to the HAR-residual framing)

Nothing in bayesian_neural/ is modified; project imports are lazy with retry
because a concurrent process may be editing bayesian_neural/config.py.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# --------------------------------------------------------------------------- #
# Lazy, defensive project imports (concurrent edits to bayesian_neural/)
# --------------------------------------------------------------------------- #
_PROJECT: dict[str, Any] = {}


def project_modules() -> dict[str, Any]:
    """Import (once, with retry) everything needed from bayesian_neural.

    training.py imports RunConfig transitively, so a transient syntax error
    in config.py breaks every project import; retry with a short sleep.
    """
    if _PROJECT:
        return _PROJECT
    last_error: Exception | None = None
    for attempt in range(12):
        try:
            from bayesian_neural.baseline import fit_har_rv, har_rv_features
            from bayesian_neural.config import RunConfig
            from bayesian_neural.data import (
                ExampleSplit,
                Normalizer,
                PreparedData,
                prepare_data,
                read_parquet,
            )
            from bayesian_neural.evaluation import (
                EvaluationResult,
                PredictionArrays,
                evaluate_predictions,
            )
            from bayesian_neural.training import (
                _normalized_tensors,
                predict_split,
                train_model,
            )

            _PROJECT.update(
                RunConfig=RunConfig,
                read_parquet=read_parquet,
                prepare_data=prepare_data,
                ExampleSplit=ExampleSplit,
                Normalizer=Normalizer,
                PreparedData=PreparedData,
                fit_har_rv=fit_har_rv,
                har_rv_features=har_rv_features,
                evaluate_predictions=evaluate_predictions,
                PredictionArrays=PredictionArrays,
                EvaluationResult=EvaluationResult,
                train_model=train_model,
                predict_split=predict_split,
                _normalized_tensors=_normalized_tensors,
            )
            return _PROJECT
        except Exception as exc:  # transient concurrent edit
            last_error = exc
            print(
                f"project import failed (attempt {attempt + 1}): {exc!r}; retrying",
                flush=True,
            )
            time.sleep(2.0)
    raise RuntimeError("could not import bayesian_neural after retries") from last_error


# --------------------------------------------------------------------------- #
# Protocol constants (phase-2 winner recipe, identical to phase 4)
# --------------------------------------------------------------------------- #
DATA_PATH = REPO_ROOT / "data" / "processed" / "btc_training.parquet"
RESULTS_DIR = REPO_ROOT / "results" / "phase7"
EXCHANGE = "binance"
SYMBOL = "BTC_USDT"

SEEDS = (0, 1, 2)
BATCH_SIZE = 256
GRID_TRAINING = dict(epochs=100, patience=40, min_epochs=10, num_threads=8)
WINNER_OVERRIDES = dict(kl_weight=0.1, kl_warmup_epochs=0)

WINDOW_SIZE = 61
NUM_FEATURES = 9  # 6 base OHLCV channels + 3 HAR columns
CONCEPT_CHANNELS = (1, 2, 3)  # FEATURE_NAMES: high, low, close log returns
HORIZON = 549
BASE_PRIOR_STD = 0.05
CONCEPT_SIGN_SEED = 101  # kept from phase 4 for continuity
CONTROL_SIGN_SEED = 202
SATURATION_THRESHOLD = 5.0
SIGMA0_SWEEP_A = (0.01, 0.003, 0.001)
SIGMA0_SWEEP_B = (0.01, 0.003)
TRAJECTORY_EPOCHS = (1, 2, 3, 4, 5)
CROSS_SEED_OFFSET = 1  # student seed s gets teacher seed (s + 1) % len(SEEDS)


# --------------------------------------------------------------------------- #
# Shared data helpers (self-contained copies of the phase-2/4 recipe)
# --------------------------------------------------------------------------- #
def base_config(**overrides: object) -> Any:
    RunConfig = project_modules()["RunConfig"]
    values: dict[str, Any] = dict(
        target_mode="log_realized_volatility",
        input_features=NUM_FEATURES,
        **GRID_TRAINING,
    )
    values.update(overrides)
    return RunConfig(**values)


def metric_view(result: Any) -> dict[str, float]:
    keys = (
        "correlation",
        "gaussian_nll_normalized",
        "gaussian_crps_raw_return",
        "mse_raw_return",
        "mean_total_std_raw",
        "pit_uniform_ks",
        "quantile_calibration_rmse",
    )
    return {key: float(result.metrics[key]) for key in keys}


def append_har_columns(prepared: Any, close: np.ndarray, horizon: int) -> Any:
    """Rebuild ``prepared`` with 3 constant HAR-RV columns added per bar."""
    modules = project_modules()
    ExampleSplit, Normalizer, PreparedData = (
        modules["ExampleSplit"],
        modules["Normalizer"],
        modules["PreparedData"],
    )
    har_rv_features = modules["har_rv_features"]

    def augmented(split: Any) -> Any:
        columns = har_rv_features(close, horizon=horizon, anchors=split.end_bar)
        stacked = np.broadcast_to(
            columns[:, None, :], (len(split), split.inputs.shape[1], 3)
        )
        inputs = np.concatenate((split.inputs, stacked.astype(np.float32)), axis=2)
        return ExampleSplit(
            inputs,
            split.targets,
            split.start_bar,
            split.end_bar,
            split.target_end_bar,
            split.end_time_ns,
        )

    train = augmented(prepared.train)
    normalizer = Normalizer.fit(train.inputs, train.targets)
    return PreparedData(
        train,
        augmented(prepared.validation),
        augmented(prepared.test),
        normalizer,
        prepared.expected_interval_ns,
    )


def residual_view(
    prepared: Any, augmented: Any, close: np.ndarray, horizon: int
) -> tuple[dict[str, np.ndarray], Any]:
    """HAR-residual dataset: targets replaced by raw target minus HAR OLS.

    The HAR fit uses the train anchors and normalized train targets exactly
    like ``training.py`` fits its own baseline; no validation/test leak.
    """
    modules = project_modules()
    ExampleSplit, Normalizer, PreparedData = (
        modules["ExampleSplit"],
        modules["Normalizer"],
        modules["PreparedData"],
    )
    fit_har_rv = modules["fit_har_rv"]

    har = fit_har_rv(
        close,
        horizon=horizon,
        anchors=prepared.train.end_bar,
        targets=np.asarray(
            prepared.normalizer.normalize_targets(prepared.train.targets)
        ),
    )
    predictions: dict[str, np.ndarray] = {}
    splits: dict[str, Any] = {}
    for name, original, enhanced in (
        ("train", prepared.train, augmented.train),
        ("validation", prepared.validation, augmented.validation),
        ("test", prepared.test, augmented.test),
    ):
        prediction = har.predict(close, original.end_bar)
        predictions[name] = prediction
        residuals = original.targets - prediction * prepared.normalizer.target_scale
        splits[name] = ExampleSplit(
            enhanced.inputs,
            residuals.astype(np.float32),
            original.start_bar,
            original.end_bar,
            original.target_end_bar,
            original.end_time_ns,
        )
    normalizer = Normalizer.fit(splits["train"].inputs, splits["train"].targets)
    residual_data = PreparedData(
        splits["train"],
        splits["validation"],
        splits["test"],
        normalizer,
        prepared.expected_interval_ns,
    )
    return predictions, residual_data


def evaluate_residual_model(
    model: Any,
    config: Any,
    prepared: Any,
    residual_data: Any,
    har_predictions: dict[str, np.ndarray],
    split_name: str,
) -> dict[str, float]:
    """Map the residual model back onto the original normalized targets."""
    modules = project_modules()
    inputs, _ = modules["_normalized_tensors"](
        getattr(residual_data, split_name), residual_data
    )
    target = np.asarray(
        prepared.normalizer.normalize_targets(getattr(prepared, split_name).targets)
    )
    predictions = modules["predict_split"](
        model,
        inputs,
        torch.from_numpy(target.astype(np.float32)),
        BATCH_SIZE,
        torch.device("cpu"),
    )
    scale = residual_data.normalizer.target_scale / prepared.normalizer.target_scale
    evaluated = modules["evaluate_predictions"](
        modules["PredictionArrays"](
            location=har_predictions[split_name] + predictions.location * scale,
            aleatoric_variance=predictions.aleatoric_variance * scale**2,
            epistemic_variance=predictions.epistemic_variance * scale**2,
            total_variance=predictions.total_variance * scale**2,
            target=target,
        ),
        prepared.normalizer,
        config,
    )
    return metric_view(evaluated)


# --------------------------------------------------------------------------- #
# Idea A: scaled synthetic concept
# --------------------------------------------------------------------------- #
def masked_indices() -> torch.Tensor:
    """Flattened layer-0 weight columns for (all rows) x concept channels.

    Row-major flatten of ``[window, features]``: column j is window row
    ``j // NUM_FEATURES``, channel ``j % NUM_FEATURES``.
    """
    return torch.tensor(
        [
            row * NUM_FEATURES + channel
            for row in range(WINDOW_SIZE)
            for channel in CONCEPT_CHANNELS
        ],
        dtype=torch.long,
    )


def sign_pattern(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.where(
        torch.rand(len(masked_indices()), generator=generator) < 0.5, -1.0, 1.0
    )


def calibrate_concept_scale(data: Any, signs: torch.Tensor) -> dict[str, Any]:
    """Choose c so std(proj) ~ 1.0 on normalized train windows.

    This is the core fix for phase-4 failure mode 1: mu0 = c * signs with c
    calibrated per framing from the TRAIN split only (no val/test leak). The
    achieved projection statistics are returned so the saturation claim is
    verified, not assumed.
    """
    _normalized_tensors = project_modules()["_normalized_tensors"]
    inputs, _ = _normalized_tensors(data.train, data)
    flat = inputs.reshape(-1, WINDOW_SIZE * NUM_FEATURES)
    unit_direction = torch.zeros(WINDOW_SIZE * NUM_FEATURES)
    unit_direction[masked_indices()] = signs
    projection = flat @ unit_direction
    c = 1.0 / float(projection.std())
    scaled = projection * c
    absolute = scaled.abs()
    stats = {
        "mean": float(scaled.mean()),
        "std": float(scaled.std()),
        "abs_p50": float(absolute.quantile(0.5)),
        "abs_p95": float(absolute.quantile(0.95)),
        "abs_p99": float(absolute.quantile(0.99)),
        "fraction_abs_above_5": float((absolute > SATURATION_THRESHOLD).float().mean()),
        "fraction_abs_above_3": float((absolute > 3.0).float().mean()),
        "saturation_threshold": SATURATION_THRESHOLD,
        "calibration": (
            "c = 1 / std(proj) on normalized train windows; target std ~1.0, "
            "median |proj| ~0.7 (Gaussian), nowhere near the >5 saturation zone"
        ),
    }
    return {"c": c, "stats": stats, "direction": unit_direction * c}


def synthetic_priors(
    direction: torch.Tensor, sigma0: float
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Informative prior mean/std maps for layer 0 (every unit shares direction)."""
    indices = masked_indices()
    width = WINDOW_SIZE * NUM_FEATURES
    mean = torch.zeros(128, width)
    mean[:, indices] = direction[indices]
    std_map = torch.full((128, width), BASE_PRIOR_STD)
    std_map[:, indices] = sigma0
    return {0: mean}, {0: std_map}


# --------------------------------------------------------------------------- #
# Idea B: distillation priors
# --------------------------------------------------------------------------- #
def distillation_priors(
    mu0_layers: dict[int, torch.Tensor], sigma0: float
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """mu0 = teacher weight_mu on ALL layer-0/1 weights, tight sigma0, no mask."""
    mean = {layer: tensor.clone() for layer, tensor in mu0_layers.items()}
    std_map = {
        layer: torch.full_like(tensor, sigma0) for layer, tensor in mu0_layers.items()
    }
    return mean, std_map


def shuffle_signs_per_layer(
    mu0_layers: dict[int, torch.Tensor], seed: int
) -> dict[int, torch.Tensor]:
    """Same magnitude distribution, destroyed direction: per-layer sign permutation."""
    shuffled: dict[int, torch.Tensor] = {}
    for layer, tensor in mu0_layers.items():
        generator = torch.Generator().manual_seed(7000 + 10 * seed + layer)
        signs = torch.where(tensor >= 0.0, 1.0, -1.0).reshape(-1)
        perm = torch.randperm(signs.numel(), generator=generator)
        shuffled_signs = signs[perm].reshape(tensor.shape)
        shuffled[layer] = tensor.abs() * shuffled_signs
    return shuffled


def teacher_weights(model: Any) -> dict[int, torch.Tensor]:
    return {
        layer: model.bnn_layers[layer].weight_mu.detach().clone() for layer in (0, 1)
    }


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def adherence_diagnostic_arm_a(
    model: Any, prior_mean_layer0: torch.Tensor, direction: torch.Tensor
) -> dict[str, Any]:
    """Trained weight_mu distance from mu0 on vs. off the concept mask (layer 0)."""
    weight = model.bnn_layers[0].weight_mu.detach()
    mask = prior_mean_layer0 != 0.0
    on_mask = (weight - prior_mean_layer0).abs()[mask]
    off_mask = weight.abs()[~mask]
    trained_projection = weight[:, masked_indices()] @ direction[masked_indices()]
    return {
        "layer": 0,
        "mean_abs_mu_minus_mu0_on_mask": float(on_mask.mean()),
        "mean_abs_mu0_on_mask": float(prior_mean_layer0[mask].abs().mean()),
        "mean_abs_mu_off_mask": float(off_mask.mean()),
        "std_trained_masked_projection_onto_concept": float(trained_projection.std()),
        "note": (
            "pull verified if mean_abs_mu_minus_mu0_on_mask << phase-4's 0.70 "
            "and small relative to mean_abs_mu0_on_mask"
        ),
    }


def adherence_diagnostic_distill(
    model: Any, mu0_layers: dict[int, torch.Tensor]
) -> dict[str, Any]:
    """Per-layer: posterior-mean distance from mu0, magnitude scale, cosine."""
    report: dict[str, Any] = {"layers": {}}
    for layer, mu0 in mu0_layers.items():
        weight = model.bnn_layers[layer].weight_mu.detach()
        flat_w = weight.reshape(-1)
        flat_m = mu0.reshape(-1)
        cosine = float(
            torch.dot(flat_w, flat_m) / (flat_w.norm() * flat_m.norm()).clamp_min(1e-12)
        )
        report["layers"][str(layer)] = {
            "mean_abs_mu_minus_mu0": float((weight - mu0).abs().mean()),
            "mean_abs_mu0": float(mu0.abs().mean()),
            "l2_mu0": float(mu0.norm()),
            "cosine_trained_vs_mu0": cosine,
        }
    report["note"] = (
        "pull verified if mean_abs_mu_minus_mu0 << mean_abs_mu0 and the "
        "cosine clearly exceeds the shuffled-control cosine"
    )
    return report


def teacher_geometry(teachers: dict[int, Any]) -> dict[str, Any]:
    """Cross-seed overlap of the trained basins (layers 0 and 1)."""
    report: dict[str, Any] = {}
    for layer in (0, 1):
        flats = {
            seed: teachers[seed].bnn_layers[layer].weight_mu.detach().reshape(-1)
            for seed in SEEDS
        }
        pairs: dict[str, float] = {}
        for i, seed_a in enumerate(SEEDS):
            for seed_b in SEEDS[i + 1 :]:
                key = f"cos_seed{seed_a}_seed{seed_b}"
                pairs[key] = float(
                    torch.dot(flats[seed_a], flats[seed_b])
                    / (flats[seed_a].norm() * flats[seed_b].norm()).clamp_min(1e-12)
                )
        report[f"layer_{layer}"] = {
            "l2_norms": {str(s): float(flats[s].norm()) for s in SEEDS},
            "pairwise_cosine": pairs,
        }
    report["note"] = (
        "cosine ~ 0 means seed-specific basins (a cross-seed mu0 points "
        "nowhere in particular); cosine ~ 1 means a shared basin"
    )
    return report


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_one(
    *,
    framing: str,
    seed: int,
    datasets: dict[str, Any],
    close: np.ndarray,
    har_predictions: dict[str, np.ndarray],
    prepared: Any,
    concept_priors: dict[int, torch.Tensor] | None,
    concept_prior_stds: dict[int, torch.Tensor] | None,
    adherence: str,
    adherence_payload: Any,
    train_model: Any,
) -> dict[str, Any]:
    """Train one paired arm-seed and collect metrics + diagnostics."""
    config = base_config(seed=seed, **WINNER_OVERRIDES)
    started = time.perf_counter()
    result = train_model(
        config,
        datasets[framing],
        close=close,
        concept_priors=concept_priors,
        concept_prior_stds=concept_prior_stds,
    )
    seconds = time.perf_counter() - started

    record: dict[str, Any] = {}
    if framing == "har_residual":
        for split_name in ("validation", "test"):
            record[split_name] = evaluate_residual_model(
                result.model,
                config,
                prepared,
                datasets[framing],
                har_predictions,
                split_name,
            )
    else:
        record["validation"] = metric_view(result.validation)
        record["test"] = metric_view(result.test)

    history = list(result.history)
    record["best_epoch"] = int(result.best_epoch)
    record["best_validation_nll"] = min(
        float(entry["validation_nll"]) for entry in history
    )
    record["val_nll_trajectory_epochs_1_to_5"] = {
        str(int(entry["epoch"])): float(entry["validation_nll"])
        for entry in history
        if int(entry["epoch"]) in TRAJECTORY_EPOCHS
    }
    record["final_kl"] = float(history[-1]["kl"])
    record["duration_seconds"] = seconds
    if adherence == "arm_a":
        record["pull_diagnostics"] = adherence_diagnostic_arm_a(
            result.model,
            adherence_payload["prior_mean"],
            adherence_payload["direction"],
        )
    elif adherence == "distill":
        record["pull_diagnostics"] = adherence_diagnostic_distill(
            result.model, adherence_payload
        )

    test_row = record["test"]
    print(
        f"    seed {seed}: test_corr={test_row['correlation']:.4f} "
        f"test_nll={test_row['gaussian_nll_normalized']:.4f} "
        f"test_crps={test_row['gaussian_crps_raw_return']:.4f} "
        f"best_epoch={record['best_epoch']} ({seconds:.1f}s)",
        flush=True,
    )
    return record


def summarize(rows: dict) -> dict:
    seeds = sorted(rows["seeds"])
    summary: dict[str, dict] = {}
    for split_name in ("validation", "test"):
        metrics = rows["seeds"][seeds[0]][split_name]
        summary[split_name] = {}
        for key in metrics:
            values = np.array([rows["seeds"][seed][split_name][key] for seed in seeds])
            summary[split_name][key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
            }
    summary["best_epoch_mean"] = float(
        np.mean([rows["seeds"][seed]["best_epoch"] for seed in seeds])
    )
    return summary


def paired_benefit(
    rows_treatment: dict, rows_reference: dict, split: str, key: str, higher_is_better: bool
) -> dict:
    """Per-seed paired benefit (same seed = same init); positive favors treatment."""
    seeds = sorted(rows_treatment["seeds"])
    deltas = []
    for seed in seeds:
        left = rows_treatment["seeds"][seed][split][key]
        right = rows_reference["seeds"][seed][split][key]
        deltas.append(left - right if higher_is_better else right - left)
    return {
        "per_seed": deltas,
        "mean": float(np.mean(deltas)),
        "std": float(np.std(deltas, ddof=1)),
        "treatment_better_in_n_of_3": int(sum(value > 0 for value in deltas)),
    }


def paired_report(rows_treatment: dict, rows_reference: dict) -> dict[str, Any]:
    metrics = (
        ("correlation", True),
        ("gaussian_nll_normalized", False),
        ("gaussian_crps_raw_return", False),
    )
    treatment_summary = summarize(rows_treatment)
    reference_summary = summarize(rows_reference)
    report: dict[str, Any] = {}
    for split in ("validation", "test"):
        for key, higher_is_better in metrics:
            mean_delta = (
                treatment_summary[split][key]["mean"]
                - reference_summary[split][key]["mean"]
            )
            if not higher_is_better:
                mean_delta = -mean_delta
            report[f"{split}_{key}"] = {
                "mean_benefit_treatment_minus_reference": float(mean_delta),
                **paired_benefit(
                    rows_treatment, rows_reference, split, key, higher_is_better
                ),
            }
    return report


# --------------------------------------------------------------------------- #
# Selection + verdict (validation-only choice; test reported for chosen arms)
# --------------------------------------------------------------------------- #
def selection_and_verdict(
    rows: dict, teacher_report: dict | None
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "selection_metric": "validation gaussian_nll_normalized (mean over paired seeds)"
    }

    def mean_val_nll(arm_name: str) -> float:
        return summarize(rows[arm_name])["validation"]["gaussian_nll_normalized"]["mean"]

    # ----- Idea A ----- #
    idea_a: dict[str, Any] = {}
    for suffix, framing in (("residual", "har_residual"), ("raw", "raw_vol")):
        scratch = f"a_{suffix}_scratch"
        if scratch not in rows:
            continue
        concept_arms = {sigma0: f"concept_{suffix}_sigma{sigma0:g}" for sigma0 in SIGMA0_SWEEP_A}
        ranked = sorted(concept_arms.items(), key=lambda item: mean_val_nll(item[1]))
        best_sigma0, best_arm = ranked[0]
        control_arm = f"control_{suffix}_sigma{best_sigma0:g}"
        idea_a[framing] = {
            "val_nll_by_sigma0": {
                str(sigma0): {
                    "concept": mean_val_nll(arm),
                    "control": mean_val_nll(f"control_{suffix}_sigma{sigma0:g}"),
                    "scratch": mean_val_nll(scratch),
                }
                for sigma0, arm in concept_arms.items()
            },
            "chosen_sigma0": best_sigma0,
            "chosen_beats_control_on_validation": bool(
                mean_val_nll(best_arm) < mean_val_nll(control_arm)
            ),
            "chosen_beats_scratch_on_validation": bool(
                mean_val_nll(best_arm) < mean_val_nll(scratch)
            ),
            "paired_deltas_chosen_concept_vs_scratch": paired_report(
                rows[best_arm], rows[scratch]
            ),
            "paired_deltas_chosen_concept_vs_control": paired_report(
                rows[best_arm], rows[control_arm]
            ),
            "paired_deltas_control_vs_scratch": paired_report(
                rows[control_arm], rows[scratch]
            ),
            "scratch_test_reference": {
                key: summarize(rows[scratch])["test"][key]
                for key in ("correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return")
            },
        }
    idea_a["decision_rule"] = (
        "the concept is credible only if the chosen sigma0 beats BOTH the "
        "random-direction control (same mask, same |c|, same sigma0) and the "
        "scratch reference on validation NLL, with test confirming"
    )
    report["idea_A_scaled_concept"] = idea_a

    # ----- Idea B ----- #
    scratch = "a_residual_scratch"
    treatment_arms = {
        (kind, sigma0): f"b_distill_{kind}_sigma{sigma0:g}"
        for kind in ("self", "cross")
        for sigma0 in SIGMA0_SWEEP_B
    }
    control_arms = {
        sigma0: f"b_distill_shuffled_sigma{sigma0:g}" for sigma0 in SIGMA0_SWEEP_B
    }
    ranked = sorted(treatment_arms.items(), key=lambda item: mean_val_nll(item[1]))
    (best_kind, best_sigma0), best_arm = ranked[0]
    best_control = control_arms[best_sigma0]
    report["idea_B_self_distillation"] = {
        "val_nll_by_arm": {
            **{f"{kind}_sigma{sigma0:g}": mean_val_nll(arm) for (kind, sigma0), arm in treatment_arms.items()},
            **{f"shuffled_sigma{sigma0:g}": mean_val_nll(arm) for sigma0, arm in control_arms.items()},
        },
        "scratch_val_nll": mean_val_nll(scratch),
        "chosen_arm": best_arm,
        "paired_deltas_chosen_vs_scratch": paired_report(rows[best_arm], rows[scratch]),
        "paired_deltas_chosen_vs_shuffled_control": paired_report(
            rows[best_arm], rows[best_control]
        ),
        "paired_deltas_self_vs_cross_same_sigma": {
            f"sigma{sigma0:g}": paired_report(
                rows[f"b_distill_self_sigma{sigma0:g}"],
                rows[f"b_distill_cross_sigma{sigma0:g}"],
            )
            for sigma0 in SIGMA0_SWEEP_B
        },
        "paired_deltas_self_vs_shuffled_same_sigma": {
            f"sigma{sigma0:g}": paired_report(
                rows[f"b_distill_self_sigma{sigma0:g}"],
                rows[f"b_distill_shuffled_sigma{sigma0:g}"],
            )
            for sigma0 in SIGMA0_SWEEP_B
        },
        "best_epoch_by_arm": {
            name: summarize(rows[name])["best_epoch_mean"]
            for name in (
                scratch,
                *treatment_arms.values(),
                *control_arms.values(),
            )
            if name in rows
        },
        "epoch_1_3_5_val_nll_trajectories": {
            name: {
                seed: rows[name]["seeds"][seed]["val_nll_trajectory_epochs_1_to_5"]
                for seed in sorted(rows[name]["seeds"])
            }
            for name in (
                scratch,
                "b_distill_self_sigma0.01",
                "b_distill_self_sigma0.003",
                "b_distill_cross_sigma0.01",
                "b_distill_cross_sigma0.003",
                "b_distill_shuffled_sigma0.01",
                "b_distill_shuffled_sigma0.003",
            )
            if name in rows
        },
        "cross_seed_basin_question": {
            "teacher_pairwise_cosine": (
                None if teacher_report is None
                else teacher_report["cross_seed_geometry"]
            ),
            "interpretation": (
                "self better than cross => basin is (partly) seed-specific; "
                "cross ~ self => basin shared; both ~= scratch => no free "
                "lunch from the prior beyond what training finds anyway"
            ),
        },
        "decision_rule": (
            "distillation 'works' only if the chosen arm beats BOTH the "
            "scratch reference and the shuffled-magnitude control on "
            "validation NLL; an earlier best_epoch alone would indicate "
            "faster convergence, not a better basin"
        ),
    }
    return report


# --------------------------------------------------------------------------- #
# Result persistence (incremental: partial results survive interruption)
# --------------------------------------------------------------------------- #
def write_payload(
    rows: dict,
    calibration: dict,
    n_train: int,
    effective_pull: dict,
    teacher_report: dict | None,
) -> None:
    complete = teacher_report is not None and "b_distill_self_sigma0.01" in rows
    summaries = {name: summarize(rows[name]) for name in rows}
    payload: dict[str, Any] = {
        "experiment": "phase7_prior_retry",
        "complete": complete,
        "question": (
            "With the saturation fixed (projection std ~1) and the pull "
            "strengthened (sigma0 down to 0.001), does an informative prior "
            "mean - a scaled synthetic concept or a self-distillation target - "
            "beat both the no-prior reference and its matched control?"
        ),
        "phase4_post_mortem_addressed": {
            "saturation": (
                "c calibrated per framing so std(proj) ~ 1.0 on normalized "
                "train windows (phase 4: ~22, 66% of windows beyond |proj|>5)"
            ),
            "weak_pull": (
                "sigma0 swept to 0.001 -> per-weight pull beta/N/sigma0^2 ~ 20 "
                "(phase 4: sigma0=0.01 -> ~0.2, drift 0.70)"
            ),
        },
        "census_informed_note": (
            "phase-3 census: trained layer-1 rows spread mass across all 61 "
            "lags and all channels (max ~20% per channel) - vol features are "
            "averages, so the dense across-window mask is the right geometry; "
            "only the scale was wrong. Layer-1 collapses to ~1 effective "
            "feature (participation ratio ~1.1-1.9 in the 6-feature census), "
            "so cross-seed distillation tests whether the surviving direction "
            "is shared across seeds."
        ),
        "protocol": {
            "config": {
                **base_config(window_size=WINDOW_SIZE, horizon=HORIZON).to_dict(),
                **WINNER_OVERRIDES,
                "seed": "per arm: 0/1/2",
            },
            "winner_source": (
                "results/phase2/ablation_grid.json winner_by_validation_nll = "
                "warmup_0_klw_0.1 (kl_weight=0.1, kl_warmup_epochs=0); phase-2 "
                "fixed protocol (epochs=100, patience=40, min_epochs=10)"
            ),
            "seeds": list(SEEDS),
            "paired_initialization": (
                "train_model seeds torch before building the model, so arms "
                "within a seed start from identical initial weights; the prior "
                "is the only difference. The idea-B teachers ARE the residual "
                "scratch arm runs (identical config and seeds, deterministic)."
            ),
            "n_train_examples": n_train,
            "effective_pull_beta_over_N_over_sigma0_sq": effective_pull,
            "selection_metric": "validation gaussian_nll_normalized",
            "raw_framing_scope": "idea A only (raw vol is the weak setting)",
        },
        "projection_calibration": calibration,
        "teacher_geometry": teacher_report,
        "arms": rows,
        "summary_mean_std": summaries,
        "selection_and_verdict": (
            selection_and_verdict(rows, teacher_report) if complete else None
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "prior_retry.json"
    path.write_text(json.dumps(payload, indent=1))
    print(f"wrote {path} (complete={complete})", flush=True)


def print_summary(name: str, rows: dict) -> None:
    s = summarize(rows)
    for split in ("validation", "test"):
        m = s[split]
        print(
            f"  SUMMARY {name} {split}: corr={m['correlation']['mean']:.4f}"
            f"+/-{m['correlation']['std']:.4f} "
            f"nll={m['gaussian_nll_normalized']['mean']:.4f}"
            f"+/-{m['gaussian_nll_normalized']['std']:.4f} "
            f"crps={m['gaussian_crps_raw_return']['mean']:.4f} "
            f"best_epoch~{s['best_epoch_mean']:.1f}",
            flush=True,
        )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-raw",
        action="store_true",
        help="run only the strong HAR-residual framing (raw vol is the weak setting)",
    )
    args = parser.parse_args()

    modules = project_modules()
    read_parquet, prepare_data, train_model = (
        modules["read_parquet"],
        modules["prepare_data"],
        modules["train_model"],
    )

    market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
    config_template = base_config(window_size=WINDOW_SIZE, horizon=HORIZON)
    prepared = prepare_data(market, config_template)
    n_train = len(prepared.train)
    print(
        f"splits: train={len(prepared.train)} "
        f"validation={len(prepared.validation)} test={len(prepared.test)}",
        flush=True,
    )

    augmented = append_har_columns(prepared, market.close, HORIZON)
    har_predictions, residual_data = residual_view(
        prepared, augmented, market.close, HORIZON
    )
    datasets = {"har_residual": residual_data, "raw_vol": augmented}
    framings = ["har_residual"] if args.skip_raw else ["har_residual", "raw_vol"]

    effective_pull = {
        f"sigma{sigma0:g}": float(WINNER_OVERRIDES["kl_weight"] / n_train / sigma0**2)
        for sigma0 in sorted(set(SIGMA0_SWEEP_A) | set(SIGMA0_SWEEP_B))
    }
    print(f"per-weight KL pull coefficient beta/N/sigma0^2: {effective_pull}", flush=True)

    rows: dict[str, Any] = {}
    calibration: dict[str, dict[str, Any]] = {}
    directions: dict[str, dict[str, torch.Tensor]] = {}

    def run_arm(
        name: str,
        description: str,
        framing: str,
        prior: dict[str, Any] | None,
        seed_priors: dict[str, tuple[dict, dict]] | None = None,
        adherence: str = "none",
        adherence_payload: Any = None,
    ) -> dict:
        print(f"arm {name}: {description}", flush=True)
        arm_rows: dict[str, Any] = {"description": description, **({"prior": prior} if prior else {}), "seeds": {}}
        for seed in SEEDS:
            if seed_priors is None:
                mean, std_map, payload = None, None, None
            else:
                mean, std_map = seed_priors[str(seed)]
                payload = adherence_payload(str(seed)) if callable(adherence_payload) else adherence_payload
            arm_rows["seeds"][str(seed)] = run_one(
                framing=framing,
                seed=seed,
                datasets=datasets,
                close=market.close,
                har_predictions=har_predictions,
                prepared=prepared,
                concept_priors=mean,
                concept_prior_stds=std_map,
                adherence=adherence,
                adherence_payload=payload,
                train_model=train_model,
            )
        print_summary(name, arm_rows)
        rows[name] = arm_rows
        write_payload(rows, calibration, n_train, effective_pull, None)
        return arm_rows

    # ----- Idea A calibration: c from the train split only, per framing ------ #
    concept_signs = sign_pattern(CONCEPT_SIGN_SEED)
    control_signs = sign_pattern(CONTROL_SIGN_SEED)
    for framing in framings:
        concept_cal = calibrate_concept_scale(datasets[framing], concept_signs)
        control_cal = calibrate_concept_scale(datasets[framing], control_signs)
        calibration[framing] = {
            "concept": {"c": concept_cal["c"], "achieved_projection": concept_cal["stats"]},
            "control": {"c": control_cal["c"], "achieved_projection": control_cal["stats"]},
        }
        directions[framing] = {
            "concept": concept_cal["direction"],
            "control": control_cal["direction"],
        }
        stats = concept_cal["stats"]
        print(
            f"calibration {framing}: c_concept={concept_cal['c']:.5f} "
            f"c_control={control_cal['c']:.5f} "
            f"proj_std={stats['std']:.3f} abs_p50={stats['abs_p50']:.3f} "
            f"frac|proj|>5={stats['fraction_abs_above_5']:.2e}",
            flush=True,
        )

    # ----- Idea B teachers = residual scratch arm (run first, reused) --------- #
    scratch_residual = run_arm(
        "a_residual_scratch",
        "HAR-residual scratch reference, zero-mean priors (phase-4 arm A; idea-B teachers)",
        "har_residual",
        prior=None,
    )
    # Teachers are retrained with the exact scratch recipe (identical config
    # and seeds, deterministic algorithms), so their weights are identical to
    # the scratch arm runs and can serve as mu0 sources without bookkeeping.
    teacher_report: dict[str, Any] | None = None
    teachers, teacher_meta = {}, {}
    for seed in SEEDS:
        config = base_config(seed=seed, **WINNER_OVERRIDES)
        result = train_model(config, residual_data, close=market.close)
        teachers[seed] = result.model
        # Score the teacher with the SAME residual->original mapping used for
        # every other arm (train_model's own .test scores the residual target
        # directly and is not comparable across framings), then verify the
        # equality claim: a retrained teacher must reproduce the residual
        # scratch arm's mapped test metrics exactly (same call, deterministic).
        mapped_test = evaluate_residual_model(
            result.model, config, prepared, residual_data, har_predictions, "test"
        )
        mapped_val = evaluate_residual_model(
            result.model, config, prepared, residual_data, har_predictions, "validation"
        )
        scratch_seed = rows["a_residual_scratch"]["seeds"][str(seed)]["test"]
        verified = all(
            abs(mapped_test[key] - scratch_seed[key]) <= 1e-12
            for key in mapped_test
        )
        if not verified:
            raise RuntimeError(
                f"teacher seed {seed} does not reproduce the residual scratch "
                "arm; mu0 sources are not the phase-4 arm-A models"
            )
        teacher_meta[str(seed)] = {
            "best_epoch": int(result.best_epoch),
            "validation_nll_mapped": float(mapped_val["gaussian_nll_normalized"]),
            "test_correlation_mapped": float(mapped_test["correlation"]),
            "test_nll_mapped": float(mapped_test["gaussian_nll_normalized"]),
            "test_crps_mapped": float(mapped_test["gaussian_crps_raw_return"]),
            "identical_to_residual_scratch_arm": verified,
        }
    teacher_report = {
        "protocol": (
            "teachers = the residual scratch arm recipe (identical config and "
            "seeds; train_model re-seeds torch at entry, and mapped teacher "
            "metrics are asserted to reproduce the scratch arm exactly)"
        ),
        "per_seed": teacher_meta,
        "cross_seed_geometry": teacher_geometry(teachers),
    }

    mu0_self = {seed: teacher_weights(teachers[seed]) for seed in SEEDS}
    mu0_cross = {
        seed: teacher_weights(teachers[(seed + CROSS_SEED_OFFSET) % len(SEEDS)])
        for seed in SEEDS
    }
    mu0_shuffled = {
        seed: shuffle_signs_per_layer(mu0_self[seed], seed) for seed in SEEDS
    }

    # ----- Idea A arms --------------------------------------------------------- #
    for framing in framings:
        suffix = "residual" if framing == "har_residual" else "raw"
        if framing == "raw_vol":
            run_arm(
                f"a_{suffix}_scratch",
                "raw-vol scratch reference, zero-mean priors",
                framing,
                prior=None,
            )
        for role, signs, sign_seed in (
            ("concept", concept_signs, CONCEPT_SIGN_SEED),
            ("control", control_signs, CONTROL_SIGN_SEED),
        ):
            direction = directions[framing][role]
            c = calibration[framing][role]["c"]
            for sigma0 in SIGMA0_SWEEP_A:
                mean, std_map = synthetic_priors(direction, sigma0)
                run_arm(
                    f"{role}_{suffix}_sigma{sigma0:g}",
                    (
                        "scaled synthetic concept" if role == "concept" else "random-direction control"
                    )
                    + f" ({framing}), mu0=c*signs c={c:.6f}, sigma0={sigma0}, "
                    f"pull={effective_pull[f'sigma{sigma0:g}']:.1f}",
                    framing,
                    prior={
                        "mu0": f"c*signs on mask, c={c:.6f}",
                        "sigma0_on_mask": sigma0,
                        "base_prior_std_off_mask": BASE_PRIOR_STD,
                        "sign_seed": sign_seed,
                        "effective_pull": effective_pull[f"sigma{sigma0:g}"],
                    },
                    seed_priors={str(s): (mean, std_map) for s in SEEDS},
                    adherence="arm_a",
                    adherence_payload=lambda seed, m=mean, d=direction: {
                        "prior_mean": m[0],
                        "direction": d,
                    },
                )

    # ----- Idea B arms (residual framing: the strong setting) ------------------ #
    distill_specs = (
        ("self", mu0_self, "mu0 = same-seed teacher's trained layer-0/1 weight_mu"),
        (
            "cross",
            mu0_cross,
            f"mu0 = DIFFERENT-seed teacher's weight_mu (student s <- teacher s+{CROSS_SEED_OFFSET} mod 3)",
        ),
        ("shuffled", mu0_shuffled, "control: teacher magnitudes with per-layer signs permuted"),
    )
    for kind, mu0_map, description in distill_specs:
        for sigma0 in SIGMA0_SWEEP_B:
            mean_by_seed, std_by_seed = {}, {}
            for seed in SEEDS:
                mean_by_seed[str(seed)], std_by_seed[str(seed)] = distillation_priors(
                    mu0_map[seed], sigma0
                )
            run_arm(
                f"b_distill_{kind}_sigma{sigma0:g}",
                f"{description}, sigma0={sigma0} on all layer-0/1 weights, "
                f"pull={effective_pull[f'sigma{sigma0:g}']:.1f}",
                "har_residual",
                prior={
                    "mu0": description,
                    "layers": [0, 1],
                    "sigma0_on_all_layer_01_weights": sigma0,
                    "effective_pull": effective_pull[f"sigma{sigma0:g}"],
                    **(
                        {
                            "teacher_map": {
                                str(s): str((s + CROSS_SEED_OFFSET) % len(SEEDS))
                                for s in SEEDS
                            }
                        }
                        if kind == "cross"
                        else {}
                    ),
                },
                seed_priors={
                    str(s): (mean_by_seed[str(s)], std_by_seed[str(s)]) for s in SEEDS
                },
                adherence="distill",
                adherence_payload=lambda seed, m=mu0_map: m[int(seed)],
            )

    # ----- Final payload with selection + verdict ------------------------------ #
    write_payload(rows, calibration, n_train, effective_pull, teacher_report)

    # Console verdict digest
    verdict = selection_and_verdict(rows, teacher_report)
    print("\n===== VERDICT DIGEST =====", flush=True)
    for framing, entry in verdict["idea_A_scaled_concept"].items():
        if not isinstance(entry, dict) or "chosen_sigma0" not in entry:
            continue
        print(
            f"[A {framing}] chosen sigma0={entry['chosen_sigma0']} "
            f"beats control={entry['chosen_beats_control_on_validation']} "
            f"beats scratch={entry['chosen_beats_scratch_on_validation']}",
            flush=True,
        )
    b = verdict["idea_B_self_distillation"]
    print(
        f"[B] chosen arm={b['chosen_arm']} scratch_val_nll={b['scratch_val_nll']:.4f}",
        flush=True,
    )
    print("teacher cross-seed cosine:", flush=True)
    if teacher_report is not None:
        for layer, geo in teacher_report["cross_seed_geometry"].items():
            if layer.startswith("layer_"):
                print(f"  {layer}: {geo['pairwise_cosine']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
