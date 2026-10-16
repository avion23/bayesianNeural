#!/usr/bin/env python3
"""Phase 2: BNN-vs-HAR-RV gap closure on the log-realized-volatility target.

Question
--------
The canonical vol-target BNN run (results/vol_bnn_seed0) reaches test
correlation 0.383 / NLL 1.356 / CRPS 0.719 while the 4-feature HAR-RV OLS
baseline reaches 0.615 / 1.073 / 0.443 on identical anchors.  This script
(a) grids the training hyperparameters Phase A flagged as diagnostic
(kl_weight, kl_warmup_epochs, prior_std, learning_rate, variance_floor) with
the epoch-5 warmup-selection artifact removed (epochs=100, patience=40,
min_epochs=10 so early stopping can only fire after the KL ramp completes),
and (b) seeds the network with the HAR-RV trailing log-RV features so the
model can see volatility at the target's own scale (549/2745/12078 bars of
trailing history versus the 61-bar base window).

Protocol
--------
Shared: ``read_parquet`` + ``prepare_data`` on the full BTC 1-min stream,
window 61, horizon 549, strides = horizon, splits 5007/1080/1080,
train-only robust normalization -- the repo's canonical path, unmodified.

Phase B (results/phase2/ablation_grid.json): every run trains through
``train_model`` with the grid overrides; the winner is selected on
VALIDATION NLL (never test) and only then are its test metrics reported.

Phase C (results/phase2/har_seed_comparison.json), 3 seeds each:
  (i)   BNN on the 6 base features, best Phase B config;
  (ii)  BNN on 9 features: the 3 HAR trailing log-RV columns (from
        ``bayesian_neural.baseline.har_rv_features``) appended to every bar
        of each window and robust-scaled train-only like the base features;
  (iii) HAR-residual: identical 9-feature inputs, but the network predicts
        the residual ``target - HAR_OLS(target)`` and the HAR prediction is
        added back at evaluation time.  The OLS fit uses the train anchors
        and normalized targets exactly as ``training.py`` fits its own HAR
        baseline, so no information from validation/test leaks into the fit.
        Metrics are computed against the ORIGINAL targets, keeping every
        row directly comparable.
  (iv)  HarRvOls (deterministic; identical for every seed);
  (v)   UnconditionalGaussian (deterministic).

Determinism: every ``train_model`` call seeds python/numpy/torch from
``config.seed`` and enables deterministic algorithms; HAR features and OLS
fits are closed-form NumPy.  Re-running the script reproduces every number.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase2_har_seed.py [--phase b|c|both]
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

from bayesian_neural.baseline import (  # noqa: E402
    HarRvOls,
    fit_har_rv,
    fit_unconditional_gaussian,
    har_rv_features,
)
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import (  # noqa: E402
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    prepare_data,
    read_parquet,
)
from bayesian_neural.evaluation import (  # noqa: E402
    EvaluationResult,
    PredictionArrays,
    evaluate_predictions,
)
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    predict_split,
    train_model,
)

DATA_PATH = REPO_ROOT / "data" / "processed" / "btc_training.parquet"
RESULTS_DIR = REPO_ROOT / "results" / "phase2"
EXCHANGE = "binance"
SYMBOL = "BTC_USDT"

SEEDS = (0, 1, 2)
# Fixes the epoch-5 warmup-selection artifact of the reference run: with
# min_epochs=10 early stopping can only fire after the KL ramp completed.
GRID_TRAINING = dict(epochs=100, patience=40, min_epochs=10, num_threads=8)
BATCH_SIZE = 256

# HAR reference numbers from results/vol_bnn_seed0/summary.json (identical
# anchors; reproduced by the har_rv_ols rows below as a sanity check).
HAR_REFERENCE_TEST = {
    "correlation": 0.6154058103113245,
    "gaussian_nll_normalized": 1.0726548309897763,
    "gaussian_crps_raw_return": 0.44271457984728024,
}


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def base_config(**overrides: object) -> RunConfig:
    values: dict[str, Any] = dict(
        target_mode="log_realized_volatility",
        **GRID_TRAINING,
    )
    values.update(overrides)
    return RunConfig(**values)


def metric_view(result: EvaluationResult) -> dict[str, float]:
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


def constant_prediction(
    mean: float, variance: float, target: np.ndarray
) -> PredictionArrays:
    count = len(target)
    return PredictionArrays(
        location=np.full(count, mean),
        aleatoric_variance=np.full(count, variance),
        epistemic_variance=np.zeros(count),
        total_variance=np.full(count, variance),
        target=target,
    )


def evaluate_har(market: MarketSeries, prepared: PreparedData) -> tuple[HarRvOls, dict]:
    """HAR-RV row on the identical normalized anchors (deterministic)."""
    normalizer = prepared.normalizer
    har = fit_har_rv(
        market.close,
        horizon=base_config().horizon,
        anchors=prepared.train.end_bar,
        targets=np.asarray(normalizer.normalize_targets(prepared.train.targets)),
    )
    rows: dict[str, dict[str, dict]] = {"validation": {}, "test": {}}
    for split_name, split in (
        ("validation", prepared.validation),
        ("test", prepared.test),
    ):
        target = np.asarray(normalizer.normalize_targets(split.targets))
        prediction = har.predict(market.close, split.end_bar)
        count = len(target)
        evaluated = evaluate_predictions(
            PredictionArrays(
                location=prediction,
                aleatoric_variance=np.full(count, har.residual_variance),
                epistemic_variance=np.zeros(count),
                total_variance=np.full(count, har.residual_variance),
                target=target,
            ),
            normalizer,
            base_config(),
        )
        rows[split_name] = metric_view(evaluated)
    return har, rows


def evaluate_unconditional(prepared: PreparedData) -> dict:
    normalizer = prepared.normalizer
    unconditional = fit_unconditional_gaussian(
        np.asarray(normalizer.normalize_targets(prepared.train.targets))
    )
    rows: dict[str, dict[str, dict]] = {"validation": {}, "test": {}}
    for split_name, split in (
        ("validation", prepared.validation),
        ("test", prepared.test),
    ):
        target = np.asarray(normalizer.normalize_targets(split.targets))
        evaluated = evaluate_predictions(
            constant_prediction(unconditional.mean, unconditional.variance, target),
            normalizer,
            base_config(),
        )
        rows[split_name] = metric_view(evaluated)
    return rows


def append_har_columns(
    prepared: PreparedData, close: np.ndarray, horizon: int
) -> PreparedData:
    """Rebuild ``prepared`` with 3 constant HAR-RV columns added per bar.

    The HAR columns are per-anchor scalars (trailing log-RV at 1x, 5x, 22x
    the horizon); they are broadcast across all 61 bars of each window and
    robust-scaled train-only by refitting the ``Normalizer`` on the
    augmented train inputs, exactly the scaling the base features receive.
    """

    def augmented(split: ExampleSplit) -> ExampleSplit:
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
    validation = augmented(prepared.validation)
    test = augmented(prepared.test)
    normalizer = Normalizer.fit(train.inputs, train.targets)
    return PreparedData(
        train, validation, test, normalizer, prepared.expected_interval_ns
    )


def residual_view(
    prepared: PreparedData,
    augmented: PreparedData,
    close: np.ndarray,
    horizon: int,
) -> tuple[HarRvOls, dict[str, np.ndarray], PreparedData]:
    """HAR-residual dataset: targets replaced by raw target minus HAR OLS.

    The HAR fit uses the train anchors and normalized train targets exactly
    like ``training.py`` fits its own baseline.  The returned PreparedData
    keeps the 9-feature augmented inputs and refits a train-only normalizer
    on the residual targets.
    """
    har = fit_har_rv(
        close,
        horizon=horizon,
        anchors=prepared.train.end_bar,
        targets=np.asarray(
            prepared.normalizer.normalize_targets(prepared.train.targets)
        ),
    )
    predictions: dict[str, np.ndarray] = {}
    splits: dict[str, ExampleSplit] = {}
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
    return har, predictions, residual_data


def run_training(config: RunConfig, prepared: PreparedData, close: np.ndarray):
    started = time.perf_counter()
    result = train_model(config, prepared, close=close)
    return result, time.perf_counter() - started


# --------------------------------------------------------------------------- #
# Phase B: ablation grid
# --------------------------------------------------------------------------- #
GRID: dict[str, dict[str, object]] = {
    "kl_weight_0": dict(kl_weight=0.0),
    "kl_weight_1e4": dict(kl_weight=1e-4),
    "kl_weight_1e3": dict(kl_weight=1e-3),
    "kl_weight_1e2": dict(kl_weight=1e-2),
    "kl_weight_1e1": dict(kl_weight=1e-1),
    "warmup_0_klw_1e2": dict(kl_weight=1e-2, kl_warmup_epochs=0),
    "prior_std_0.01": dict(prior_std=0.01),
    "prior_std_0.2": dict(prior_std=0.2),
    "lr_1e3": dict(learning_rate=1e-3),
    "lr_1e2": dict(learning_rate=1e-2),
    "variance_floor_1e3": dict(variance_floor=1e-3),
}


def phase_b(market: MarketSeries, prepared: PreparedData) -> dict:
    runs: dict[str, dict] = {}
    print(f"phase B: {len(GRID)} grid runs", flush=True)
    for name, overrides in GRID.items():
        config = base_config(**overrides)
        result, seconds = run_training(config, prepared, market.close)
        diagnostics = result.model.diagnostics()
        runs[name] = {
            "overrides": dict(overrides),
            "best_epoch": result.best_epoch,
            "duration_seconds": seconds,
            "final_train_nll": float(result.history[-1]["train_nll"]),
            "final_kl": float(result.history[-1]["kl"]),
            "validation": metric_view(result.validation),
            "test": metric_view(result.test),
            "model_diagnostics": {
                "kl_divergence": diagnostics["kl_divergence"],
                "mean_posterior_std": diagnostics["mean_posterior_std"],
                "clamp_variance_floor_fraction": diagnostics[
                    "clamp_variance_floor_fraction"
                ],
                "clamp_log_variance_max_fraction": diagnostics[
                    "clamp_log_variance_max_fraction"
                ],
            },
        }
        print(
            f"  {name}: best_epoch={result.best_epoch} "
            f"val_nll={runs[name]['validation']['gaussian_nll_normalized']:.4f} "
            f"val_corr={runs[name]['validation']['correlation']:.4f} "
            f"test_nll={runs[name]['test']['gaussian_nll_normalized']:.4f} "
            f"test_corr={runs[name]['test']['correlation']:.4f} ({seconds:.1f}s)",
            flush=True,
        )

    # Cross kl_warmup_epochs=0 with the most promising kl_weight by val NLL.
    best_klw_name = min(
        (name for name in runs if name.startswith("kl_weight")),
        key=lambda name: runs[name]["validation"]["gaussian_nll_normalized"],
    )
    best_klw = runs[best_klw_name]["overrides"]["kl_weight"]
    extra_name = f"warmup_0_klw_{best_klw:g}"
    if best_klw != 1e-2 and extra_name not in runs:
        config = base_config(kl_weight=best_klw, kl_warmup_epochs=0)
        result, seconds = run_training(config, prepared, market.close)
        diagnostics = result.model.diagnostics()
        runs[extra_name] = {
            "overrides": dict(kl_weight=best_klw, kl_warmup_epochs=0),
            "best_epoch": result.best_epoch,
            "duration_seconds": seconds,
            "final_train_nll": float(result.history[-1]["train_nll"]),
            "final_kl": float(result.history[-1]["kl"]),
            "validation": metric_view(result.validation),
            "test": metric_view(result.test),
            "model_diagnostics": {
                "kl_divergence": diagnostics["kl_divergence"],
                "mean_posterior_std": diagnostics["mean_posterior_std"],
                "clamp_variance_floor_fraction": diagnostics[
                    "clamp_variance_floor_fraction"
                ],
                "clamp_log_variance_max_fraction": diagnostics[
                    "clamp_log_variance_max_fraction"
                ],
            },
        }
        print(
            f"  {extra_name}: best_epoch={result.best_epoch} "
            f"val_nll={runs[extra_name]['validation']['gaussian_nll_normalized']:.4f} "
            f"val_corr={runs[extra_name]['validation']['correlation']:.4f} "
            f"test_nll={runs[extra_name]['test']['gaussian_nll_normalized']:.4f} "
            f"test_corr={runs[extra_name]['test']['correlation']:.4f} ({seconds:.1f}s)",
            flush=True,
        )

    winner_nll = min(
        runs, key=lambda name: runs[name]["validation"]["gaussian_nll_normalized"]
    )
    winner_corr = max(runs, key=lambda name: runs[name]["validation"]["correlation"])
    winner_test = runs[winner_nll]["test"]
    return {
        "experiment": "phase2_ablation_grid",
        "selection": (
            "winner = minimum VALIDATION gaussian_nll_normalized; "
            "test metrics reported only after selection"
        ),
        "grid_training": dict(GRID_TRAINING),
        "runs": runs,
        "winner_by_validation_nll": winner_nll,
        "winner_by_validation_correlation": winner_corr,
        "winner_test_metrics": winner_test,
        "gap_closed_by_nll": bool(winner_test["gaussian_nll_normalized"] <= 1.1),
        "gap_closed_by_correlation": bool(winner_test["correlation"] >= 0.6),
        "har_reference_test": HAR_REFERENCE_TEST,
    }


# --------------------------------------------------------------------------- #
# Phase C: HAR-seeded variants, 3 seeds
# --------------------------------------------------------------------------- #
def evaluate_residual_model(
    result,
    prepared: PreparedData,
    residual_data: PreparedData,
    har_predictions: dict[str, np.ndarray],
    split_name: str,
) -> dict[str, float]:
    """Map the residual model back onto the original normalized targets."""
    original_split = getattr(prepared, split_name)
    residual_split = getattr(residual_data, split_name)
    inputs, _ = _normalized_tensors(residual_split, residual_data)
    target = np.asarray(prepared.normalizer.normalize_targets(original_split.targets))
    predictions = predict_split(
        result.model,
        inputs,
        torch.from_numpy(target.astype(np.float32)),
        BATCH_SIZE,
        torch.device("cpu"),
    )
    # Residual-normalized -> original-normalized unit conversion.
    scale = residual_data.normalizer.target_scale / prepared.normalizer.target_scale
    location = har_predictions[split_name] + predictions.location * scale
    evaluated = evaluate_predictions(
        PredictionArrays(
            location=location,
            aleatoric_variance=predictions.aleatoric_variance * scale**2,
            epistemic_variance=predictions.epistemic_variance * scale**2,
            total_variance=predictions.total_variance * scale**2,
            target=target,
        ),
        prepared.normalizer,
        result.config,
    )
    return metric_view(evaluated)


def phase_c(
    market: MarketSeries, prepared: PreparedData, winner_overrides: dict[str, object]
) -> dict:
    config_template: dict[str, object] = dict(winner_overrides)
    config_template.update(GRID_TRAINING)
    config_template.setdefault("kl_weight", 1e-2)
    horizon = base_config().horizon

    augmented = append_har_columns(prepared, market.close, horizon)
    har_model, har_predictions, residual_data = residual_view(
        prepared, augmented, market.close, horizon
    )
    original_har, original_har_rows = evaluate_har(market, prepared)
    unconditional_rows = evaluate_unconditional(prepared)

    variants = {
        "bnn_6_features": dict(),
        "bnn_9_features": dict(input_features=9),
        "bnn_9_features_har_residual": dict(input_features=9),
    }
    rows: dict[str, dict] = {}
    for variant, extra in variants.items():
        rows[variant] = {"seeds": {}, "durations_seconds": {}}
        for seed in SEEDS:
            config = base_config(seed=seed, **config_template, **extra)
            if variant == "bnn_9_features_har_residual":
                result, seconds = run_training(config, residual_data, market.close)
                for split_name in ("validation", "test"):
                    metrics = evaluate_residual_model(
                        result, prepared, residual_data, har_predictions, split_name
                    )
                    rows[variant]["seeds"].setdefault(str(seed), {})[split_name] = (
                        metrics
                    )
            else:
                data = prepared if variant == "bnn_6_features" else augmented
                result, seconds = run_training(config, data, market.close)
                for split_name in ("validation", "test"):
                    evaluation = (
                        result.validation if split_name == "validation" else result.test
                    )
                    rows[variant]["seeds"].setdefault(str(seed), {})[split_name] = (
                        metric_view(evaluation)
                    )
            rows[variant]["durations_seconds"][str(seed)] = seconds
            test_row = rows[variant]["seeds"][str(seed)]["test"]
            print(
                f"  {variant} seed {seed}: test_corr={test_row['correlation']:.4f} "
                f"test_nll={test_row['gaussian_nll_normalized']:.4f} "
                f"test_crps={test_row['gaussian_crps_raw_return']:.4f} ({seconds:.1f}s)",
                flush=True,
            )
    rows["har_rv_ols"] = original_har_rows
    rows["unconditional_gaussian"] = unconditional_rows

    summary: dict[str, dict] = {}
    for variant in (*variants, "har_rv_ols", "unconditional_gaussian"):
        payload = rows[variant]
        if "seeds" not in payload or not payload["seeds"]:
            continue
        summary[variant] = {}
        first = next(iter(payload["seeds"].values()))
        for split_name in ("validation", "test"):
            collected = {
                metric: np.array(
                    [
                        payload["seeds"][seed][split_name][metric]
                        for seed in sorted(payload["seeds"])
                    ]
                )
                for metric in first[split_name]
            }
            summary[variant][split_name] = {
                metric: {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                }
                for metric, values in collected.items()
            }

    return {
        "experiment": "phase2_har_seed_comparison",
        "seeds": list(SEEDS),
        "config_template": config_template,
        "rows": rows,
        "summary_mean_std": summary,
        "har_coefficients": har_model.coefficients.tolist(),
        "har_train_residual_variance_normalized": har_model.residual_variance,
        "har_row_reproduces_reference": {
            "test_correlation_matches": bool(
                np.isclose(
                    rows["har_rv_ols"]["test"]["correlation"],
                    HAR_REFERENCE_TEST["correlation"],
                    atol=1e-6,
                )
            ),
            "test_nll_matches": bool(
                np.isclose(
                    rows["har_rv_ols"]["test"]["gaussian_nll_normalized"],
                    HAR_REFERENCE_TEST["gaussian_nll_normalized"],
                    atol=1e-6,
                )
            ),
        },
        "residual_target_scale": residual_data.normalizer.target_scale,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("b", "c", "both"), default="both")
    args = parser.parse_args()

    market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
    prepared = prepare_data(market, base_config())
    print(
        f"splits: train={len(prepared.train)} validation={len(prepared.validation)} "
        f"test={len(prepared.test)}",
        flush=True,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }

    winner_overrides: dict[str, object] = {}
    if args.phase in ("b", "both"):
        grid_result = phase_b(market, prepared)
        grid_result["environment"] = environment
        winner_overrides = dict(
            grid_result["runs"][grid_result["winner_by_validation_nll"]]["overrides"]
        )
        path = RESULTS_DIR / "ablation_grid.json"
        path.write_text(json.dumps(grid_result, indent=1))
        print(f"wrote {path}", flush=True)
    if args.phase in ("c", "both"):
        comparison = phase_c(market, prepared, winner_overrides)
        comparison["environment"] = environment
        path = RESULTS_DIR / "har_seed_comparison.json"
        path.write_text(json.dumps(comparison, indent=1))
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
