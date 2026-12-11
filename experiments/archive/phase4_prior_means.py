#!/usr/bin/env python3
"""Phase 4: informative prior means ("concept units") on the volatility BNN.

Question
--------
The user wants to "hard-precode singular neurons to concepts so the NN is
pulled into a basin / prebiased into a direction we want." The Bayesian-native
mechanism is an informative prior: give selected first-layer weights
``N(mu0, sigma0^2)`` priors instead of ``N(0, 0.05^2)`` so the analytical KL
term holds them near the concept direction while the likelihood refines it.
Until now every prior was zero-mean, so any injected init direction was
dragged back to zero during training.

The concept tested (grounded, not decorative)
---------------------------------------------
On the vol task the input layer is ``61 windows x 9 channels -> 128`` and the
input is flattened row-major (``Tensor.flatten(1)`` on ``[batch, window,
features]``), so weight-column ``j`` maps to window row ``j // 9`` and channel
``j % 9``. Channels 0..5 are the base OHLCV features
(``bayesian_neural.data.FEATURE_NAMES``), so channel 1 = high log return,
channel 2 = low log return, channel 3 = close log return. The concept is a
within-window realized-volatility proxy: prior means are nonzero ONLY on
channels {1, 2, 3} across ALL 61 rows, at +/-1.0 in a fixed pseudo-random
sign pattern (seeded generator), with a tight prior std of 0.01 on exactly
those weights; every other weight keeps the zero-mean, 0.05 prior. This pins
one "window vol shape" direction v (183 masked coordinates, all 128 hidden
units share it) whose |projection onto the normalized window| drives every
hidden unit's NPN pre-activation.

Why a signed pattern at all (NPN evenness)
------------------------------------------
The NPN activation is EVEN: ``a(z) = r - q*exp(-tau z^2 / 2)`` depends on z
only through z^2, so flipping ALL weights feeding one hidden unit leaves the
network function unchanged and a global sign flip of mu0 is a no-op. What the
signs DO set is the relative pattern across input coordinates, i.e. WHICH
linear functional proj(x) = sum_j mu0_j x_j each unit computes; the evenness
means the units respond to |proj(x)|. The causal test is therefore against a
control arm with the SAME sparsity pattern, SAME tight 0.01 prior std, and
SAME +/-1 magnitudes but signs from a DIFFERENT seed (a different random
functional). If concept ~= control, the specific vol-shape direction did
nothing beyond pinning 183 weights somewhere.

Arms (Phase-2 fixed protocol; winner config kl_weight=0.1,
kl_warmup_epochs=0 from results/phase2/ablation_grid.json
"winner_by_validation_nll" = "warmup_0_klw_0.1"; epochs=100, patience=40,
min_epochs=10; 3 seeds 0/1/2). Because ``train_model`` seeds torch before
building the model, arms within a seed start from IDENTICAL initial weights;
the prior is the only difference.

  HAR-residual framing (9-feature inputs, BNN predicts target - HAR_OLS,
  HAR added back at evaluation, exactly the Phase-2
  "bnn_9_features_har_residual" recipe):
    a_residual_reference  no concept priors (Phase-2 winner recipe; should
                          reproduce results/phase2/har_seed_comparison.json)
    b_concept_residual    vol-shape concept prior (mu0 +/-1 on mask, std 0.01)
    c_control_residual    random-direction control prior (same mask/std)

  RAW vol framing (9-feature inputs, direct log-RV target; the model is weak
  here, test corr ~0.44 in Phase 2, so concepts have the most to add):
    a_raw_reference / b_concept_raw / c_control_raw (same construction)

Honest-null design: the control arm is what makes a null interpretable.
Saturation caveat (checked empirically below): with robust-normalized inputs
and 183 +/-1 weights, std(proj(x)) can far exceed 1, and |proj| >> 3 pushes
the even NPN into its flat saturation regime (a(z) -> r, variance -> 0), in
which case the pinned units degenerate into learned biases and a null result
is the EXPECTED outcome. The script records the empirical projection
distribution so the verdict is mechanistically interpretable.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase4_prior_means.py
"""

from __future__ import annotations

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
    fit_har_rv,
    fit_unconditional_gaussian,
    har_rv_features,
)
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import (  # noqa: E402
    ExampleSplit,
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
RESULTS_DIR = REPO_ROOT / "results" / "phase4"
EXCHANGE = "binance"
SYMBOL = "BTC_USDT"

SEEDS = (0, 1, 2)
BATCH_SIZE = 256
# Phase-2 fixed protocol (results/phase2/ablation_grid.json: epochs/patience/
# min_epochs/num_threads) and its validation-NLL winner (warmup_0_klw_0.1).
GRID_TRAINING = dict(epochs=100, patience=40, min_epochs=10, num_threads=8)
WINNER_OVERRIDES = dict(kl_weight=0.1, kl_warmup_epochs=0)

# Concept specification: window rows x base channels {high, low, close}.
WINDOW_SIZE = 61
NUM_FEATURES = 9  # 6 base OHLCV channels + 3 HAR columns
CONCEPT_CHANNELS = (1, 2, 3)  # FEATURE_NAMES: high, low, close log returns
CONCEPT_MAGNITUDE = 1.0
CONCEPT_STD = 0.01
BASE_PRIOR_STD = 0.05
CONCEPT_SIGN_SEED = 101
CONTROL_SIGN_SEED = 202
# NPN saturation diagnostic threshold: at |z| = 5, exp(-z^2/2) ~ 3.7e-6, so
# the even activation is within ~1e-5 of its asymptote r.
SATURATION_THRESHOLD = 5.0


# --------------------------------------------------------------------------- #
# Shared data helpers (self-contained copies of the Phase-2 recipe)
# --------------------------------------------------------------------------- #
def base_config(**overrides: object) -> RunConfig:
    values: dict[str, Any] = dict(
        target_mode="log_realized_volatility",
        input_features=NUM_FEATURES,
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


def append_har_columns(
    prepared: PreparedData, close: np.ndarray, horizon: int
) -> PreparedData:
    """Rebuild ``prepared`` with 3 constant HAR-RV columns added per bar."""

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
    normalizer = Normalizer.fit(train.inputs, train.targets)
    return PreparedData(
        train,
        augmented(prepared.validation),
        augmented(prepared.test),
        normalizer,
        prepared.expected_interval_ns,
    )


def residual_view(
    prepared: PreparedData,
    augmented: PreparedData,
    close: np.ndarray,
    horizon: int,
) -> tuple[dict[str, np.ndarray], PreparedData]:
    """HAR-residual dataset: targets replaced by raw target minus HAR OLS.

    The HAR fit uses the train anchors and normalized train targets exactly
    like ``training.py`` fits its own baseline; no validation/test leak.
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
    return predictions, residual_data


def evaluate_residual_model(
    model,
    config: RunConfig,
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
        model,
        inputs,
        torch.from_numpy(target.astype(np.float32)),
        BATCH_SIZE,
        torch.device("cpu"),
    )
    # Residual-normalized -> original-normalized unit conversion.
    scale = residual_data.normalizer.target_scale / prepared.normalizer.target_scale
    evaluated = evaluate_predictions(
        PredictionArrays(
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
# Concept construction
# --------------------------------------------------------------------------- #
def masked_indices() -> torch.Tensor:
    """Flattened first-layer weight columns for (all rows) x concept channels.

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


def concept_priors(
    sign_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Informative prior mean/std maps for layer 0 of the 9-feature model.

    Returns ``(prior_mean [128, 549], prior_std_map [128, 549], signs)``.
    Every hidden unit shares the same input-space direction: signs are +/-1
    on the mask at ``CONCEPT_MAGNITUDE`` scale, zero elsewhere; the prior std
    is ``CONCEPT_STD`` on the mask and ``BASE_PRIOR_STD`` elsewhere.
    """
    indices = masked_indices()
    generator = torch.Generator().manual_seed(sign_seed)
    signs = torch.where(torch.rand(len(indices), generator=generator) < 0.5, -1.0, 1.0)
    width = WINDOW_SIZE * NUM_FEATURES
    mean = torch.zeros(128, width)
    mean[:, indices] = CONCEPT_MAGNITUDE * signs
    std_map = torch.full((128, width), BASE_PRIOR_STD)
    std_map[:, indices] = CONCEPT_STD
    return mean, std_map, signs.tolist()


def projection_diagnostic(data: PreparedData, direction: torch.Tensor) -> dict:
    """Empirical |<normalized window, direction>| distribution on train data.

    The even NPN responds to |proj|; when |proj| >> 1 the units saturate
    (a(z) -> r with vanishing variance) and carry no signal to layer 2.
    """
    inputs, _ = _normalized_tensors(data.train, data)
    flat = inputs.reshape(-1, WINDOW_SIZE * NUM_FEATURES)
    projection = flat @ direction
    absolute = projection.abs()
    return {
        "mean": float(projection.mean()),
        "std": float(projection.std()),
        "abs_p50": float(absolute.quantile(0.5)),
        "abs_p95": float(absolute.quantile(0.95)),
        "abs_p99": float(absolute.quantile(0.99)),
        "fraction_abs_above_5": float((absolute > SATURATION_THRESHOLD).float().mean()),
        "saturation_threshold": SATURATION_THRESHOLD,
        "note": (
            "|proj| >> 1 saturates the even NPN (a(z) -> r, variance -> 0); "
            "saturated concept units act as learned biases, so a null result "
            "is expected regardless of the pinned direction"
        ),
    }


def adherence_diagnostic(model, prior_mean: torch.Tensor) -> dict:
    """Trained weight_mu distance from mu0 on vs. off the concept mask."""
    weight = model.bnn_layers[0].weight_mu.detach()
    mask = prior_mean != 0.0
    on_mask = (weight - prior_mean).abs()[mask]
    off_mask = weight.abs()[~mask]
    return {
        "mean_abs_mu_minus_mu0_on_mask": float(on_mask.mean()),
        "mean_abs_mu_off_mask": float(off_mask.mean()),
        "note": (
            "posterior means should stay within ~CONCEPT_STD of mu0 on the "
            "mask (the KL holds them there) and freely drift off it"
        ),
    }


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #
HORIZON = 549

ARMS: dict[str, dict[str, Any]] = {
    "a_residual_reference": dict(
        framing="har_residual",
        concept="none",
        description="HAR-residual BNN, zero-mean priors (Phase-2 winner recipe)",
    ),
    "b_concept_residual": dict(
        framing="har_residual",
        concept="vol_shape",
        description="HAR-residual BNN + vol-shape concept prior (mu0 +/-1 on mask, std 0.01)",
    ),
    "c_control_residual": dict(
        framing="har_residual",
        concept="random_control",
        description="HAR-residual BNN + random-direction control prior (same mask/std)",
    ),
    "a_raw_reference": dict(
        framing="raw_vol",
        concept="none",
        description="Raw vol-target BNN, zero-mean priors",
    ),
    "b_concept_raw": dict(
        framing="raw_vol",
        concept="vol_shape",
        description="Raw vol-target BNN + vol-shape concept prior",
    ),
    "c_control_raw": dict(
        framing="raw_vol",
        concept="random_control",
        description="Raw vol-target BNN + random-direction control prior",
    ),
}


def run_arm(
    name: str,
    spec: dict[str, Any],
    datasets: dict[str, PreparedData],
    close: np.ndarray,
    har_predictions: dict[str, np.ndarray],
    prepared: PreparedData,
    priors: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict:
    data = datasets[spec["framing"]]
    concept_mean, concept_std = (
        (None, None) if spec["concept"] == "none" else priors[spec["concept"]]
    )
    rows: dict[str, Any] = {"seeds": {}, "durations_seconds": {}}
    for seed in SEEDS:
        config = base_config(seed=seed, **WINNER_OVERRIDES)
        started = time.perf_counter()
        result = train_model(
            config,
            data,
            close=close,
            concept_priors=None if concept_mean is None else {0: concept_mean},
            concept_prior_stds=None if concept_std is None else {0: concept_std},
        )
        seconds = time.perf_counter() - started
        if spec["framing"] == "har_residual":
            # The network predicts the HAR residual; add the (train-fitted)
            # HAR prediction back and score against the original targets.
            for split_name in ("validation", "test"):
                metrics = evaluate_residual_model(
                    result.model,
                    config,
                    prepared,
                    data,
                    har_predictions,
                    split_name,
                )
                rows["seeds"].setdefault(str(seed), {})[split_name] = metrics
        else:
            rows["seeds"][str(seed)] = {
                "validation": metric_view(result.validation),
                "test": metric_view(result.test),
            }
        rows["seeds"][str(seed)]["best_epoch"] = result.best_epoch
        rows["seeds"][str(seed)]["final_kl"] = float(result.history[-1]["kl"])
        if concept_mean is not None:
            rows["seeds"][str(seed)]["concept_adherence"] = adherence_diagnostic(
                result.model, concept_mean
            )
        rows["durations_seconds"][str(seed)] = seconds
        test_row = rows["seeds"][str(seed)]["test"]
        print(
            f"  {name} seed {seed}: test_corr={test_row['correlation']:.4f} "
            f"test_nll={test_row['gaussian_nll_normalized']:.4f} "
            f"test_crps={test_row['gaussian_crps_raw_return']:.4f} ({seconds:.1f}s)",
            flush=True,
        )
    return rows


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
    return summary


def paired_benefit(
    rows_concept: dict,
    rows_reference: dict,
    split: str,
    key: str,
    higher_is_better: bool,
) -> dict:
    """Per-seed paired benefit of the concept arm (same seed = same init).

    Positive values mean the concept arm beat the reference arm on that seed.
    """
    seeds = sorted(rows_concept["seeds"])
    deltas = []
    for seed in seeds:
        left = rows_concept["seeds"][seed][split][key]
        right = rows_reference["seeds"][seed][split][key]
        deltas.append(left - right if higher_is_better else right - left)
    return {
        "per_seed": deltas,
        "mean": float(np.mean(deltas)),
        "std": float(np.std(deltas, ddof=1)),
        "concept_better_in_n_of_3": int(sum(value > 0 for value in deltas)),
    }


def verdict(summary: dict, rows: dict) -> dict:
    """Concept vs. no-prior reference and vs. random-direction control.

    Positive mean deltas favor the concept arm; the paired per-seed records
    exploit the identical initializations across arms within a seed.
    """
    metrics = (
        ("correlation", True),
        ("gaussian_nll_normalized", False),
        ("gaussian_crps_raw_return", False),
    )
    report: dict[str, Any] = {}
    for framing, suffix in (("har_residual", "residual"), ("raw_vol", "raw")):
        concept_summary = summary[f"b_concept_{suffix}"]
        concept_rows = rows[f"b_concept_{suffix}"]
        references = {
            "vs_no_prior": (
                summary[f"a_{suffix}_reference"],
                rows[f"a_{suffix}_reference"],
            ),
            "vs_control": (
                summary[f"c_control_{suffix}"],
                rows[f"c_control_{suffix}"],
            ),
        }
        arm_report: dict[str, Any] = {}
        for reference_name, (reference_summary, reference_rows) in references.items():
            for split in ("validation", "test"):
                for key, higher_is_better in metrics:
                    mean_delta = (
                        concept_summary[split][key]["mean"]
                        - reference_summary[split][key]["mean"]
                    )
                    if not higher_is_better:
                        mean_delta = -mean_delta
                    arm_report[f"{reference_name}_{split}_{key}"] = {
                        "mean_benefit_concept_minus_reference": float(mean_delta),
                        "paired_per_seed": paired_benefit(
                            concept_rows, reference_rows, split, key, higher_is_better
                        ),
                    }
        report[framing] = arm_report
    report["decision_rule"] = (
        "the concept is only credible if it beats the random-direction "
        "control (same sparsity, same tight prior, different signs) on "
        "validation NLL (the selection metric) AND test metrics; beating "
        "merely the no-prior reference is not evidence of a real concept"
    )
    return report


def main() -> int:
    market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
    config_template = base_config(window_size=WINDOW_SIZE, horizon=HORIZON)
    prepared = prepare_data(market, config_template)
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

    concept_mean, concept_std, concept_signs = concept_priors(CONCEPT_SIGN_SEED)
    control_mean, control_std, control_signs = concept_priors(CONTROL_SIGN_SEED)
    assert torch.equal(concept_std, control_std), "control must share the mask/std"
    priors = {
        "vol_shape": (concept_mean, concept_std),
        "random_control": (control_mean, control_std),
    }

    projection_diagnostics = {
        "vol_shape_residual": projection_diagnostic(residual_data, concept_mean[0]),
        "random_control_residual": projection_diagnostic(
            residual_data, control_mean[0]
        ),
        "vol_shape_raw": projection_diagnostic(augmented, concept_mean[0]),
        "random_control_raw": projection_diagnostic(augmented, control_mean[0]),
    }
    print(
        "projection std on normalized train windows: "
        f"concept={projection_diagnostics['vol_shape_residual']['std']:.2f} "
        f"control={projection_diagnostics['random_control_residual']['std']:.2f} "
        f"(fraction |proj|>5: "
        f"{projection_diagnostics['vol_shape_residual']['fraction_abs_above_5']:.3f})",
        flush=True,
    )

    rows: dict[str, Any] = {}
    for name, spec in ARMS.items():
        print(f"arm {name}: {spec['description']}", flush=True)
        rows[name] = run_arm(
            name, spec, datasets, market.close, har_predictions, prepared, priors
        )

    summary = {name: summarize(rows[name]) for name in ARMS}
    for name in ARMS:
        for split in ("validation", "test"):
            print(
                f"  SUMMARY {name} {split}: corr="
                f"{summary[name][split]['correlation']['mean']:.4f}"
                f"+/-{summary[name][split]['correlation']['std']:.4f} "
                f"nll={summary[name][split]['gaussian_nll_normalized']['mean']:.4f}"
                f"+/-{summary[name][split]['gaussian_nll_normalized']['std']:.4f} "
                f"crps={summary[name][split]['gaussian_crps_raw_return']['mean']:.4f}",
                flush=True,
            )

    indices = masked_indices()
    payload = {
        "experiment": "phase4_prior_means",
        "question": (
            "Do informative weight-prior means (concept units) beat both the "
            "zero-mean reference and a random-direction control on the vol task?"
        ),
        "npn_evenness_note": (
            "the NPN activation is even (r - q*exp(-tau z^2/2)), so a global "
            "sign flip of the prior mean is a no-op and units respond to "
            "|projection|; the sign PATTERN (relative signs across input "
            "coordinates) selects which linear functional the pinned units "
            "compute, and that is exactly what the control arm randomizes"
        ),
        "protocol": {
            "config": {
                **config_template.to_dict(),
                **WINNER_OVERRIDES,
                "seed": "per arm: 0/1/2",
            },
            "winner_source": (
                "results/phase2/ablation_grid.json winner_by_validation_nll "
                "= warmup_0_klw_0.1 (kl_weight=0.1, kl_warmup_epochs=0); "
                "Phase-2 fixed training protocol (epochs=100, patience=40, "
                "min_epochs=10)"
            ),
            "seeds": list(SEEDS),
            "paired_initialization": (
                "train_model seeds torch before building the model, so arms "
                "within a seed start from identical initial weights; the "
                "prior is the only difference"
            ),
            "selection_metric": "validation gaussian_nll_normalized",
        },
        "concept_mask": {
            "layer": 0,
            "shape": [128, WINDOW_SIZE * NUM_FEATURES],
            "indexing": (
                "row-major flatten of [window=61, features=9]: column j is "
                "window row j//9, channel j%9"
            ),
            "channels": {
                "1": "high_log_return",
                "2": "low_log_return",
                "3": "close_log_return",
            },
            "window_rows": "all 61",
            "masked_weight_count_per_hidden_unit": len(indices),
            "hidden_units_pinned": 128,
            "prior_mean": f"+/-{CONCEPT_MAGNITUDE} seeded signs on the mask, 0 elsewhere",
            "prior_std": f"{CONCEPT_STD} on the mask, {BASE_PRIOR_STD} elsewhere",
            "concept_sign_seed": CONCEPT_SIGN_SEED,
            "control_sign_seed": CONTROL_SIGN_SEED,
            "concept_signs": concept_signs,
            "control_signs": control_signs,
            "bias_priors": "always zero-mean with the scalar prior_std (unchanged)",
        },
        "projection_diagnostics": projection_diagnostics,
        "arms": {
            name: {
                "description": spec["description"],
                "target_framing": spec["framing"],
                "concept": spec["concept"],
                **rows[name],
            }
            for name in ARMS
        },
        "summary_mean_std": summary,
        "verdict": verdict(summary, rows),
        "har_train_residual_variance_normalized": float(
            fit_har_rv(
                market.close,
                horizon=HORIZON,
                anchors=prepared.train.end_bar,
                targets=np.asarray(
                    prepared.normalizer.normalize_targets(prepared.train.targets)
                ),
            ).residual_variance
        ),
        "unconditional_baseline": fit_unconditional_gaussian(
            np.asarray(prepared.normalizer.normalize_targets(prepared.train.targets))
        ).to_dict(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "prior_means_comparison.json"
    path.write_text(json.dumps(payload, indent=1))
    print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
