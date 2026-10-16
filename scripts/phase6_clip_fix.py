#!/usr/bin/env python3
"""Phase 6: diagnose and lift the gradient-clipping pathology.

Question
--------
Phase 2 found ``gradient_clip=1.0`` binding in 62% of batches (pre-clip norms
50-145 at epoch 1); phase 3 measured 92% binding inside a 25-epoch growth run
and observed >50% of layer-2 units spiking at epoch 1 and then being silenced
(15 silenced + 23 thrashers out of 64).  Because the clip rescales the whole
gradient whenever the norm falls below 1.0, it is a plausible major cause of
the BNN's bad learning.  This phase (a) quantifies WHERE the norm lives before
changing anything, (b) grids clip fixes, (c) measures how much the clip was
costing on both the raw vol target and the HAR-residual recipe, and (d) re-runs
the phase-3 unit-growth analysis under the winning setting.

Diagnosis design
----------------
One instrumented reference run (vol target, phase-2 winner config: kl_weight
0.1, warmup 0, epochs 100, patience 40, min_epochs 10, seed 0, num_threads 1)
records, for every batch: the exact total pre-clip norm (the value
``clip_grad_norm_`` itself compares against, obtained by calling it with
``max_norm=inf`` -- the clamp coefficient is exactly 1.0, a bitwise no-op),
the per-parameter-group norms for all 12 fine groups (3 layers x {weight_mu,
weight_rho, bias_mu, bias_rho}), and -- via two extra retained-graph backwards
-- the norm contributed by the NLL term alone versus the KL term alone
(loss = batch NLL mean + beta * KL / N, N = 5007).  The joint grads are then
restored with one more plain ``loss.backward()``, bitwise identical to the
single backward ``train_model`` performs, so the instrumented trajectory IS
the canonical trajectory; this is verified bitwise at epoch 1 against
``train_model`` (phase-3 protocol).

Hypotheses under test
---------------------
H1 the norm is concentrated in one parameter group (e.g. the rho / softplus
   variance parameters), making a GLOBAL clip distort the other groups'
   updates disproportionately;
H2 the loss scale itself (KL / N with N = 5007 vs the NLL batch mean) creates
   the large norms;
H3 epoch-1 norms are an initialization transient and the clip mainly hurts by
   binding chronically at 5-30x afterwards.

Fix grid (validation-NLL selection, test reported for winners only)
-------------------------------------------------------------------
(a) global ``gradient_clip`` in {1, 10, 50, 150, 1e9 (= off)} at winner
    config, driven through the canonical ``train_model``;
(b) per-group clipping (per layer, and targeted at/away from the group the
    diagnosis identifies as dominant) via a faithful in-script replica of the
    ``train_model`` loop (the library path only supports global clipping);
    the replica is verified to reproduce ``train_model`` bitwise when given
    the identical global-clip configuration;
(c) learning_rate in {1e-3, 3e-3, 1e-2} at each framing's best clip setting;
(d) capacity: ``hidden_sizes`` in {(128, 32), (64, 32)} at the best clip/lr
    (RunConfig gained an optional ``hidden_sizes`` field whose default
    (128, 64) is bit-identical to the historical hardcoded shape; guarded by
    tests/test_config_hidden_sizes.py).

Everything runs on BOTH framings: raw vol target (6 features) and the
phase-2 HAR-residual recipe (9 features, residual targets, HAR add-back at
evaluation, helpers imported read-only from ``scripts/phase2_har_seed.py``).
The wide grid is single-seed (0); winners and the clip=1 reference are
re-run with 3 seeds.  Finally the phase-3 growth analysis (25 epochs,
checkpoints {0,1,2,3,5,8,13,21}, per-unit spread trajectories, phase-3
classification imported read-only) is re-run under each framing's winning
setting and compared against results/phase3/growth.json.

Run: KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/phase6_clip_fix.py
     [--stages diagnosis grid final growth] [--out results/phase6]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bayesian_neural.baseline import fit_unconditional_gaussian  # noqa: E402
from bayesian_neural.config import RunConfig  # noqa: E402
from bayesian_neural.data import (  # noqa: E402
    MarketSeries,
    PreparedData,
    prepare_data,
    read_parquet,
)
from bayesian_neural.evaluation import (  # noqa: E402
    EvaluationResult,
    evaluate_predictions,
    predictive_nll,
)
from bayesian_neural.probability import gaussian_nll  # noqa: E402
from bayesian_neural.training import (  # noqa: E402
    _normalized_tensors,
    _ranges,
    build_model,
    kl_weight_for_epoch,
    predict_split,
    train_model,
)
import scripts.phase2_har_seed as phase2  # noqa: E402  (read-only import)
import scripts.phase3_unit_census as phase3  # noqa: E402  (read-only import)

DATA_PATH = REPO_ROOT / "data" / "processed" / "btc_training.parquet"
DEFAULT_OUT = REPO_ROOT / "results" / "phase6"
EXCHANGE = "binance"
SYMBOL = "BTC_USDT"

# Phase-2 ablation winner + shared protocol (phase-3 convention: num_threads=1
# for bitwise determinism; verified to reproduce the published numbers exactly).
WINNER = dict(kl_weight=0.1, kl_warmup_epochs=0)
PROTOCOL = dict(epochs=100, patience=40, min_epochs=10)
BATCH_SIZE = 256
NUM_THREADS = 1
SEED = 0

# Published seed-0 winner test metrics (results/phase2/ablation_grid.json).
PUBLISHED_RAW_TEST = {
    "correlation": 0.4220362607495732,
    "gaussian_nll_normalized": 1.1908854364190165,
}
PHASE3_GROWTH_PATH = REPO_ROOT / "results" / "phase3" / "growth.json"
PHASE3_CENSUS_PATH = REPO_ROOT / "results" / "phase3" / "census.json"

CLIP_GRID = (1.0, 10.0, 50.0, 150.0, 1e9)
LR_GRID = (1e-3, 3e-3, 1e-2)
HIDDEN_GRID = ((128, 32), (64, 32))
GROWTH_EPOCHS = 25
GROWTH_CHECKPOINTS = (0, 1, 2, 3, 5, 8, 13, 21)

LAYER_TAGS = ("L0", "L1", "L2")
METRIC_KEYS = ("correlation", "gaussian_nll_normalized", "gaussian_crps_raw_return")


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def sanitize(value: Any) -> Any:
    """Convert numpy scalars/arrays and tuples to plain JSON types."""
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


def base_config(**overrides: object) -> RunConfig:
    values: dict[str, Any] = dict(
        target_mode="log_realized_volatility",
        **WINNER,
        **PROTOCOL,
        num_threads=NUM_THREADS,
        seed=SEED,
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


def triplet(metrics: dict[str, float]) -> dict[str, float]:
    return {key: float(metrics[key]) for key in METRIC_KEYS}


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
    }


def clip_label(clip: float) -> str:
    return "off" if clip >= 1e9 else f"{clip:g}"


# --------------------------------------------------------------------------- #
# Determinism scaffolding (mirrors train_model exactly)
# --------------------------------------------------------------------------- #
def _setup_determinism(config: RunConfig) -> tuple[bool, int]:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    if previous_threads != config.num_threads:
        torch.set_num_threads(config.num_threads)
    return previous_determinism, previous_threads


def _teardown_determinism(previous_determinism: bool, previous_threads: int) -> None:
    if torch.get_num_threads() != previous_threads:
        torch.set_num_threads(previous_threads)
    torch.use_deterministic_algorithms(previous_determinism)


# --------------------------------------------------------------------------- #
# Parameter groups and clipping
# --------------------------------------------------------------------------- #
def parameter_group_registry(model) -> dict[str, list[torch.nn.Parameter]]:
    """Fine (12) plus coarse (3) parameter groups partitioning all parameters.

    Coarse groups (``L0``, ``L1``, ``L2``) come first and hold all four
    tensors of one Bayesian linear layer; fine groups hold exactly one tensor
    each.  Clip specs must use either coarse keys or fine keys, never both.
    """
    registry: dict[str, list[torch.nn.Parameter]] = {}
    for tag, module in zip(LAYER_TAGS, model.bnn_layers):
        registry[tag] = [
            module.weight_mu, module.weight_rho, module.bias_mu, module.bias_rho
        ]
    for tag, module in zip(LAYER_TAGS, model.bnn_layers):
        registry[f"{tag}.weight_mu"] = [module.weight_mu]
        registry[f"{tag}.weight_rho"] = [module.weight_rho]
        registry[f"{tag}.bias_mu"] = [module.bias_mu]
        registry[f"{tag}.bias_rho"] = [module.bias_rho]
    return registry


def group_grad_norm(params: list[torch.nn.Parameter]) -> float:
    total = 0.0
    for parameter in params:
        if parameter.grad is not None:
            total += float(parameter.grad.square().sum())
    return math.sqrt(total)


def _assert_unclipped_grads_finite(model, covered: set[int]) -> None:
    for name, parameter in model.named_parameters():
        if id(parameter) in covered:
            continue
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"non-finite gradient in unclipped group: {name}")


def apply_clipping(
    model,
    config: RunConfig,
    clip_spec: dict[str, float] | None,
    registry: dict[str, list[torch.nn.Parameter]],
) -> dict[str, float]:
    """Clip exactly like ``training._clip_gradients`` unless a spec is given.

    Returns the pre-clip norms of the applied group(s): the same values
    ``clip_grad_norm_`` compares against its threshold.
    """
    if clip_spec is None:
        if config.gradient_clip > 0.0:
            return {
                "__global__": float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.gradient_clip, error_if_nonfinite=True
                    )
                )
            }
        invalid = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        if invalid:
            raise FloatingPointError("non-finite gradients in: " + ", ".join(invalid))
        return {}
    covered: set[int] = set()
    pre_norms: dict[str, float] = {}
    for name, value in clip_spec.items():
        params = registry[name]
        covered.update(id(parameter) for parameter in params)
        pre_norms[name] = group_grad_norm(params)
        if value > 0.0:
            torch.nn.utils.clip_grad_norm_(params, value, error_if_nonfinite=True)
    _assert_unclipped_grads_finite(model, covered)
    return pre_norms


# --------------------------------------------------------------------------- #
# Faithful training replica (needed for per-group clipping)
# --------------------------------------------------------------------------- #
@dataclass
class CustomResult:
    model: Any
    config: RunConfig
    validation: EvaluationResult
    test: EvaluationResult
    best_epoch: int
    history: list[dict[str, float | str]]


def train_custom(
    config: RunConfig,
    data: PreparedData,
    *,
    clip_spec: dict[str, float] | None = None,
) -> CustomResult:
    """Replicate ``train_model`` (seeding, batching, objective, per-epoch
    validation, early stopping, best-state selection, frozen-split evaluation)
    with a per-group clip spec.  With ``clip_spec=None`` the loop is the
    canonical global clip; verified bitwise by ``verify_replica``.
    """
    device = torch.device(config.device)
    previous_determinism, previous_threads = _setup_determinism(config)
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        validation_inputs, validation_target = _normalized_tensors(data.validation, data)
        test_inputs, test_target = _normalized_tensors(data.test, data)
        model = build_model(config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        registry = parameter_group_registry(model)
        baseline = fit_unconditional_gaussian(train_target.numpy())
        history: list[dict[str, float | str]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        total = len(train_target)
        for epoch in range(1, config.epochs + 1):
            model.train()
            beta = kl_weight_for_epoch(config, epoch)
            total_nll = 0.0
            total_kl = 0.0
            for start, end in _ranges(total, config.batch_size):
                optimizer.zero_grad(set_to_none=True)
                output = model(train_inputs[start:end].to(device))
                batch_target = train_target[start:end].to(device)
                batch_nll = gaussian_nll(output.mean, output.total_variance, batch_target)
                likelihood_weight = (end - start) / total
                kl = model.kl_divergence()
                loss = batch_nll + beta * kl / total
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite objective at epoch {epoch}")
                loss.backward()
                apply_clipping(model, config, clip_spec, registry)
                optimizer.step()
                total_nll += likelihood_weight * float(batch_nll.detach())
                total_kl += likelihood_weight * float(kl.detach())
            validation_predictions = predict_split(
                model, validation_inputs, validation_target, config.batch_size, device
            )
            validation_nll = predictive_nll(validation_predictions)
            history.append(
                {
                    "epoch": float(epoch),
                    "train_nll": total_nll,
                    "kl": total_kl,
                    "kl_weight": beta,
                    "validation_nll": validation_nll,
                }
            )
            if validation_nll < best_metric:
                best_metric = validation_nll
                best_epoch = epoch
                stale = 0
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
            else:
                stale += 1
            if epoch >= config.min_epochs and stale >= config.patience:
                break
        if best_state is None:
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
        model.load_state_dict(best_state, strict=True)
        validation_result = evaluate_predictions(
            predict_split(
                model, validation_inputs, validation_target, config.batch_size, device
            ),
            data.normalizer,
            config,
            baseline=baseline,
            include_threshold_sweep=True,
        )
        test_result = evaluate_predictions(
            predict_split(model, test_inputs, test_target, config.batch_size, device),
            data.normalizer,
            config,
            baseline=baseline,
            include_threshold_sweep=False,
        )
        model.cpu()
        return CustomResult(
            model=model,
            config=config,
            validation=validation_result,
            test=test_result,
            best_epoch=best_epoch,
            history=history,
        )
    finally:
        _teardown_determinism(previous_determinism, previous_threads)


def verify_replica(config: RunConfig, data: PreparedData, close: np.ndarray) -> dict[str, Any]:
    """The replica with the canonical global clip must equal train_model bitwise."""
    reference = train_model(config, data, close=close)
    replica = train_custom(config, data, clip_spec=None)
    states_equal = all(
        torch.equal(reference.model.state_dict()[name], value)
        for name, value in replica.model.state_dict().items()
    )
    metrics_equal = triplet(reference.test.metrics) == triplet(replica.test.metrics)
    return {
        "config_gradient_clip": config.gradient_clip,
        "state_dict_bitwise_equal": bool(states_equal),
        "test_metrics_equal": bool(metrics_equal),
        "best_epoch_reference": int(reference.best_epoch),
        "best_epoch_replica": int(replica.best_epoch),
    }


# --------------------------------------------------------------------------- #
# Stage 1: diagnosis
# --------------------------------------------------------------------------- #
def _total_norm(model) -> float:
    """The exact norm clip_grad_norm_ compares against; max_norm=inf multiplies
    every gradient by exactly 1.0 (clamped coefficient), a bitwise no-op."""
    return float(
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf"), error_if_nonfinite=True
        )
    )


def _instrumented_step(
    model,
    optimizer,
    batch_nll: torch.Tensor,
    kl: torch.Tensor,
    kl_term: torch.Tensor,
    config: RunConfig,
    registry: dict[str, list[torch.nn.Parameter]],
    fine_tags: list[str],
    *,
    linearity_probe: bool,
) -> dict[str, Any]:
    """One canonical backward + decomposition + restore + clip + step."""
    optimizer.zero_grad(set_to_none=True)
    loss = batch_nll + kl_term
    loss.backward(retain_graph=True)
    total_norm = _total_norm(model)
    fine_norms = {name: group_grad_norm(registry[name]) for name in fine_tags}
    optimizer.zero_grad(set_to_none=True)
    kl_term.backward(retain_graph=True)
    kl_norm = _total_norm(model)
    optimizer.zero_grad(set_to_none=True)
    batch_nll.backward(retain_graph=True)
    nll_norm = _total_norm(model)
    rebuilt_gap = 0.0
    if linearity_probe:
        optimizer.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        rebuilt_gap = abs(total_norm - _total_norm(model))
    # Restore the exact joint gradient (bitwise = the single backward train_model does).
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if config.gradient_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.gradient_clip, error_if_nonfinite=True
        )
    optimizer.step()
    return {
        "total_norm": total_norm,
        "nll_grad_norm": nll_norm,
        "kl_grad_norm": kl_norm,
        "batch_nll": float(batch_nll.detach()),
        "kl": float(kl.detach()),
        "kl_term": float(kl_term.detach()),
        "group_norms": fine_norms,
        "linearity_gap": rebuilt_gap,
    }


def diagnose_run(config: RunConfig, data: PreparedData, close: np.ndarray) -> dict[str, Any]:
    device = torch.device(config.device)
    previous_determinism, previous_threads = _setup_determinism(config)
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        validation_inputs, validation_target = _normalized_tensors(data.validation, data)
        test_inputs, test_target = _normalized_tensors(data.test, data)
        model = build_model(config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        registry = parameter_group_registry(model)
        fine_tags = [name for name in registry if "." in name]
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        total = len(train_target)
        per_epoch: list[dict[str, Any]] = []
        epoch1_batches: list[dict[str, Any]] = []
        all_norms: list[float] = []
        all_binding: list[float] = []
        group_sq_accum: dict[str, float] = {name: 0.0 for name in fine_tags}
        group_norm_accum: dict[str, list[float]] = {name: [] for name in fine_tags}
        nll_norms: list[float] = []
        kl_norms: list[float] = []
        linearity_error = 0.0
        for epoch in range(1, config.epochs + 1):
            model.train()
            beta = kl_weight_for_epoch(config, epoch)
            epoch_norms: list[float] = []
            epoch_binding: list[float] = []
            epoch_nll: list[float] = []
            epoch_kl: list[float] = []
            epoch_group_means: dict[str, list[float]] = {name: [] for name in fine_tags}
            for batch_index, (start, end) in enumerate(_ranges(total, config.batch_size)):
                optimizer.zero_grad(set_to_none=True)
                output = model(train_inputs[start:end].to(device))
                batch_target = train_target[start:end].to(device)
                batch_nll = gaussian_nll(output.mean, output.total_variance, batch_target)
                kl = model.kl_divergence()
                kl_term = beta * kl / total
                if not torch.isfinite(batch_nll + kl_term):
                    raise FloatingPointError(f"non-finite objective at epoch {epoch}")
                record = _instrumented_step(
                    model,
                    optimizer,
                    batch_nll,
                    kl,
                    kl_term,
                    config,
                    registry,
                    fine_tags,
                    linearity_probe=(epoch == 1 and batch_index < 2),
                )
                linearity_error = max(linearity_error, record.pop("linearity_gap"))
                bound = record["total_norm"] > config.gradient_clip
                epoch_norms.append(record["total_norm"])
                epoch_binding.append(float(bound))
                epoch_nll.append(record["nll_grad_norm"])
                epoch_kl.append(record["kl_grad_norm"])
                all_norms.append(record["total_norm"])
                all_binding.append(float(bound))
                nll_norms.append(record["nll_grad_norm"])
                kl_norms.append(record["kl_grad_norm"])
                for name in fine_tags:
                    value = record["group_norms"][name]
                    group_sq_accum[name] += value**2
                    group_norm_accum[name].append(value)
                    epoch_group_means[name].append(value)
                if epoch == 1:
                    epoch1_batches.append({"batch": batch_index, "examples": int(end - start),
                                           "binding": bool(bound), **record})
            validation_predictions = predict_split(
                model, validation_inputs, validation_target, config.batch_size, device
            )
            validation_nll = predictive_nll(validation_predictions)
            if validation_nll < best_metric:
                best_metric = validation_nll
                best_epoch = epoch
                stale = 0
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
            else:
                stale += 1
            per_epoch.append(
                {
                    "epoch": epoch,
                    "best_val_nll_so_far": best_metric,
                    "binding_fraction": float(np.mean(epoch_binding)),
                    "total_norm": percentile_summary(np.array(epoch_norms)),
                    "nll_grad_norm_mean": float(np.mean(epoch_nll)),
                    "kl_grad_norm_mean": float(np.mean(epoch_kl)),
                    "group_norms_mean": {
                        name: float(np.mean(values))
                        for name, values in epoch_group_means.items()
                    },
                }
            )
            if epoch >= config.min_epochs and stale >= config.patience:
                break
        if best_state is None:
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
        model.load_state_dict(best_state, strict=True)
        baseline = fit_unconditional_gaussian(train_target.numpy())
        validation_result = evaluate_predictions(
            predict_split(
                model, validation_inputs, validation_target, config.batch_size, device
            ),
            data.normalizer,
            config,
            baseline=baseline,
            include_threshold_sweep=True,
        )
        test_result = evaluate_predictions(
            predict_split(model, test_inputs, test_target, config.batch_size, device),
            data.normalizer,
            config,
            baseline=baseline,
            include_threshold_sweep=False,
        )
        model.cpu()

        # Bitwise faithfulness of epoch 1 against the canonical train_model.
        one_epoch = RunConfig(**{**config.to_dict(), "epochs": 1, "patience": 1, "min_epochs": 1})
        reference = train_model(one_epoch, data, close=close)
        epoch1_matches = all(
            torch.equal(reference.model.state_dict()[name], value)
            for name, value in _instrumented_epoch1_state(config, data).items()
        )

        norms = np.array(all_norms)
        group_sq_total = sum(group_sq_accum.values())
        group_share = {
            name: (group_sq_accum[name] / group_sq_total if group_sq_total > 0 else 0.0)
            for name in fine_tags
        }
        coarse_share = {
            tag: (
                sum(group_sq_accum[f"{tag}.{part}"] for part in
                    ("weight_mu", "weight_rho", "bias_mu", "bias_rho"))
                / group_sq_total
                if group_sq_total > 0 else 0.0
            )
            for tag in LAYER_TAGS
        }
        rho_share = sum(value for name, value in group_share.items() if ".rho" in name)
        dominant = max(group_share, key=lambda name: group_share[name])
        nll_mean = float(np.mean(nll_norms))
        kl_mean = float(np.mean(kl_norms))
        payload: dict[str, Any] = {
            "experiment": "phase6_diagnosis",
            "config": config.to_dict(),
            "hypotheses": {
                "H1_norm_concentrated_in_one_group": {
                    "group_share_of_expected_squared_norm": group_share,
                    "coarse_layer_share": coarse_share,
                    "rho_params_share": rho_share,
                    "dominant_group": dominant,
                    "dominant_share": group_share[dominant],
                    "note": (
                        "shares are E[||g_group||^2] / E[||g_total||^2] over all "
                        "training batches; groups partition all parameters"
                    ),
                },
                "H2_kl_term_drives_norm": {
                    "mean_nll_grad_norm": nll_mean,
                    "mean_kl_term_grad_norm": kl_mean,
                    "kl_share_of_grad_norm": kl_mean / (nll_mean + kl_mean),
                    "loss_scales_epoch1": {
                        "mean_batch_nll": float(
                            np.mean([row["batch_nll"] for row in epoch1_batches])
                        ),
                        "mean_kl_term": float(
                            np.mean([row["kl_term"] for row in epoch1_batches])
                        ),
                        "note": "loss = batch NLL mean + beta * KL / N with N = 5007",
                    },
                },
                "H3_epoch1_transient": (
                    "see per_epoch binding_fraction / total_norm; epoch 1 is the "
                    "xavier-init transient, later epochs show the chronic regime"
                ),
            },
            "faithfulness": {
                "epoch1_matches_train_model_bitwise": bool(epoch1_matches),
                "decomposition_max_total_norm_gap": linearity_error,
            },
            "reference_run_metrics": {
                "best_epoch": best_epoch,
                "validation": metric_view(validation_result),
                "test": metric_view(test_result),
            },
            "published_reference_test": PUBLISHED_RAW_TEST,
            "summary": {
                "batches_total": int(len(all_norms)),
                "overall_binding_fraction": float(np.mean(all_binding)),
                "total_norm": percentile_summary(norms),
                "epoch1_total_norm": percentile_summary(
                    np.array([row["total_norm"] for row in epoch1_batches])
                ),
                "group_norms_mean": {
                    name: float(np.mean(values))
                    for name, values in group_norm_accum.items()
                },
                "dominant_group": dominant,
                "dominant_share": group_share[dominant],
            },
            "per_epoch": per_epoch,
            "epoch1_batches": epoch1_batches,
        }
        return payload
    finally:
        _teardown_determinism(previous_determinism, previous_threads)


def _instrumented_epoch1_state(config: RunConfig, data: PreparedData) -> dict[str, torch.Tensor]:
    """Exactly one instrumented epoch (same code path as diagnose_run); the
    returned state must be bitwise equal to train_model's 1-epoch result."""
    device = torch.device(config.device)
    previous_determinism, previous_threads = _setup_determinism(config)
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        model = build_model(config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        registry = parameter_group_registry(model)
        fine_tags = [name for name in registry if "." in name]
        total = len(train_target)
        beta = kl_weight_for_epoch(config, 1)
        for start, end in _ranges(total, config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            output = model(train_inputs[start:end].to(device))
            batch_target = train_target[start:end].to(device)
            batch_nll = gaussian_nll(output.mean, output.total_variance, batch_target)
            kl = model.kl_divergence()
            _instrumented_step(
                model, optimizer, batch_nll, kl, beta * kl / total, config,
                registry, fine_tags, linearity_probe=False,
            )
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }
    finally:
        _teardown_determinism(previous_determinism, previous_threads)


# --------------------------------------------------------------------------- #
# Stage 2: fix grid
# --------------------------------------------------------------------------- #
def evaluate_framing(
    framing: str,
    result: Any,
    prepared: PreparedData,
    residual_data: PreparedData,
    har_predictions: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Selection metric = the validation NLL train_model itself optimized
    (residual-target NLL for the residual framing); residual metrics are also
    mapped back to the original normalized targets (phase-2 evaluation)."""
    row: dict[str, Any] = {
        "framing": framing,
        "selection_validation_nll": float(result.validation.metrics["gaussian_nll_normalized"]),
        "best_epoch": int(result.best_epoch),
        "validation": triplet(result.validation.metrics),
        "test": triplet(result.test.metrics),
    }
    if framing == "residual":
        for split in ("validation", "test"):
            mapped = phase2.evaluate_residual_model(
                result, prepared, residual_data, har_predictions, split
            )
            row[f"{split}_mapped_to_original_targets"] = triplet(mapped)
    return row


def build_clip_specs(dominant_group: str) -> dict[str, dict[str, float]]:
    coarse_dominant = dominant_group.split(".")[0]
    specs: dict[str, dict[str, float]] = {
        "per_layer_10": {tag: 10.0 for tag in LAYER_TAGS},
        "per_layer_50": {tag: 50.0 for tag in LAYER_TAGS},
        f"only_{coarse_dominant}_at_10": {coarse_dominant: 10.0},
        f"all_but_{coarse_dominant}_at_10": {
            tag: 10.0 for tag in LAYER_TAGS if tag != coarse_dominant
        },
    }
    if ".rho" in dominant_group:
        specs["rho_groups_at_10"] = {
            **{f"{tag}.weight_rho": 10.0 for tag in LAYER_TAGS},
            **{f"{tag}.bias_rho": 10.0 for tag in LAYER_TAGS},
        }
    else:
        specs["mu_groups_at_10"] = {
            **{f"{tag}.weight_mu": 10.0 for tag in LAYER_TAGS},
            **{f"{tag}.bias_mu": 10.0 for tag in LAYER_TAGS},
        }
    return specs


def run_grid(
    market: MarketSeries,
    prepared: PreparedData,
    residual_data: PreparedData,
    har_predictions: dict[str, np.ndarray],
    diagnosis: dict[str, Any],
) -> dict[str, Any]:
    runs: dict[str, dict[str, Any]] = {}
    dominant_group = str(diagnosis["summary"]["dominant_group"])
    clip_specs = build_clip_specs(dominant_group)
    replica_check = verify_replica(base_config(), prepared, market.close)

    def run_one(name: str, framing: str, config: RunConfig, use_replica: bool,
                spec: dict[str, float] | None) -> None:
        data = prepared if framing == "raw" else residual_data
        started = time.perf_counter()
        if use_replica:
            result = train_custom(config, data, clip_spec=spec)
        else:
            result = train_model(config, data, close=market.close)
        row = evaluate_framing(framing, result, prepared, residual_data, har_predictions)
        row["duration_seconds"] = time.perf_counter() - started
        row["settings"] = {
            key: config.to_dict()[key]
            for key in ("gradient_clip", "learning_rate", "hidden_sizes", "kl_weight",
                        "kl_warmup_epochs", "input_features", "seed")
        }
        if spec is not None:
            row["clip_spec"] = spec
        runs[name] = row
        test_row = row.get("test_mapped_to_original_targets", row["test"])
        print(
            f"  {name}: best_epoch={row['best_epoch']} "
            f"val_nll={row['selection_validation_nll']:.4f} "
            f"test_corr={test_row['correlation']:.4f} "
            f"test_nll={test_row['gaussian_nll_normalized']:.4f} "
            f"({row['duration_seconds']:.1f}s)",
            flush=True,
        )

    def clip_name(framing: str, clip: float) -> str:
        return f"{framing}::clip_{clip_label(clip)}"

    def best_among(names: list[str]) -> str:
        return min(names, key=lambda name: runs[name]["selection_validation_nll"])

    # (a) global clip sweep, both framings, through canonical train_model.
    for framing in ("raw", "residual"):
        for clip in CLIP_GRID:
            run_one(
                clip_name(framing, clip), framing,
                base_config(input_features=0 if framing == "raw" else 9, gradient_clip=clip),
                False, None,
            )
    best_clip_name = {
        framing: best_among([clip_name(framing, clip) for clip in CLIP_GRID])
        for framing in ("raw", "residual")
    }
    best_clip = {
        framing: runs[name]["settings"]["gradient_clip"]
        for framing, name in best_clip_name.items()
    }
    print(
        f"  best global clip by validation NLL: "
        f"raw={clip_label(best_clip['raw'])}, residual={clip_label(best_clip['residual'])}",
        flush=True,
    )

    # (b) per-group clipping, both framings, through the verified replica.
    for spec_name, spec in clip_specs.items():
        run_one(f"raw::{spec_name}", "raw", base_config(), True, dict(spec))
    for spec_name, spec in clip_specs.items():
        run_one(f"residual::{spec_name}", "residual", base_config(input_features=9),
                True, dict(spec))

    # (c) learning-rate interaction at each framing's best clip setting.
    lr_name: dict[str, list[str]] = {"raw": [], "residual": []}
    for framing in ("raw", "residual"):
        for lr in LR_GRID:
            if lr == 3e-3:
                continue  # already covered by the clip sweep
            name = f"{framing}::clip_{clip_label(best_clip[framing])}_lr_{lr:g}"
            lr_name[framing].append(name)
            run_one(
                name, framing,
                base_config(
                    input_features=0 if framing == "raw" else 9,
                    gradient_clip=best_clip[framing],
                    learning_rate=lr,
                ),
                False, None,
            )

    # (d) capacity at each framing's best (clip, lr) so far.
    for framing in ("raw", "residual"):
        best_so_far = best_among(
            [clip_name(framing, clip) for clip in CLIP_GRID] + lr_name[framing]
        )
        best_lr = runs[best_so_far]["settings"]["learning_rate"]
        for hidden in HIDDEN_GRID:
            run_one(
                f"{framing}::hidden_{hidden[0]}x{hidden[1]}", framing,
                base_config(
                    input_features=0 if framing == "raw" else 9,
                    gradient_clip=best_clip[framing],
                    learning_rate=best_lr,
                    hidden_sizes=hidden,
                ),
                False, None,
            )

    winners = {
        framing: best_among([name for name in runs if name.startswith(f"{framing}::")])
        for framing in ("raw", "residual")
    }
    return {
        "experiment": "phase6_clip_grid",
        "selection": (
            "per framing, winner = minimum validation gaussian_nll_normalized on the "
            "target train_model optimizes (residual-target NLL for the residual "
            "framing); test metrics reported for context, mapped to original "
            "normalized targets for the residual framing"
        ),
        "protocol": {**WINNER, **PROTOCOL, "num_threads": NUM_THREADS,
                     "batch_size": BATCH_SIZE},
        "replica_faithfulness": replica_check,
        "dominant_group_from_diagnosis": dominant_group,
        "best_global_clip_by_framing": {
            framing: float(value) for framing, value in best_clip.items()
        },
        "runs": runs,
        "winners_by_framing": winners,
        "winner_rows": {framing: runs[name] for framing, name in winners.items()},
    }


# --------------------------------------------------------------------------- #
# Stage 3: final comparison (top configs, 3 seeds, both framings)
# --------------------------------------------------------------------------- #
def run_final(
    market: MarketSeries,
    prepared: PreparedData,
    residual_data: PreparedData,
    har_predictions: dict[str, np.ndarray],
    grid: dict[str, Any],
    phase2_comparison: dict[str, Any],
) -> dict[str, Any]:
    seeds = (0, 1, 2)

    # Reference (clip=1) plus the top-2 grid configs per framing, by the
    # selection validation NLL (stable name tie-break).
    candidates: list[tuple[str, str, dict[str, Any]]] = [
        ("reference_clip1", "raw", grid["runs"]["raw::clip_1"]["settings"]),
        ("reference_clip1", "residual", grid["runs"]["residual::clip_1"]["settings"]),
    ]
    for framing in ("raw", "residual"):
        ranked = sorted(
            (name for name in grid["runs"] if name.startswith(f"{framing}::")),
            key=lambda name: (
                grid["runs"][name]["selection_validation_nll"],
                name,
            ),
        )
        for rank, name in enumerate(ranked[:2], start=1):
            candidates.append((f"grid_top{rank}_{name.split('::')[-1]}", framing,
                               grid["runs"][name]["settings"]))
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, str, dict[str, Any]]] = []
    for label, framing, settings in candidates:
        key = (framing, json.dumps(sanitize(settings), sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        unique.append((label, framing, settings))

    configs: dict[str, dict[str, Any]] = {}
    for label, framing, settings in unique:
        key = f"{label}__{framing}"
        rows: dict[str, dict[str, dict[str, float]]] = {}
        durations: dict[str, float] = {}
        for seed in seeds:
            config = base_config(
                seed=seed,
                **{name: value for name, value in settings.items() if name != "seed"},
            )
            data = prepared if framing == "raw" else residual_data
            started = time.perf_counter()
            result = train_model(config, data, close=market.close)
            durations[str(seed)] = time.perf_counter() - started
            row = evaluate_framing(framing, result, prepared, residual_data, har_predictions)
            if framing == "residual":
                rows[str(seed)] = {
                    "validation": row["validation_mapped_to_original_targets"],
                    "test": row["test_mapped_to_original_targets"],
                }
            else:
                rows[str(seed)] = {"validation": row["validation"], "test": row["test"]}
            test_row = rows[str(seed)]["test"]
            print(
                f"  {key} seed {seed}: test_corr={test_row['correlation']:.4f} "
                f"test_nll={test_row['gaussian_nll_normalized']:.4f} "
                f"test_crps={test_row['gaussian_crps_raw_return']:.4f}",
                flush=True,
            )
        summary: dict[str, dict[str, dict[str, float]]] = {}
        for split in ("validation", "test"):
            summary[split] = {}
            for metric in METRIC_KEYS:
                values = np.array([rows[str(seed)][split][metric] for seed in seeds])
                summary[split][metric] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                }
        configs[key] = {
            "framing": framing,
            "settings": settings,
            "seeds": rows,
            "durations_seconds": durations,
            "summary_mean_std": summary,
        }

    def reference_rows(variant: str) -> dict[str, Any]:
        block = phase2_comparison["summary_mean_std"][variant]

        def stats(split: str) -> dict[str, Any]:
            return {
                "mean": {key: float(block[split][key]["mean"]) for key in METRIC_KEYS},
                "std": {key: float(block[split][key]["std"]) for key in METRIC_KEYS},
            }

        return {"validation": stats("validation"), "test": stats("test")}

    return {
        "experiment": "phase6_final_comparison",
        "seeds": list(seeds),
        "selection": (
            "per-framing grid winners re-run with 3 seeds next to the clip=1 "
            "reference; residual metrics mapped to original normalized targets"
        ),
        "references_phase2_mean_of_3_seeds": {
            "bnn_6_features_raw": reference_rows("bnn_6_features"),
            "bnn_9_features_raw": reference_rows("bnn_9_features"),
            "bnn_9_features_har_residual": reference_rows("bnn_9_features_har_residual"),
            "har_rv_ols": {"test": triplet(phase2_comparison["rows"]["har_rv_ols"]["test"])},
        },
        "configs": configs,
    }


# --------------------------------------------------------------------------- #
# Stage 4: unit-level growth check under the winner
# --------------------------------------------------------------------------- #
def train_with_checkpoints(
    config: RunConfig,
    data: PreparedData,
    save_epochs: tuple[int, ...],
    clip_spec: dict[str, float] | None,
) -> tuple[dict[int, dict[str, torch.Tensor]], list[dict[str, float]]]:
    """Phase-3 growth driver (verified bitwise against train_model there)
    extended with the clip spec and per-group clip-binding telemetry."""
    device = torch.device(config.device)
    previous_determinism, previous_threads = _setup_determinism(config)
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        model = build_model(config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        registry = parameter_group_registry(model)
        states: dict[int, dict[str, torch.Tensor]] = {}
        if 0 in save_epochs:
            states[0] = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
        gradient_stats: list[dict[str, float]] = []
        spec_binding: dict[str, list[float]] = {}
        total = len(train_target)
        for epoch in range(1, config.epochs + 1):
            model.train()
            beta = kl_weight_for_epoch(config, epoch)
            norms: list[float] = []
            binding: list[float] = []
            for start, end in _ranges(total, config.batch_size):
                optimizer.zero_grad(set_to_none=True)
                output = model(train_inputs[start:end].to(device))
                batch_target = train_target[start:end].to(device)
                batch_nll = gaussian_nll(output.mean, output.total_variance, batch_target)
                kl = model.kl_divergence()
                loss = batch_nll + beta * kl / total
                loss.backward()
                pre_norms = apply_clipping(model, config, clip_spec, registry)
                if clip_spec is None:
                    norm = pre_norms["__global__"]
                    norms.append(norm)
                    binding.append(float(norm > config.gradient_clip))
                else:
                    norms.append(math.sqrt(sum(value**2 for value in pre_norms.values())))
                    for name, value in pre_norms.items():
                        spec_binding.setdefault(name, []).append(
                            float(value > clip_spec[name])
                        )
                optimizer.step()
            if epoch in save_epochs:
                states[epoch] = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
            entry: dict[str, float] = {
                "epoch": float(epoch),
                "mean_grad_norm": float(np.mean(norms)),
                "max_grad_norm": float(np.max(norms)),
                "clip_binding_fraction": float(np.mean(binding)),
            }
            for name, values in spec_binding.items():
                entry[f"binding_fraction[{name}]"] = float(np.mean(values))
            gradient_stats.append(entry)
        return states, gradient_stats
    finally:
        _teardown_determinism(previous_determinism, previous_threads)


def growth_check(
    label: str,
    settings: dict[str, Any],
    prepared: PreparedData,
    residual_data: PreparedData,
    close: np.ndarray,
    batch: torch.Tensor,
) -> dict[str, Any]:
    growth_settings = {
        name: value for name, value in settings.items() if name != "seed"
    }
    config = base_config(
        seed=SEED,
        **growth_settings,
        epochs=GROWTH_EPOCHS,
        patience=GROWTH_EPOCHS,
        min_epochs=GROWTH_EPOCHS,
    )
    data = prepared if settings["input_features"] == 0 else residual_data
    started = time.perf_counter()
    states, gradient_stats = train_with_checkpoints(config, data, GROWTH_CHECKPOINTS, None)
    payload: dict[str, Any] = {
        "label": label,
        "config": config.to_dict(),
        "duration_seconds": time.perf_counter() - started,
        "gradient_clip": {
            "clip_value": config.gradient_clip,
            "per_epoch": gradient_stats,
            "overall_binding_fraction": float(
                np.mean([entry["clip_binding_fraction"] for entry in gradient_stats])
            ),
        },
        "spread_checkpoints_epochs": sorted(states),
    }
    model = build_model(config)
    for layer_index, layer_name in ((0, "layer_1"), (1, "layer_2")):
        spread_series: dict[int, list[float]] = {}
        for epoch in sorted(states):
            model.load_state_dict(states[epoch])
            captures = phase3.moment_forward(model, batch)
            spread_series[epoch] = (
                captures[layer_index]["post_mean"].std(dim=0, unbiased=False).tolist()
            )
        width = len(spread_series[sorted(states)[0]])
        trajectories = {
            unit: np.array([spread_series[epoch][unit] for epoch in sorted(states)])
            for unit in range(width)
        }
        labels = phase3.classify_growth(trajectories)
        counts: dict[str, int] = {}
        coarse_counts: dict[str, int] = {}
        for value in labels.values():
            counts[value] = counts.get(value, 0) + 1
            coarse = phase3.COARSE_GROWTH_LABELS[value]
            coarse_counts[coarse] = coarse_counts.get(coarse, 0) + 1
        final_spreads = np.array(
            [trajectory[-1] for trajectory in trajectories.values()]
        )
        payload[layer_name] = {
            "width": width,
            "label_counts": counts,
            "coarse_label_counts": coarse_counts,
            "n_silenced": counts.get("silenced", 0) + counts.get("dead_always", 0),
            "n_thrashed_or_decayed": counts.get("thrashed", 0) + counts.get("decaying", 0),
            "n_grew_into_detector": coarse_counts.get("grew_into_detector", 0),
            "median_final_spread": float(np.median(final_spreads)),
            "live_fraction_final_spread_ge_1e-4": float((final_spreads >= 1e-4).mean()),
        }
    # Final-model census on the best (100-epoch) state under the same settings.
    final_config = base_config(seed=SEED, **growth_settings)
    final_result = train_model(final_config, data, close=close)
    final_captures = phase3.moment_forward(final_result.model, batch)
    census: dict[str, Any] = {"best_epoch": int(final_result.best_epoch)}
    for layer_index, layer_name in ((0, "layer_1"), (1, "layer_2")):
        full = phase3.layer_census(final_captures, layer_index)
        census[layer_name] = {
            "width": full["width"],
            "participation_ratio_unit_mean_covariance": full[
                "participation_ratio_unit_mean_covariance"
            ],
            "n_alive_spread_ge_1e-6": full["n_alive"],
            "n_near_dead_spread_lt_1e-4": full["n_near_dead_spread_lt_1e-4"],
            "spread_median": full["spread"]["median"],
            "spread_p25": full["spread"]["p25"],
            "spread_p75": full["spread"]["p75"],
        }
    payload["final_model_100epoch_census"] = census
    return payload


# --------------------------------------------------------------------------- #
# "Before" blocks read from the published phase-3 artifacts
# --------------------------------------------------------------------------- #
def _growth_before(path: Path) -> dict[str, Any]:
    data = _load_json(path)
    summary: dict[str, Any] = {
        "gradient_clip": {
            "clip_value": data["gradient_clip"]["clip_value"],
            "overall_binding_fraction": data["gradient_clip"]["overall_binding_fraction"],
            "epoch1_mean_grad_norm": data["gradient_clip"]["per_epoch"][0]["mean_grad_norm"],
        },
        "config": data["config"],
    }
    for layer_name in ("layer_1", "layer_2"):
        block = data[layer_name]
        summary[layer_name] = {
            "width": block["width"],
            "label_counts": block["label_counts"],
            "coarse_label_counts": block["coarse_label_counts"],
            "median_final_spread": block["median_final_spread"],
        }
    return summary


def _census_before(path: Path) -> dict[str, Any]:
    data = _load_json(path)
    model = data["models"]["vol_full_seed0"]
    summary: dict[str, Any] = {
        "model": "vol_full_seed0",
        "test_metrics": model["test_metrics"],
    }
    for layer_name in ("layer_1", "layer_2"):
        block = model[layer_name]
        summary[layer_name] = {
            "participation_ratio_unit_mean_covariance": block[
                "participation_ratio_unit_mean_covariance"
            ],
            "n_alive_spread_ge_1e-6": block["n_alive"],
            "n_near_dead_spread_lt_1e-4": block["n_near_dead_spread_lt_1e-4"],
            "spread_median": block["spread"]["median"],
        }
    return summary


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=("diagnosis", "grid", "final", "growth"),
        choices=("diagnosis", "grid", "final", "growth"),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_started = time.perf_counter()
    market = read_parquet(DATA_PATH, exchange=EXCHANGE, symbol=SYMBOL)
    config = base_config()
    prepared = prepare_data(market, config)
    print(
        f"splits: train={len(prepared.train)} validation={len(prepared.validation)} "
        f"test={len(prepared.test)}; target_scale={prepared.normalizer.target_scale:.6g}",
        flush=True,
    )
    horizon = config.horizon
    augmented = phase2.append_har_columns(prepared, market.close, horizon)
    _har_model, har_predictions, residual_data = phase2.residual_view(
        prepared, augmented, market.close, horizon
    )
    phase2_comparison = _load_json(
        REPO_ROOT / "results" / "phase2" / "har_seed_comparison.json"
    )
    print("residual recipe rebuilt (phase-2 helpers, read-only)", flush=True)

    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }
    diagnosis: dict[str, Any] | None = None
    grid: dict[str, Any] | None = None

    if "diagnosis" in args.stages:
        print("stage: diagnosis (instrumented reference run) ...", flush=True)
        started = time.perf_counter()
        payload = diagnose_run(config, prepared, market.close)
        payload["environment"] = environment
        faithful = payload["faithfulness"]["epoch1_matches_train_model_bitwise"]
        summary = payload["summary"]
        test_metrics = payload["reference_run_metrics"]["test"]
        print(
            f"  done in {time.perf_counter() - started:.1f}s: faithful={faithful} "
            f"binding={summary['overall_binding_fraction']:.2f} "
            f"dominant_group={summary['dominant_group']} "
            f"({summary['dominant_share']:.2f} of E[||g||^2]); "
            f"test_corr={test_metrics['correlation']:.4f} "
            f"test_nll={test_metrics['gaussian_nll_normalized']:.4f}",
            flush=True,
        )
        path = out_dir / "diagnosis.json"
        path.write_text(json.dumps(sanitize(payload), indent=1))
        print(f"wrote {path}", flush=True)
        diagnosis = payload
    elif "grid" in args.stages:
        diagnosis = _load_json(out_dir / "diagnosis.json")

    if "grid" in args.stages:
        print("stage: fix grid (both framings, seed 0) ...", flush=True)
        started = time.perf_counter()
        payload = run_grid(market, prepared, residual_data, har_predictions, diagnosis)
        payload["environment"] = environment
        print(f"  grid done in {time.perf_counter() - started:.1f}s", flush=True)
        for framing, name in payload["winners_by_framing"].items():
            print(f"  winner[{framing}] = {name}", flush=True)
        path = out_dir / "grid.json"
        path.write_text(json.dumps(sanitize(payload), indent=1))
        print(f"wrote {path}", flush=True)
        grid = payload
    elif "final" in args.stages or "growth" in args.stages:
        grid = _load_json(out_dir / "grid.json")

    if "final" in args.stages:
        print("stage: final comparison (top configs, seeds 0/1/2) ...", flush=True)
        started = time.perf_counter()
        payload = run_final(
            market, prepared, residual_data, har_predictions, grid, phase2_comparison
        )
        payload["environment"] = environment
        print(f"  final done in {time.perf_counter() - started:.1f}s", flush=True)
        path = out_dir / "final_comparison.json"
        path.write_text(json.dumps(sanitize(payload), indent=1))
        print(f"wrote {path}", flush=True)

    if "growth" in args.stages:
        print("stage: growth check under each framing's winner ...", flush=True)
        batch, _stats = phase3.fixed_batch(prepared, None)
        residual_batch, _rstats = phase3.fixed_batch(
            residual_data, None,
            raw_targets=prepared.test.targets,
            target_scale=prepared.normalizer.target_scale,
        )
        blocks: dict[str, Any] = {}
        for framing in ("raw", "residual"):
            name = grid["winners_by_framing"][framing]
            settings = grid["runs"][name]["settings"]
            key = f"{framing}::{name.split('::')[-1]}"
            print(f"  growth for {key} ...", flush=True)
            blocks[key] = growth_check(
                key, settings, prepared, residual_data, market.close,
                batch if framing == "raw" else residual_batch,
            )
        payload = {
            "experiment": "phase6_growth_check",
            "before_phase3": {
                "growth_winner_config_clip1": _growth_before(PHASE3_GROWTH_PATH),
                "census_seed0_final_model": _census_before(PHASE3_CENSUS_PATH),
            },
            "after": blocks,
            "environment": environment,
        }
        path = out_dir / "growth_check.json"
        path.write_text(json.dumps(sanitize(payload), indent=1))
        print(f"wrote {path}", flush=True)

    print(f"total wall time: {time.perf_counter() - overall_started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
