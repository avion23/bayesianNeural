"""Exact-evidence warm start and exact prequential dynamic training."""

from __future__ import annotations

import copy
import math
import random
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .baseline import UnconditionalStudentT, fit_unconditional_student_t
from .config import RunConfig
from .data import FEATURE_NAMES, ExampleSplit, PreparedData
from .evaluation import (
    EvaluationResult,
    PredictionArrays,
    evaluate_predictions,
    predictive_nll,
)
from .model import BayesianReturnModel
from .probability import (
    DynamicState,
    _filter_no_grad,
    filter_nll,
    filter_sequence,
    initial_dynamic_state,
    normal_inverse_gamma_negative_log_evidence,
    solve_static_posterior,
    static_predictive,
)
from .progress import (
    ProgressStore,
    capture_rng_state,
    clone_state_dict,
    cpu_tree,
    restore_rng_state,
)
from .rich import RichDiagnostics, fit_rich_transform


@dataclass(frozen=True, slots=True)
class StaticStatistics:
    gram: torch.Tensor
    information: torch.Tensor
    weighted_target_square: torch.Tensor
    log_relative_variance_determinant: torch.Tensor
    noise_log_square: torch.Tensor
    feature_energy: torch.Tensor
    sample_count: int


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: BayesianReturnModel
    config: RunConfig
    data: PreparedData
    baseline: UnconditionalStudentT
    rich: RichDiagnostics | None
    process_optimization: dict[str, Any]
    validation: EvaluationResult
    test: EvaluationResult
    history: tuple[dict[str, float | str], ...]
    best_epoch: int
    duration_seconds: float

    def summary(self) -> dict[str, Any]:
        return {
            "best_epoch": self.best_epoch,
            "duration_seconds": self.duration_seconds,
            "unconditional_baseline": self.baseline.to_dict(),
            "model_parameters": self.model.count_parameters(),
            "model": self.model.diagnostics(),
            "rich": None if self.rich is None else self.rich.to_dict(),
            "process_optimization": self.process_optimization,
            "validation": self.validation.metrics,
            "test": self.test.metrics,
        }


def _validate_progress_model(model: BayesianReturnModel) -> None:
    """Reject a snapshot before it can become the next resume boundary."""
    for name, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"non-finite model state at progress boundary: {name}")
    if bool(model.static_fitted):
        model.static_posterior().validate()
    if bool(model.dynamic_fitted):
        model.dynamic_state().validate(check_psd=True)
    if bool(model.rich_fitted):
        transform = model.rich_transform
        if not torch.allclose(transform, torch.tril(transform), rtol=0.0, atol=1e-12):
            raise ValueError("invalid Rich transform at progress boundary")
        if bool(torch.any(torch.diagonal(transform) <= 0.0)):
            raise ValueError("invalid Rich transform diagonal at progress boundary")


class _ProgressReporter:
    """Turn completed training boundaries into atomic state and JSON events."""

    def __init__(
        self,
        store: ProgressStore | None,
        identity: Mapping[str, Any] | None,
        callback: Callable[[dict[str, Any]], None] | None,
        *,
        started: float,
        elapsed_offset: float = 0.0,
    ) -> None:
        self.store = store
        self.identity = None if identity is None else dict(identity)
        self.callback = callback
        self.started = started
        self.elapsed_offset = float(elapsed_offset)
        self.last_boundary = time.perf_counter()
        self.context: dict[str, Any] = {}

    def commit(
        self,
        model: BayesianReturnModel,
        history: list[dict[str, float | str]],
        phase: str,
        epoch: int,
        *,
        examples: int,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        best_state: Mapping[str, torch.Tensor] | None = None,
        best_metric: float | None = None,
        best_epoch: int = 0,
        stale_count: int = 0,
    ) -> None:
        _validate_progress_model(model)
        now = time.perf_counter()
        step_seconds = max(0.0, now - self.last_boundary)
        elapsed = self.elapsed_offset + max(0.0, now - self.started)
        examples_per_second = (
            float(examples) / step_seconds if examples > 0 and step_seconds > 0.0 else 0.0
        )
        if self.store is not None:
            if self.identity is None:
                raise ValueError("progress identity is required for state persistence")
            state = {
                "progress_format_version": 1,
                "identity": dict(self.identity),
                "phase": phase,
                "epoch": int(epoch),
                "last_completed_phase": phase,
                "last_completed_epoch": int(epoch),
                "model_state_dict": clone_state_dict(model.state_dict()),
                "optimizer_state_dict": (
                    None if optimizer is None else cpu_tree(copy.deepcopy(optimizer.state_dict()))
                ),
                "scheduler_state_dict": (
                    None
                    if scheduler is None
                    else cpu_tree(copy.deepcopy(scheduler.state_dict()))
                ),
                "best_state": (
                    None if best_state is None else clone_state_dict(best_state)
                ),
                "best_metric": best_metric,
                "best_epoch": int(best_epoch),
                "stale_count": int(stale_count),
                "history": copy.deepcopy(history),
                "rng_state": capture_rng_state(),
                "context": copy.deepcopy(self.context),
            }
            self.store.save_state(
                state,
                elapsed_seconds=elapsed,
                last_step_seconds=step_seconds,
                examples_per_second=examples_per_second,
            )
            event = self.store.read_manifest()
        else:
            event = {
                "status": "running",
                "phase": phase,
                "epoch": int(epoch),
                "elapsed_seconds": elapsed,
                "last_step_seconds": step_seconds,
                "epoch_duration_seconds": step_seconds,
                "examples_per_second": examples_per_second,
            }
        self.last_boundary = now
        if self.callback is not None:
            self.callback(dict(event))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def build_model(config: RunConfig) -> BayesianReturnModel:
    return BayesianReturnModel(
        window_size=config.window_size,
        num_features=len(FEATURE_NAMES),
        encoder_channels=config.encoder_channels,
        encoder_blocks=config.encoder_blocks,
        kernel_size=config.kernel_size,
        activation=config.activation,
        prior_precision=config.prior_precision,
        variance_shape_prior=config.variance_shape_prior,
        variance_scale_prior=config.variance_scale_prior,
        process_std_init=config.process_std_init,
        minimum_process_std=config.minimum_process_std,
        maximum_process_std=config.maximum_process_std,
        variance_discount_init=config.variance_discount_init,
        minimum_variance_discount=config.minimum_variance_discount,
        maximum_variance_discount=config.maximum_variance_discount,
        relative_noise_log_range=config.relative_noise_log_range,
    )


def _normalized_tensors(
    split: ExampleSplit,
    data: PreparedData,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(data.normalizer.normalize_inputs(split.inputs)),
        torch.from_numpy(data.normalizer.normalize_targets(split.targets)),
        torch.from_numpy(split.transition_steps.copy()).double(),
    )


def _ranges(count: int, size: int) -> Iterable[tuple[int, int]]:
    for start in range(0, count, size):
        yield start, min(count, start + size)


@torch.no_grad()
def collect_static_statistics(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> StaticStatistics:
    dimension = model.posterior_dimension
    gram = torch.zeros((dimension, dimension), dtype=torch.float64, device=device)
    information = torch.zeros(dimension, dtype=torch.float64, device=device)
    target_square = torch.zeros((), dtype=torch.float64, device=device)
    logdet = torch.zeros((), dtype=torch.float64, device=device)
    noise_penalty = torch.zeros((), dtype=torch.float64, device=device)
    feature_energy = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    was_training = model.training
    model.eval()
    try:
        for start, end in _ranges(len(inputs), batch_size):
            batch_inputs = inputs[start:end].to(device)
            batch_target = target[start:end].to(device).double().reshape(-1)
            design, relative_std, log_std, features = model.design_and_noise(
                batch_inputs
            )
            inverse_variance = relative_std.square().reciprocal()
            gram.add_(design.T @ (inverse_variance[:, None] * design))
            information.add_(design.T @ (inverse_variance * batch_target))
            target_square.add_(torch.sum(inverse_variance * batch_target.square()))
            logdet.add_(2.0 * torch.log(relative_std).sum())
            noise_penalty.add_(log_std.double().square().sum())
            feature_energy.add_(features.double().square().sum())
            count += int(batch_target.numel())
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("cannot condition on empty data")
    return StaticStatistics(
        gram,
        information,
        target_square,
        logdet,
        noise_penalty,
        feature_energy,
        count,
    )


def _fixed_prior(model: BayesianReturnModel, like: torch.Tensor) -> torch.Tensor:
    return model.prior_precision().to(like).expand(model.posterior_dimension)


def _static_objective(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    config: RunConfig,
    device: torch.device,
) -> torch.Tensor:
    target = target.to(device).double().reshape(-1)
    design, relative_std, log_std, features = model.design_and_noise(inputs.to(device))
    inverse_variance = relative_std.square().reciprocal()
    gram = design.T @ (inverse_variance[:, None] * design)
    information = design.T @ (inverse_variance * target)
    target_square = torch.sum(inverse_variance * target.square())
    logdet = 2.0 * torch.log(relative_std).sum()
    prior = _fixed_prior(model, gram)
    sample_count = int(target.numel())
    objective = (
        normal_inverse_gamma_negative_log_evidence(
            gram + torch.diag(prior),
            information,
            target_square,
            logdet,
            prior,
            config.variance_shape_prior,
            config.variance_scale_prior,
            sample_count,
        )
        / sample_count
    )
    return objective + (
        config.noise_log_regularization * log_std.double().square().sum() / sample_count
        + config.feature_energy_regularization
        * features.double().square().sum()
        / (sample_count * model.feature_width)
    )


def _static_objective_gradients(
    model: BayesianReturnModel,
    statistics: StaticStatistics,
    config: RunConfig,
) -> tuple[float, tuple[torch.Tensor, ...]]:
    gram = statistics.gram.detach().requires_grad_(True)
    information = statistics.information.detach().requires_grad_(True)
    target_square = statistics.weighted_target_square.detach().requires_grad_(True)
    logdet = statistics.log_relative_variance_determinant.detach().requires_grad_(True)
    noise_penalty = statistics.noise_log_square.detach().requires_grad_(True)
    feature_energy = statistics.feature_energy.detach().requires_grad_(True)
    prior = _fixed_prior(model, gram)
    objective = (
        normal_inverse_gamma_negative_log_evidence(
            gram + torch.diag(prior),
            information,
            target_square,
            logdet,
            prior,
            config.variance_shape_prior,
            config.variance_scale_prior,
            statistics.sample_count,
        )
        / statistics.sample_count
    )
    objective = objective + (
        config.noise_log_regularization * noise_penalty / statistics.sample_count
        + config.feature_energy_regularization
        * feature_energy
        / (statistics.sample_count * model.feature_width)
    )
    gradients = torch.autograd.grad(
        objective,
        (
            gram,
            information,
            target_square,
            logdet,
            noise_penalty,
            feature_energy,
        ),
        allow_unused=False,
    )
    return float(objective.detach()), tuple(value.detach() for value in gradients)


def _replay_static_gradients(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    batch_size: int,
    device: torch.device,
    statistic_gradients: tuple[torch.Tensor, ...],
) -> None:
    (
        g_gram,
        g_information,
        g_target_square,
        g_logdet,
        g_noise,
        g_feature,
    ) = statistic_gradients
    for start, end in _ranges(len(inputs), batch_size):
        batch_inputs = inputs[start:end].to(device)
        batch_target = target[start:end].to(device).double().reshape(-1)
        design, relative_std, log_std, features = model.design_and_noise(batch_inputs)
        inverse_variance = relative_std.square().reciprocal()
        local_gram = design.T @ (inverse_variance[:, None] * design)
        local_information = design.T @ (inverse_variance * batch_target)
        local_target_square = torch.sum(inverse_variance * batch_target.square())
        local_logdet = 2.0 * torch.log(relative_std).sum()
        local_noise = log_std.double().square().sum()
        local_feature = features.double().square().sum()
        surrogate = (
            (g_gram.to(local_gram) * local_gram).sum()
            + (g_information.to(local_information) * local_information).sum()
            + g_target_square.to(local_target_square) * local_target_square
            + g_logdet.to(local_logdet) * local_logdet
            + g_noise.to(local_noise) * local_noise
            + g_feature.to(local_feature) * local_feature
        )
        surrogate.backward()


@torch.no_grad()
def condition_static_posterior(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    config: RunConfig,
    device: torch.device,
) -> float:
    statistics = collect_static_statistics(
        model,
        inputs,
        target,
        config.evidence_batch_size,
        device,
    )
    prior = _fixed_prior(model, statistics.gram)
    posterior = solve_static_posterior(
        statistics.gram + torch.diag(prior),
        statistics.information,
        statistics.weighted_target_square,
        statistics.log_relative_variance_determinant,
        prior,
        config.variance_shape_prior,
        config.variance_scale_prior,
        statistics.sample_count,
    )
    model.set_static_posterior(posterior)
    return float(posterior.negative_log_evidence / statistics.sample_count)


@torch.no_grad()
def static_predictions(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> PredictionArrays:
    values: dict[str, list[torch.Tensor]] = {
        name: []
        for name in (
            "location",
            "scale",
            "df",
            "epistemic",
            "aleatoric",
            "total",
            "leverage",
        )
    }
    posterior = model.static_posterior()
    for start, end in _ranges(len(inputs), batch_size):
        design, relative_std, _, _ = model.design_and_noise(
            inputs[start:end].to(device)
        )
        prediction = static_predictive(design, relative_std, posterior)
        values["location"].append(prediction.location.cpu())
        values["scale"].append(prediction.scale.cpu())
        values["df"].append(prediction.degrees_of_freedom.expand(end - start).cpu())
        values["epistemic"].append(prediction.epistemic_variance.cpu())
        values["aleatoric"].append(prediction.aleatoric_variance.cpu())
        values["total"].append(prediction.total_variance.cpu())
        values["leverage"].append(prediction.leverage.cpu())
    return PredictionArrays(
        *(
            torch.cat(values[name]).numpy()
            for name in (
                "location",
                "scale",
                "df",
                "epistemic",
                "aleatoric",
                "total",
                "leverage",
            )
        ),
        target.numpy(),
    )


def _optimizer(
    model: BayesianReturnModel,
    config: RunConfig,
) -> torch.optim.Optimizer:
    hyperparameters = [model.raw_process_std, model.raw_variance_discount]
    hyperparameter_ids = {id(value) for value in hyperparameters}
    point = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in hyperparameter_ids
    ]
    return torch.optim.AdamW(
        [
            {"params": point, "weight_decay": config.weight_decay},
            {"params": hyperparameters, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )


def _clip_gradients(model: BayesianReturnModel, clip: float) -> None:
    if clip > 0.0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            clip,
            error_if_nonfinite=True,
        )
        return
    invalid = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    if invalid:
        raise FloatingPointError("non-finite gradients in: " + ", ".join(invalid))


def train_static_stage(
    model: BayesianReturnModel,
    train_inputs: torch.Tensor,
    train_target: torch.Tensor,
    validation_inputs: torch.Tensor,
    validation_target: torch.Tensor,
    config: RunConfig,
    device: torch.device,
    history: list[dict[str, float | str]],
    *,
    resume_state: Mapping[str, Any] | None = None,
    progress: _ProgressReporter | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    optimizer = _optimizer(model, config)
    best_state: dict[str, torch.Tensor] | None = None
    best_nll = float("inf")
    start_epoch = 1
    stage_started = time.perf_counter()
    last_epoch_boundary = stage_started
    if resume_state is not None:
        if resume_state.get("phase") != "static_evidence":
            raise ValueError("static resume state belongs to another phase")
        start_epoch = int(resume_state["epoch"]) + 1
        if resume_state["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        if resume_state["best_state"] is not None:
            best_state = clone_state_dict(resume_state["best_state"])
        if resume_state["best_metric"] is not None:
            best_nll = float(resume_state["best_metric"])
    single_batch = 0 < len(train_inputs) <= config.evidence_batch_size
    for epoch in range(start_epoch, config.static_epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        if single_batch:
            objective_tensor = _static_objective(
                model,
                train_inputs,
                train_target,
                config,
                device,
            )
            objective = float(objective_tensor.detach())
            objective_tensor.backward()
        else:
            statistics = collect_static_statistics(
                model,
                train_inputs,
                train_target,
                config.evidence_batch_size,
                device,
            )
            objective, statistic_gradients = _static_objective_gradients(
                model,
                statistics,
                config,
            )
            _replay_static_gradients(
                model,
                train_inputs,
                train_target,
                config.evidence_batch_size,
                device,
                statistic_gradients,
            )
        _clip_gradients(model, config.gradient_clip)
        optimizer.step()
        train_evidence = condition_static_posterior(
            model,
            train_inputs,
            train_target,
            config,
            device,
        )
        validation = static_predictions(
            model,
            validation_inputs,
            validation_target,
            config.evidence_batch_size,
            device,
        )
        validation_nll = predictive_nll(validation)
        history.append(
            {
                "stage": "static_evidence",
                "epoch": float(epoch),
                "objective": objective,
                "train_negative_log_evidence": train_evidence,
                "validation_nll": validation_nll,
                "process_std": float(model.process_std().detach()),
                "variance_discount": float(model.variance_discount().detach()),
            }
        )
        if validation_nll < best_nll:
            best_nll = validation_nll
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        if progress is not None:
            progress.commit(
                model,
                history,
                "static_evidence",
                epoch,
                examples=len(train_inputs),
                optimizer=optimizer,
                best_state=best_state,
                best_metric=best_nll,
            )
        elif progress_callback is not None:
            now = time.perf_counter()
            duration = max(0.0, now - last_epoch_boundary)
            progress_callback(
                {
                    "status": "running",
                    "phase": "static_evidence",
                    "epoch": epoch,
                    "elapsed_seconds": max(0.0, now - stage_started),
                    "last_step_seconds": duration,
                    "epoch_duration_seconds": duration,
                    "examples_per_second": (
                        len(train_inputs) / duration if duration > 0.0 else 0.0
                    ),
                }
            )
            last_epoch_boundary = now
    if best_state is None:
        raise RuntimeError("static evidence training produced no candidate")
    model.load_state_dict(best_state, strict=True)
    model.to(device)
    condition_static_posterior(
        model,
        train_inputs,
        train_target,
        config,
        device,
    )


def _initial_state(
    model: BayesianReturnModel,
    config: RunConfig,
    device: torch.device,
) -> DynamicState:
    return initial_dynamic_state(
        model.posterior_dimension,
        model.prior_precision(),
        config.variance_shape_prior,
        config.variance_scale_prior,
        dtype=torch.float64,
        device=device,
    )


def dynamic_objective(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    transition_steps: torch.Tensor,
    config: RunConfig,
    device: torch.device,
) -> tuple[torch.Tensor, DynamicState]:
    inputs = inputs.to(device)
    target = target.to(device).double().reshape(-1)
    transition_steps = transition_steps.to(device).double().reshape(-1)
    process_variance = model.process_variance().double()
    variance_discount = model.variance_discount().double()
    state = _initial_state(model, config, device)
    total_nll = torch.zeros((), dtype=torch.float64, device=device)
    noise_penalty = torch.zeros_like(total_nll)
    feature_penalty = torch.zeros_like(total_nll)
    for start, end in _ranges(len(inputs), config.filter_chunk_size):
        design, relative_std, log_std, features = model.design_and_noise(
            inputs[start:end]
        )

        def function(
            mean: torch.Tensor,
            covariance: torch.Tensor,
            shape: torch.Tensor,
            scale: torch.Tensor,
            local_design: torch.Tensor,
            local_relative_std: torch.Tensor,
            local_target: torch.Tensor,
            local_transition: torch.Tensor,
            local_process_variance: torch.Tensor,
            local_variance_discount: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            updated, nll = filter_nll(
                local_design,
                local_relative_std,
                local_target,
                DynamicState(mean, covariance, shape, scale),
                local_process_variance,
                config.covariance_jitter,
                local_transition,
                local_variance_discount,
            )
            return (
                updated.mean,
                updated.covariance_scale,
                updated.variance_shape,
                updated.variance_scale,
                nll,
            )

        outputs = checkpoint(
            function,
            state.mean,
            state.covariance_scale,
            state.variance_shape,
            state.variance_scale,
            design,
            relative_std,
            target[start:end],
            transition_steps[start:end],
            process_variance,
            variance_discount,
            use_reentrant=True,
        )
        state = DynamicState(outputs[0], outputs[1], outputs[2], outputs[3])
        total_nll = total_nll + outputs[4]
        noise_penalty = noise_penalty + log_std.double().square().sum()
        feature_penalty = feature_penalty + features.double().square().sum()
    count = len(target)
    objective = total_nll / count
    objective = objective + (
        config.noise_log_regularization * noise_penalty / count
        + config.feature_energy_regularization
        * feature_penalty
        / (count * model.feature_width)
    )
    if config.process_log_regularization > 0.0:
        objective = (
            objective
            + config.process_log_regularization
            * (
                torch.log(model.process_std().double())
                - math.log(config.process_std_init)
            ).square()
        )
    if config.variance_discount_log_regularization > 0.0:
        objective = (
            objective
            + config.variance_discount_log_regularization
            * (
                torch.log1p(-model.variance_discount().double())
                - math.log1p(-config.variance_discount_init)
            ).square()
        )
    return objective, state


@torch.no_grad()
def dynamic_predictions(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    transition_steps: torch.Tensor,
    initial_state: DynamicState,
    config: RunConfig,
    device: torch.device,
) -> tuple[PredictionArrays, DynamicState]:
    state = initial_state
    values: dict[str, list[torch.Tensor]] = {
        name: []
        for name in (
            "location",
            "scale",
            "df",
            "epistemic",
            "aleatoric",
            "total",
            "leverage",
        )
    }
    process_variance = model.process_variance().double()
    variance_discount = model.variance_discount().double()
    for start, end in _ranges(len(inputs), config.filter_chunk_size):
        design, relative_std, _, _ = model.design_and_noise(
            inputs[start:end].to(device)
        )
        prediction, state, _ = filter_sequence(
            design,
            relative_std,
            target[start:end].to(device).double(),
            state,
            process_variance,
            config.covariance_jitter,
            transition_steps[start:end].to(device).double(),
            variance_discount,
        )
        values["location"].append(prediction.location.cpu())
        values["scale"].append(prediction.scale.cpu())
        values["df"].append(prediction.degrees_of_freedom.cpu())
        values["epistemic"].append(prediction.epistemic_variance.cpu())
        values["aleatoric"].append(prediction.aleatoric_variance.cpu())
        values["total"].append(prediction.total_variance.cpu())
        values["leverage"].append(prediction.leverage.cpu())
    arrays = PredictionArrays(
        *(
            torch.cat(values[name]).numpy()
            for name in (
                "location",
                "scale",
                "df",
                "epistemic",
                "aleatoric",
                "total",
                "leverage",
            )
        ),
        target.numpy(),
    )
    return arrays, state


@torch.no_grad()
def _dynamic_state_and_nll(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    transition_steps: torch.Tensor,
    initial_state: DynamicState,
    config: RunConfig,
    device: torch.device,
) -> tuple[DynamicState, torch.Tensor]:
    target = target.to(device).double().reshape(-1)
    transition_steps = transition_steps.to(device).double().reshape(-1)
    state = initial_state
    total = torch.zeros((), dtype=torch.float64, device=device)
    process_variance = model.process_variance().double()
    variance_discount = model.variance_discount().double()
    for start, end in _ranges(len(inputs), config.filter_chunk_size):
        design, relative_std, _, _ = model.design_and_noise(
            inputs[start:end].to(device)
        )
        state, _, nll = _filter_no_grad(
            design,
            relative_std,
            target[start:end],
            state,
            process_variance,
            config.covariance_jitter,
            transition_steps[start:end],
            variance_discount,
            collect_prediction=False,
            compute_nll=True,
        )
        total.add_(nll)
    return state, total


@torch.no_grad()
def prequential_nll(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    transition_steps: torch.Tensor,
    config: RunConfig,
    device: torch.device,
) -> float:
    _, total = _dynamic_state_and_nll(
        model,
        inputs,
        target,
        transition_steps,
        _initial_state(model, config, device),
        config,
        device,
    )
    return float(total / len(target))


def train_dynamic_stage(
    model: BayesianReturnModel,
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    validation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    config: RunConfig,
    device: torch.device,
    history: list[dict[str, float | str]],
    *,
    resume_state: Mapping[str, Any] | None = None,
    progress: _ProgressReporter | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> int:
    train_inputs, train_target, train_transition = train
    validation_inputs, validation_target, validation_transition = validation
    optimizer = _optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(2, config.patience // 3),
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_validation_nll = float("inf")
    best_epoch = 0
    stale = 0
    start_epoch = 1
    stage_started = time.perf_counter()
    last_epoch_boundary = stage_started
    if resume_state is not None:
        if resume_state.get("phase") != "dynamic_prequential":
            raise ValueError("dynamic resume state belongs to another phase")
        start_epoch = int(resume_state["epoch"]) + 1
        if resume_state["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        if resume_state["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        if resume_state["best_state"] is not None:
            best_state = clone_state_dict(resume_state["best_state"])
        if resume_state["best_metric"] is not None:
            best_validation_nll = float(resume_state["best_metric"])
        best_epoch = int(resume_state["best_epoch"])
        stale = int(resume_state["stale_count"])

    should_stop = (
        start_epoch > 1
        and start_epoch - 1 >= config.minimum_dynamic_epochs
        and stale >= config.patience
    )
    for epoch in range(start_epoch, config.dynamic_epochs + 1):
        if should_stop:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        objective, _ = dynamic_objective(
            model,
            train_inputs,
            train_target,
            train_transition,
            config,
            device,
        )
        if not torch.isfinite(objective):
            raise FloatingPointError(
                f"non-finite dynamic objective: {float(objective.detach())}"
            )
        objective.backward()
        _clip_gradients(model, config.gradient_clip)
        optimizer.step()

        initial = _initial_state(model, config, device)
        train_state, _ = _dynamic_state_and_nll(
            model,
            train_inputs,
            train_target,
            train_transition,
            initial,
            config,
            device,
        )
        _, validation_total_nll = _dynamic_state_and_nll(
            model,
            validation_inputs,
            validation_target,
            validation_transition,
            train_state,
            config,
            device,
        )
        validation_nll = float(validation_total_nll / len(validation_target))
        scheduler.step(validation_nll)
        # Keep every persisted dynamic boundary a fully valid exact state. The
        # final deployment pass below replaces this training-only state.
        model.set_dynamic_state(train_state)
        history.append(
            {
                "stage": "dynamic_prequential",
                "epoch": float(epoch),
                "objective": float(objective.detach()),
                "validation_nll": validation_nll,
                "process_std": float(model.process_std().detach()),
                "variance_discount": float(model.variance_discount().detach()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if validation_nll < best_validation_nll:
            best_validation_nll = validation_nll
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        if progress is not None:
            progress.commit(
                model,
                history,
                "dynamic_prequential",
                epoch,
                examples=len(train_target),
                optimizer=optimizer,
                scheduler=scheduler,
                best_state=best_state,
                best_metric=best_validation_nll,
                best_epoch=best_epoch,
                stale_count=stale,
            )
        elif progress_callback is not None:
            now = time.perf_counter()
            duration = max(0.0, now - last_epoch_boundary)
            progress_callback(
                {
                    "status": "running",
                    "phase": "dynamic_prequential",
                    "epoch": epoch,
                    "elapsed_seconds": max(0.0, now - stage_started),
                    "last_step_seconds": duration,
                    "epoch_duration_seconds": duration,
                    "examples_per_second": (
                        len(train_target) / duration if duration > 0.0 else 0.0
                    ),
                }
            )
            last_epoch_boundary = now
        if epoch >= config.minimum_dynamic_epochs and stale >= config.patience:
            should_stop = True
            break

    if best_state is None:
        raise RuntimeError("dynamic training produced no checkpoint candidate")
    model.load_state_dict(best_state, strict=True)
    model.to(device)
    return best_epoch


def optimize_dynamic_hyperparameters(
    model: BayesianReturnModel,
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    config: RunConfig,
    device: torch.device,
) -> dict[str, float | int | bool]:
    """Coordinate-optimize exact process and variance-discount evidence.

    Both scalars are selected on the chronological training sequence only.
    Each accepted coordinate step must improve exact prequential Student-t NLL;
    failed or non-finite SciPy results leave the previous value untouched.
    """
    from scipy.optimize import minimize_scalar

    train_inputs, train_target, train_transition = train

    # The encoder is fixed throughout this scalar search.  Compute its design
    # once; each objective evaluation only changes the two filter scalars.
    cached = []
    cached_target = train_target.to(device).double().reshape(-1)
    cached_transition = train_transition.to(device).double().reshape(-1)
    with torch.no_grad():
        for start, end in _ranges(len(train_inputs), config.filter_chunk_size):
            design, relative_std, _, _ = model.design_and_noise(
                train_inputs[start:end].to(device)
            )
            cached.append(
                (
                    design,
                    relative_std,
                    cached_target[start:end],
                    cached_transition[start:end],
                )
            )

    @torch.no_grad()
    def score() -> float:
        state = _initial_state(model, config, device)
        total = torch.zeros((), dtype=torch.float64, device=device)
        process_variance = model.process_variance().double()
        variance_discount = model.variance_discount().double()
        for design, relative_std, target, transition in cached:
            state, nll = filter_nll(
                design,
                relative_std,
                target,
                state,
                process_variance,
                config.covariance_jitter,
                transition,
                variance_discount,
            )
            total.add_(nll)
        return float(total / len(cached_target))

    initial_std = float(model.process_std().detach())
    initial_discount = float(model.variance_discount().detach())
    best_std = initial_std
    best_discount = initial_discount
    initial_nll = score()
    best_nll = initial_nll
    total_evaluations = 0
    all_success = True

    process_lower = math.log(config.minimum_process_std * 1.001)
    process_upper = math.log(config.maximum_process_std * 0.999)
    discount_span = config.maximum_variance_discount - config.minimum_variance_discount
    discount_lower = config.minimum_variance_discount + 1e-6 * discount_span
    discount_upper = config.maximum_variance_discount - 1e-6 * discount_span

    # Two deterministic coordinate rounds are enough for two smooth scalars and
    # avoid pretending this small empirical-Bayes problem needs a meta-optimizer.
    for _ in range(2):

        def process_objective(log_std: float) -> float:
            model.set_process_std(math.exp(float(log_std)))
            model.set_variance_discount(best_discount)
            return score()

        process_result = minimize_scalar(
            process_objective,
            bounds=(process_lower, process_upper),
            method="bounded",
            options={
                "maxiter": config.process_search_iterations,
                "xatol": config.process_search_tolerance,
            },
        )
        total_evaluations += int(process_result.nfev)
        all_success = all_success and bool(process_result.success)
        if np.isfinite(process_result.fun) and float(process_result.fun) <= best_nll:
            best_std = math.exp(float(process_result.x))
            best_nll = float(process_result.fun)
        model.set_process_std(best_std)
        model.set_variance_discount(best_discount)

        def discount_objective(discount: float) -> float:
            model.set_process_std(best_std)
            model.set_variance_discount(float(discount))
            return score()

        discount_result = minimize_scalar(
            discount_objective,
            bounds=(discount_lower, discount_upper),
            method="bounded",
            options={
                "maxiter": config.process_search_iterations,
                "xatol": config.process_search_tolerance,
            },
        )
        total_evaluations += int(discount_result.nfev)
        all_success = all_success and bool(discount_result.success)
        if np.isfinite(discount_result.fun) and float(discount_result.fun) <= best_nll:
            best_discount = float(discount_result.x)
            best_nll = float(discount_result.fun)
        model.set_process_std(best_std)
        model.set_variance_discount(best_discount)

    return {
        "success": all_success,
        "evaluations": total_evaluations,
        "initial_process_std": initial_std,
        "optimized_process_std": best_std,
        "initial_variance_discount": initial_discount,
        "optimized_variance_discount": best_discount,
        "initial_train_nll": initial_nll,
        "optimized_train_nll": best_nll,
    }


@torch.no_grad()
def _unconditional_dynamic_predictions(
    target: torch.Tensor,
    transition_steps: torch.Tensor,
    initial_state: DynamicState,
    process_std: float,
    variance_discount: float,
    config: RunConfig,
    device: torch.device,
) -> tuple[PredictionArrays, DynamicState]:
    """Exact beta-gamma intercept-only dynamic baseline."""
    target = target.to(device).double().reshape(-1)
    transition_steps = transition_steps.to(device).double().reshape(-1)
    design = torch.ones((len(target), 1), dtype=torch.float64, device=device)
    relative_std = torch.ones(len(target), dtype=torch.float64, device=device)
    prediction, state, _ = filter_sequence(
        design,
        relative_std,
        target,
        initial_state,
        process_variance=float(process_std) ** 2,
        covariance_jitter=config.covariance_jitter,
        transition_steps=transition_steps,
        variance_discount=float(variance_discount),
    )
    arrays = PredictionArrays(
        prediction.location.cpu().numpy(),
        prediction.scale.cpu().numpy(),
        prediction.degrees_of_freedom.cpu().numpy(),
        prediction.epistemic_variance.cpu().numpy(),
        prediction.aleatoric_variance.cpu().numpy(),
        prediction.total_variance.cpu().numpy(),
        prediction.leverage.cpu().numpy(),
        target.cpu().numpy(),
    )
    return arrays, state


def _unconditional_dynamic_nll(
    target: torch.Tensor,
    transition_steps: torch.Tensor,
    initial_state: DynamicState,
    process_std: float,
    variance_discount: float,
    config: RunConfig,
    device: torch.device,
) -> float:
    """Score the intercept-only filter without constructing prediction tensors."""
    if device.type != "cpu":
        prediction, _ = _unconditional_dynamic_predictions(
            target,
            transition_steps,
            initial_state,
            process_std,
            variance_discount,
            config,
            device,
        )
        return predictive_nll(prediction)

    targets = target.detach().double().reshape(-1).numpy()
    transitions = transition_steps.detach().double().reshape(-1).numpy()
    mean = float(initial_state.mean[0])
    covariance = float(initial_state.covariance_scale[0, 0])
    shape = float(initial_state.variance_shape)
    scale_parameter = float(initial_state.variance_scale)
    process_variance = float(process_std) ** 2
    discount = float(variance_discount)
    tiny = np.finfo(np.float64).tiny
    nll = 0.0

    for value, elapsed in zip(targets, transitions, strict=True):
        prior_shape = discount * shape
        prior_scale = discount * scale_parameter
        prior_covariance = covariance + (
            process_variance * elapsed + config.covariance_jitter
        )
        prior_covariance = 0.5 * (prior_covariance + prior_covariance)
        leverage = max(prior_covariance, 0.0)
        predictive_factor = max(1.0 + leverage, tiny)
        update_factor = max(1.0 + prior_covariance, tiny)
        location = mean
        degrees_of_freedom = 2.0 * prior_shape
        predictive_scale = math.sqrt(
            max(
                prior_scale / prior_shape * predictive_factor,
                tiny,
            )
        )
        residual = value - location
        gain = prior_covariance / update_factor
        mean = mean + gain * residual
        correction = 1.0 - gain
        covariance = correction * prior_covariance * correction + gain * gain
        covariance = 0.5 * (covariance + covariance)
        shape = prior_shape + 0.5
        scale_parameter = prior_scale + 0.5 * residual * residual / update_factor

        squared = ((value - location) / predictive_scale) ** 2
        nll -= (
            math.lgamma((degrees_of_freedom + 1.0) / 2.0)
            - math.lgamma(degrees_of_freedom / 2.0)
            - 0.5 * math.log(degrees_of_freedom * math.pi)
            - math.log(predictive_scale)
            - 0.5
            * (degrees_of_freedom + 1.0)
            * math.log1p(squared / degrees_of_freedom)
        )

    return nll / len(targets)


def _fit_dynamic_unconditional_baseline(
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    validation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    config: RunConfig,
    device: torch.device,
) -> tuple[PredictionArrays, PredictionArrays, dict[str, float | int | bool]]:
    """Fit an exact adaptive intercept baseline on training only."""
    from scipy.optimize import minimize_scalar

    _, train_target, train_transition = train
    _, validation_target, validation_transition = validation
    _, test_target, test_transition = test

    def initial_state() -> DynamicState:
        return initial_dynamic_state(
            1,
            config.prior_precision,
            config.variance_shape_prior,
            config.variance_scale_prior,
            dtype=torch.float64,
            device=device,
        )

    def train_nll(process_std: float, variance_discount: float) -> float:
        return _unconditional_dynamic_nll(
            train_target,
            train_transition,
            initial_state(),
            process_std,
            variance_discount,
            config,
            device,
        )

    initial_std = config.process_std_init
    initial_discount = config.variance_discount_init
    process_std = initial_std
    variance_discount = initial_discount
    initial_nll = train_nll(process_std, variance_discount)
    best_nll = initial_nll
    total_evaluations = 0
    all_success = True
    lower_process = math.log(config.minimum_process_std * 1.001)
    upper_process = math.log(config.maximum_process_std * 0.999)
    span = config.maximum_variance_discount - config.minimum_variance_discount
    lower_discount = config.minimum_variance_discount + 1e-6 * span
    upper_discount = config.maximum_variance_discount - 1e-6 * span

    for _ in range(2):
        process_result = minimize_scalar(
            lambda log_std: train_nll(math.exp(float(log_std)), variance_discount),
            bounds=(lower_process, upper_process),
            method="bounded",
            options={
                "maxiter": config.process_search_iterations,
                "xatol": config.process_search_tolerance,
            },
        )
        total_evaluations += int(process_result.nfev)
        all_success = all_success and bool(process_result.success)
        if np.isfinite(process_result.fun) and float(process_result.fun) <= best_nll:
            process_std = math.exp(float(process_result.x))
            best_nll = float(process_result.fun)

        discount_result = minimize_scalar(
            lambda discount: train_nll(process_std, float(discount)),
            bounds=(lower_discount, upper_discount),
            method="bounded",
            options={
                "maxiter": config.process_search_iterations,
                "xatol": config.process_search_tolerance,
            },
        )
        total_evaluations += int(discount_result.nfev)
        all_success = all_success and bool(discount_result.success)
        if np.isfinite(discount_result.fun) and float(discount_result.fun) <= best_nll:
            variance_discount = float(discount_result.x)
            best_nll = float(discount_result.fun)

    _, train_state = _unconditional_dynamic_predictions(
        train_target,
        train_transition,
        initial_state(),
        process_std,
        variance_discount,
        config,
        device,
    )
    validation_predictions, validation_state = _unconditional_dynamic_predictions(
        validation_target,
        validation_transition,
        train_state,
        process_std,
        variance_discount,
        config,
        device,
    )
    test_predictions, _ = _unconditional_dynamic_predictions(
        test_target,
        test_transition,
        validation_state,
        process_std,
        variance_discount,
        config,
        device,
    )
    diagnostics: dict[str, float | int | bool] = {
        "success": all_success,
        "evaluations": total_evaluations,
        "initial_process_std": float(initial_std),
        "optimized_process_std": float(process_std),
        "initial_variance_discount": float(initial_discount),
        "optimized_variance_discount": float(variance_discount),
        "initial_train_nll": float(initial_nll),
        "optimized_train_nll": float(best_nll),
    }
    return validation_predictions, test_predictions, diagnostics


def _three_split_dynamic_predictions(
    model: BayesianReturnModel,
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    validation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    config: RunConfig,
    device: torch.device,
) -> tuple[PredictionArrays, PredictionArrays, DynamicState]:
    train_inputs, train_target, train_transition = train
    validation_inputs, validation_target, validation_transition = validation
    test_inputs, test_target, test_transition = test
    initial = _initial_state(model, config, device)
    _, train_state = dynamic_predictions(
        model,
        train_inputs,
        train_target,
        train_transition,
        initial,
        config,
        device,
    )
    validation_predictions, validation_state = dynamic_predictions(
        model,
        validation_inputs,
        validation_target,
        validation_transition,
        train_state,
        config,
        device,
    )
    test_predictions, deployment_state = dynamic_predictions(
        model,
        test_inputs,
        test_target,
        test_transition,
        validation_state,
        config,
        device,
    )
    return validation_predictions, test_predictions, deployment_state


def _baseline_from_dict(value: Mapping[str, Any]) -> UnconditionalStudentT:
    expected = {"location", "scale", "degrees_of_freedom"}
    if set(value) != expected:
        raise ValueError("stored unconditional baseline is invalid")
    return UnconditionalStudentT(
        float(value["location"]),
        float(value["scale"]),
        float(value["degrees_of_freedom"]),
    )


def _rich_from_dict(value: Mapping[str, Any] | None) -> RichDiagnostics | None:
    if value is None:
        return None
    fields = {
        "anchors",
        "chronological_anchors",
        "candidate_pool",
        "encoder_parameters",
        "projection_rank",
        "projection_residual_ratio",
        "explained_ntk_fraction",
        "correction_min_eigenvalue",
        "correction_mean_eigenvalue",
        "correction_max_eigenvalue",
        "clipped_eigenvalues",
        "metric_condition_number",
    }
    if set(value) != fields:
        raise ValueError("stored Rich diagnostics are invalid")
    return RichDiagnostics(**dict(value))


def _progress_store(
    value: ProgressStore | str | Path | None,
) -> ProgressStore | None:
    if value is None or isinstance(value, ProgressStore):
        return value
    return ProgressStore(value)


def train_model(
    config: RunConfig,
    data: PreparedData,
    *,
    progress: ProgressStore | str | Path | None = None,
    resume: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    run_identity: Mapping[str, Any] | None = None,
) -> TrainingResult:
    """Train and evaluate the exact Rich-BLL dynamic Bayesian pipeline."""
    device = resolve_device(config.device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    if previous_threads != config.num_threads:
        torch.set_num_threads(config.num_threads)
    started = time.perf_counter()
    progress_store = _progress_store(progress)
    try:
        if resume and progress_store is None:
            raise ValueError("resume requires a progress store")
        train = _normalized_tensors(data.train, data)
        validation = _normalized_tensors(data.validation, data)
        test = _normalized_tensors(data.test, data)
        train_inputs, train_target, _ = train
        validation_inputs, validation_target, _ = validation
        test_inputs, test_target, _ = test

        if run_identity is None:
            from .progress import build_run_identity

            identity = build_run_identity(config, data)
        else:
            identity = dict(run_identity)
        resume_state = (
            None
            if progress_store is None
            else progress_store.prepare(identity, resume=resume)
        )
        manifest_elapsed = 0.0
        if progress_store is not None:
            manifest_elapsed = float(
                progress_store.read_manifest().get("elapsed_seconds", 0.0)
            )

        model = build_model(config).to(device)
        if resume_state is not None:
            saved_model = resume_state["model_state_dict"]
            if saved_model:
                model.load_state_dict(saved_model, strict=True)
            if resume_state["rng_state"]:
                restore_rng_state(resume_state["rng_state"])

        reporter = None
        if progress_store is not None or progress_callback is not None:
            reporter = _ProgressReporter(
                progress_store,
                identity,
                progress_callback,
                started=started,
                elapsed_offset=manifest_elapsed if resume_state is not None else 0.0,
            )
            if resume_state is not None:
                reporter.context.update(dict(resume_state["context"]))

        phase = "initial" if resume_state is None else str(resume_state["phase"])
        history: list[dict[str, float | str]] = (
            []
            if resume_state is None
            else copy.deepcopy(resume_state["history"])
        )
        if reporter is not None and phase in {"prepare", "initial"}:
            reporter.commit(model, history, "initial", 0, examples=0)
            phase = "initial"

        # A baseline boundary contains no trainable Bayesian state, but saving it
        # lets a resumed run avoid repeating a potentially long scalar search.
        baseline_done = phase not in {"prepare", "initial"}
        stored_context = reporter.context if reporter is not None else {}
        if baseline_done and "baseline" in stored_context:
            baseline = _baseline_from_dict(reporter.context["baseline"])
            dynamic_baseline_process = dict(
                reporter.context["dynamic_baseline_process"]
            )
        else:
            baseline = fit_unconditional_student_t(
                train_target.numpy(),
                prior_precision=config.prior_precision,
                variance_shape_prior=config.variance_shape_prior,
                variance_scale_prior=config.variance_scale_prior,
            )
            (
                dynamic_baseline_validation,
                dynamic_baseline_test,
                dynamic_baseline_process,
            ) = _fit_dynamic_unconditional_baseline(
                train,
                validation,
                test,
                config,
                device,
            )
            if reporter is not None:
                reporter.context.update(
                    {
                        "baseline": baseline.to_dict(),
                        "dynamic_baseline_process": dynamic_baseline_process,
                    }
                )
                reporter.commit(
                    model,
                    history,
                    "baselines",
                    0,
                    examples=len(train_target) + len(validation_target) + len(test_target),
                )
            phase = "baselines"

        if baseline_done and "baseline" in (reporter.context if reporter else {}):
            baseline = _baseline_from_dict(reporter.context["baseline"])
            dynamic_baseline_process = dict(
                reporter.context["dynamic_baseline_process"]
            )

        if baseline_done:
            process_std = float(dynamic_baseline_process["optimized_process_std"])
            variance_discount = float(
                dynamic_baseline_process["optimized_variance_discount"]
            )
            initial_baseline_state = initial_dynamic_state(
                1,
                config.prior_precision,
                config.variance_shape_prior,
                config.variance_scale_prior,
                dtype=torch.float64,
                device=device,
            )
            _, baseline_train_state = _unconditional_dynamic_predictions(
                train_target,
                train[2],
                initial_baseline_state,
                process_std,
                variance_discount,
                config,
                device,
            )
            dynamic_baseline_validation, validation_baseline_state = (
                _unconditional_dynamic_predictions(
                    validation_target,
                    validation[2],
                    baseline_train_state,
                    process_std,
                    variance_discount,
                    config,
                    device,
                )
            )
            dynamic_baseline_test, _ = _unconditional_dynamic_predictions(
                test_target,
                test[2],
                validation_baseline_state,
                process_std,
                variance_discount,
                config,
                device,
            )

        # 1. Exact collapsed static evidence gives a stable feature warm start.
        static_done = phase not in {
            "prepare",
            "initial",
            "baselines",
            "static_evidence",
        }
        if not static_done:
            train_static_stage(
                model,
                train_inputs,
                train_target,
                validation_inputs,
                validation_target,
                config,
                device,
                history,
                resume_state=(
                    resume_state if phase == "static_evidence" else None
                ),
                progress=reporter,
            )
            if reporter is not None:
                reporter.commit(
                    model,
                    history,
                    "static_complete",
                    config.static_epochs,
                    examples=len(train_inputs),
                )
            phase = "static_complete"

        # 2. Train the temporal representation on exact one-step predictive
        #    evidence while the feature metric is still the ordinary BLL metric.
        dynamic_done = phase not in {
            "prepare",
            "initial",
            "baselines",
            "static_evidence",
            "static_complete",
            "dynamic_prequential",
        }
        if not dynamic_done:
            best_epoch = train_dynamic_stage(
                model,
                train,
                validation,
                config,
                device,
                history,
                resume_state=(
                    resume_state if phase == "dynamic_prequential" else None
                ),
                progress=reporter,
            )
            if reporter is not None:
                reporter.context["best_epoch"] = best_epoch
                reporter.commit(
                    model,
                    history,
                    "dynamic_complete",
                    config.dynamic_epochs,
                    examples=len(train_target),
                    best_epoch=best_epoch,
                )
            phase = "dynamic_complete"
        else:
            best_epoch = int(
                (reporter.context if reporter else {}).get(
                    "best_epoch",
                    0 if resume_state is None else resume_state["best_epoch"],
                )
            )

        # 3. Optimize the standard dynamic BLL process scale on training only,
        #    then preserve all ordinary-BLL ablations before enriching features.
        standard_done = phase in {"standard_bll", "rich_bll", "final_evaluation"}
        if not standard_done:
            standard_process = optimize_dynamic_hyperparameters(
                model, train, config, device
            )
            condition_static_posterior(
                model,
                train_inputs,
                train_target,
                config,
                device,
            )
            model.clear_dynamic_state()
            if reporter is not None:
                reporter.context["standard_process"] = standard_process
                reporter.commit(
                    model,
                    history,
                    "standard_bll",
                    0,
                    examples=len(train_target),
                )
            phase = "standard_bll"
        else:
            standard_process = dict(
                (reporter.context if reporter else {})["standard_process"]
            )
        # Standard ablations always use the identity feature transform. A
        # resumed Rich boundary already has the fitted transform active, so
        # temporarily clear it and restore the exact transform afterward.
        rich_transform = None
        if bool(model.rich_fitted):
            rich_transform = model.rich_transform.detach().cpu().clone()
            model.clear_rich_transform()
        condition_static_posterior(
            model,
            train_inputs,
            train_target,
            config,
            device,
        )
        standard_static_validation = static_predictions(
            model,
            validation_inputs,
            validation_target,
            config.evidence_batch_size,
            device,
        )
        standard_static_test = static_predictions(
            model,
            test_inputs,
            test_target,
            config.evidence_batch_size,
            device,
        )
        standard_dynamic_validation, standard_dynamic_test, _ = (
            _three_split_dynamic_predictions(
                model,
                train,
                validation,
                test,
                config,
                device,
            )
        )
        if rich_transform is not None:
            model.set_rich_transform(rich_transform)
            condition_static_posterior(
                model,
                train_inputs,
                train_target,
                config,
                device,
            )

        rich_diagnostics = None
        process_optimization: dict[str, Any] = {
            "dynamic_unconditional": dynamic_baseline_process,
            "standard_bll": standard_process,
        }
        rich_done = phase in {"rich_bll", "final_evaluation"}
        if config.rich_enabled and config.rich_strength > 0.0 and not rich_done:
            # Rich-BLL must be estimated after the encoder is final. No encoder
            # update occurs after this point, so the eNTK projection cannot go stale.
            model.clear_rich_transform()
            condition_static_posterior(
                model,
                train_inputs,
                train_target,
                config,
                device,
            )
            rich_diagnostics = fit_rich_transform(
                model,
                train_inputs,
                anchors=config.rich_anchors,
                anchor_pool_multiplier=config.rich_anchor_pool_multiplier,
                ridge=config.rich_ridge,
                strength=config.rich_strength,
                jitter=config.rich_jitter,
                max_condition_number=config.rich_max_condition_number,
            )
            condition_static_posterior(
                model,
                train_inputs,
                train_target,
                config,
                device,
            )
            rich_process = optimize_dynamic_hyperparameters(
                model,
                train,
                config,
                device,
            )
            process_optimization["rich_bll"] = rich_process
            condition_static_posterior(
                model,
                train_inputs,
                train_target,
                config,
                device,
            )
            if reporter is not None:
                reporter.context["rich_diagnostics"] = rich_diagnostics.to_dict()
                reporter.context["rich_process"] = rich_process
                reporter.commit(
                    model,
                    history,
                    "rich_bll",
                    0,
                    examples=len(train_target),
                )
            phase = "rich_bll"
        elif rich_done:
            rich_diagnostics = _rich_from_dict(
                (reporter.context if reporter else {}).get("rich_diagnostics")
            )
            if rich_diagnostics is not None:
                process_optimization["rich_bll"] = dict(
                    (reporter.context if reporter else {})["rich_process"]
                )
        elif reporter is not None:
            reporter.context["rich_diagnostics"] = None
            reporter.commit(
                model,
                history,
                "rich_bll",
                0,
                examples=len(train_target),
            )
            phase = "rich_bll"

        rich_static_validation = static_predictions(
            model,
            validation_inputs,
            validation_target,
            config.evidence_batch_size,
            device,
        )
        rich_static_test = static_predictions(
            model,
            test_inputs,
            test_target,
            config.evidence_batch_size,
            device,
        )
        final_validation, final_test, deployment_state = (
            _three_split_dynamic_predictions(
                model,
                train,
                validation,
                test,
                config,
                device,
            )
        )

        validation_result = evaluate_predictions(
            final_validation,
            data.normalizer,
            config,
            baseline=baseline,
            dynamic_baseline_predictions=dynamic_baseline_validation,
            standard_static_predictions=standard_static_validation,
            standard_dynamic_predictions=standard_dynamic_validation,
            rich_static_predictions=rich_static_validation,
            include_threshold_sweep=True,
        )
        test_result = evaluate_predictions(
            final_test,
            data.normalizer,
            config,
            baseline=baseline,
            dynamic_baseline_predictions=dynamic_baseline_test,
            standard_static_predictions=standard_static_test,
            standard_dynamic_predictions=standard_dynamic_test,
            rich_static_predictions=rich_static_test,
            include_threshold_sweep=False,
        )
        model.set_dynamic_state(deployment_state)
        if reporter is not None and phase != "final_evaluation":
            reporter.commit(
                model,
                history,
                "final_evaluation",
                0,
                examples=len(train_target) + len(validation_target) + len(test_target),
            )
        model.to("cpu")
        return TrainingResult(
            model=model,
            config=config,
            data=data,
            baseline=baseline,
            rich=rich_diagnostics,
            process_optimization=process_optimization,
            validation=validation_result,
            test=test_result,
            history=tuple(copy.deepcopy(history)),
            best_epoch=best_epoch,
            duration_seconds=time.perf_counter() - started,
        )
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)
