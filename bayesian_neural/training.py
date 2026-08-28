"""Exact-evidence training for the collapsed Bayesian neural-linear model."""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .baseline import UnconditionalStudentT, fit_unconditional_student_t
from .config import RunConfig
from .data import FEATURE_NAMES, ExampleSplit, PreparedData
from .evaluation import (
    EvaluationResult,
    collect_predictions,
    evaluate_predictions,
    predictive_nll,
)
from .model import BayesianReturnModel
from .probability import (
    normal_inverse_gamma_negative_log_evidence,
    solve_normal_inverse_gamma_posterior,
)


@dataclass(frozen=True, slots=True)
class SufficientStatistics:
    gram: torch.Tensor
    information: torch.Tensor
    weighted_target_square: torch.Tensor
    log_relative_variance_determinant: torch.Tensor
    noise_log_square: torch.Tensor
    sample_count: int

    def posterior_precision(
        self,
        prior_precision: torch.Tensor,
    ) -> torch.Tensor:
        if prior_precision.shape != (self.gram.shape[0],):
            raise ValueError("prior precision has the wrong shape")
        return self.gram + torch.diag(prior_precision)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: BayesianReturnModel
    config: RunConfig
    data: PreparedData
    baseline: UnconditionalStudentT
    validation: EvaluationResult
    test: EvaluationResult
    history: tuple[dict[str, float], ...]
    best_epoch: int
    duration_seconds: float

    def summary(self) -> dict[str, Any]:
        return {
            "best_epoch": self.best_epoch,
            "duration_seconds": self.duration_seconds,
            "unconditional_baseline": self.baseline.to_dict(),
            "model_parameters": self.model.count_parameters(),
            "posterior": self.model.posterior_diagnostics(),
            "validation": self.validation.metrics,
            "test": self.test.metrics,
        }


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return device


def build_model(config: RunConfig) -> BayesianReturnModel:
    return BayesianReturnModel(
        window_size=config.window_size,
        num_features=len(FEATURE_NAMES),
        hidden_sizes=config.hidden_sizes,
        activation=config.activation,
        prior_precision_init=config.prior_precision_init,
        minimum_relative_noise_std=config.minimum_relative_noise_std,
    )


def _tensor_dataset(split: ExampleSplit, data: PreparedData) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(data.normalizer.normalize_inputs(split.inputs)),
        torch.from_numpy(data.normalizer.normalize_targets(split.targets)),
    )


def _loader(
    split: ExampleSplit,
    data: PreparedData,
    config: RunConfig,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        _tensor_dataset(split, data),
        batch_size=config.evidence_batch_size,
        shuffle=False,
        num_workers=config.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.workers > 0,
    )


def _statistics_dtype(device: torch.device) -> torch.dtype:
    # MPS currently lacks reliable float64 linear algebra.  The posterior is
    # small, so CPU/CUDA use float64 sufficient statistics by default.
    return torch.float32 if device.type == "mps" else torch.float64


@torch.no_grad()
def collect_sufficient_statistics(
    model: BayesianReturnModel,
    loader: Iterable,
    device: torch.device,
) -> SufficientStatistics:
    """Accumulate the exact conjugate sufficient statistics in one pass."""
    dimension = model.posterior_dimension
    dtype = _statistics_dtype(device)
    gram = torch.zeros((dimension, dimension), dtype=dtype, device=device)
    information = torch.zeros(dimension, dtype=dtype, device=device)
    weighted_target_square = torch.zeros((), dtype=dtype, device=device)
    log_relative_variance_determinant = torch.zeros(
        (), dtype=dtype, device=device
    )
    noise_log_square = torch.zeros((), dtype=dtype, device=device)
    sample_count = 0

    was_training = model.training
    model.eval()
    try:
        for inputs, target in loader:
            inputs = inputs.to(device, non_blocking=device.type == "cuda")
            target = target.to(
                device,
                non_blocking=device.type == "cuda",
            ).reshape(-1)
            design, relative_noise_std, _ = model.design_and_noise(inputs)
            design = design.to(dtype)
            target = target.to(dtype)
            relative_noise_std = relative_noise_std.to(dtype)
            inverse_relative_variance = relative_noise_std.square().reciprocal()
            weighted_design = inverse_relative_variance.unsqueeze(1) * design
            gram.add_(design.T @ weighted_design)
            information.add_(
                design.T @ (inverse_relative_variance * target)
            )
            weighted_target_square.add_(
                torch.sum(inverse_relative_variance * target.square())
            )
            log_relative_noise = torch.log(relative_noise_std)
            log_relative_variance_determinant.add_(
                2.0 * log_relative_noise.sum()
            )
            noise_log_square.add_(log_relative_noise.square().sum())
            sample_count += int(target.numel())
    finally:
        model.train(was_training)

    if sample_count == 0:
        raise ValueError("cannot condition on an empty dataset")
    return SufficientStatistics(
        gram,
        information,
        weighted_target_square,
        log_relative_variance_determinant,
        noise_log_square,
        sample_count,
    )


def _effective_prior_precision(
    model: BayesianReturnModel,
    config: RunConfig,
) -> torch.Tensor:
    return model.prior_precision() + model.raw_prior_precision.new_tensor(
        config.posterior_jitter
    )


@torch.no_grad()
def condition_exact_posterior(
    model: BayesianReturnModel,
    statistics: SufficientStatistics,
    config: RunConfig,
) -> float:
    prior_precision = _effective_prior_precision(model, config).to(
        statistics.gram.dtype
    )
    precision = statistics.posterior_precision(prior_precision)
    posterior = solve_normal_inverse_gamma_posterior(
        precision,
        statistics.information,
        statistics.weighted_target_square,
        statistics.log_relative_variance_determinant,
        prior_precision,
        config.variance_shape_prior,
        config.variance_scale_prior,
        statistics.sample_count,
    )
    model.set_posterior(
        posterior.mean,
        posterior.precision_cholesky,
        posterior.variance_shape,
        posterior.variance_scale,
    )
    return float(posterior.negative_log_evidence)


def _evidence_statistic_gradients(
    model: BayesianReturnModel,
    statistics: SufficientStatistics,
    config: RunConfig,
) -> tuple[float, tuple[torch.Tensor, ...], torch.Tensor]:
    """Differentiate exact evidence with respect to additive statistics."""
    gram = statistics.gram.detach().requires_grad_(True)
    information = statistics.information.detach().requires_grad_(True)
    target_square = statistics.weighted_target_square.detach().requires_grad_(True)
    logdet = (
        statistics.log_relative_variance_determinant.detach().requires_grad_(True)
    )
    noise_penalty = statistics.noise_log_square.detach().requires_grad_(True)

    prior_precision = _effective_prior_precision(model, config).to(gram.dtype)
    precision = gram + torch.diag(prior_precision)
    negative_log_evidence = normal_inverse_gamma_negative_log_evidence(
        precision,
        information,
        target_square,
        logdet,
        prior_precision,
        config.variance_shape_prior,
        config.variance_scale_prior,
        statistics.sample_count,
    )
    objective = negative_log_evidence / statistics.sample_count
    if config.noise_log_regularization > 0.0:
        objective = objective + (
            config.noise_log_regularization
            * noise_penalty
            / statistics.sample_count
        )
    if config.prior_log_regularization > 0.0:
        reference = prior_precision.new_tensor(
            math.log(config.prior_precision_init)
        )
        objective = objective + config.prior_log_regularization * (
            (torch.log(prior_precision) - reference).square().mean()
        )

    gradients = torch.autograd.grad(
        objective,
        (
            gram,
            information,
            target_square,
            logdet,
            noise_penalty,
            model.raw_prior_precision,
        ),
        allow_unused=False,
    )
    statistic_gradients = tuple(value.detach() for value in gradients[:-1])
    return float(objective.detach()), statistic_gradients, gradients[-1].detach()


def _backpropagate_statistic_gradients(
    model: BayesianReturnModel,
    loader: Iterable,
    device: torch.device,
    statistic_gradients: tuple[torch.Tensor, ...],
    prior_gradient: torch.Tensor,
    statistics_dtype: torch.dtype,
) -> None:
    """Replay chunks and apply the exact evidence VJP with bounded memory."""
    g_gram, g_information, g_target_square, g_logdet, g_noise_penalty = (
        statistic_gradients
    )
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=device.type == "cuda")
        target = target.to(
            device,
            non_blocking=device.type == "cuda",
        ).reshape(-1)
        design, relative_noise_std, _ = model.design_and_noise(inputs)
        design = design.to(statistics_dtype)
        target = target.to(statistics_dtype)
        relative_noise_std = relative_noise_std.to(statistics_dtype)
        inverse_relative_variance = relative_noise_std.square().reciprocal()
        local_gram = design.T @ (
            inverse_relative_variance.unsqueeze(1) * design
        )
        local_information = design.T @ (
            inverse_relative_variance * target
        )
        local_target_square = torch.sum(
            inverse_relative_variance * target.square()
        )
        local_log_noise = torch.log(relative_noise_std)
        local_logdet = 2.0 * local_log_noise.sum()
        local_noise_penalty = local_log_noise.square().sum()

        surrogate = (
            (g_gram.to(local_gram) * local_gram).sum()
            + (g_information.to(local_information) * local_information).sum()
            + g_target_square.to(local_target_square) * local_target_square
            + g_logdet.to(local_logdet) * local_logdet
            + g_noise_penalty.to(local_noise_penalty) * local_noise_penalty
        )
        surrogate.backward()

    model.raw_prior_precision.grad = prior_gradient.to(
        model.raw_prior_precision
    ).reshape_as(model.raw_prior_precision)


def _optimizer(
    model: BayesianReturnModel,
    config: RunConfig,
) -> torch.optim.Optimizer:
    prior = [model.raw_prior_precision]
    prior_ids = {id(value) for value in prior}
    point = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in prior_ids
    ]
    return torch.optim.AdamW(
        [
            {"params": point, "weight_decay": config.weight_decay},
            {"params": prior, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )


def _assert_finite_gradients(model: BayesianReturnModel) -> None:
    invalid = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    if invalid:
        raise FloatingPointError(
            "non-finite gradients in: " + ", ".join(invalid[:8])
        )


def train_model(config: RunConfig, data: PreparedData) -> TrainingResult:
    """Train by exact marginal likelihood and evaluate once on held-out test."""
    device = resolve_device(config.device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    previous_determinism = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    try:
        train_loader = _loader(data.train, data, config, device)
        validation_loader = _loader(data.validation, data, config, device)
        test_loader = _loader(data.test, data, config, device)
        baseline = fit_unconditional_student_t(
            data.normalizer.normalize_targets(data.train.targets),
            prior_precision=config.prior_precision_init,
            variance_shape_prior=config.variance_shape_prior,
            variance_scale_prior=config.variance_scale_prior,
        )
        model = build_model(config).to(device)
        optimizer = _optimizer(model, config)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(2, config.patience // 3),
        )

        history: list[dict[str, float]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_validation_nll = float("inf")
        best_epoch = 0
        stale = 0
        statistics_dtype = _statistics_dtype(device)

        for epoch in range(1, config.epochs + 1):
            model.train()
            model.clear_posterior(
                config.variance_shape_prior,
                config.variance_scale_prior,
            )
            statistics = collect_sufficient_statistics(
                model,
                train_loader,
                device,
            )
            objective, gradients, prior_gradient = (
                _evidence_statistic_gradients(model, statistics, config)
            )
            optimizer.zero_grad(set_to_none=True)
            _backpropagate_statistic_gradients(
                model,
                train_loader,
                device,
                gradients,
                prior_gradient,
                statistics_dtype,
            )
            if config.gradient_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.gradient_clip,
                    error_if_nonfinite=True,
                )
            else:
                _assert_finite_gradients(model)
            optimizer.step()

            updated_statistics = collect_sufficient_statistics(
                model,
                train_loader,
                device,
            )
            train_nle = condition_exact_posterior(
                model,
                updated_statistics,
                config,
            )
            validation_predictions = collect_predictions(
                model,
                validation_loader,
                device,
            )
            validation_nll = predictive_nll(validation_predictions)
            scheduler.step(validation_nll)
            prior_precision = model.prior_precision().detach()
            history.append(
                {
                    "epoch": float(epoch),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "negative_log_evidence_per_sample": train_nle
                    / updated_statistics.sample_count,
                    "optimization_objective": objective,
                    "prior_precision_min": float(prior_precision.min()),
                    "prior_precision_mean": float(prior_precision.mean()),
                    "prior_precision_max": float(prior_precision.max()),
                    "validation_nll": validation_nll,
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
            if epoch >= config.minimum_epochs and stale >= config.patience:
                break

        if best_state is None:
            raise RuntimeError("training produced no checkpoint candidate")
        model.load_state_dict(best_state, strict=True)
        model.to(device)
        final_statistics = collect_sufficient_statistics(
            model,
            train_loader,
            device,
        )
        condition_exact_posterior(model, final_statistics, config)

        validation_predictions = collect_predictions(
            model,
            validation_loader,
            device,
        )
        validation = evaluate_predictions(
            validation_predictions,
            data.normalizer,
            config,
            include_threshold_sweep=True,
            baseline=baseline,
        )
        test_predictions = collect_predictions(model, test_loader, device)
        test = evaluate_predictions(
            test_predictions,
            data.normalizer,
            config,
            include_threshold_sweep=False,
            baseline=baseline,
        )
        model.to("cpu")
        return TrainingResult(
            model=model,
            config=config,
            data=data,
            baseline=baseline,
            validation=validation,
            test=test,
            history=tuple(copy.deepcopy(history)),
            best_epoch=best_epoch,
            duration_seconds=time.perf_counter() - started,
        )
    finally:
        torch.use_deterministic_algorithms(previous_determinism)
