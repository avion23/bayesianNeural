"""Deterministic optimization for the canonical Bayesian return model."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from typing import Any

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
    fit_calibration_scale,
    predictive_nll,
)
from .model import BayesianReturnModel
from .probability import kl_warmup, student_t_expected_nll_upper_bound


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: BayesianReturnModel
    config: RunConfig
    data: PreparedData
    calibration_scale: float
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
            "calibration_scale": self.calibration_scale,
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
        prior_std=config.prior_std,
        posterior_std_init=config.posterior_std_init,
        student_t_df=config.student_t_df,
        minimum_scale=config.minimum_scale,
    )


def _tensor_dataset(split: ExampleSplit, data: PreparedData) -> TensorDataset:
    inputs = data.normalizer.normalize_inputs(split.inputs)
    targets = data.normalizer.normalize_targets(split.targets)
    return TensorDataset(
        torch.from_numpy(inputs),
        torch.from_numpy(targets),
    )


def _loaders(
    data: PreparedData,
    config: RunConfig,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(config.seed)
    common = {
        "batch_size": config.batch_size,
        "num_workers": config.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": config.workers > 0,
    }
    train = DataLoader(
        _tensor_dataset(data.train, data),
        shuffle=True,
        generator=generator,
        **common,
    )
    validation = DataLoader(
        _tensor_dataset(data.validation, data),
        shuffle=False,
        **common,
    )
    test = DataLoader(
        _tensor_dataset(data.test, data),
        shuffle=False,
        **common,
    )
    return train, validation, test


def _optimizer(model: BayesianReturnModel, config: RunConfig) -> torch.optim.Optimizer:
    posterior_parameters = list(model.location_head.parameters())
    posterior_ids = {id(parameter) for parameter in posterior_parameters}
    point_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in posterior_ids
    ]
    return torch.optim.AdamW(
        [
            {"params": posterior_parameters, "weight_decay": 0.0},
            {"params": point_parameters, "weight_decay": config.weight_decay},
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


def _training_step(
    model: BayesianReturnModel,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    target: torch.Tensor,
    dataset_size: int,
    beta: float,
    gradient_clip: float,
) -> tuple[float, float, float]:
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    optimizer.zero_grad(set_to_none=True)
    output = model(inputs)
    data_loss = student_t_expected_nll_upper_bound(
        output.location,
        output.conditional_scale,
        output.degrees_of_freedom,
        target.reshape(-1),
        output.location_variance,
    )
    objective = data_loss + beta * output.kl_divergence / dataset_size
    if not torch.isfinite(objective):
        raise FloatingPointError(
            "non-finite objective: "
            f"total={float(objective.detach())}, "
            f"data={float(data_loss.detach())}, "
            f"kl={float(output.kl_divergence.detach())}, beta={beta}"
        )
    objective.backward()
    if gradient_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip, error_if_nonfinite=True
        )
    else:
        _assert_finite_gradients(model)
    optimizer.step()
    return (
        float(objective.detach()),
        float(data_loss.detach()),
        float(output.kl_divergence.detach()),
    )


def train_model(config: RunConfig, data: PreparedData) -> TrainingResult:
    """Train in memory, calibrate on validation, and evaluate once on test."""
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
        train_loader, validation_loader, test_loader = _loaders(
            data, config, device
        )
        baseline = fit_unconditional_student_t(
            data.normalizer.normalize_targets(data.train.targets),
            config.student_t_df,
        )
        model = build_model(config).to(device)
        optimizer = _optimizer(model, config)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(2, config.patience // 3)
        )

        history: list[dict[str, float]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_validation_nll = float("inf")
        best_epoch = 0
        stale = 0
        train_count = len(train_loader.dataset)

        for epoch in range(1, config.epochs + 1):
            model.train()
            beta = kl_warmup(
                epoch, config.beta_warmup_epochs, config.beta_schedule
            )
            weighted_objective = 0.0
            weighted_data_loss = 0.0
            samples = 0
            last_kl = 0.0

            for inputs, target in train_loader:
                inputs = inputs.to(device, non_blocking=device.type == "cuda")
                target = target.to(device, non_blocking=device.type == "cuda")
                objective, data_loss, last_kl = _training_step(
                    model,
                    optimizer,
                    inputs,
                    target,
                    train_count,
                    beta,
                    config.gradient_clip,
                )
                batch = int(target.numel())
                weighted_objective += objective * batch
                weighted_data_loss += data_loss * batch
                samples += batch

            validation_predictions = collect_predictions(
                model, validation_loader, device
            )
            validation_nll = predictive_nll(validation_predictions)
            scheduler.step(validation_nll)
            history.append(
                {
                    "epoch": float(epoch),
                    "beta": beta,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "train_objective": weighted_objective / samples,
                    "train_data_loss": weighted_data_loss / samples,
                    "kl_divergence": last_kl,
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

        validation_predictions = collect_predictions(
            model, validation_loader, device
        )
        calibration_scale, _ = fit_calibration_scale(validation_predictions)
        validation = evaluate_predictions(
            validation_predictions,
            data.normalizer,
            config,
            calibration_scale=calibration_scale,
            include_threshold_sweep=True,
            baseline=baseline,
        )
        test_predictions = collect_predictions(model, test_loader, device)
        test = evaluate_predictions(
            test_predictions,
            data.normalizer,
            config,
            calibration_scale=calibration_scale,
            include_threshold_sweep=False,
            baseline=baseline,
        )
        model.to("cpu")
        duration = time.perf_counter() - started
        return TrainingResult(
            model=model,
            config=config,
            data=data,
            calibration_scale=calibration_scale,
            baseline=baseline,
            validation=validation,
            test=test,
            history=tuple(copy.deepcopy(history)),
            best_epoch=best_epoch,
            duration_seconds=duration,
        )
    finally:
        torch.use_deterministic_algorithms(previous_determinism)
