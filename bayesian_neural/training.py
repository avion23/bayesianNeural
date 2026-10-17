"""One epoch-based training path for the analytical diagonal Gaussian BNN."""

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

from .baseline import (
    HarRvOls,
    UnconditionalGaussian,
    fit_har_rv,
    fit_unconditional_gaussian,
)
from .config import RunConfig
from .data import ExampleSplit, PreparedData
from .evaluation import (
    EvaluationResult,
    PredictionArrays,
    evaluate_predictions,
    predictive_nll,
)
from .model import BayesianReturnModel
from .probability import gaussian_nll
from .progress import (
    ProgressStore,
    build_run_identity,
    capture_rng_state,
    clone_state_dict,
    cpu_tree,
    restore_rng_state,
)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: BayesianReturnModel
    config: RunConfig
    data: PreparedData
    baseline: UnconditionalGaussian
    validation: EvaluationResult
    test: EvaluationResult
    history: tuple[dict[str, float | str], ...]
    best_epoch: int
    duration_seconds: float
    # Test-split HAR-RV baseline metrics; populated only for the
    # log_realized_volatility target mode.
    har_baseline: EvaluationResult | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "target_mode": self.config.target_mode,
            "best_epoch": self.best_epoch,
            "duration_seconds": self.duration_seconds,
            "unconditional_baseline": self.baseline.to_dict(),
            "har_baseline": (
                None if self.har_baseline is None else self.har_baseline.metrics
            ),
            "model_parameters": self.model.count_parameters(),
            "model": self.model.diagnostics(),
            "validation": self.validation.metrics,
            "test": self.test.metrics,
        }


def _validate_progress_model(model: BayesianReturnModel) -> None:
    model.validate()
    for name, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(
                f"non-finite model state at progress boundary: {name}"
            )


class _ProgressReporter:
    """Turn completed epochs into atomic state and ordinary JSON events."""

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

    def commit(
        self,
        model: BayesianReturnModel,
        history: list[dict[str, float | str]],
        phase: str,
        epoch: int,
        *,
        examples: int,
        optimizer: torch.optim.Optimizer | None = None,
        best_state: Mapping[str, torch.Tensor] | None = None,
        best_metric: float | None = None,
        best_epoch: int = 0,
        stale_count: int = 0,
    ) -> None:
        _validate_progress_model(model)
        now = time.perf_counter()
        step_seconds = max(0.0, now - self.last_boundary)
        elapsed = self.elapsed_offset + max(0.0, now - self.started)
        rate = float(examples) / step_seconds if examples and step_seconds else 0.0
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
                    None
                    if optimizer is None
                    else cpu_tree(copy.deepcopy(optimizer.state_dict()))
                ),
                "best_state": None
                if best_state is None
                else clone_state_dict(best_state),
                "best_metric": best_metric,
                "best_epoch": int(best_epoch),
                "stale_count": int(stale_count),
                "history": copy.deepcopy(history),
                "rng_state": capture_rng_state(),
                "context": {},
            }
            self.store.save_state(
                state,
                elapsed_seconds=elapsed,
                last_step_seconds=step_seconds,
                examples_per_second=rate,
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
                "examples_per_second": rate,
            }
        self.last_boundary = now
        if self.callback is not None:
            self.callback(dict(event))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def build_model(
    config: RunConfig,
    *,
    concept_priors: Mapping[int, torch.Tensor] | None = None,
    concept_prior_stds: Mapping[int, torch.Tensor] | None = None,
) -> BayesianReturnModel:
    """Build the fixed model; optional concept priors pass through unchanged.

    The default (``None``) path is untouched: zero-mean scalar-std priors on
    every layer.
    """
    return BayesianReturnModel(
        window_size=config.window_size,
        num_features=config.resolved_input_features,
        prior_std=config.prior_std,
        rho_init=config.rho_init,
        variance_floor=config.variance_floor,
        hidden_sizes=tuple(config.hidden_sizes),
        variance_skip=tuple(config.variance_skip_channels),
        concept_priors=None if concept_priors is None else dict(concept_priors),
        concept_prior_stds=(
            None if concept_prior_stds is None else dict(concept_prior_stds)
        ),
    )


def _normalized_tensors(
    split: ExampleSplit,
    data: PreparedData,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(data.normalizer.normalize_inputs(split.inputs)),
        torch.from_numpy(data.normalizer.normalize_targets(split.targets)),
    )


def _ranges(count: int, size: int) -> Iterable[tuple[int, int]]:
    for start in range(0, count, size):
        yield start, min(count, start + size)


def kl_weight_for_epoch(config: RunConfig, epoch: int) -> float:
    if config.kl_warmup_epochs == 0:
        return config.kl_weight
    return config.kl_weight * min(1.0, epoch / config.kl_warmup_epochs)


@torch.no_grad()
def predict_split(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> PredictionArrays:
    if len(inputs) == 0:
        raise ValueError("cannot predict an empty split")
    was_training = model.training
    model.eval()
    values = {name: [] for name in ("location", "aleatoric", "epistemic", "total")}
    try:
        for start, end in _ranges(len(inputs), batch_size):
            output = model.predict(inputs[start:end].to(device))
            values["location"].append(output.mean.cpu())
            values["aleatoric"].append(output.aleatoric_variance.cpu())
            values["epistemic"].append(output.epistemic_variance.cpu())
            values["total"].append(output.total_variance.cpu())
    finally:
        model.train(was_training)
    return PredictionArrays(
        torch.cat(values["location"]).numpy(),
        torch.cat(values["aleatoric"]).numpy(),
        torch.cat(values["epistemic"]).numpy(),
        torch.cat(values["total"]).numpy(),
        target.detach().cpu().numpy(),
    )


def _optimizer(model: BayesianReturnModel, config: RunConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def _clip_gradients(model: BayesianReturnModel, clip: float) -> None:
    if clip > 0.0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), clip, error_if_nonfinite=True
        )
        return
    invalid = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    if invalid:
        raise FloatingPointError("non-finite gradients in: " + ", ".join(invalid))


def train_epoch(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    config: RunConfig,
    epoch: int,
    device: torch.device,
) -> tuple[float, float, float]:
    """Run one chronological mini-batch epoch and return NLL, KL, objective."""
    model.train()
    total_examples = len(target)
    beta = kl_weight_for_epoch(config, epoch)
    total_nll = 0.0
    total_kl = 0.0
    total_objective = 0.0
    ranges = tuple(_ranges(total_examples, config.batch_size))
    for start, end in ranges:
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs[start:end].to(device))
        batch_target = target[start:end].to(device)
        batch_nll = gaussian_nll(output.mean, output.total_variance, batch_target)
        likelihood_weight = (end - start) / total_examples
        kl = model.kl_divergence()
        loss = batch_nll + beta * kl / total_examples
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite objective at epoch {epoch}")
        loss.backward()
        _clip_gradients(model, config.gradient_clip)
        optimizer.step()
        total_nll += likelihood_weight * float(batch_nll.detach())
        total_kl += likelihood_weight * float(kl.detach())
        total_objective += likelihood_weight * float(loss.detach())
    return total_nll, total_kl, total_objective


def _progress_store(value: ProgressStore | str | Path | None) -> ProgressStore | None:
    if value is None or isinstance(value, ProgressStore):
        return value
    return ProgressStore(value)


def train_model(
    config: RunConfig,
    data: PreparedData,
    *,
    close: np.ndarray | None = None,
    progress: ProgressStore | str | Path | None = None,
    resume: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    run_identity: Mapping[str, Any] | None = None,
    concept_priors: Mapping[int, torch.Tensor] | None = None,
    concept_prior_stds: Mapping[int, torch.Tensor] | None = None,
) -> TrainingResult:
    """Train one model, select by validation Gaussian NLL, then test once.

    Selection uses the chronological tail of the validation split covering
    ``config.selection_val_tail_fraction`` of it (the default 1.0 selects
    on the full split and is bitwise identical to the historical path).
    Reported validation/test metrics always cover the full splits.

    ``close`` is the raw close series the prepared data was built from; it is
    required for the ``log_realized_volatility`` target mode so the HAR-RV
    baseline can be fitted on the same train anchors and evaluated on the
    same test anchors as the model.

    ``concept_priors`` / ``concept_prior_stds`` optionally attach informative
    weight-prior means and elementwise prior scales to hidden layers (see
    ``BayesianReturnModel``); both default to ``None`` for the unchanged
    zero-mean path. They are not part of ``RunConfig`` and are not covered by
    progress-store resume identities, so callers using them must not resume.
    """
    store = _progress_store(progress)
    if resume and store is None:
        raise ValueError("resume requires a progress store")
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
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        validation_inputs, validation_target = _normalized_tensors(
            data.validation, data
        )
        test_inputs, test_target = _normalized_tensors(data.test, data)
        # Selection tensors: the chronological tail of the (chronologically
        # ordered) validation split -- the last ceil(fraction * N_val)
        # examples.  For the default fraction of 1.0 the slice is the full
        # arrays, so every per-epoch selection decision is bitwise identical
        # to the historical full-validation NLL path.  Final reported
        # validation metrics below always use the full split.
        tail_count = len(validation_target)
        if config.selection_val_tail_fraction < 1.0:
            tail_count = int(math.ceil(config.selection_val_tail_fraction * tail_count))
        selection_inputs = validation_inputs[len(validation_inputs) - tail_count :]
        selection_target = validation_target[len(validation_target) - tail_count :]
        identity = (
            dict(run_identity)
            if run_identity is not None
            else build_run_identity(config, data)
        )
        resume_state = None if store is None else store.prepare(identity, resume=resume)
        manifest_elapsed = 0.0
        if store is not None and resume_state is not None:
            manifest_elapsed = float(store.read_manifest().get("elapsed_seconds", 0.0))

        model = build_model(
            config,
            concept_priors=concept_priors,
            concept_prior_stds=concept_prior_stds,
        ).to(device)
        optimizer = _optimizer(model, config)
        history: list[dict[str, float | str]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        phase = "training"
        start_epoch = 1
        if resume_state is not None and resume_state["phase"] == "prepare":
            resume_state = None
        if resume_state is not None:
            phase = str(resume_state["phase"])
            if phase not in {"training", "final"}:
                raise ValueError("progress belongs to an unsupported training phase")
            if resume_state["model_state_dict"]:
                model.load_state_dict(resume_state["model_state_dict"], strict=True)
            if resume_state["optimizer_state_dict"] is not None:
                optimizer.load_state_dict(resume_state["optimizer_state_dict"])
            if resume_state["best_state"] is not None:
                best_state = clone_state_dict(resume_state["best_state"])
            if resume_state["best_metric"] is not None:
                best_metric = float(resume_state["best_metric"])
            best_epoch = int(resume_state["best_epoch"])
            stale = int(resume_state["stale_count"])
            history = copy.deepcopy(resume_state["history"])
            restore_rng_state(resume_state["rng_state"])
            start_epoch = int(resume_state["epoch"]) + 1

        reporter = None
        if store is not None or progress_callback is not None:
            reporter = _ProgressReporter(
                store,
                identity,
                progress_callback,
                started=started,
                elapsed_offset=manifest_elapsed,
            )
        if reporter is not None and resume_state is None:
            reporter.commit(
                model, history, "training", 0, examples=0, optimizer=optimizer
            )

        baseline = fit_unconditional_gaussian(train_target.numpy())
        har_baseline: HarRvOls | None = None
        if config.target_mode == "log_realized_volatility":
            if close is None:
                raise ValueError(
                    "log_realized_volatility requires the raw close series "
                    "for the HAR-RV baseline"
                )
            har_baseline = fit_har_rv(
                close,
                horizon=config.horizon,
                anchors=data.train.end_bar,
                targets=train_target.numpy(),
            )
        if phase != "final" and (
            stale < config.patience or start_epoch - 1 < config.min_epochs
        ):
            for epoch in range(start_epoch, config.epochs + 1):
                train_nll, kl_value, objective = train_epoch(
                    model,
                    train_inputs,
                    train_target,
                    optimizer,
                    config,
                    epoch,
                    device,
                )
                model.reset_clamp_stats()
                # The per-epoch pass covers the selection tensors (full
                # validation split by default, its chronological tail when
                # ``selection_val_tail_fraction`` < 1).  The recorded
                # ``validation_nll`` is the selection metric that drives the
                # best-epoch and early-stopping decisions.
                selection_predictions = predict_split(
                    model,
                    selection_inputs,
                    selection_target,
                    config.batch_size,
                    device,
                )
                clamp = model.clamp_stats
                selection_nll = predictive_nll(selection_predictions)
                beta = kl_weight_for_epoch(config, epoch)
                history.append(
                    {
                        "stage": "training",
                        "epoch": float(epoch),
                        "train_nll": train_nll,
                        "objective": objective,
                        "kl": kl_value,
                        "kl_weight": beta,
                        "validation_nll": selection_nll,
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "log_variance_clamp_fraction": (
                            clamp.log_variance_max_clamp_fraction
                        ),
                        "variance_floor_clamp_fraction": clamp.variance_floor_fraction,
                    }
                )
                if selection_nll < best_metric:
                    best_metric = selection_nll
                    best_epoch = epoch
                    stale = 0
                    best_state = clone_state_dict(model.state_dict())
                else:
                    stale += 1
                if reporter is not None:
                    reporter.commit(
                        model,
                        history,
                        "training",
                        epoch,
                        examples=len(train_target),
                        optimizer=optimizer,
                        best_state=best_state,
                        best_metric=best_metric,
                        best_epoch=best_epoch,
                        stale_count=stale,
                    )
                if epoch >= config.min_epochs and stale >= config.patience:
                    break

        if best_state is None:
            best_state = clone_state_dict(model.state_dict())
            if best_epoch == 0:
                best_epoch = max(0, min(config.epochs, start_epoch - 1))
        model.load_state_dict(best_state, strict=True)
        validation_predictions = predict_split(
            model, validation_inputs, validation_target, config.batch_size, device
        )
        # This is the only model prediction pass over the frozen test split.
        test_predictions = predict_split(
            model, test_inputs, test_target, config.batch_size, device
        )
        validation_result = evaluate_predictions(
            validation_predictions,
            data.normalizer,
            config,
            baseline=baseline,
            include_threshold_sweep=True,
        )
        test_result = evaluate_predictions(
            test_predictions,
            data.normalizer,
            config,
            baseline=baseline,
            include_threshold_sweep=False,
        )
        har_result: EvaluationResult | None = None
        if har_baseline is not None:
            count = len(data.test)
            har_predictions = PredictionArrays(
                location=har_baseline.predict(close, data.test.end_bar),
                aleatoric_variance=np.full(count, har_baseline.residual_variance),
                epistemic_variance=np.zeros(count),
                total_variance=np.full(count, har_baseline.residual_variance),
                # Normalized targets: HAR was fitted on normalized train
                # targets, so its scores are comparable in normalized units
                # with the model's and the unconditional baseline's.
                target=test_target.detach().cpu().numpy(),
            )
            har_result = evaluate_predictions(har_predictions, data.normalizer, config)
        if reporter is not None:
            reporter.commit(
                model,
                history,
                "final",
                best_epoch,
                examples=len(train_target) + len(validation_target) + len(test_target),
                optimizer=optimizer,
                best_state=best_state,
                best_metric=best_metric,
                best_epoch=best_epoch,
                stale_count=stale,
            )
        model.cpu()
        return TrainingResult(
            model=model,
            config=config,
            data=data,
            baseline=baseline,
            validation=validation_result,
            test=test_result,
            history=tuple(copy.deepcopy(history)),
            best_epoch=best_epoch,
            duration_seconds=time.perf_counter() - started,
            har_baseline=har_result,
        )
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)
