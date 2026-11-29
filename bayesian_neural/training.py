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
    predictive_crps,
    predictive_nll,
    predictive_student_t_nll,
)
from .model import BayesianReturnModel, PrecomputedInputs
from .probability import (
    elbo_gaussian_crps,
    elbo_gaussian_nll,
    elbo_student_t_nll,
    gaussian_nll,
)
from .progress import (
    ProgressStore,
    build_run_identity,
    capture_rng_state,
    clone_state_dict,
    cpu_tree,
    restore_rng_state,
)

_EB_BURNIN_EPOCHS = 3
_SHUFFLE_EPOCH_STRIDE = 1_000_003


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
        # CUDA wins for throughput; on Apple Silicon, AMX multi-core CPU is
        # faster than MPS kernel-launch overhead for compact tabular MLPs
        # (explicit device="mps" remains supported).
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return device


def build_model(
    config: RunConfig,
    *,
    concept_priors: Mapping[int, torch.Tensor] | None = None,
    concept_prior_stds: Mapping[int, torch.Tensor] | None = None,
) -> BayesianReturnModel:
    """Build the configured analytical diagonal-PFP Bayesian model."""
    return BayesianReturnModel(
        window_size=config.window_size,
        num_features=config.resolved_input_features,
        prior_std=config.prior_std,
        rho_init=config.rho_init,
        std_floor=config.std_floor,
        variance_floor=config.variance_floor,
        hidden_sizes=tuple(config.hidden_sizes),
        variance_skip=tuple(config.variance_skip_channels),
        use_summary_skip=config.use_summary_skip,
        stein_alpha=config.stein_alpha,
        input_leak=config.input_leak,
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


def _train_ranges(count: int, size: int) -> Iterable[tuple[int, int]]:
    """Mini-batch ranges merging any tiny trailing remainder (< size // 2) into the prior batch."""
    if count <= size or size <= 1:
        yield 0, count
        return
    min_tail = size // 2
    start = 0
    while start < count:
        end = min(count, start + size)
        if 0 < count - end < min_tail:
            yield start, count
            return
        yield start, end
        start = end


def _selection_metric(predictions: PredictionArrays, config: RunConfig) -> float:
    """Validation selection score aligned with ``config.loss_mode``."""
    if config.loss_mode == "elbo_gaussian":
        return predictive_nll(predictions)
    if config.loss_mode == "elbo_student_t":
        return predictive_student_t_nll(predictions, df=config.student_t_df)
    if config.loss_mode == "elbo_crps":
        return predictive_crps(predictions)
    raise ValueError(f"unsupported loss_mode: {config.loss_mode!r}")


def kl_weight_for_epoch(config: RunConfig, epoch: int) -> float:
    if config.kl_warmup_epochs == 0:
        return config.kl_weight
    return config.kl_weight * min(1.0, epoch / config.kl_warmup_epochs)


def lr_for_epoch(config: RunConfig, epoch: int) -> float:
    """Deterministic cosine learning-rate decay across configured epochs."""
    if config.epochs <= 1:
        return config.learning_rate
    progress = min(max(epoch - 1, 0), config.epochs - 1) / float(config.epochs - 1)
    min_lr = 0.05 * config.learning_rate
    return min_lr + 0.5 * (config.learning_rate - min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


@torch.no_grad()
def predict_split(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    batch_size: int,
    device: torch.device,
    *,
    precomputed: PrecomputedInputs | None = None,
) -> PredictionArrays:
    count = len(inputs)
    if count == 0:
        raise ValueError("cannot predict an empty split")
    was_training = model.training
    model.eval()
    loc = np.empty(count, dtype=np.float32)
    alea = np.empty(count, dtype=np.float32)
    epi = np.empty(count, dtype=np.float32)
    tot = np.empty(count, dtype=np.float32)
    try:
        for start, end in _ranges(count, batch_size):
            if precomputed is not None:
                output = model.forward_precomputed(
                    precomputed.slice_batch(slice(start, end))
                )
            else:
                batch_x = (
                    inputs[start:end]
                    if inputs.device == device
                    else inputs[start:end].to(device)
                )
                output = model(batch_x)
            loc[start:end] = output.mean.cpu().numpy()
            alea[start:end] = output.aleatoric_variance.cpu().numpy()
            epi[start:end] = output.epistemic_variance.cpu().numpy()
            tot[start:end] = output.total_variance.cpu().numpy()
    finally:
        model.train(was_training)
    return PredictionArrays(loc, alea, epi, tot, target.detach().cpu().numpy())


def _optimizer(model: BayesianReturnModel, config: RunConfig) -> torch.optim.Optimizer:
    """Create AdamW with variational parameters exempted from decoupled L2 decay."""
    base_mu: list[torch.nn.Parameter] = []
    skip_mu: list[torch.nn.Parameter] = []
    rho_params: list[torch.nn.Parameter] = []
    deterministic_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("summary_skip.") and name.endswith("_mu"):
            skip_mu.append(param)
        elif name.endswith("_mu"):
            base_mu.append(param)
        elif name.endswith("_rho"):
            rho_params.append(param)
        else:
            deterministic_params.append(param)

    groups: list[dict[str, Any]] = []
    if base_mu:
        groups.append(
            {
                "params": base_mu,
                "lr": config.learning_rate,
                "weight_decay": 0.0,
                "lr_scale": 1.0,
            }
        )
    if skip_mu:
        groups.append(
            {
                "params": skip_mu,
                "lr": config.learning_rate * 3.0,
                "weight_decay": 0.0,
                "lr_scale": 3.0,
            }
        )
    if rho_params:
        groups.append(
            {
                "params": rho_params,
                "lr": config.learning_rate * 2.0,
                "weight_decay": 0.0,
                "lr_scale": 2.0,
            }
        )
    if deterministic_params:
        groups.append(
            {
                "params": deterministic_params,
                "lr": config.learning_rate,
                "weight_decay": config.weight_decay,
                "lr_scale": 1.0,
            }
        )
    return torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=0.0)


def _clip_gradients(model: torch.nn.Module, clip: float) -> None:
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
    *,
    shuffle: bool = False,
    precomputed: PrecomputedInputs | None = None,
) -> tuple[float, float, float]:
    """Run one mini-batch epoch with single end-of-epoch host sync."""
    model.train()
    total_examples = len(target)
    beta = kl_weight_for_epoch(config, epoch)
    stride_ratio = min(1.0, config.resolved_train_stride / float(config.horizon))
    effective_examples = (
        float(config.effective_sample_size)
        if config.effective_sample_size > 0.0
        else max(1.0, total_examples * stride_ratio)
    )

    dev_inputs = (
        inputs
        if precomputed is not None or inputs.device == device
        else inputs.to(device)
    )
    dev_target = target if target.device == device else target.to(device)

    if shuffle and total_examples > config.batch_size:
        gen = torch.Generator()
        gen.manual_seed(int(config.seed) + _SHUFFLE_EPOCH_STRIDE * int(epoch))
        permutation: torch.Tensor | None = torch.randperm(
            total_examples, generator=gen
        ).to(device)
    else:
        permutation = None

    nll_accum = torch.zeros((), dtype=torch.float64, device=device)
    kl_accum = torch.zeros((), dtype=torch.float64, device=device)
    obj_accum = torch.zeros((), dtype=torch.float64, device=device)

    for start, end in _train_ranges(total_examples, config.batch_size):
        optimizer.zero_grad(set_to_none=True)
        index: slice | torch.Tensor = (
            slice(start, end) if permutation is None else permutation[start:end]
        )
        batch_target = dev_target[index]
        if precomputed is not None:
            output = model.forward_precomputed(precomputed.slice_batch(index))
        else:
            output = model(dev_inputs[index])
        aleatoric = getattr(output, "aleatoric_variance", None)
        epistemic = getattr(output, "epistemic_variance", None)
        if aleatoric is not None and epistemic is not None:
            if config.loss_mode == "elbo_gaussian":
                batch_nll = elbo_gaussian_nll(
                    output.mean, aleatoric, epistemic, batch_target
                )
            elif config.loss_mode == "elbo_student_t":
                batch_nll = elbo_student_t_nll(
                    output.mean,
                    aleatoric,
                    epistemic,
                    batch_target,
                    df=config.student_t_df,
                )
            elif config.loss_mode == "elbo_crps":
                batch_nll = elbo_gaussian_crps(
                    output.mean, aleatoric, epistemic, batch_target
                )
            else:
                raise ValueError(f"unsupported loss_mode: {config.loss_mode!r}")
        else:
            batch_nll = gaussian_nll(
                output.mean, output.total_variance, batch_target
            )

        likelihood_weight = (end - start) / total_examples
        kl = model.kl_divergence()
        loss = batch_nll + beta * kl / effective_examples
        loss.backward()
        _clip_gradients(model, config.gradient_clip)
        optimizer.step()

        nll_accum.add_(batch_nll.detach().to(torch.float64), alpha=likelihood_weight)
        kl_accum.add_(kl.detach().to(torch.float64), alpha=likelihood_weight)
        obj_accum.add_(loss.detach().to(torch.float64), alpha=likelihood_weight)

    metrics_cpu = torch.stack((nll_accum, kl_accum, obj_accum)).cpu()
    if not torch.isfinite(metrics_cpu).all():
        raise FloatingPointError(f"non-finite objective at epoch {epoch}")
    return (
        float(metrics_cpu[0].item()),
        float(metrics_cpu[1].item()),
        float(metrics_cpu[2].item()),
    )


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
    """Train one model, select by validation Gaussian NLL, then test once."""
    store = _progress_store(progress)
    if resume and store is None:
        raise ValueError("resume requires a progress store")
    if config.target_mode == "log_realized_volatility" and close is None:
        raise ValueError(
            "log_realized_volatility requires the raw close series "
            "for the HAR-RV baseline"
        )
    device = resolve_device(config.device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True, warn_only=(device.type == "mps"))
    if config.num_threads > 0 and previous_threads != config.num_threads:
        torch.set_num_threads(config.num_threads)

    started = time.perf_counter()
    try:
        train_inputs, train_target = _normalized_tensors(data.train, data)
        validation_inputs, validation_target = _normalized_tensors(
            data.validation, data
        )
        test_inputs, test_target = _normalized_tensors(data.test, data)
        tail_count = len(validation_target)
        if config.selection_val_tail_fraction < 1.0:
            tail_count = int(math.ceil(config.selection_val_tail_fraction * tail_count))
        selection_inputs = validation_inputs[len(validation_inputs) - tail_count :]
        selection_target = validation_target[len(validation_target) - tail_count :]
        identity: dict[str, Any] | None = None
        resume_state = None
        manifest_elapsed = 0.0
        if store is not None:
            identity = (
                dict(run_identity)
                if run_identity is not None
                else build_run_identity(config, data)
            )
            resume_state = store.prepare(identity, resume=resume)
            if resume_state is not None:
                manifest_elapsed = float(
                    store.read_manifest().get("elapsed_seconds", 0.0)
                )

        model = build_model(
            config,
            concept_priors=concept_priors,
            concept_prior_stds=concept_prior_stds,
        ).to(device)
        if resume_state is not None and resume_state["phase"] == "prepare":
            resume_state = None
        if resume_state is None:
            model.fit_summary_whitening(train_inputs)

        optimizer = _optimizer(model, config)
        history: list[dict[str, float | str]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        phase = "training"
        start_epoch = 1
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

        baseline = fit_unconditional_gaussian(train_target.numpy())
        har_baseline: HarRvOls | None = None
        if config.target_mode == "log_realized_volatility":
            assert close is not None
            har_baseline = fit_har_rv(
                close,
                horizon=config.horizon,
                anchors=data.train.end_bar,
                targets=train_target.numpy(),
            )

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

        dev_train_inputs = train_inputs.to(device)
        dev_train_target = train_target.to(device)
        dev_selection_inputs = selection_inputs.to(device)
        precomputed_train = model.precompute_inputs(dev_train_inputs)
        precomputed_selection = model.precompute_inputs(dev_selection_inputs)

        if phase != "final" and (
            stale < config.patience or start_epoch - 1 < config.min_epochs
        ):
            for epoch in range(start_epoch, config.epochs + 1):
                epoch_lr = lr_for_epoch(config, epoch)
                for group in optimizer.param_groups:
                    group["lr"] = epoch_lr * float(group.get("lr_scale", 1.0))

                train_nll, kl_value, objective = train_epoch(
                    model,
                    dev_train_inputs,
                    dev_train_target,
                    optimizer,
                    config,
                    epoch,
                    device,
                    shuffle=True,
                    precomputed=precomputed_train,
                )
                beta = kl_weight_for_epoch(config, epoch)
                if config.eb_enabled and epoch >= _EB_BURNIN_EPOCHS:
                    model.eb_update(max(beta, 0.05))

                model.reset_clamp_stats()
                selection_predictions = predict_split(
                    model,
                    dev_selection_inputs,
                    selection_target,
                    config.batch_size,
                    device,
                    precomputed=precomputed_selection,
                )
                clamp = model.clamp_stats
                selection_nll = predictive_nll(selection_predictions)
                selection_score = (
                    selection_nll
                    if config.loss_mode == "elbo_gaussian"
                    else _selection_metric(selection_predictions, config)
                )
                history.append(
                    {
                        "stage": "training",
                        "epoch": float(epoch),
                        "train_nll": train_nll,
                        "objective": objective,
                        "kl": kl_value,
                        "kl_weight": beta,
                        "validation_nll": selection_nll,
                        "selection_metric": selection_score,
                        "learning_rate": float(epoch_lr),
                        "log_variance_clamp_fraction": (
                            clamp.log_variance_max_clamp_fraction
                        ),
                        "variance_floor_clamp_fraction": clamp.variance_floor_fraction,
                    }
                )
                if epoch >= config.min_epochs:
                    if selection_score < best_metric:
                        best_metric = selection_score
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
            model,
            validation_inputs,
            validation_target,
            config.batch_size,
            device,
            precomputed=(
                precomputed_selection
                if config.selection_val_tail_fraction >= 1.0
                else None
            ),
        )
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
            assert close is not None
            count = len(data.test)
            har_predictions = PredictionArrays(
                location=har_baseline.predict(close, data.test.end_bar),
                aleatoric_variance=np.full(count, har_baseline.residual_variance),
                epistemic_variance=np.zeros(count),
                total_variance=np.full(count, har_baseline.residual_variance),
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
        model.reset_clamp_stats()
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
        torch.use_deterministic_algorithms(
            previous_determinism, warn_only=previous_warn_only
        )
