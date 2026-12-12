"""One epoch-based training path for the analytical diagonal Gaussian BNN."""

from __future__ import annotations

import copy
import math
import os
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core import (
    BackendName,
    BayesianReturnModel,
    PrecomputedInputs,
    RunConfig,
    compile_analytical_weights,
    elbo_gaussian_crps,
    elbo_gaussian_nll,
    elbo_student_t_nll,
    gaussian_crps,
    gaussian_crps_numpy,
    gaussian_kl_divergence,
    gaussian_nll,
    hybrid_gaussian_elbo_nll,
    is_backend_available,
    predictive_gaussian_nll,
    predictive_nll_crps_hybrid,
    predictive_qlike_penalty,
    predictive_student_t_nll_loss,
    resolve_backend,
)
from ..market import (
    ExampleSplit,
    HarRvOls,
    PreparedData,
    UnconditionalGaussian,
    fit_har_rv,
    fit_unconditional_gaussian,
)
from .evaluation import (
    EvaluationResult,
    PredictionArrays,
    evaluate_predictions,
    predictive_crps,
    predictive_nll,
    predictive_student_t_nll,
)
from .optimizers import SOAPBNN, MuonBNN, MuonNGVI, NaturalGradientVI
from .progress import (
    FinalizeRun,
    ProgressStore,
    RecordEpoch,
    StartRun,
    build_run_identity,
    clone_state_dict,
    cpu_tree,
)

_EB_BURNIN_EPOCHS = 3
_SHUFFLE_EPOCH_STRIDE = 1_000_003
_LOG_TWO_PI = math.log(2.0 * math.pi)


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
            "har_baseline": (None if self.har_baseline is None else self.har_baseline.metrics),
            "model_parameters": self.model.count_parameters(),
            "model": self.model.diagnostics(),
            "validation": self.validation.metrics,
            "test": self.test.metrics,
        }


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
        num_features=config.resolved_dynamic_features,
        num_static_features=config.resolved_static_features,
        prior_std=config.prior_std,
        rho_init=config.rho_init,
        std_floor=config.std_floor,
        variance_floor=config.variance_floor,
        hidden_sizes=tuple(config.hidden_sizes),
        use_summary_skip=config.use_summary_skip,
        stein_alpha=config.stein_alpha,
        input_leak=config.input_leak,
        concept_priors=None if concept_priors is None else dict(concept_priors),
        concept_prior_stds=(None if concept_prior_stds is None else dict(concept_prior_stds)),
    )


def _normalized_tensors(
    split: ExampleSplit,
    data: PreparedData,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    win = torch.from_numpy(data.normalizer.normalize_inputs(split.inputs))
    assert split.static_inputs is not None
    static = (
        torch.from_numpy(data.normalizer.normalize_static(split.static_inputs))
        if split.static_inputs.shape[1] > 0
        else None
    )
    target = torch.from_numpy(data.normalizer.normalize_targets(split.targets))
    return win, static, target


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
    if config.loss_mode in ("elbo_gaussian", "predictive_gaussian", "hybrid_gaussian_elbo"):
        return predictive_nll(predictions)
    if config.loss_mode in ("elbo_student_t", "predictive_student_t"):
        return predictive_student_t_nll(predictions, df=config.student_t_df)
    if config.loss_mode == "elbo_crps":
        return predictive_crps(predictions)
    if config.loss_mode == "hybrid_predictive_crps":
        w = config.hybrid_crps_weight
        return (1.0 - w) * predictive_nll(predictions) + w * predictive_crps(predictions)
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
    return min_lr + 0.5 * (config.learning_rate - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.inference_mode()
def predict_split(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    target: torch.Tensor,
    batch_size: int,
    device: torch.device,
    *,
    static_inputs: torch.Tensor | None = None,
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
                output = model.forward_precomputed(precomputed.slice_batch(slice(start, end)))
            else:
                batch_x = (
                    inputs[start:end] if inputs.device == device else inputs[start:end].to(device)
                )
                batch_static = (
                    None
                    if static_inputs is None
                    else (
                        static_inputs[start:end]
                        if static_inputs.device == device
                        else static_inputs[start:end].to(device)
                    )
                )
                output = model(batch_x, batch_static)
            loc[start:end] = output.mean.cpu().numpy()
            alea[start:end] = output.aleatoric_variance.cpu().numpy()
            epi[start:end] = output.epistemic_variance.cpu().numpy()
            tot[start:end] = output.total_variance.cpu().numpy()
    finally:
        model.train(was_training)
    return PredictionArrays(loc, alea, epi, tot, target.detach().cpu().numpy())


@torch.inference_mode()
def _score_selection_on_device(
    model: BayesianReturnModel,
    inputs: torch.Tensor,
    static_inputs: torch.Tensor | None,
    target_dev: torch.Tensor,
    batch_size: int,
    device: torch.device,
    config: RunConfig,
    *,
    precomputed: PrecomputedInputs | None = None,
) -> tuple[float, float]:
    count = len(target_dev)
    if count == 0:
        raise ValueError("cannot score an empty validation selection split")
    accum_dtype = torch.float32 if device.type == "mps" else torch.float64
    nll_sum = torch.zeros((), dtype=accum_dtype, device=device)
    sel_sum = torch.zeros((), dtype=accum_dtype, device=device)
    was_training = model.training
    model.eval()
    df = float(config.student_t_df)
    t_log_norm = (
        math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df)
    )
    try:
        for start, end in _ranges(count, batch_size):
            if precomputed is not None:
                output = model.forward_precomputed(precomputed.slice_batch(slice(start, end)))
            else:
                batch_x = (
                    inputs[start:end] if inputs.device == device else inputs[start:end].to(device)
                )
                batch_static = (
                    None
                    if static_inputs is None
                    else (
                        static_inputs[start:end]
                        if static_inputs.device == device
                        else static_inputs[start:end].to(device)
                    )
                )
                output = model(batch_x, batch_static)
            batch_y = target_dev[start:end]
            safe_var = output.total_variance.clamp_min(
                torch.finfo(output.total_variance.dtype).tiny
            )
            diff_sq = (batch_y - output.mean).square()
            batch_nll_vec = 0.5 * (_LOG_TWO_PI + torch.log(safe_var) + diff_sq / safe_var)
            nll_sum.add_(batch_nll_vec.sum(dtype=accum_dtype))
            if config.loss_mode in ("elbo_gaussian", "predictive_gaussian", "hybrid_gaussian_elbo"):
                sel_sum.add_(batch_nll_vec.sum(dtype=accum_dtype))
            elif config.loss_mode in ("elbo_student_t", "predictive_student_t"):
                scale_sq = ((df - 2.0) / df) * safe_var
                batch_t_vec = (
                    -t_log_norm
                    + 0.5 * torch.log(scale_sq)
                    + 0.5 * (df + 1.0) * torch.log1p(diff_sq / (df * scale_sq))
                )
                sel_sum.add_(batch_t_vec.sum(dtype=accum_dtype))
            elif config.loss_mode == "elbo_crps":
                batch_crps_vec = gaussian_crps(output.mean, torch.sqrt(safe_var), batch_y)
                sel_sum.add_(batch_crps_vec.sum(dtype=accum_dtype))
            elif config.loss_mode == "hybrid_predictive_crps":
                batch_crps_vec = gaussian_crps(output.mean, torch.sqrt(safe_var), batch_y)
                w = float(config.hybrid_crps_weight)
                sel_sum.add_(
                    ((1.0 - w) * batch_nll_vec + w * batch_crps_vec).sum(dtype=accum_dtype)
                )
            else:
                raise ValueError(f"unsupported loss_mode: {config.loss_mode!r}")
    finally:
        model.train(was_training)

    scores_cpu = (torch.stack((nll_sum, sel_sum)) / float(count)).cpu()
    val_nll = float(scores_cpu[0].item())
    sel_score = float(scores_cpu[1].item())
    if not math.isfinite(val_nll) or not math.isfinite(sel_score):
        raise FloatingPointError(
            f"non-finite validation selection score: nll={val_nll}, sel={sel_score}"
        )
    return val_nll, sel_score


def _optimizer(model: BayesianReturnModel, config: RunConfig) -> torch.optim.Optimizer:
    """Create configured optimizer (AdamW, Muon, NGVI, Muon+NGVI, or SOAP)."""
    is_wsp2 = config.init_method == "wsp2"
    matrix_lr_mult = 0.02 if is_wsp2 else 1.0
    if config.optimizer == "muon":
        return MuonBNN(
            model,
            lr=config.learning_rate,
            muon_lr=config.learning_rate * config.muon_lr_scale * matrix_lr_mult,
            weight_decay=0.0,
            skip_mu_lr_scale=config.skip_mu_lr_scale,
            rho_lr_scale=config.rho_lr_scale,
        )
    if config.optimizer == "ngvi":
        return NaturalGradientVI(
            model,
            lr=config.learning_rate,
            curvature_batch_scale=float(config.batch_size),
            weight_decay=0.0,
            skip_mu_lr_scale=config.skip_mu_lr_scale,
        )
    if config.optimizer == "muon_ngvi":
        return MuonNGVI(
            model,
            lr=config.learning_rate,
            muon_lr=config.learning_rate * config.muon_lr_scale * matrix_lr_mult,
            curvature_batch_scale=float(config.batch_size),
            weight_decay=0.0,
            skip_mu_lr_scale=config.skip_mu_lr_scale,
        )
    if config.optimizer == "soap":
        return SOAPBNN(
            model,
            lr=config.learning_rate,
            soap_lr=config.learning_rate * config.muon_lr_scale * matrix_lr_mult,
            weight_decay=0.0,
            skip_mu_lr_scale=config.skip_mu_lr_scale,
            rho_lr_scale=config.rho_lr_scale,
            rho_mode="adamw",
        )
    if config.optimizer == "soap_ngvi":
        return SOAPBNN(
            model,
            lr=config.learning_rate,
            soap_lr=config.learning_rate * config.muon_lr_scale * matrix_lr_mult,
            curvature_batch_scale=float(config.batch_size),
            weight_decay=0.0,
            skip_mu_lr_scale=config.skip_mu_lr_scale,
            rho_lr_scale=config.rho_lr_scale,
            rho_mode="ngvi",
        )
    if config.optimizer != "adamw":
        raise ValueError(f"unsupported optimizer: {config.optimizer!r}")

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
                "lr": config.learning_rate * config.skip_mu_lr_scale,
                "weight_decay": 0.0,
                "lr_scale": config.skip_mu_lr_scale,
            }
        )
    if rho_params:
        groups.append(
            {
                "params": rho_params,
                "lr": config.learning_rate * config.rho_lr_scale,
                "weight_decay": 0.0,
                "lr_scale": config.rho_lr_scale,
            }
        )
    if deterministic_params:
        groups.append(
            {
                "params": deterministic_params,
                "lr": config.learning_rate,
                "weight_decay": 0.0,
                "lr_scale": 1.0,
            }
        )
    return torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=0.0)


def _compute_batch_data_loss(
    output: Any,
    batch_target: torch.Tensor,
    config: RunConfig,
) -> torch.Tensor:
    aleatoric = getattr(output, "aleatoric_variance", None)
    epistemic = getattr(output, "epistemic_variance", None)
    if aleatoric is None or epistemic is None:
        base_loss = gaussian_nll(output.mean, output.total_variance, batch_target)
    elif config.loss_mode == "elbo_gaussian":
        base_loss = elbo_gaussian_nll(output.mean, aleatoric, epistemic, batch_target)
    elif config.loss_mode == "predictive_gaussian":
        base_loss = predictive_gaussian_nll(output.mean, aleatoric, epistemic, batch_target)
    elif config.loss_mode == "elbo_student_t":
        base_loss = elbo_student_t_nll(
            output.mean,
            aleatoric,
            epistemic,
            batch_target,
            df=config.student_t_df,
        )
    elif config.loss_mode == "predictive_student_t":
        base_loss = predictive_student_t_nll_loss(
            output.mean,
            aleatoric,
            epistemic,
            batch_target,
            df=config.student_t_df,
        )
    elif config.loss_mode == "elbo_crps":
        base_loss = elbo_gaussian_crps(output.mean, aleatoric, epistemic, batch_target)
    elif config.loss_mode == "hybrid_gaussian_elbo":
        base_loss = hybrid_gaussian_elbo_nll(
            output.mean,
            aleatoric,
            epistemic,
            batch_target,
            elbo_weight=config.hybrid_elbo_weight,
        )
    elif config.loss_mode == "hybrid_predictive_crps":
        base_loss = predictive_nll_crps_hybrid(
            output.mean,
            aleatoric,
            epistemic,
            batch_target,
            crps_weight=config.hybrid_crps_weight,
        )
    else:
        raise ValueError(f"unsupported loss_mode: {config.loss_mode!r}")

    if config.qlike_weight > 0.0:
        qlike = predictive_qlike_penalty(output.mean, output.total_variance, batch_target)
        return base_loss + config.qlike_weight * qlike
    return base_loss


def _model_kl_divergence(model: BayesianReturnModel, config: RunConfig) -> torch.Tensor:
    if config.free_bits_per_neuron <= 0.0:
        return model.kl_divergence()
    layers = model._all_bayesian_layers()
    total = torch.zeros(
        (),
        device=layers[0].weight_mu.device,
        dtype=layers[0].weight_mu.dtype,
    )
    for layer in layers:
        weight_std, bias_std = layer.posterior_std()
        total = total + gaussian_kl_divergence(
            layer.weight_mu,
            weight_std,
            layer.bias_mu,
            bias_std,
            layer._log_prior_var,
            layer._inv_prior_var,
            layer._log_bias_prior_var,
            layer._inv_bias_prior_var,
            weight_prior_mean=layer.weight_prior_mean,
            free_bits_per_neuron=config.free_bits_per_neuron,
        )
    return total


def _apply_eb_update(
    model: BayesianReturnModel,
    config: RunConfig,
    beta: float,
    *,
    hidden_prior_floors: Sequence[float] | None = None,
) -> None:
    model.eb_update(max(beta, 0.05))
    if config.eb_prior_floor <= 0.0:
        return
    floor = float(config.eb_prior_floor)
    hidden_count = max(len(model.bnn_layers) - 1, 0)
    with torch.no_grad():
        for idx, layer in enumerate(model._all_bayesian_layers()):
            layer_floor = (
                min(floor, hidden_prior_floors[idx])
                if hidden_prior_floors is not None and idx < hidden_count
                else floor
            )
            if layer.weight_prior_std_map is None and float(layer.prior_std.item()) < layer_floor:
                layer.prior_std.fill_(layer_floor)
                layer._sync_prior_buffers()


def _clip_gradients(model: torch.nn.Module, clip: float) -> None:
    if clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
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
    static_inputs: torch.Tensor | None = None,
    shuffle: bool = False,
    precomputed: PrecomputedInputs | None = None,
) -> tuple[float, float, float]:
    """Run one mini-batch epoch with indexed per-epoch shuffle and single host sync."""
    model.train()
    total_examples = len(target)
    beta = kl_weight_for_epoch(config, epoch)
    stride_ratio = min(1.0, config.resolved_train_stride / float(config.horizon))
    effective_examples = (
        float(config.effective_sample_size)
        if config.effective_sample_size > 0.0
        else max(1.0, total_examples * stride_ratio)
    )
    set_kl_scale = getattr(optimizer, "set_kl_scale", None)
    if callable(set_kl_scale):
        set_kl_scale(float(beta) / effective_examples)

    dev_inputs = inputs if precomputed is not None or inputs.device == device else inputs.to(device)
    dev_static = (
        None
        if precomputed is not None or static_inputs is None
        else (static_inputs if static_inputs.device == device else static_inputs.to(device))
    )
    dev_target = target if target.device == device else target.to(device)

    permutation: torch.Tensor | None = None
    if shuffle and total_examples > config.batch_size:
        gen = torch.Generator()
        gen.manual_seed(int(config.seed) + _SHUFFLE_EPOCH_STRIDE * int(epoch))
        permutation = torch.randperm(total_examples, generator=gen).to(device)

    accum_dtype = torch.float32 if device.type == "mps" else torch.float64
    nll_accum = torch.zeros((), dtype=accum_dtype, device=device)
    kl_accum = torch.zeros((), dtype=accum_dtype, device=device)
    obj_accum = torch.zeros((), dtype=accum_dtype, device=device)

    for start, end in _train_ranges(total_examples, config.batch_size):
        optimizer.zero_grad(set_to_none=True)
        batch_idx: slice | torch.Tensor = (
            slice(start, end) if permutation is None else permutation[start:end]
        )
        batch_target = dev_target[batch_idx]
        if precomputed is not None:
            output = model.forward_precomputed(precomputed.slice_batch(batch_idx))
        else:
            batch_static = None if dev_static is None else dev_static[batch_idx]
            output = model(dev_inputs[batch_idx], batch_static)
        batch_nll = _compute_batch_data_loss(output, batch_target, config)

        likelihood_weight = (end - start) / total_examples
        if beta > 0.0:
            kl = _model_kl_divergence(model, config)
            loss = batch_nll + beta * kl / effective_examples
            kl_detached = kl.detach().to(accum_dtype)
        else:
            loss = batch_nll
            kl_detached = torch.zeros((), dtype=accum_dtype, device=device)
        loss.backward()
        _clip_gradients(model, config.gradient_clip)
        optimizer.step()

        nll_accum.add_(batch_nll.detach().to(accum_dtype), alpha=likelihood_weight)
        kl_accum.add_(kl_detached, alpha=likelihood_weight)
        obj_accum.add_(loss.detach().to(accum_dtype), alpha=likelihood_weight)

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


def _score_selection_numpy(
    mean: np.ndarray,
    total_var: np.ndarray,
    target: np.ndarray,
    config: RunConfig,
) -> tuple[float, float]:
    """Compute loss-matched (val_nll, selection_score) from numpy predictions."""
    safe_var = np.maximum(np.asarray(total_var, dtype=np.float64), np.finfo(np.float64).tiny)
    mean_64 = np.asarray(mean, dtype=np.float64)
    tgt_64 = np.asarray(target, dtype=np.float64)
    diff_sq = np.square(tgt_64 - mean_64)
    val_nll = float(np.mean(0.5 * (_LOG_TWO_PI + np.log(safe_var) + diff_sq / safe_var)))
    if config.loss_mode in ("elbo_gaussian", "predictive_gaussian", "hybrid_gaussian_elbo"):
        sel_score = val_nll
    elif config.loss_mode in ("elbo_student_t", "predictive_student_t"):
        df = float(config.student_t_df)
        t_log_norm = (
            math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df)
        )
        scale_sq = ((df - 2.0) / df) * safe_var
        sel_score = float(
            np.mean(
                -t_log_norm
                + 0.5 * np.log(scale_sq)
                + 0.5 * (df + 1.0) * np.log1p(diff_sq / (df * scale_sq))
            )
        )
    elif config.loss_mode == "elbo_crps":
        sel_score = float(np.mean(gaussian_crps_numpy(mean_64, np.sqrt(safe_var), tgt_64)))
    elif config.loss_mode == "hybrid_predictive_crps":
        crps_score = float(np.mean(gaussian_crps_numpy(mean_64, np.sqrt(safe_var), tgt_64)))
        w = float(config.hybrid_crps_weight)
        sel_score = (1.0 - w) * val_nll + w * crps_score
    else:
        raise ValueError(f"unsupported loss_mode: {config.loss_mode!r}")
    if not math.isfinite(val_nll) or not math.isfinite(sel_score):
        raise FloatingPointError(
            f"non-finite validation selection score: nll={val_nll}, sel={sel_score}"
        )
    return val_nll, sel_score


def _native_training_supported(
    config: RunConfig,
    device: torch.device,
    *,
    progress: ProgressStore | str | Path | None,
    resume: bool,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    concept_priors: Mapping[int, torch.Tensor] | None,
    concept_prior_stds: Mapping[int, torch.Tensor] | None,
) -> bool:
    return (
        device.type == "cpu"
        and progress is None
        and not resume
        and progress_callback is None
        and concept_priors is None
        and concept_prior_stds is None
        and config.init_method == "random"
        and config.optimizer == "adamw"
        and config.loss_mode in ("elbo_gaussian", "elbo_crps", "elbo_student_t")
        and config.eb_prior_floor == 0.0
        and config.free_bits_per_neuron == 0.0
        and config.qlike_weight == 0.0
    )


def _train_native_loop(
    model: BayesianReturnModel,
    config: RunConfig,
    train_win: torch.Tensor,
    train_static: torch.Tensor | None,
    train_target: torch.Tensor,
    sel_win: torch.Tensor,
    sel_static: torch.Tensor | None,
    sel_target: torch.Tensor,
) -> tuple[list[dict[str, float | str]], int]:
    from ..core.native_backend import NativePfpTrainer

    win_tr = np.ascontiguousarray(train_win.numpy(), dtype=np.float32)
    stat_tr = (
        None
        if train_static is None
        else np.ascontiguousarray(train_static.numpy(), dtype=np.float32)
    )
    y_tr = np.ascontiguousarray(train_target.numpy(), dtype=np.float32)
    win_sel = np.ascontiguousarray(sel_win.numpy(), dtype=np.float32)
    stat_sel = (
        None if sel_static is None else np.ascontiguousarray(sel_static.numpy(), dtype=np.float32)
    )
    y_sel = np.ascontiguousarray(sel_target.numpy(), dtype=np.float64)

    trainer = NativePfpTrainer.from_pytorch_model(model, max_batch=max(config.batch_size * 2, 1))
    history: list[dict[str, float | str]] = []
    best_snap = None
    best_metric = float("inf")
    best_epoch = 0
    stale = 0
    try:
        tr_fb, tr_sx, tr_vx = trainer.engine.precompute_inputs(win_tr, stat_tr)
        sel_fb, sel_sx, sel_vx = trainer.engine.precompute_inputs(win_sel, stat_sel)
        n_train = len(y_tr)
        stride_ratio = min(1.0, config.resolved_train_stride / float(config.horizon))
        effective_examples = (
            float(config.effective_sample_size)
            if config.effective_sample_size > 0.0
            else max(1.0, n_train * stride_ratio)
        )
        for epoch in range(1, config.epochs + 1):
            epoch_lr = lr_for_epoch(config, epoch)
            beta = kl_weight_for_epoch(config, epoch)
            kl_scale = beta / effective_examples
            if n_train > config.batch_size:
                gen = torch.Generator()
                gen.manual_seed(int(config.seed) + _SHUFFLE_EPOCH_STRIDE * int(epoch))
                perm: np.ndarray | None = (
                    torch.randperm(n_train, generator=gen).numpy().astype(np.int32)
                )
            else:
                perm = None

            total_obj, train_nll, kl_value = trainer.train_epoch(
                tr_fb,
                tr_sx,
                tr_vx,
                y_tr,
                batch_size=config.batch_size,
                permutation=perm,
                loss_mode=config.loss_mode,
                student_t_df=config.student_t_df,
                kl_scale=kl_scale,
                lr=epoch_lr,
                skip_mu_lr_scale=config.skip_mu_lr_scale,
                rho_lr_scale=config.rho_lr_scale,
                grad_clip=config.gradient_clip,
            )
            if config.eb_enabled and epoch >= config.eb_burnin_epochs:
                trainer.eb_update(beta=max(beta, 0.05))
            trainer.sync_to_engine()
            sel_out = trainer.engine.predict_precomputed(sel_fb, sel_sx, sel_vx)
            selection_nll, selection_score = _score_selection_numpy(
                sel_out.mean, sel_out.total_variance, y_sel, config
            )
            row: dict[str, float | str] = {
                "stage": "training",
                "epoch": float(epoch),
                "train_nll": float(train_nll),
                "objective": float(total_obj),
                "kl": float(kl_value),
                "kl_weight": float(beta),
                "validation_nll": selection_nll,
                "selection_metric": selection_score,
                "learning_rate": float(epoch_lr),
                "log_variance_clamp_fraction": 0.0,
                "variance_floor_clamp_fraction": 0.0,
            }
            history.append(row)
            if epoch >= config.min_epochs:
                if selection_score < best_metric:
                    best_metric = selection_score
                    best_epoch = epoch
                    stale = 0
                    best_snap = trainer.snapshot_weights()
                else:
                    stale += 1
            if epoch >= config.min_epochs and stale >= config.patience:
                break

        if best_snap is not None:
            trainer.restore_weights(best_snap, sync_engine=False)
        elif best_epoch == 0:
            best_epoch = len(history)
        trainer.sync_to_pytorch_model(model)
        return history, best_epoch
    finally:
        trainer.close()


def _mlx_training_supported(
    config: RunConfig,
    device: torch.device,
    *,
    progress: ProgressStore | str | Path | None,
    resume: bool,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    concept_priors: Mapping[int, torch.Tensor] | None,
    concept_prior_stds: Mapping[int, torch.Tensor] | None,
) -> bool:
    return (
        device.type in ("cpu", "mps")
        and progress is None
        and not resume
        and progress_callback is None
        and concept_priors is None
        and concept_prior_stds is None
        and config.optimizer in ("adamw", "muon", "ngvi", "muon_ngvi")
        and config.loss_mode
        in (
            "elbo_gaussian",
            "elbo_crps",
            "elbo_student_t",
            "predictive_gaussian",
            "predictive_student_t",
            "hybrid_gaussian_elbo",
            "hybrid_predictive_crps",
        )
    )


def _train_mlx_loop(
    model: BayesianReturnModel,
    config: RunConfig,
    train_win: torch.Tensor,
    train_static: torch.Tensor | None,
    train_target: torch.Tensor,
    val_win: torch.Tensor,
    val_static: torch.Tensor | None,
    val_target: torch.Tensor,
    test_win: torch.Tensor,
    test_static: torch.Tensor | None,
    test_target: torch.Tensor,
) -> tuple[list[dict[str, float | str]], int, PredictionArrays, PredictionArrays]:
    from ..core.mlx_backend import MlxModelConfig, train_mlx

    mlx_cfg = MlxModelConfig.from_run_config(config)
    mlx_device = "cpu" if config.device == "cpu" else "auto"
    is_wsp2 = config.init_method == "wsp2"
    hidden_prior_floors: tuple[float, ...] | None = None
    if is_wsp2:
        hidden_prior_floors = tuple(
            min(
                float(config.eb_prior_floor),
                max(0.015, 0.34 / math.sqrt(max(layer.in_features, 1))),
                float(layer.prior_std.item()),
            )
            for layer in model.bnn_layers[:-1]
        )
    mlx_res = train_mlx(
        train_win=np.ascontiguousarray(train_win.numpy(), dtype=np.float32),
        train_static=(
            None
            if train_static is None
            else np.ascontiguousarray(train_static.numpy(), dtype=np.float32)
        ),
        train_target=np.ascontiguousarray(train_target.numpy(), dtype=np.float32),
        val_win=np.ascontiguousarray(val_win.numpy(), dtype=np.float32),
        val_static=(
            None
            if val_static is None
            else np.ascontiguousarray(val_static.numpy(), dtype=np.float32)
        ),
        val_target=np.ascontiguousarray(val_target.numpy(), dtype=np.float32),
        test_win=np.ascontiguousarray(test_win.numpy(), dtype=np.float32),
        test_static=(
            None
            if test_static is None
            else np.ascontiguousarray(test_static.numpy(), dtype=np.float32)
        ),
        test_target=np.ascontiguousarray(test_target.numpy(), dtype=np.float32),
        config=mlx_cfg,
        horizon=config.horizon,
        train_stride=config.resolved_train_stride,
        batch_size=config.batch_size,
        epochs=config.epochs,
        patience=config.patience,
        min_epochs=config.min_epochs,
        learning_rate=config.learning_rate,
        gradient_clip=config.gradient_clip,
        kl_weight=config.kl_weight,
        kl_warmup_epochs=config.kl_warmup_epochs,
        eb_enabled=config.eb_enabled,
        loss_mode=config.loss_mode,
        student_t_df=config.student_t_df,
        hybrid_elbo_weight=config.hybrid_elbo_weight,
        hybrid_crps_weight=config.hybrid_crps_weight,
        qlike_weight=config.qlike_weight,
        skip_mu_lr_scale=config.skip_mu_lr_scale,
        rho_lr_scale=config.rho_lr_scale,
        eb_burnin_epochs=config.eb_burnin_epochs,
        eb_prior_floor=config.eb_prior_floor,
        hidden_prior_floors=hidden_prior_floors,
        free_bits_per_neuron=config.free_bits_per_neuron,
        optimizer=config.optimizer,
        muon_lr_scale=float(config.muon_lr_scale) * 0.02 if is_wsp2 else config.muon_lr_scale,
        initial_state_dict=(
            {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            if is_wsp2
            else None
        ),
        effective_sample_size=config.effective_sample_size,
        selection_val_tail_fraction=config.selection_val_tail_fraction,
        seed=config.seed,
        device=mlx_device,
    )
    state = {k: torch.from_numpy(v) for k, v in mlx_res.model.state_dict().items()}
    model.load_state_dict(state, strict=False)
    for layer in model._all_bayesian_layers():
        layer._sync_prior_buffers()
    history: list[dict[str, float | str]] = [
        {
            "stage": "training",
            "epoch": float(row["epoch"]),
            "train_nll": float(row["train_nll"]),
            "objective": float(row["objective"]),
            "kl": float(row["kl"]),
            "kl_weight": float(row["kl_weight"]),
            "validation_nll": float(row["validation_nll"]),
            "selection_metric": float(row["selection_metric"]),
            "learning_rate": float(row["learning_rate"]),
            "log_variance_clamp_fraction": 0.0,
            "variance_floor_clamp_fraction": 0.0,
        }
        for row in mlx_res.history
    ]
    val_mean, val_ale, val_epi, val_tot = mlx_res.validation_predictions
    test_mean, test_ale, test_epi, test_tot = mlx_res.test_predictions
    val_preds = PredictionArrays(
        location=val_mean,
        aleatoric_variance=val_ale,
        epistemic_variance=val_epi,
        total_variance=val_tot,
        target=val_target.detach().cpu().numpy(),
    )
    test_preds = PredictionArrays(
        location=test_mean,
        aleatoric_variance=test_ale,
        epistemic_variance=test_epi,
        total_variance=test_tot,
        target=test_target.detach().cpu().numpy(),
    )
    return history, int(mlx_res.best_epoch), val_preds, test_preds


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
    backend: BackendName = "torch",
) -> TrainingResult:
    """Train one model, select by validation loss-matched score, then test once."""
    resolved_backend = resolve_backend(backend)
    store = _progress_store(progress)
    if resume and store is None:
        raise ValueError("resume requires a progress store")
    if config.target_mode == "log_realized_volatility" and close is None:
        raise ValueError(
            "log_realized_volatility requires the raw close series for the HAR-RV baseline"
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
    target_threads = config.num_threads if config.num_threads > 0 else min(4, os.cpu_count() or 1)
    if previous_threads != target_threads:
        torch.set_num_threads(target_threads)

    started = time.perf_counter()
    try:
        train_win, train_static, train_target = _normalized_tensors(data.train, data)
        val_win, val_static, val_target = _normalized_tensors(data.validation, data)
        n_train = len(train_target)
        n_val = len(val_target)
        n_test = len(data.test)

        tail_count = n_val
        if config.selection_val_tail_fraction < 1.0:
            tail_count = int(math.ceil(config.selection_val_tail_fraction * tail_count))
        sel_offset = len(val_win) - tail_count
        sel_win = val_win[sel_offset:]
        sel_static = None if val_static is None else val_static[sel_offset:]
        sel_target = val_target[sel_offset:]

        identity: dict[str, Any] | None = None
        resume_snapshot = None
        elapsed_offset = 0.0
        if store is not None:
            identity = (
                dict(run_identity) if run_identity is not None else build_run_identity(config, data)
            )
            resume_snapshot = store.prepare(identity, resume=resume)
            if resume_snapshot is not None:
                elapsed_offset = float(resume_snapshot.elapsed_seconds)

        init_method = config.init_method
        if init_method not in ("random", "wsp2"):
            raise ValueError(f"unsupported init_method: {init_method!r}")

        will_run_native = False
        if resolved_backend == "native":
            if _native_training_supported(
                config,
                device,
                progress=progress,
                resume=resume,
                progress_callback=progress_callback,
                concept_priors=concept_priors,
                concept_prior_stds=concept_prior_stds,
            ):
                will_run_native = True
            elif backend != "auto":
                raise ValueError(
                    "backend='native' requires device='cpu' without resume/progress/concept_priors"
                )
        will_run_mlx = False
        if not will_run_native and (
            resolved_backend == "mlx" or (backend == "auto" and is_backend_available("mlx"))
        ):
            if _mlx_training_supported(
                config,
                device,
                progress=progress,
                resume=resume,
                progress_callback=progress_callback,
                concept_priors=concept_priors,
                concept_prior_stds=concept_prior_stds,
            ):
                will_run_mlx = True
            elif resolved_backend == "mlx" and backend != "auto":
                raise ValueError(
                    "backend='mlx' requires cpu/mps device without resume/progress/concept_priors"
                )

        if resume_snapshot is None and init_method == "wsp2":
            if concept_priors is not None or concept_prior_stds is not None:
                raise ValueError("init_method='wsp2' cannot be combined with concept_priors")
            model = compile_analytical_weights(
                train_win.cpu(),
                train_target.cpu(),
                None if train_static is None else train_static.cpu(),
                config=config,
                hidden_sizes=tuple(config.hidden_sizes),
                method="wsp2",
                use_swim=config.wsp2_use_swim,
            )
            model.train()
        else:
            model = build_model(
                config,
                concept_priors=concept_priors,
                concept_prior_stds=concept_prior_stds,
            )
            if resume_snapshot is None and not will_run_mlx:
                model.fit_summary_whitening(train_win, train_static)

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

        history: list[dict[str, float | str]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        phase = "training"
        start_epoch = 1
        last_epoch = 0
        optimizer: torch.optim.Optimizer | None = None
        precomputed_sel: PrecomputedInputs | None = None
        mlx_val_preds: PredictionArrays | None = None
        mlx_test_preds: PredictionArrays | None = None

        ran_accelerated = False
        if will_run_native:
            history, best_epoch = _train_native_loop(
                model,
                config,
                train_win,
                train_static,
                train_target,
                sel_win,
                sel_static,
                sel_target,
            )
            ran_accelerated = True
        elif will_run_mlx:
            test_win, test_static, test_target = _normalized_tensors(data.test, data)
            mlx_result = _train_mlx_loop(
                model,
                config,
                train_win,
                train_static,
                train_target,
                val_win,
                val_static,
                val_target,
                test_win,
                test_static,
                test_target,
            )
            if len(mlx_result) == 4:
                history, best_epoch, mlx_val_preds, mlx_test_preds = mlx_result
            else:
                history, best_epoch = mlx_result[0], mlx_result[1]
            del test_win, test_static, test_target
            ran_accelerated = True

        if ran_accelerated:
            best_state = clone_state_dict(model.state_dict())
            phase = "final"
            start_epoch = config.epochs + 1
            last_epoch = best_epoch
        else:
            model = model.to(device)
            dev_train_win = train_win.to(device)
            dev_train_static = None if train_static is None else train_static.to(device)
            dev_train_target = train_target.to(device)
            dev_sel_win = sel_win.to(device)
            dev_sel_static = None if sel_static is None else sel_static.to(device)
            dev_sel_target = sel_target.to(device)

            hidden_prior_floors: tuple[float, ...] | None = None
            if init_method == "wsp2":
                hidden_prior_floors = tuple(
                    min(
                        float(config.eb_prior_floor),
                        max(0.015, 0.34 / math.sqrt(max(layer.in_features, 1))),
                        float(layer.prior_std.item()),
                    )
                    if resume_snapshot is None
                    else min(
                        float(config.eb_prior_floor),
                        max(0.015, 0.34 / math.sqrt(max(layer.in_features, 1))),
                    )
                    for layer in model.bnn_layers[:-1]
                )

            optimizer = _optimizer(model, config)
            if resume_snapshot is not None:
                phase = resume_snapshot.phase
                if resume_snapshot.model_state_dict:
                    model.load_state_dict(resume_snapshot.model_state_dict, strict=True)
                if resume_snapshot.optimizer_state_dict is not None:
                    optimizer.load_state_dict(resume_snapshot.optimizer_state_dict)
                if resume_snapshot.best_state is not None:
                    best_state = clone_state_dict(resume_snapshot.best_state)
                if resume_snapshot.best_metric is not None:
                    best_metric = float(resume_snapshot.best_metric)
                best_epoch = int(resume_snapshot.best_epoch)
                stale = int(resume_snapshot.stale_count)
                history = [dict(row) for row in resume_snapshot.history]
                start_epoch = int(resume_snapshot.epoch) + 1

            if store is not None and resume_snapshot is None:
                assert identity is not None
                model.validate()
                event_payload = store.apply(
                    StartRun(),
                    identity=identity,
                    model_state_dict=clone_state_dict(model.state_dict()),
                    optimizer_state_dict=cpu_tree(optimizer.state_dict()),
                    best_state=None,
                )
                if progress_callback is not None:
                    progress_callback(dict(event_payload))
            elif progress_callback is not None and resume_snapshot is None:
                progress_callback(
                    {
                        "status": "running",
                        "phase": "training",
                        "epoch": 0,
                        "elapsed_seconds": 0.0,
                        "last_step_seconds": 0.0,
                        "epoch_duration_seconds": 0.0,
                        "examples_per_second": 0.0,
                    }
                )

            precomputed_train = model.precompute_inputs(
                dev_train_win, dev_train_static, include_squares=False
            )
            precomputed_sel = model.precompute_inputs(
                dev_sel_win, dev_sel_static, include_squares=False
            )

            last_epoch = start_epoch - 1
            if phase != "final" and (stale < config.patience or last_epoch < config.min_epochs):
                for epoch in range(start_epoch, config.epochs + 1):
                    step_started = time.perf_counter()
                    epoch_lr = lr_for_epoch(config, epoch)
                    for group in optimizer.param_groups:
                        group["lr"] = epoch_lr * float(group.get("lr_scale", 1.0))

                    train_nll, kl_value, objective = train_epoch(
                        model,
                        dev_train_win,
                        dev_train_target,
                        optimizer,
                        config,
                        epoch,
                        device,
                        static_inputs=dev_train_static,
                        shuffle=True,
                        precomputed=precomputed_train,
                    )
                    beta = kl_weight_for_epoch(config, epoch)
                    if config.eb_enabled and epoch >= config.eb_burnin_epochs:
                        _apply_eb_update(
                            model,
                            config,
                            beta,
                            hidden_prior_floors=hidden_prior_floors,
                        )

                    model.reset_clamp_stats()
                    selection_nll, selection_score = _score_selection_on_device(
                        model,
                        dev_sel_win,
                        dev_sel_static,
                        dev_sel_target,
                        config.batch_size,
                        device,
                        config,
                        precomputed=precomputed_sel,
                    )
                    clamp = model.clamp_stats
                    row: dict[str, float | str] = {
                        "stage": "training",
                        "epoch": float(epoch),
                        "train_nll": train_nll,
                        "objective": objective,
                        "kl": kl_value,
                        "kl_weight": beta,
                        "validation_nll": selection_nll,
                        "selection_metric": selection_score,
                        "learning_rate": float(epoch_lr),
                        "log_variance_clamp_fraction": (clamp.log_variance_max_clamp_fraction),
                        "variance_floor_clamp_fraction": clamp.variance_floor_fraction,
                    }
                    history.append(row)
                    last_epoch = epoch
                    if epoch >= config.min_epochs:
                        if selection_score < best_metric:
                            best_metric = selection_score
                            best_epoch = epoch
                            stale = 0
                            best_state = clone_state_dict(model.state_dict())
                        else:
                            stale += 1

                    # Pure compute time excluding disk/fsync serialization overhead.
                    step_seconds = max(0.0, time.perf_counter() - step_started)
                    if store is not None:
                        assert identity is not None
                        model.validate()
                        event_payload = store.apply(
                            RecordEpoch(
                                epoch=epoch,
                                best_epoch=best_epoch,
                                best_metric=(
                                    None if not math.isfinite(best_metric) else best_metric
                                ),
                                stale_count=stale,
                                step_seconds=step_seconds,
                                examples=n_train,
                                history_row=row,
                            ),
                            identity=identity,
                            model_state_dict=clone_state_dict(model.state_dict()),
                            optimizer_state_dict=cpu_tree(optimizer.state_dict()),
                            best_state=(
                                None if best_state is None else clone_state_dict(best_state)
                            ),
                        )
                        if progress_callback is not None:
                            progress_callback(dict(event_payload))
                    elif progress_callback is not None:
                        elapsed_now = elapsed_offset + max(0.0, time.perf_counter() - started)
                        rate = float(n_train) / step_seconds if step_seconds > 0.0 else 0.0
                        progress_callback(
                            {
                                "status": "running",
                                "phase": "training",
                                "epoch": int(epoch),
                                "elapsed_seconds": elapsed_now,
                                "last_step_seconds": step_seconds,
                                "epoch_duration_seconds": step_seconds,
                                "examples_per_second": rate,
                            }
                        )

                    if epoch >= config.min_epochs and stale >= config.patience:
                        break

            del (
                dev_train_win,
                dev_train_static,
                dev_train_target,
                precomputed_train,
                dev_sel_win,
                dev_sel_static,
                dev_sel_target,
            )

        del train_win, train_static, train_target, sel_win, sel_static, sel_target

        if not ran_accelerated:
            if best_state is None:
                best_state = clone_state_dict(model.state_dict())
                if best_epoch == 0:
                    best_epoch = max(0, last_epoch)
            model.load_state_dict(best_state, strict=True)

        eval_started = time.perf_counter()
        if mlx_val_preds is not None and mlx_test_preds is not None:
            validation_predictions = mlx_val_preds
            test_predictions = mlx_test_preds
            test_target_np = mlx_test_preds.target
        else:
            test_win, test_static, test_target = _normalized_tensors(data.test, data)
            validation_predictions = predict_split(
                model,
                val_win,
                val_target,
                config.batch_size,
                device,
                static_inputs=val_static,
                precomputed=(
                    precomputed_sel if config.selection_val_tail_fraction >= 1.0 else None
                ),
            )
            test_predictions = predict_split(
                model,
                test_win,
                test_target,
                config.batch_size,
                device,
                static_inputs=test_static,
            )
            test_target_np = test_target.detach().cpu().numpy()

        validation_result = evaluate_predictions(
            validation_predictions,
            data.normalizer,
            config,
            baseline=baseline,
        )
        test_result = evaluate_predictions(
            test_predictions,
            data.normalizer,
            config,
            baseline=baseline,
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
                target=test_target_np,
            )
            har_result = evaluate_predictions(har_predictions, data.normalizer, config)

        final_step_seconds = max(0.0, time.perf_counter() - eval_started)
        total_eval_examples = n_train + n_val + n_test
        if store is not None and phase != "final":
            assert identity is not None
            assert optimizer is not None
            assert best_state is not None
            model.validate()
            event_payload = store.apply(
                FinalizeRun(
                    best_epoch=best_epoch,
                    best_metric=(None if not math.isfinite(best_metric) else best_metric),
                    stale_count=stale,
                    step_seconds=final_step_seconds,
                    examples=total_eval_examples,
                ),
                identity=identity,
                model_state_dict=clone_state_dict(model.state_dict()),
                optimizer_state_dict=cpu_tree(optimizer.state_dict()),
                best_state=clone_state_dict(best_state),
            )
            if progress_callback is not None:
                progress_callback(dict(event_payload))

        model.cpu()
        model.eval()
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
            duration_seconds=elapsed_offset + max(0.0, time.perf_counter() - started),
            har_baseline=har_result,
        )
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism, warn_only=previous_warn_only)


__all__ = [
    "TrainingResult",
    "build_model",
    "kl_weight_for_epoch",
    "lr_for_epoch",
    "predict_split",
    "resolve_device",
    "train_epoch",
    "train_model",
]
