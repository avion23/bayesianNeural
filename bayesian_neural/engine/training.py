"""One epoch-based training path for the analytical diagonal Gaussian BNN."""

from __future__ import annotations

import copy
import gc
import inspect
import math
import os
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..core import (
    BackendName,
    BayesianReturnModel,
    PrecomputedInputs,
    RunConfig,
    compile_analytical_weights,
    elbo_gaussian_nll,
    gaussian_crps,
    gaussian_crps_numpy,
    gaussian_nll,
    is_backend_available,
    predictive_gaussian_nll,
    predictive_nll_crps_hybrid,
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
)
from .optimizers import MuonNGVI

_EB_BURNIN_EPOCHS = 3
_SHUFFLE_EPOCH_STRIDE = 1_000_003
_LOG_TWO_PI = math.log(2.0 * math.pi)


def _clone_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("model state dictionaries must contain tensors")
        result[name] = value.detach().cpu().clone()
    return result


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: BayesianReturnModel
    config: RunConfig
    data: PreparedData
    baseline: UnconditionalGaussian
    validation: EvaluationResult
    test: EvaluationResult
    history: tuple[dict[str, float | str | None], ...]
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
    num_static_features: int | None = None,
) -> BayesianReturnModel:
    """Build the configured analytical diagonal-PFP Bayesian model."""
    resolved_static = (
        config.resolved_static_features if num_static_features is None else int(num_static_features)
    )
    rv_static = config.model_config.num_rv_static_features
    if rv_static is None:
        rv_static = len(config.rv_horizons)
    if rv_static > resolved_static:
        rv_static = resolved_static
    return BayesianReturnModel(
        window_size=config.window_size,
        num_features=config.resolved_dynamic_features,
        num_static_features=resolved_static,
        num_rv_static_features=rv_static,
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
    if config.loss_mode in ("elbo_gaussian", "predictive_gaussian"):
        return predictive_nll(predictions)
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
            if config.loss_mode in ("elbo_gaussian", "predictive_gaussian"):
                sel_sum.add_(batch_nll_vec.sum(dtype=accum_dtype))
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
    """Create configured optimizer (AdamW or Muon+NGVI)."""
    is_wsp2 = config.init_method == "wsp2"
    matrix_lr_mult = 0.02 if is_wsp2 else 1.0
    if config.optimizer == "muon_ngvi":
        rho_update_mode = getattr(config, "rho_update_mode", "ngvi_corrected")
        return MuonNGVI(
            model,
            lr=config.learning_rate,
            muon_lr=config.learning_rate * config.muon_lr_scale * matrix_lr_mult,
            curvature_batch_scale=float(config.batch_size),
            weight_decay=0.0,
            skip_mu_lr_scale=config.skip_mu_lr_scale,
            rho_update_mode=rho_update_mode,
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
        return gaussian_nll(output.mean, output.total_variance, batch_target)
    if config.loss_mode == "elbo_gaussian":
        return elbo_gaussian_nll(output.mean, aleatoric, epistemic, batch_target)
    if config.loss_mode == "predictive_gaussian":
        return predictive_gaussian_nll(output.mean, aleatoric, epistemic, batch_target)
    if config.loss_mode == "hybrid_predictive_crps":
        return predictive_nll_crps_hybrid(
            output.mean,
            aleatoric,
            epistemic,
            batch_target,
            crps_weight=config.hybrid_crps_weight,
        )
    raise ValueError(f"unsupported loss_mode: {config.loss_mode!r}")


def _compute_kl_and_active_masks(
    model: BayesianReturnModel,
    free_bits_per_neuron: float,
    *,
    include_masks: bool = True,
) -> tuple[torch.Tensor, dict[int, torch.Tensor] | None]:
    """Compute analytical KL divergence and optional per-neuron Free-Bits active masks."""
    if not math.isfinite(free_bits_per_neuron) or free_bits_per_neuron < 0.0:
        raise ValueError("free_bits_per_neuron must be non-negative and finite")
    if free_bits_per_neuron <= 0.0:
        return model.kl_divergence(), None

    layers = model._all_bayesian_layers()
    total = torch.zeros(
        (),
        device=layers[0].weight_mu.device,
        dtype=layers[0].weight_mu.dtype,
    )
    masks: dict[int, torch.Tensor] | None = {} if include_masks else None
    for layer in layers:
        weight_std, bias_std = layer.posterior_std()
        weight_diff = (
            layer.weight_mu - layer.weight_prior_mean
            if layer.weight_prior_mean is not None
            else layer.weight_mu
        )
        kl_weight = 0.5 * (
            layer._log_prior_var
            - 2.0 * torch.log(weight_std)
            + (weight_std.square() + weight_diff.square()) * layer._inv_prior_var
            - 1.0
        )
        kl_bias = 0.5 * (
            layer._log_bias_prior_var
            - 2.0 * torch.log(bias_std)
            + (bias_std.square() + layer.bias_mu.square()) * layer._inv_bias_prior_var
            - 1.0
        )
        kl_neuron = kl_weight.sum(dim=-1) + kl_bias
        total = total + kl_neuron.clamp_min(free_bits_per_neuron).sum()
        if masks is not None:
            active = kl_neuron.detach() >= free_bits_per_neuron
            masks[id(layer.weight_mu)] = active.unsqueeze(-1).expand_as(layer.weight_mu)
            masks[id(layer.bias_mu)] = active
    return total, masks


def _model_kl_divergence(model: BayesianReturnModel, config: RunConfig) -> torch.Tensor:
    kl, _ = _compute_kl_and_active_masks(
        model,
        config.free_bits_per_neuron,
        include_masks=False,
    )
    return kl


def _clear_layer_step_moments(model: BayesianReturnModel) -> None:
    """Clear forward-cached rho moments before running a separate KL backward pass."""
    for layer in model._all_bayesian_layers():
        layer._step_moments = None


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
    kl_scale = float(beta) / effective_examples
    set_kl_scale = getattr(optimizer, "set_kl_scale", None)
    if callable(set_kl_scale):
        set_kl_scale(kl_scale)

    muon_opt = optimizer if isinstance(optimizer, MuonNGVI) else None
    rho_mode = (
        str(
            getattr(
                muon_opt,
                "rho_update_mode",
                getattr(config, "rho_update_mode", "ngvi_corrected"),
            )
        )
        if muon_opt is not None
        else "adamw"
    )
    if muon_opt is not None and rho_mode not in ("ngvi_corrected", "fisher_exact", "direct_adam"):
        raise ValueError(f"unsupported rho_update_mode: {rho_mode!r}")

    mu_params: list[torch.nn.Parameter] = []
    if muon_opt is not None and rho_mode == "ngvi_corrected":
        pairs_by_mu_id = getattr(muon_opt, "_pairs_by_mu_id", None)
        if isinstance(pairs_by_mu_id, Mapping) and pairs_by_mu_id:
            mu_params = [pair.mu for pair in pairs_by_mu_id.values() if pair.mu.requires_grad]
        else:
            mu_params = [
                param
                for name, param in model.named_parameters()
                if param.requires_grad and name.endswith("_mu")
            ]

    fisher_fn: Callable[..., dict[int, torch.Tensor]] | None = None
    fisher_accepts_precomputed = False
    if muon_opt is not None and rho_mode == "fisher_exact":
        from .optimizers import compute_exact_gaussian_fisher_diag

        fisher_fn = compute_exact_gaussian_fisher_diag
        fisher_accepts_precomputed = (
            "precomputed" in inspect.signature(compute_exact_gaussian_fisher_diag).parameters
        )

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
        actual_bs = int(batch_target.shape[0])
        likelihood_weight = (end - start) / total_examples

        batch_precomputed = precomputed.slice_batch(batch_idx) if precomputed is not None else None
        batch_window = None if precomputed is not None else dev_inputs[batch_idx]
        batch_static = (
            None if (precomputed is not None or dev_static is None) else dev_static[batch_idx]
        )

        fisher_diag: dict[int, torch.Tensor] | None = None
        if fisher_fn is not None:
            if batch_window is not None:
                fisher_diag = fisher_fn(model, batch_window, batch_static)
            elif len(dev_inputs) > 0:
                raw_win = dev_inputs[batch_idx]
                raw_static = None if dev_static is None else dev_static[batch_idx]
                fisher_diag = fisher_fn(model, raw_win, raw_static)
            elif fisher_accepts_precomputed and batch_precomputed is not None:
                fisher_diag = fisher_fn(model, precomputed=batch_precomputed)
            else:
                raise ValueError(
                    "rho_update_mode='fisher_exact' requires window inputs when precomputed is unsupported"
                )
            optimizer.zero_grad(set_to_none=True)
            model.train()

        if batch_precomputed is not None:
            output = model.forward_precomputed(batch_precomputed)
        else:
            assert batch_window is not None
            output = model(batch_window, batch_static)
        batch_nll = _compute_batch_data_loss(output, batch_target, config)

        if muon_opt is not None and rho_mode == "ngvi_corrected":
            batch_nll.backward()
            data_grads = {id(p): p.grad.detach().clone() for p in mu_params if p.grad is not None}
            if kl_scale > 0.0:
                _clear_layer_step_moments(model)
                kl, kl_active_masks = _compute_kl_and_active_masks(
                    model,
                    config.free_bits_per_neuron,
                    include_masks=True,
                )
                (kl_scale * kl).backward()
                kl_detached = kl.detach().to(accum_dtype)
                obj_detached = (batch_nll.detach() + kl_scale * kl.detach()).to(accum_dtype)
            else:
                kl_active_masks = None
                kl_detached = torch.zeros((), dtype=accum_dtype, device=device)
                obj_detached = batch_nll.detach().to(accum_dtype)
            _clip_gradients(model, config.gradient_clip)
            muon_opt.step(
                actual_batch_size=actual_bs,
                data_grads=data_grads,
                kl_active_masks=kl_active_masks,
            )
        else:
            need_masks = muon_opt is not None and rho_mode == "fisher_exact"
            if kl_scale > 0.0:
                kl, kl_active_masks = _compute_kl_and_active_masks(
                    model,
                    config.free_bits_per_neuron,
                    include_masks=need_masks,
                )
                loss = batch_nll + kl_scale * kl
                kl_detached = kl.detach().to(accum_dtype)
            else:
                kl_active_masks = None
                loss = batch_nll
                kl_detached = torch.zeros((), dtype=accum_dtype, device=device)
            loss.backward()
            _clip_gradients(model, config.gradient_clip)
            if muon_opt is not None and rho_mode == "fisher_exact":
                muon_opt.step(
                    actual_batch_size=actual_bs,
                    fisher_diag=fisher_diag,
                    kl_active_masks=kl_active_masks,
                )
            elif muon_opt is not None:
                muon_opt.step(actual_batch_size=actual_bs)
            else:
                optimizer.step()
            obj_detached = loss.detach().to(accum_dtype)

        nll_accum.add_(batch_nll.detach().to(accum_dtype), alpha=likelihood_weight)
        kl_accum.add_(kl_detached, alpha=likelihood_weight)
        obj_accum.add_(obj_detached, alpha=likelihood_weight)

    metrics_cpu = torch.stack((nll_accum, kl_accum, obj_accum)).cpu()
    if not torch.isfinite(metrics_cpu).all():
        raise FloatingPointError(f"non-finite objective at epoch {epoch}")
    return (
        float(metrics_cpu[0].item()),
        float(metrics_cpu[1].item()),
        float(metrics_cpu[2].item()),
    )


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
    if config.loss_mode in ("elbo_gaussian", "predictive_gaussian"):
        sel_score = val_nll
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


def _mlx_training_supported(
    config: RunConfig,
    device: torch.device,
    *,
    concept_priors: Mapping[int, torch.Tensor] | None,
    concept_prior_stds: Mapping[int, torch.Tensor] | None,
) -> bool:
    return (
        device.type in ("cpu", "mps")
        and concept_priors is None
        and concept_prior_stds is None
        and config.optimizer in ("adamw", "muon_ngvi")
        and config.loss_mode
        in (
            "elbo_gaussian",
            "predictive_gaussian",
            "hybrid_predictive_crps",
        )
    )


def _supports_streaming_mlx_args(fn: Any) -> bool:
    params = inspect.signature(fn).parameters.values()
    return any(
        p.name == "normalize_inputs" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )


def _supports_streaming_wsp2_args(fn: Any) -> bool:
    params = inspect.signature(fn).parameters.values()
    return any(
        p.name == "normalize_inputs" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )


def _to_np_f32(value: torch.Tensor | np.ndarray) -> np.ndarray:
    raw = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
    return np.ascontiguousarray(raw, dtype=np.float32)


def _optional_static_np_f32(value: torch.Tensor | np.ndarray | None) -> np.ndarray | None:
    if value is None:
        return None
    if value.ndim == 2 and value.shape[1] == 0:
        return None
    return _to_np_f32(value)


def _train_mlx_loop(
    model: BayesianReturnModel,
    config: RunConfig,
    train_win: torch.Tensor | np.ndarray,
    train_static: torch.Tensor | np.ndarray | None,
    train_target: torch.Tensor | np.ndarray,
    val_win: torch.Tensor | np.ndarray,
    val_static: torch.Tensor | np.ndarray | None,
    val_target: torch.Tensor | np.ndarray,
    test_win: torch.Tensor | np.ndarray,
    test_static: torch.Tensor | np.ndarray | None,
    test_target: torch.Tensor | np.ndarray,
    *,
    normalize_inputs: Callable[[np.ndarray], np.ndarray] | None = None,
    normalize_static: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[list[dict[str, float | str | None]], int, PredictionArrays, PredictionArrays]:
    from ..core.mlx_backend import MlxModelConfig, train_mlx

    actual_static = (
        int(train_static.shape[1]) if train_static is not None else int(model.num_static_features)
    )
    mlx_cfg = MlxModelConfig.from_run_config(config, num_static_features=actual_static)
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
    val_target_np = _to_np_f32(val_target).reshape(-1)
    test_target_np = _to_np_f32(test_target).reshape(-1)
    extra_mlx_kwargs: dict[str, Any] = {}
    if "rho_update_mode" in inspect.signature(train_mlx).parameters:
        extra_mlx_kwargs["rho_update_mode"] = getattr(config, "rho_update_mode", "ngvi_corrected")
    mlx_res = train_mlx(
        train_win=_to_np_f32(train_win),
        train_static=_optional_static_np_f32(train_static),
        train_target=_to_np_f32(train_target).reshape(-1),
        val_win=_to_np_f32(val_win),
        val_static=_optional_static_np_f32(val_static),
        val_target=val_target_np,
        test_win=_to_np_f32(test_win),
        test_static=_optional_static_np_f32(test_static),
        test_target=test_target_np,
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
        hybrid_crps_weight=config.hybrid_crps_weight,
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
        normalize_inputs=normalize_inputs,
        normalize_static=normalize_static,
        **extra_mlx_kwargs,
    )
    state = {k: torch.from_numpy(v) for k, v in mlx_res.model.state_dict().items()}
    model.load_state_dict(state, strict=False)
    for layer in model._all_bayesian_layers():
        layer._sync_prior_buffers()
    history: list[dict[str, float | str | None]] = [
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
            "log_variance_clamp_fraction": None,
            "variance_floor_clamp_fraction": None,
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
        target=val_target_np,
    )
    test_preds = PredictionArrays(
        location=test_mean,
        aleatoric_variance=test_ale,
        epistemic_variance=test_epi,
        total_variance=test_tot,
        target=test_target_np,
    )
    return history, int(mlx_res.best_epoch), val_preds, test_preds


def train_model(
    config: RunConfig,
    data: PreparedData,
    *,
    close: np.ndarray | None = None,
    concept_priors: Mapping[int, torch.Tensor] | None = None,
    concept_prior_stds: Mapping[int, torch.Tensor] | None = None,
    backend: BackendName = "torch",
) -> TrainingResult:
    """Train one model, select by validation loss-matched score, then test once."""
    if backend == "native":
        raise ValueError(
            "backend='native' is inference-only (NativePfpEngine); use 'auto', 'mlx', or 'torch' for training"
        )
    resolved_backend = resolve_backend(backend)
    if resolved_backend == "native" and backend != "auto":
        raise ValueError(
            "backend='native' is inference-only (NativePfpEngine); use 'auto', 'mlx', or 'torch' for training"
        )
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
        init_method = config.init_method
        if init_method not in ("random", "wsp2"):
            raise ValueError(f"unsupported init_method: {init_method!r}")

        will_run_mlx = False
        if resolved_backend == "mlx" or (backend == "auto" and is_backend_available("mlx")):
            if _mlx_training_supported(
                config,
                device,
                concept_priors=concept_priors,
                concept_prior_stds=concept_prior_stds,
            ):
                will_run_mlx = True
            elif resolved_backend == "mlx" and backend != "auto":
                raise ValueError("backend='mlx' requires cpu/mps device without concept_priors")

        if init_method == "wsp2" and (concept_priors is not None or concept_prior_stds is not None):
            raise ValueError("init_method='wsp2' cannot be combined with concept_priors")

        actual_static = (
            int(data.train.static_inputs.shape[1])
            if data.train.static_inputs is not None
            else config.resolved_static_features
        )

        train_target_np = np.ascontiguousarray(
            data.normalizer.normalize_targets(data.train.targets),
            dtype=np.float32,
        ).reshape(-1)
        baseline = fit_unconditional_gaussian(train_target_np)
        har_baseline: HarRvOls | None = None
        if config.target_mode == "log_realized_volatility":
            assert close is not None
            har_baseline = fit_har_rv(
                close,
                horizon=config.horizon,
                anchors=data.train.end_bar,
                targets=train_target_np,
            )

        history: list[dict[str, float | str | None]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_metric = float("inf")
        best_epoch = 0
        stale = 0
        last_epoch = 0
        precomputed_sel: PrecomputedInputs | None = None
        val_target: torch.Tensor | None = None
        mlx_val_preds: PredictionArrays | None = None
        mlx_test_preds: PredictionArrays | None = None

        if will_run_mlx:
            supports_streaming = _supports_streaming_mlx_args(_train_mlx_loop)
            supports_wsp2_streaming = supports_streaming and _supports_streaming_wsp2_args(
                compile_analytical_weights
            )
            if init_method == "wsp2":
                if supports_wsp2_streaming:
                    raw_train_static = (
                        data.train.static_inputs
                        if (actual_static > 0 and data.train.static_inputs is not None)
                        else None
                    )
                    model = compile_analytical_weights(
                        data.train.inputs,
                        train_target_np,
                        raw_train_static,
                        config=config,
                        hidden_sizes=tuple(config.hidden_sizes),
                        method="wsp2",
                        use_swim=config.wsp2_use_swim,
                        num_static_features=actual_static,
                        normalize_inputs=data.normalizer.normalize_inputs,
                        normalize_static=(
                            data.normalizer.normalize_static if actual_static > 0 else None
                        ),
                    )
                else:
                    train_win, train_static, train_target = _normalized_tensors(data.train, data)
                    model = compile_analytical_weights(
                        train_win.cpu(),
                        train_target.cpu(),
                        None if train_static is None else train_static.cpu(),
                        config=config,
                        hidden_sizes=tuple(config.hidden_sizes),
                        method="wsp2",
                        use_swim=config.wsp2_use_swim,
                        num_static_features=actual_static,
                    )
                    if supports_streaming:
                        del train_win, train_static, train_target
                        gc.collect()
                model.train()
            else:
                model = build_model(
                    config,
                    concept_priors=concept_priors,
                    concept_prior_stds=concept_prior_stds,
                    num_static_features=actual_static,
                )

            if supports_streaming:
                val_target_np = np.ascontiguousarray(
                    data.normalizer.normalize_targets(data.validation.targets),
                    dtype=np.float32,
                ).reshape(-1)
                test_target_np = np.ascontiguousarray(
                    data.normalizer.normalize_targets(data.test.targets),
                    dtype=np.float32,
                ).reshape(-1)
                mlx_result = _train_mlx_loop(
                    model,
                    config,
                    data.train.inputs,
                    data.train.static_inputs,
                    train_target_np,
                    data.validation.inputs,
                    data.validation.static_inputs,
                    val_target_np,
                    data.test.inputs,
                    data.test.static_inputs,
                    test_target_np,
                    normalize_inputs=data.normalizer.normalize_inputs,
                    normalize_static=data.normalizer.normalize_static,
                )
            else:
                if init_method != "wsp2":
                    train_win, train_static, train_target = _normalized_tensors(data.train, data)
                val_win_tmp, val_static_tmp, val_target_tmp = _normalized_tensors(
                    data.validation, data
                )
                test_win_tmp, test_static_tmp, test_target_tmp = _normalized_tensors(
                    data.test, data
                )
                mlx_result = _train_mlx_loop(
                    model,
                    config,
                    train_win,
                    train_static,
                    train_target,
                    val_win_tmp,
                    val_static_tmp,
                    val_target_tmp,
                    test_win_tmp,
                    test_static_tmp,
                    test_target_tmp,
                )
                del (
                    train_win,
                    train_static,
                    train_target,
                    val_win_tmp,
                    val_static_tmp,
                    val_target_tmp,
                    test_win_tmp,
                    test_static_tmp,
                    test_target_tmp,
                )

            if len(mlx_result) == 4:
                history, best_epoch, mlx_val_preds, mlx_test_preds = mlx_result
            else:
                history, best_epoch = mlx_result[0], mlx_result[1]
            best_state = _clone_state_dict(model.state_dict())
        else:
            train_win, train_static, train_target = _normalized_tensors(data.train, data)
            if init_method == "wsp2":
                model = compile_analytical_weights(
                    train_win.cpu(),
                    train_target.cpu(),
                    None if train_static is None else train_static.cpu(),
                    config=config,
                    hidden_sizes=tuple(config.hidden_sizes),
                    method="wsp2",
                    use_swim=config.wsp2_use_swim,
                    num_static_features=actual_static,
                )
                model.train()
            else:
                model = build_model(
                    config,
                    concept_priors=concept_priors,
                    concept_prior_stds=concept_prior_stds,
                    num_static_features=actual_static,
                )
                model.fit_summary_whitening(train_win, train_static)

            model = model.to(device)
            dev_train_win = train_win.to(device)
            dev_train_static = None if train_static is None else train_static.to(device)
            dev_train_target = train_target.to(device)

            hidden_prior_floors: tuple[float, ...] | None = None
            if init_method == "wsp2":
                hidden_prior_floors = tuple(
                    min(
                        float(config.eb_prior_floor),
                        max(0.015, 0.34 / math.sqrt(max(layer.in_features, 1))),
                        float(layer.prior_std.item()),
                    )
                    for layer in model.bnn_layers[:-1]
                )

            optimizer = _optimizer(model, config)
            rho_mode = str(
                getattr(
                    optimizer,
                    "rho_update_mode",
                    getattr(config, "rho_update_mode", "ngvi_corrected"),
                )
            )
            use_precomputed_train = not (
                isinstance(optimizer, MuonNGVI) and rho_mode == "fisher_exact"
            )
            precomputed_train = (
                model.precompute_inputs(dev_train_win, dev_train_static, include_squares=False)
                if use_precomputed_train
                else None
            )
            if use_precomputed_train:
                del train_win, train_static, train_target, dev_train_win, dev_train_static
            else:
                del train_win, train_static, train_target

            val_win, val_static, val_target = _normalized_tensors(data.validation, data)
            n_val = len(val_target)
            tail_count = n_val
            if config.selection_val_tail_fraction < 1.0:
                tail_count = int(math.ceil(config.selection_val_tail_fraction * tail_count))
            sel_offset = n_val - tail_count
            sel_win = val_win[sel_offset:]
            sel_static = None if val_static is None else val_static[sel_offset:]
            dev_sel_win = sel_win.to(device)
            dev_sel_static = None if sel_static is None else sel_static.to(device)
            dev_sel_target = val_target[sel_offset:].to(device)
            precomputed_sel = model.precompute_inputs(
                dev_sel_win, dev_sel_static, include_squares=False
            )
            del val_win, val_static, sel_win, sel_static, dev_sel_win, dev_sel_static

            dummy_inputs = torch.empty((0,), dtype=torch.float32, device=device)
            for epoch in range(1, config.epochs + 1):
                epoch_lr = lr_for_epoch(config, epoch)
                for group in optimizer.param_groups:
                    group["lr"] = epoch_lr * float(group.get("lr_scale", 1.0))

                train_nll, kl_value, objective = train_epoch(
                    model,
                    dummy_inputs if use_precomputed_train else dev_train_win,
                    dev_train_target,
                    optimizer,
                    config,
                    epoch,
                    device,
                    static_inputs=None if use_precomputed_train else dev_train_static,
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
                    dummy_inputs,
                    None,
                    dev_sel_target,
                    config.batch_size,
                    device,
                    config,
                    precomputed=precomputed_sel,
                )
                clamp = model.clamp_stats
                row: dict[str, float | str | None] = {
                    "stage": "training",
                    "epoch": float(epoch),
                    "train_nll": train_nll,
                    "objective": objective,
                    "kl": kl_value,
                    "kl_weight": beta,
                    "validation_nll": selection_nll,
                    "selection_metric": selection_score,
                    "learning_rate": float(epoch_lr),
                    "log_variance_clamp_fraction": clamp.log_variance_max_clamp_fraction,
                    "variance_floor_clamp_fraction": clamp.variance_floor_fraction,
                }
                history.append(row)
                last_epoch = epoch
                if epoch >= config.min_epochs:
                    if selection_score < best_metric:
                        best_metric = selection_score
                        best_epoch = epoch
                        stale = 0
                        best_state = _clone_state_dict(model.state_dict())
                    else:
                        stale += 1

                if epoch >= config.min_epochs and stale >= config.patience:
                    break

            if not use_precomputed_train:
                del dev_train_win, dev_train_static
            del dev_train_target, precomputed_train, dev_sel_target, dummy_inputs

        if not will_run_mlx:
            if best_state is None:
                best_state = _clone_state_dict(model.state_dict())
                if best_epoch == 0:
                    best_epoch = max(0, last_epoch)
            model.load_state_dict(best_state, strict=True)

        if mlx_val_preds is not None and mlx_test_preds is not None:
            validation_predictions = mlx_val_preds
            test_predictions = mlx_test_preds
            test_target_np = mlx_test_preds.target
        else:
            if (
                precomputed_sel is not None
                and val_target is not None
                and config.selection_val_tail_fraction >= 1.0
            ):
                val_inputs_arg = torch.empty(
                    (len(val_target), 0), dtype=torch.float32, device=device
                )
                val_static_arg: torch.Tensor | None = None
                val_target_arg = val_target
            else:
                val_inputs_arg, val_static_arg, val_target_arg = _normalized_tensors(
                    data.validation, data
                )
            validation_predictions = predict_split(
                model,
                val_inputs_arg,
                val_target_arg,
                config.batch_size,
                device,
                static_inputs=val_static_arg,
                precomputed=(
                    precomputed_sel if config.selection_val_tail_fraction >= 1.0 else None
                ),
            )
            del val_inputs_arg, val_static_arg, val_target_arg, precomputed_sel, val_target

            test_win, test_static, test_target = _normalized_tensors(data.test, data)
            test_predictions = predict_split(
                model,
                test_win,
                test_target,
                config.batch_size,
                device,
                static_inputs=test_static,
            )
            test_target_np = test_target.detach().cpu().numpy()
            del test_win, test_static, test_target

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
            duration_seconds=max(0.0, time.perf_counter() - started),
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
