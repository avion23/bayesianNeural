"""Weight-Space Programming (WSP) for analytical diagonal-PFP Bayesian neural networks.

Treats raw neural network parameters as transparent, inspectable, programmable
code:
- ``audit_model_weights`` (WSP-Audit): inspects SVD rank, neuron/weight SNR,
  KL decomposition, VoV slopes, and channel attributions.
- ``compile_domain_prior_weights`` (WSP-0): zero-target, zero-SGD compilation of
  HAR-RV, Garman-Klass, downside-leverage, and Stein-Weierstrass regime circuits.
- ``compile_analytical_weights`` (WSP-1): closed-form Bayesian Ridge + Laplace +
  heteroscedastic Fisher-scoring weight-space compilation (zero backprop/epochs).
- ``patch_model_weights`` (WSP-Patch): surgical validation-only pruning of
  low-SNR neurons, analytical residual bias removal, and damped Gauss-Newton
  VoV variance calibration.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import torch

from .config import FEATURE_NAMES, ModelConfig, RunConfig
from .model import (
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianLinear,
    BayesianReturnModel,
    ModelOutput,
)
from .probability import _gh_standard_normal_rule, gaussian_nll, inverse_softplus, npn_moments

# Pre-warm CPU GH rules outside torch.inference_mode so downstream inference_mode
# calls (e.g. model.predict) never cache inference tensors into _GH*_CACHE.
_gh_standard_normal_rule(11, torch.device("cpu"), torch.float32)
_gh_standard_normal_rule(11, torch.device("cpu"), torch.float64)
_gh_standard_normal_rule(7, torch.device("cpu"), torch.float32)
_gh_standard_normal_rule(7, torch.device("cpu"), torch.float64)

# E[log(chi^2_1)] = -gamma - log(2); adding +1.2703628454614782 de-biases log(e^2).
_LOG_CHI2_1_OFFSET = 1.2703628454614782
_CHUNK_ROWS = 16384


def _chunked_mean_std(
    x_mat: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float64 column mean and std in cache-sized chunks without full float64 copy."""
    n_rows, n_cols = x_mat.shape
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        x64 = x_mat.to(dtype=torch.float64)
        mean = x64.mean(dim=0)
        std = x64.std(dim=0, unbiased=False).clamp_min(1e-2)
        return mean, std
    sum_x = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
    sum_sq = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
    for start in range(0, n_rows, chunk_size):
        chunk = x_mat[start : start + chunk_size]
        sum_x.add_(chunk.sum(dim=0, dtype=torch.float64))
        sum_sq.add_((chunk * chunk).sum(dim=0, dtype=torch.float64))
    inv_n = 1.0 / float(max(n_rows, 1))
    mean = sum_x * inv_n
    var = (sum_sq * inv_n - mean.square()).clamp_min(0.0)
    return mean, torch.sqrt(var).clamp_min(1e-2)


def _chunked_xt_w_x(
    x_mat: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> torch.Tensor:
    """Compute float64 X^T diag(weights) X in cache-resident chunks."""
    n_rows, n_cols = x_mat.shape
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        x64 = x_mat.to(dtype=torch.float64)
        if weights is None:
            return x64.T @ x64
        return (x64 * weights.unsqueeze(1)).T @ x64
    gram = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=x_mat.device)
    w_cast = None if weights is None else weights.to(dtype=x_mat.dtype)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = x_mat[start:end]
        if w_cast is None:
            gram.add_((chunk.T @ chunk).to(dtype=torch.float64))
        else:
            wc = w_cast[start:end].unsqueeze(1)
            gram.add_(((chunk * wc).T @ chunk).to(dtype=torch.float64))
    return gram


def _chunked_xt_y(
    x_mat: torch.Tensor,
    vec: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> torch.Tensor:
    """Compute float64 X^T vec using zero-copy BLAS without full float64 copy of x_mat."""
    n_rows = x_mat.shape[0]
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        return x_mat.to(dtype=torch.float64).T @ vec.to(dtype=torch.float64)
    return (x_mat.T @ vec.to(dtype=x_mat.dtype)).to(dtype=torch.float64)


def _chunked_matvec(
    x_mat: torch.Tensor,
    vec: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> torch.Tensor:
    """Compute float64 X @ vec using zero-copy BLAS without full float64 copy of x_mat."""
    n_rows = x_mat.shape[0]
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        return x_mat.to(dtype=torch.float64) @ vec.to(dtype=torch.float64)
    return (x_mat @ vec.to(dtype=x_mat.dtype)).to(dtype=torch.float64)


def _chunked_xsq_matvec(
    x_mat: torch.Tensor,
    vec: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> torch.Tensor:
    """Compute float64 (X * X) @ vec in cache-resident chunks without full X^2 copy."""
    n_rows = x_mat.shape[0]
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        x64 = x_mat.to(dtype=torch.float64)
        return (x64 * x64) @ vec.to(dtype=torch.float64)
    out = torch.empty(n_rows, dtype=torch.float64, device=x_mat.device)
    v_cast = vec.to(dtype=x_mat.dtype)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = x_mat[start:end]
        out[start:end] = ((chunk * chunk) @ v_cast).to(dtype=torch.float64)
    return out


@dataclass(frozen=True, slots=True)
class LayerWeightAudit:
    """Per-layer weight-space audit metrics."""

    name: str
    in_features: int
    out_features: int
    parameter_count: int
    weight_mu_norm: float
    bias_mu_norm: float
    effective_svd_rank: float
    dead_neuron_count: int
    dead_neuron_fraction: float
    low_snr_weight_fraction: float
    snr_quantiles: dict[str, float]
    kl_divergence: float
    mean_posterior_std: float


@dataclass(frozen=True, slots=True)
class WeightAuditReport:
    """Full structural and SNR audit of a ``BayesianReturnModel``."""

    total_parameters: int
    total_kl_divergence: float
    layers: tuple[LayerWeightAudit, ...]
    overall_snr_quantiles: dict[str, float]
    hidden_dead_neuron_count: int
    hidden_dead_neuron_fraction: float
    summary_skip_output_weight_norm: float
    summary_skip_mean_head_norm: float
    summary_skip_var_head_norm: float
    mlp_output_head_weight_norm: float
    mlp_output_mean_head_norm: float
    mlp_output_var_head_norm: float
    vov_head_weights: dict[str, float] | None
    vov_head_intercept: float | None
    top_summary_channels: tuple[tuple[str, float, float], ...]
    top_input_channels: tuple[tuple[str, float], ...]
    kl_by_module: dict[str, float]


@dataclass(frozen=True, slots=True)
class WeightPatchReport:
    """Audit trail of surgical validation-only weight edits."""

    pruned_neurons: int
    pruned_neurons_by_layer: dict[str, int]
    mean_bias_shift: float
    variance_bias_shift: float
    vov_weight_delta_norm: float
    modified_parameter_count: int
    total_parameter_count: int
    modified_parameter_fraction: float
    val_nll_before: float
    val_nll_after: float
    val_nll_improvement: float


def _as_float_tensor(
    value: torch.Tensor | np.ndarray,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(dtype=dtype)
    else:
        tensor = torch.as_tensor(np.asarray(value), dtype=dtype)
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor


def _validate_target_vector(
    y: torch.Tensor | np.ndarray,
    expected_len: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> torch.Tensor:
    target = _as_float_tensor(y, dtype=dtype, device=device)
    if target.ndim == 2 and target.shape[1] == 1:
        target = target.squeeze(1)
    elif target.ndim != 1:
        raise ValueError(f"target y must be 1D [N] or [N, 1], got {tuple(target.shape)}")
    if target.shape[0] != expected_len:
        raise ValueError(f"target length {target.shape[0]} does not match examples {expected_len}")
    if not torch.isfinite(target).all():
        raise ValueError("target y must be finite")
    return target


def _std_to_rho(
    std: torch.Tensor,
    std_floor: float,
    *,
    min_excess: float = 1e-6,
    max_std: float = 50.0,
) -> torch.Tensor:
    """Map target posterior std to exact inverse-softplus ``rho``."""
    clamped = std.to(dtype=torch.float64).clamp(min=std_floor + min_excess, max=max_std)
    excess = clamped - float(std_floor)
    return torch.where(
        excess > 20.0,
        excess,
        torch.log(torch.expm1(excess).clamp_min(1e-30)),
    )


def _scalar_std_to_rho(std: float, std_floor: float, *, min_excess: float = 1e-6) -> float:
    excess = max(float(std) - float(std_floor), min_excess)
    return inverse_softplus(excess)


def _sync_model(model: BayesianReturnModel) -> None:
    for layer in model._all_bayesian_layers():
        layer._sync_prior_buffers()
        layer._clear_caches()


def _resolve_model_config(
    window_x: torch.Tensor,
    static_x: torch.Tensor | None,
    config: RunConfig | ModelConfig | None,
    *,
    hidden_sizes: tuple[int, ...] = (64, 32),
    use_summary_skip: bool = True,
    stein_alpha: float = 0.10,
    input_leak: float = 0.05,
    prior_std: float = 0.1,
    rho_init: float = -4.0,
    std_floor: float = 1e-4,
    variance_floor: float = 1e-6,
) -> ModelConfig:
    if window_x.ndim != 3:
        raise ValueError(f"window_x must be 3D [N, W, D], got {tuple(window_x.shape)}")
    n_examples, win_size, num_feat = window_x.shape
    if n_examples < 1:
        raise ValueError("window_x must be non-empty")
    if static_x is None:
        num_static = 0
    else:
        if static_x.ndim != 2 or static_x.shape[0] != n_examples:
            raise ValueError(
                f"static_x must have shape [{n_examples}, S], got {tuple(static_x.shape)}"
            )
        num_static = int(static_x.shape[1])

    if config is None:
        return ModelConfig(
            window_size=int(win_size),
            dynamic_features=int(num_feat),
            static_features=num_static,
            hidden_sizes=tuple(int(w) for w in hidden_sizes),
            use_summary_skip=bool(use_summary_skip),
            stein_alpha=float(stein_alpha),
            input_leak=float(input_leak),
            prior_std=float(prior_std),
            rho_init=float(rho_init),
            std_floor=float(std_floor),
            variance_floor=float(variance_floor),
        )

    mcfg = config.model_config if isinstance(config, RunConfig) else config
    if mcfg.window_size != win_size or mcfg.dynamic_features != num_feat:
        raise ValueError(
            f"window_x shape {tuple(window_x.shape[1:])} does not match config "
            f"({mcfg.window_size}, {mcfg.dynamic_features})"
        )
    if mcfg.static_features != num_static:
        raise ValueError(
            f"static_x width {num_static} does not match config static_features "
            f"{mcfg.static_features}"
        )
    return mcfg


def _build_model_from_config(mcfg: ModelConfig) -> BayesianReturnModel:
    return BayesianReturnModel(
        window_size=mcfg.window_size,
        num_features=mcfg.dynamic_features,
        num_static_features=mcfg.static_features,
        prior_std=mcfg.prior_std,
        rho_init=mcfg.rho_init,
        std_floor=mcfg.std_floor,
        variance_floor=mcfg.variance_floor,
        hidden_sizes=mcfg.hidden_sizes,
        use_summary_skip=mcfg.use_summary_skip,
        stein_alpha=mcfg.stein_alpha,
        input_leak=mcfg.input_leak,
    )


def _infer_feature_names(
    num_features: int,
    feature_names: Sequence[str] | None,
) -> list[str]:
    if feature_names is not None:
        names = list(feature_names)
        if len(names) != num_features:
            raise ValueError(f"expected {num_features} feature_names, got {len(names)}")
        return names
    names = list(FEATURE_NAMES)
    if num_features > len(names):
        names.extend(f"extra_feature_{i}" for i in range(len(names), num_features))
    return names[:num_features]


def _infer_static_names(
    num_static: int,
    static_names: Sequence[str] | None,
    config: RunConfig | ModelConfig | None = None,
) -> list[str]:
    if static_names is not None:
        names = list(static_names)
        if len(names) != num_static:
            raise ValueError(f"expected {num_static} static_names, got {len(names)}")
        return names
    if isinstance(config, RunConfig) and config.resolved_static_features == num_static:
        return [
            *(f"log_rv_{h}" for h in config.rv_horizons),
            *(f"log_gk_{h}" for h in config.gk_horizons),
            *(f"log_semivar_{h}" for h in config.semivariance_horizons),
        ]
    return [f"static_{i}" for i in range(num_static)]


def _summary_channel_names(
    feat_names: Sequence[str],
    stat_names: Sequence[str],
) -> list[str]:
    names = [
        *(f"win_mean:{n}" for n in feat_names),
        *(f"win_log_rms:{n}" for n in feat_names),
        *(f"win_latest:{n}" for n in feat_names),
    ]
    if stat_names:
        names.extend(f"static_val:{n}" for n in stat_names)
        names.extend(f"static_log_rms:{n}" for n in stat_names)
    return names


def _vov_channel_names(
    feat_names: Sequence[str],
    num_static: int,
) -> list[str]:
    names = [
        *(f"vov:{n}" for n in feat_names),
        *(f"max_jump:{n}" for n in feat_names),
    ]
    if num_static > 0:
        names.extend(["static_rv_std", "static_rv_slope", "static_rv_max"])
    return names


def _effective_svd_rank(weight_mu: torch.Tensor) -> float:
    svals = torch.linalg.svdvals(weight_mu.detach().to(dtype=torch.float64, device="cpu"))
    total = float(svals.sum().item())
    if svals.numel() == 0 or total <= 1e-12:
        return 0.0
    probs = (svals / total).clamp_min(1e-30)
    entropy = float(-(probs * probs.log()).sum().item())
    return float(math.exp(entropy))


def _snr_quantiles(snr_flat: torch.Tensor) -> dict[str, float]:
    if snr_flat.numel() == 0:
        return {"p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0, "mean": 0.0}
    vals = snr_flat.detach().to(dtype=torch.float64, device="cpu")
    probs = torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], dtype=torch.float64)
    q = torch.quantile(vals, probs)
    return {
        "p10": float(q[0].item()),
        "p25": float(q[1].item()),
        "p50": float(q[2].item()),
        "p75": float(q[3].item()),
        "p90": float(q[4].item()),
        "mean": float(vals.mean().item()),
    }


def _audit_single_layer(name: str, layer: BayesianLinear) -> tuple[LayerWeightAudit, torch.Tensor]:
    w_mu = layer.weight_mu.detach()
    b_mu = layer.bias_mu.detach()
    w_std, b_std = layer.posterior_std()
    w_std = w_std.detach()
    b_std = b_std.detach()
    snr = w_mu.abs() / w_std.clamp_min(1e-12)
    row_max_snr = snr.max(dim=1).values
    dead_count = int((row_max_snr < 1.0).sum().item())
    out_f = int(layer.out_features)
    low_snr_frac = float((snr < 1.0).to(torch.float64).mean().item())
    param_count = sum(p.numel() for p in layer.parameters())
    all_std = torch.cat((w_std.reshape(-1), b_std.reshape(-1)))
    audit = LayerWeightAudit(
        name=name,
        in_features=int(layer.in_features),
        out_features=out_f,
        parameter_count=int(param_count),
        weight_mu_norm=float(w_mu.norm().item()),
        bias_mu_norm=float(b_mu.norm().item()),
        effective_svd_rank=_effective_svd_rank(w_mu),
        dead_neuron_count=dead_count,
        dead_neuron_fraction=dead_count / float(out_f),
        low_snr_weight_fraction=low_snr_frac,
        snr_quantiles=_snr_quantiles(snr.reshape(-1)),
        kl_divergence=float(layer.kl_divergence().item()),
        mean_posterior_std=float(all_std.mean().item()),
    )
    return audit, snr.reshape(-1)


@torch.no_grad()
def audit_model_weights(
    model: BayesianReturnModel,
    *,
    feature_names: Sequence[str] | None = None,
    static_names: Sequence[str] | None = None,
    top_k: int = 15,
) -> WeightAuditReport:
    """Inspect raw parameter tensors of a ``BayesianReturnModel`` without running data."""
    model.validate()
    feat_names = _infer_feature_names(model.num_features, feature_names)
    stat_names = _infer_static_names(model.num_static_features, static_names)

    layer_audits: list[LayerWeightAudit] = []
    all_snrs: list[torch.Tensor] = []
    kl_by_module: dict[str, float] = {}

    hidden_dead = 0
    hidden_total = 0
    num_bnn = len(model.bnn_layers)
    for idx, mod in enumerate(model.bnn_layers):
        layer = cast(BayesianLinear, mod)
        lname = f"bnn_layers.{idx}"
        audit, snr_flat = _audit_single_layer(lname, layer)
        layer_audits.append(audit)
        all_snrs.append(snr_flat)
        kl_by_module[lname] = audit.kl_divergence
        if idx < num_bnn - 1:
            hidden_dead += audit.dead_neuron_count
            hidden_total += audit.out_features

    if model.summary_skip is not None:
        audit, snr_flat = _audit_single_layer("summary_skip", model.summary_skip)
        layer_audits.append(audit)
        all_snrs.append(snr_flat)
        kl_by_module["summary_skip"] = audit.kl_divergence

        skip_w = model.summary_skip.weight_mu.detach().cpu()
        skip_norm = float(skip_w.norm().item())
        skip_mean_norm = float(skip_w[0].norm().item())
        skip_var_norm = float(skip_w[1].norm().item())
        sum_names = _summary_channel_names(feat_names, stat_names)
        channels = [
            (sum_names[i], float(skip_w[0, i].item()), float(skip_w[1, i].item()))
            for i in range(len(sum_names))
        ]
        channels.sort(key=lambda item: max(abs(item[1]), abs(item[2])), reverse=True)
        top_summary = tuple(channels[:top_k])
    else:
        skip_norm = 0.0
        skip_mean_norm = 0.0
        skip_var_norm = 0.0
        top_summary = ()

    if model.vov_head is not None:
        audit, snr_flat = _audit_single_layer("vov_head", model.vov_head)
        layer_audits.append(audit)
        all_snrs.append(snr_flat)
        kl_by_module["vov_head"] = audit.kl_divergence

        vov_w = model.vov_head.weight_mu.detach().cpu().reshape(-1)
        vov_names = _vov_channel_names(feat_names, model.num_static_features)
        vov_dict = {vov_names[i]: float(vov_w[i].item()) for i in range(len(vov_names))}
        vov_bias = float(model.vov_head.bias_mu.detach().cpu()[0].item())
    else:
        vov_dict = None
        vov_bias = None

    first_w = cast(BayesianLinear, model.bnn_layers[0]).weight_mu.detach().cpu()
    col_norms = first_w.norm(dim=0)
    win_len = model.window_size
    n_feat = model.num_features
    input_names = [
        f"{feat_names[d]}@t-{win_len - 1 - t}" for t in range(win_len) for d in range(n_feat)
    ] + list(stat_names)
    in_ranked = [(input_names[i], float(col_norms[i].item())) for i in range(len(input_names))]
    in_ranked.sort(key=lambda item: item[1], reverse=True)
    top_inputs = tuple(in_ranked[:top_k])

    out_layer = cast(BayesianLinear, model.bnn_layers[-1])
    out_w = out_layer.weight_mu.detach().cpu()
    overall_snr = _snr_quantiles(torch.cat(all_snrs))

    return WeightAuditReport(
        total_parameters=model.count_parameters(),
        total_kl_divergence=sum(kl_by_module.values()),
        layers=tuple(layer_audits),
        overall_snr_quantiles=overall_snr,
        hidden_dead_neuron_count=hidden_dead,
        hidden_dead_neuron_fraction=(
            hidden_dead / float(hidden_total) if hidden_total > 0 else 0.0
        ),
        summary_skip_output_weight_norm=skip_norm,
        summary_skip_mean_head_norm=skip_mean_norm,
        summary_skip_var_head_norm=skip_var_norm,
        mlp_output_head_weight_norm=float(out_w.norm().item()),
        mlp_output_mean_head_norm=float(out_w[0].norm().item()),
        mlp_output_var_head_norm=float(out_w[1].norm().item()),
        vov_head_weights=vov_dict,
        vov_head_intercept=vov_bias,
        top_summary_channels=top_summary,
        top_input_channels=top_inputs,
        kl_by_module=kl_by_module,
    )


def _find_return_feature_indices(feat_names: Sequence[str]) -> tuple[int, int | None, int | None]:
    """Identify primary return, high_log_return, and low_log_return channel indices."""
    ret_idx = next(
        (i for i, n in enumerate(feat_names) if n == "close_log_return"),
        None,
    )
    if ret_idx is None:
        ret_idx = next(
            (i for i, n in enumerate(feat_names) if "close" in n and "lag" not in n),
            0 if len(feat_names) <= 3 else 3,
        )
    high_idx = next((i for i, n in enumerate(feat_names) if "high" in n), None)
    low_idx = next((i for i, n in enumerate(feat_names) if "low" in n), None)
    return int(ret_idx), high_idx, low_idx


def _parse_horizon(name: str, default: int) -> int:
    match = re.search(r"(\d+)", name)
    return int(match.group(1)) if match else default


def _program_zero_unused_rows(
    layer: BayesianLinear,
    start_row: int,
    *,
    tight_std: float = 2e-3,
) -> None:
    if start_row >= layer.out_features:
        return
    layer.weight_mu[start_row:, :].zero_()
    layer.bias_mu[start_row:].zero_()
    rho = _scalar_std_to_rho(layer.std_floor + tight_std, layer.std_floor)
    layer.weight_rho[start_row:, :].fill_(rho)
    layer.bias_rho[start_row:].fill_(rho)


def _set_layer_rho_from_active_mask(
    layer: BayesianLinear,
    active_mask: torch.Tensor,
    *,
    active_std: float,
    inactive_std: float,
    bias_std: float,
) -> None:
    rho_active = _scalar_std_to_rho(layer.std_floor + active_std, layer.std_floor)
    rho_inactive = _scalar_std_to_rho(layer.std_floor + inactive_std, layer.std_floor)
    rho_bias = _scalar_std_to_rho(layer.std_floor + bias_std, layer.std_floor)
    layer.weight_rho.copy_(
        torch.where(
            active_mask,
            torch.full_like(layer.weight_rho, rho_active),
            torch.full_like(layer.weight_rho, rho_inactive),
        )
    )
    layer.bias_rho.fill_(rho_bias)


@torch.no_grad()
def compile_domain_prior_weights(
    window_x: torch.Tensor | np.ndarray,
    static_x: torch.Tensor | np.ndarray | None = None,
    *,
    config: RunConfig | ModelConfig | None = None,
    feature_names: Sequence[str] | None = None,
    static_names: Sequence[str] | None = None,
    horizon_bars: int = 15,
    hidden_sizes: tuple[int, ...] = (64, 32),
    prior_std: float = 0.1,
    std_floor: float = 1e-4,
    variance_floor: float = 1e-6,
    stein_alpha: float = 0.10,
    input_leak: float = 0.05,
) -> BayesianReturnModel:
    """WSP-0: Compile pure domain-prior weights directly without target y or SGD."""
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be positive")
    win_t = _as_float_tensor(window_x, dtype=torch.float32)
    static_t = None if static_x is None else _as_float_tensor(static_x, dtype=torch.float32)
    if not torch.isfinite(win_t).all() or (
        static_t is not None and not torch.isfinite(static_t).all()
    ):
        raise ValueError("window_x and static_x must be finite")

    mcfg = _resolve_model_config(
        win_t,
        static_t,
        config,
        hidden_sizes=hidden_sizes,
        use_summary_skip=True,
        stein_alpha=stein_alpha,
        input_leak=input_leak,
        prior_std=prior_std,
        std_floor=std_floor,
        variance_floor=variance_floor,
    )
    model = _build_model_from_config(mcfg)
    model.eval()

    feat_names = _infer_feature_names(mcfg.dynamic_features, feature_names)
    stat_names = _infer_static_names(mcfg.static_features, static_names, config)
    ret_idx, high_idx, low_idx = _find_return_feature_indices(feat_names)

    model.fit_summary_whitening(win_t, static_t)
    pre = model.precompute_inputs(win_t, static_t)

    D = mcfg.dynamic_features
    S = mcfg.static_features
    W = mcfg.window_size

    # 1. Program summary_skip row 0 (HAR-RV + GK + semivar + leverage + dt_bars + log_rms)
    #    and row 1 (vol-of-vol prior on log-rms / log-RV).
    if model.summary_skip is not None:
        sum_dim = 3 * D + 2 * S
        w0_raw = torch.zeros(sum_dim, dtype=torch.float64)
        w1_raw = torch.zeros(sum_dim, dtype=torch.float64)

        # Window log_rms on return & range features (indices D..2D-1), plus mild downside leverage on win_mean.
        win_vol_weight = 0.28 if S == 0 else 0.15
        w0_raw[D + ret_idx] = win_vol_weight
        w1_raw[D + ret_idx] = 0.12
        w0_raw[ret_idx] = -0.06  # negative mean return -> higher future vol (leverage)
        if high_idx is not None and low_idx is not None:
            w0_raw[D + high_idx] += 0.08
            w0_raw[D + low_idx] += 0.08
            w1_raw[D + high_idx] += 0.05
            w1_raw[D + low_idx] += 0.05

        if S > 0:
            rv_indices: list[tuple[int, int]] = []
            gk_indices: list[tuple[int, int]] = []
            sv_indices: list[tuple[int, int]] = []
            dt_indices: list[int] = []
            other_indices: list[int] = []
            for idx, sname in enumerate(stat_names):
                low_name = sname.lower()
                if "dt" in low_name:
                    dt_indices.append(idx)
                elif "semivar" in low_name or "downside" in low_name or "neg" in low_name:
                    sv_indices.append((idx, _parse_horizon(low_name, horizon_bars * (idx + 1))))
                elif "gk" in low_name:
                    gk_indices.append((idx, _parse_horizon(low_name, horizon_bars * (idx + 1))))
                elif "rv" in low_name:
                    rv_indices.append((idx, _parse_horizon(low_name, horizon_bars * (idx + 1))))
                else:
                    other_indices.append(idx)

            static_base = 3 * D
            if rv_indices:
                decays = torch.tensor(
                    [math.exp(-0.5 * math.log1p(h / float(horizon_bars))) for _, h in rv_indices],
                    dtype=torch.float64,
                )
                decays = decays / decays.sum()
                for (s_i, _), wt in zip(rv_indices, decays.tolist(), strict=True):
                    w0_raw[static_base + s_i] = 0.55 * wt
                    w1_raw[static_base + s_i] = 0.18 * wt
            if gk_indices:
                decays = torch.tensor(
                    [math.exp(-0.5 * math.log1p(h / float(horizon_bars))) for _, h in gk_indices],
                    dtype=torch.float64,
                )
                decays = decays / decays.sum()
                for (s_i, _), wt in zip(gk_indices, decays.tolist(), strict=True):
                    w0_raw[static_base + s_i] = 0.25 * wt
                    w1_raw[static_base + s_i] = 0.10 * wt
            if sv_indices:
                decays = torch.tensor(
                    [math.exp(-0.5 * math.log1p(h / float(horizon_bars))) for _, h in sv_indices],
                    dtype=torch.float64,
                )
                decays = decays / decays.sum()
                for (s_i, _), wt in zip(sv_indices, decays.tolist(), strict=True):
                    w0_raw[static_base + s_i] = 0.15 * wt
                    w1_raw[static_base + s_i] = 0.12 * wt
            if dt_indices:
                for s_i in dt_indices:
                    w0_raw[static_base + s_i] = 0.12 / len(dt_indices)
            if other_indices:
                decays = torch.tensor(
                    [math.exp(-0.35 * k) for k in range(len(other_indices))],
                    dtype=torch.float64,
                )
                decays = decays / decays.sum()
                for s_i, wt in zip(other_indices, decays.tolist(), strict=True):
                    w0_raw[static_base + s_i] = 0.70 * wt
                    w1_raw[static_base + s_i] = 0.20 * wt

        # Convert raw summary weights into whitened coordinates:
        # (s_raw - mean) @ w_raw == summary_x @ (whiten^{-1} @ w_raw).
        whiten_64 = model.summary_whiten.detach().to(dtype=torch.float64)
        w0_white = torch.linalg.solve(whiten_64.T, w0_raw)
        w1_white = torch.linalg.solve(whiten_64.T, w1_raw)

        # Keep norms well-conditioned even if synthetic features have extreme variance.
        if float(w0_white.norm().item()) > 4.0:
            w0_white = w0_white * (4.0 / float(w0_white.norm().item()))
        if float(w1_white.norm().item()) > 2.0:
            w1_white = w1_white * (2.0 / float(w1_white.norm().item()))

        skip = model.summary_skip
        skip.weight_mu[0].copy_(w0_white.to(dtype=skip.weight_mu.dtype))
        skip.weight_mu[1].copy_(w1_white.to(dtype=skip.weight_mu.dtype))
        skip.bias_mu.zero_()

        # Calibrated epistemic std >= 0.04 on every whitened summary coordinate
        # guarantees strict OOD epistemic monotonicity along any direction.
        std0 = (0.04 + 0.12 * w0_white.abs()).clamp(min=0.04, max=0.5)
        std1 = (0.02 + 0.08 * w1_white.abs()).clamp(min=0.02, max=0.3)
        skip.weight_rho[0].copy_(_std_to_rho(std0, skip.std_floor).to(dtype=skip.weight_rho.dtype))
        skip.weight_rho[1].copy_(_std_to_rho(std1, skip.std_floor).to(dtype=skip.weight_rho.dtype))
        skip.bias_rho[0].fill_(_scalar_std_to_rho(0.10, skip.std_floor))
        skip.bias_rho[1].fill_(_scalar_std_to_rho(0.05, skip.std_floor))

    # 2. Program Stein-Weierstrass regime-detector circuits into bnn_layers.
    flat_b = pre.flat_bounded.to(dtype=torch.float64)
    feat_std = flat_b.std(dim=0, unbiased=False).clamp_min(1e-2)
    feat_mean = flat_b.mean(dim=0)

    layer0 = cast(BayesianLinear, model.bnn_layers[0])
    in_dim = layer0.in_features
    h0 = layer0.out_features

    circuits_w: list[torch.Tensor] = []
    circuits_b: list[float] = []
    circuit_tags: list[str] = []

    def _add_normalized_circuit(raw_w: torch.Tensor, shift: float, scale: float, tag: str) -> None:
        proj = flat_b @ raw_w
        p_mean = float(proj.mean().item())
        p_std = max(float(proj.std(unbiased=False).item()), 1e-2)
        gain = scale / p_std
        circuits_w.append(gain * raw_w)
        circuits_b.append(-gain * p_mean + shift)
        circuit_tags.append(tag)

    # (a) Window short-vs-long shock / return bursts (works for S >= 0).
    w_short = max(2, W // 6)
    w_mid = max(w_short + 1, W // 2)
    short_ret_w = torch.zeros(in_dim, dtype=torch.float64)
    for t in range(W - w_short, W):
        short_ret_w[t * D + ret_idx] = 1.0 / float(w_short)
    long_ret_w = torch.zeros(in_dim, dtype=torch.float64)
    for t in range(0, W):
        long_ret_w[t * D + ret_idx] = 1.0 / float(W)

    # Downside crash detectors (negative recent return shifts into NPN upper branch).
    _add_normalized_circuit(-short_ret_w, shift=1.5, scale=1.5, tag="crash")
    _add_normalized_circuit(-long_ret_w, shift=1.2, scale=1.2, tag="crash")

    # Individual recent-bar shock energy detectors (NPN even bell acts as r_t^2).
    for lag in range(min(4, W)):
        t = W - 1 - lag
        bar_w = torch.zeros(in_dim, dtype=torch.float64)
        bar_w[t * D + ret_idx] = 1.0
        _add_normalized_circuit(bar_w, shift=0.0, scale=1.5, tag="burst")

    # Intrabar range jump detector if high/low present.
    if high_idx is not None and low_idx is not None:
        rng_w = torch.zeros(in_dim, dtype=torch.float64)
        for t in range(W - w_short, W):
            rng_w[t * D + high_idx] = 1.0 / float(w_short)
            rng_w[t * D + low_idx] = -1.0 / float(w_short)
        _add_normalized_circuit(rng_w, shift=1.2, scale=1.5, tag="jump")

    # Short vs medium return contrast.
    mid_ret_w = torch.zeros(in_dim, dtype=torch.float64)
    for t in range(W - w_mid, W):
        mid_ret_w[t * D + ret_idx] = 1.0 / float(w_mid)
    _add_normalized_circuit(short_ret_w - mid_ret_w, shift=0.0, scale=1.5, tag="burst")

    # (b) Static multi-scale burst, GK/RV jump, downside semivar, and extreme-vol circuits.
    if S > 0:
        s_off = W * D
        rv_pos = [
            i for i, n in enumerate(stat_names) if "rv" in n.lower() and "semivar" not in n.lower()
        ]
        gk_pos = [i for i, n in enumerate(stat_names) if "gk" in n.lower()]
        sv_pos = [
            i
            for i, n in enumerate(stat_names)
            if "semivar" in n.lower() or "downside" in n.lower() or "neg" in n.lower()
        ]
        if len(rv_pos) >= 2:
            burst_w = torch.zeros(in_dim, dtype=torch.float64)
            burst_w[s_off + rv_pos[0]] = 1.0
            burst_w[s_off + rv_pos[-1]] = -1.0
            _add_normalized_circuit(burst_w, shift=1.5, scale=1.5, tag="burst")
            _add_normalized_circuit(burst_w, shift=-1.5, scale=1.5, tag="burst")
        elif S >= 2:
            burst_w = torch.zeros(in_dim, dtype=torch.float64)
            burst_w[s_off] = 1.0
            burst_w[s_off + S - 1] = -1.0
            _add_normalized_circuit(burst_w, shift=1.5, scale=1.5, tag="burst")

        if gk_pos and rv_pos:
            jump_w = torch.zeros(in_dim, dtype=torch.float64)
            jump_w[s_off + gk_pos[0]] = 1.0
            jump_w[s_off + rv_pos[0]] = -1.0
            _add_normalized_circuit(jump_w, shift=1.4, scale=1.5, tag="jump")
            _add_normalized_circuit(jump_w, shift=-1.4, scale=1.5, tag="jump")

        if sv_pos and rv_pos:
            lev_w = torch.zeros(in_dim, dtype=torch.float64)
            lev_w[s_off + sv_pos[0]] = 1.0
            lev_w[s_off + rv_pos[0]] = -1.0
            _add_normalized_circuit(lev_w, shift=1.5, scale=1.5, tag="crash")

        # Extreme-vol saturator across all static features.
        ext_w = torch.zeros(in_dim, dtype=torch.float64)
        ext_w[s_off:] = 1.0 / float(S)
        _add_normalized_circuit(ext_w, shift=1.6, scale=1.4, tag="extreme")
        _add_normalized_circuit(ext_w, shift=-1.6, scale=1.4, tag="extreme")
    else:
        # Extreme return regime saturator from standardized window energy direction.
        ext_w = feat_mean * 0.0
        for t in range(W):
            ext_w[t * D + ret_idx] = 1.0 / float(W)
        _add_normalized_circuit(ext_w / feat_std.mean(), shift=1.6, scale=1.4, tag="extreme")
        _add_normalized_circuit(ext_w / feat_std.mean(), shift=-1.6, scale=1.4, tag="extreme")

    n_used0 = min(h0, len(circuits_w))
    layer0.weight_mu.zero_()
    layer0.bias_mu.zero_()
    active_mask0 = torch.zeros_like(layer0.weight_mu, dtype=torch.bool)
    for row in range(n_used0):
        w_row = circuits_w[row].to(dtype=layer0.weight_mu.dtype)
        layer0.weight_mu[row].copy_(w_row)
        layer0.bias_mu[row] = float(circuits_b[row])
        active_mask0[row] = w_row.abs() > 0.0

    _set_layer_rho_from_active_mask(
        layer0,
        active_mask0,
        active_std=0.015,
        inactive_std=2e-4,
        bias_std=0.015,
    )
    _program_zero_unused_rows(layer0, n_used0, tight_std=2e-4)

    # Wire intermediate hidden layers (if depth >= 2) into 4 clean regime-summary channels.
    num_bnn = len(model.bnn_layers)
    active_tags = circuit_tags[:n_used0]
    tag_groups = ("burst", "crash", "jump", "extreme")

    if num_bnn >= 3:
        layer1 = cast(BayesianLinear, model.bnn_layers[1])
        layer1.weight_mu.zero_()
        layer1.bias_mu.zero_()
        active_mask1 = torch.zeros_like(layer1.weight_mu, dtype=torch.bool)
        n_used1 = min(layer1.out_features, len(tag_groups))
        for g_idx in range(n_used1):
            tname = tag_groups[g_idx]
            cols = [i for i, tag in enumerate(active_tags) if tag == tname]
            if not cols:
                cols = list(range(n_used0))
            inv_c = 0.8 / math.sqrt(float(len(cols)))
            for col in cols:
                layer1.weight_mu[g_idx, col] = inv_c
                active_mask1[g_idx, col] = True
            layer1.bias_mu[g_idx] = 0.5
        _set_layer_rho_from_active_mask(
            layer1, active_mask1, active_std=0.02, inactive_std=5e-4, bias_std=0.02
        )
        _program_zero_unused_rows(layer1, n_used1, tight_std=5e-4)

        for mid_idx in range(2, num_bnn - 1):
            mid = cast(BayesianLinear, model.bnn_layers[mid_idx])
            mid.weight_mu.zero_()
            mid.bias_mu.zero_()
            n_pass = min(mid.in_features, mid.out_features, n_used1)
            mid_mask = torch.zeros_like(mid.weight_mu, dtype=torch.bool)
            for k in range(n_pass):
                mid.weight_mu[k, k] = 1.0
                mid_mask[k, k] = True
            _set_layer_rho_from_active_mask(
                mid, mid_mask, active_std=0.02, inactive_std=5e-4, bias_std=0.02
            )
            _program_zero_unused_rows(mid, n_pass, tight_std=5e-4)
        out_in_used = n_used1
    else:
        out_in_used = n_used0

    # Output layer of BNN trunk: gentle regime corrections on row 0, positive uncertainty on row 1.
    out_layer = cast(BayesianLinear, model.bnn_layers[-1])
    out_layer.weight_mu.zero_()
    out_layer.bias_mu.zero_()
    out_mask = torch.zeros_like(out_layer.weight_mu, dtype=torch.bool)
    scale_out = 0.04 / math.sqrt(float(max(out_in_used, 1)))
    for col in range(out_in_used):
        out_layer.weight_mu[0, col] = scale_out
        out_layer.weight_mu[1, col] = 0.08 / math.sqrt(float(max(out_in_used, 1)))
        out_mask[:, col] = True
    _set_layer_rho_from_active_mask(
        out_layer, out_mask, active_std=0.03, inactive_std=5e-4, bias_std=0.04
    )

    # 3. Program vov_head aleatoric variance intercept + positive VoV/jump slopes.
    if model.vov_head is not None:
        vov_x = pre.vov_x
        assert vov_x is not None
        vov_head = model.vov_head
        vov_w = torch.zeros(vov_head.in_features, dtype=torch.float64)
        # vov indices [0..D-1], max_jump [D..2D-1], static_vov [2D..2D+2]
        vov_w[ret_idx] = 0.18
        vov_w[D + ret_idx] = 0.25
        if high_idx is not None and low_idx is not None:
            vov_w[high_idx] = 0.08
            vov_w[low_idx] = 0.08
            vov_w[D + high_idx] = 0.10
            vov_w[D + low_idx] = 0.10
        if S > 0:
            vov_w[2 * D] = 0.18  # static_rv_std
            vov_w[2 * D + 1] = 0.12  # static_rv_slope
            vov_w[2 * D + 2] = 0.12  # static_rv_max

        vov_head.weight_mu[0].copy_(vov_w.to(dtype=vov_head.weight_mu.dtype))
        # Target prior baseline aleatoric variance ~ 0.30 (log_var = -1.204).
        prior_log_var = -1.204
        p_prior = (prior_log_var - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE
        target_logit = math.log(p_prior / (1.0 - p_prior))
        mean_vov = float((vov_x.to(dtype=torch.float64) @ vov_w).mean().item())
        vov_head.bias_mu[0] = float(target_logit - mean_vov)

        vov_std = (0.02 + 0.10 * vov_w.abs()).clamp(min=0.02, max=0.25)
        vov_head.weight_rho[0].copy_(
            _std_to_rho(vov_std, vov_head.std_floor).to(dtype=vov_head.weight_rho.dtype)
        )
        vov_head.bias_rho[0] = _scalar_std_to_rho(0.04, vov_head.std_floor)
    else:
        # When summary_skip/vov_head is off, place baseline variance intercept on out_layer.bias_mu[1].
        prior_log_var = -1.204
        p_prior = (prior_log_var - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE
        out_layer.bias_mu[1] = math.log(p_prior / (1.0 - p_prior))

    _sync_model(model)
    model.validate()
    return model


def _select_ridge_gcv(
    x: torch.Tensor,
    y: torch.Tensor,
    candidates: tuple[float, ...] = (0.5, 2.0, 8.0, 25.0, 80.0, 250.0),
) -> float:
    """Closed-form SVD Generalized Cross-Validation ridge selection."""
    n_rows = x.shape[0]
    if n_rows <= 4:
        return candidates[min(2, len(candidates) - 1)]
    xc = x.to(dtype=torch.float64)
    xc = xc - xc.mean(dim=0, keepdim=True)
    yc = y.to(dtype=torch.float64).reshape(-1)
    yc = yc - yc.mean()
    u_mat, svals, _ = torch.linalg.svd(xc, full_matrices=False)
    z = u_mat.T @ yc
    s2 = svals.square()
    y_norm_sq = float(yc.square().sum().item())
    y_perp_sq = max(y_norm_sq - float(z.square().sum().item()), 0.0)

    best_lam = candidates[0]
    best_gcv = float("inf")
    for lam in candidates:
        weights = lam / (s2 + lam)
        df = float((s2 / (s2 + lam)).sum().item()) + 1.0
        denom = max(1.0 - df / float(n_rows), 0.05)
        rss = y_perp_sq + float((weights * z).square().sum().item())
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = lam
    return float(best_lam)


def _solve_bayesian_ridge(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    weight_ridge: float,
    bias_ridge: float = 1e-4,
    variance_floor: float = 1e-6,
) -> tuple[torch.Tensor, float, torch.Tensor, float]:
    """Exact closed-form Bayesian Ridge posterior mean and Laplace diagonal std.

    Returns ``(w_mu, b_mu, w_std, b_std)``.
    """
    x64 = x.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64).reshape(-1)
    n_rows, n_cols = x64.shape
    ones = torch.ones((n_rows, 1), dtype=torch.float64, device=x64.device)
    design = torch.cat((x64, ones), dim=1)

    pen = torch.full(
        (n_cols + 1,), float(max(weight_ridge, 1e-8)), dtype=torch.float64, device=x64.device
    )
    pen[-1] = float(max(bias_ridge, 1e-8))

    gram = design.T @ design
    a_mat = gram + torch.diag(pen)
    rhs = design.T @ y64

    chol = torch.linalg.cholesky(a_mat)
    theta = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
    resid = y64 - design @ theta

    eye = torch.eye(n_cols + 1, dtype=torch.float64, device=x64.device)
    a_inv = torch.cholesky_solve(eye, chol)
    eff_df = float((a_inv * gram).sum().item())
    dof = max(float(n_rows) - eff_df, 1.0)
    sigma_e2 = max(float(resid.square().sum().item()) / dof, float(variance_floor))

    # Variational I-projection KL(q || p) diagonal variance: sigma_j^2 = sigma_e^2 / A_{jj}.
    post_var = (sigma_e2 / torch.diag(a_mat).clamp_min(1e-12)).clamp_min(1e-12)
    post_std = torch.sqrt(post_var)
    return (
        theta[:-1],
        float(theta[-1].item()),
        post_std[:-1],
        float(post_std[-1].item()),
    )


def _canonical_svd_directions(x_centered: torch.Tensor, max_dirs: int) -> torch.Tensor:
    """Deterministic SVD right-singular vectors with canonical positive-max-abs sign."""
    if max_dirs <= 0 or x_centered.shape[0] < 1:
        return torch.empty((0, x_centered.shape[1]), dtype=torch.float64)
    _, _, vh = torch.linalg.svd(x_centered.to(dtype=torch.float64), full_matrices=False)
    k = min(max_dirs, vh.shape[0])
    dirs = vh[:k].clone()
    for i in range(k):
        idx = int(dirs[i].abs().argmax().item())
        if float(dirs[i, idx].item()) < 0.0:
            dirs[i].neg_()
    return dirs


def _gram_schmidt_directions(candidates: list[torch.Tensor]) -> list[torch.Tensor]:
    """Deterministically orthonormalize non-degenerate basis directions."""
    ortho: list[torch.Tensor] = []
    for vec in candidates:
        v = vec.clone().to(dtype=torch.float64)
        for q in ortho:
            v = v - torch.dot(v, q) * q
        norm = float(v.norm().item())
        if norm > 1e-8:
            v = v / norm
            idx = int(v.abs().argmax().item())
            if float(v[idx].item()) < 0.0:
                v.neg_()
            ortho.append(v)
    return ortho


def _fit_heteroscedastic_fisher_ridge(
    z_feat: torch.Tensor,
    e_sq: torch.Tensor,
    eta_target: torch.Tensor,
    *,
    weight_ridge: float,
    bias_ridge: float = 1e-3,
    variance_floor: float = 1e-6,
    max_iters: int = 8,
) -> tuple[torch.Tensor, float, torch.Tensor, float]:
    """Closed-form Ridge init + damped Fisher-scoring steps for lognormal variance head."""
    x64 = z_feat.to(dtype=torch.float64)
    e2 = e_sq.to(dtype=torch.float64).clamp_min(1e-12)
    n_rows, n_cols = x64.shape
    ones = torch.ones((n_rows, 1), dtype=torch.float64, device=x64.device)
    design = torch.cat((x64, ones), dim=1)

    w0, b0, _, _ = _solve_bayesian_ridge(
        x64,
        eta_target,
        weight_ridge=weight_ridge,
        bias_ridge=bias_ridge,
        variance_floor=variance_floor,
    )
    theta = torch.cat((w0, torch.tensor([b0], dtype=torch.float64, device=x64.device)))

    pen = torch.full(
        (n_cols + 1,), float(max(weight_ridge, 1e-6)), dtype=torch.float64, device=x64.device
    )
    pen[-1] = float(max(bias_ridge, 1e-6))

    def _penalized_nll(th: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
        eta = (design @ th).clamp(-15.0, 15.0)
        sig = torch.sigmoid(eta)
        sigma_sq = torch.exp(LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * sig) + float(variance_floor)
        nll = 0.5 * (torch.log(sigma_sq) + e2 / sigma_sq).sum()
        reg = 0.5 * (pen * th.square()).sum()
        return float((nll + reg).item()), sig, sigma_sq

    cur_loss, sig, sigma_sq = _penalized_nll(theta)
    h_fisher = torch.diag(pen)

    for _ in range(max_iters):
        g = LOG_VARIANCE_RANGE * sig * (1.0 - sig)
        grad_data = 0.5 * (design.T @ (g * (1.0 - e2 / sigma_sq)))
        grad = grad_data + pen * theta
        fisher_w = (0.5 * g.square()).clamp_min(1e-6)
        h_fisher = (design * fisher_w.unsqueeze(-1)).T @ design + torch.diag(pen)
        chol = torch.linalg.cholesky(h_fisher)
        delta = torch.cholesky_solve(grad.unsqueeze(-1), chol).squeeze(-1)

        step_size = 1.0
        accepted = False
        for _ in range(8):
            cand = theta - step_size * delta
            cand_loss, cand_sig, cand_sq = _penalized_nll(cand)
            if cand_loss < cur_loss - 1e-9:
                theta = cand
                cur_loss = cand_loss
                sig = cand_sig
                sigma_sq = cand_sq
                accepted = True
                break
            step_size *= 0.5
        if not accepted or float(delta.norm().item()) < 1e-5:
            break

    # Final Fisher matrix at converged theta; variational I-projection diagonal std = 1 / sqrt(H_jj).
    g = LOG_VARIANCE_RANGE * sig * (1.0 - sig)
    fisher_w = (0.5 * g.square()).clamp_min(1e-6)
    h_fisher = (design * fisher_w.unsqueeze(-1)).T @ design + torch.diag(pen)
    post_std = torch.rsqrt(torch.diag(h_fisher).clamp_min(1e-6))

    return (
        theta[:-1],
        float(theta[-1].item()),
        post_std[:-1],
        float(post_std[-1].item()),
    )


def _build_sparse_pls_candidates(
    x_mat: torch.Tensor,
    targets: Sequence[tuple[torch.Tensor, int, int]],
    weights: torch.Tensor,
    *,
    shifts: tuple[float, ...] = (0.0, 1.25, -1.25),
    scale: float = 1.15,
) -> list[tuple[torch.Tensor, float, float]]:
    """Build sparse supervised PLS candidate directions with zero-copy chunked BLAS."""
    _, n_cols = x_mat.shape
    x_mean, x_std = _chunked_mean_std(x_mat)
    inv_std = x_std

    cands: list[tuple[torch.Tensor, float, float]] = []
    for tgt, n_comp, k_sparse in targets:
        t_res = (tgt - tgt.mean()).clone()
        k_eff = min(max(k_sparse, 1), n_cols)
        for _ in range(n_comp):
            wt = weights * t_res
            xt_wt = _chunked_xt_y(x_mat, wt)
            corr = (xt_wt - x_mean * float(wt.sum().item())) / x_std
            top_idx = torch.topk(corr.abs(), k_eff).indices
            w_unit = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
            c_top = corr[top_idx]
            c_norm = float(c_top.norm().item())
            if c_norm <= 1e-12:
                break
            w_unit_sub = c_top / c_norm
            w_unit[top_idx] = w_unit_sub
            # Gather only the k_eff active columns instead of reading all n_cols.
            x_sub = x_mat[:, top_idx].to(dtype=torch.float64)
            pred = ((x_sub - x_mean[top_idx]) / x_std[top_idx]) @ w_unit_sub
            pred_norm = float((pred * pred * weights).sum().item())
            if pred_norm > 1e-12:
                proj_coef = float((t_res * pred * weights).sum().item()) / pred_norm
                t_res = t_res - proj_coef * pred
            w_raw = w_unit / inv_std
            if float(w_raw.norm().item()) > 1e-12:
                for shift in shifts:
                    cands.append((w_raw, float(shift), float(scale)))
    return cands


def _append_deterministic_swim_candidates(
    x_mat: torch.Tensor,
    w_eff: torch.Tensor,
    b_eff: torch.Tensor,
    targets: Sequence[torch.Tensor],
    *,
    max_row_norm: float,
    k_sparse: int,
    pool_size: int = 256,
    n_anchors: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Append deterministic-SWIM steepness-pair neurons (zero RNG / zero MC)."""
    n_rows, n_cols = x_mat.shape
    if n_rows < 4 or n_cols < 1:
        return w_eff, b_eff, None, None

    x_mean, x_std = _chunked_mean_std(x_mat)
    step = max(1, n_rows // pool_size)
    idx_pool = torch.arange(0, n_rows, step, dtype=torch.long, device=x_mat.device)[:pool_size]
    x_pool = x_mat[idx_pool].to(dtype=torch.float64)
    xn_pool = (x_pool - x_mean) / x_std

    n_ext = min(n_anchors, max(1, x_pool.shape[0] // 2))
    k_eff = min(max(k_sparse, 1), n_cols)
    extra_w: list[torch.Tensor] = []
    extra_b: list[float] = []

    for tgt in targets:
        t_pool = tgt[idx_pool]
        order = torch.argsort(t_pool)
        lows = order[:n_ext]
        highs = order[-n_ext:]
        for a_i in range(n_ext):
            ia = int(lows[a_i].item())
            dx_n = xn_pool[highs] - xn_pool[ia]
            dist = torch.sqrt(dx_n.square().sum(dim=1).clamp_min(1e-4))
            steep = (t_pool[highs] - t_pool[ia]).abs() / dist
            jb = int(highs[int(torch.argmax(steep).item())].item())
            diff_raw = x_pool[jb] - x_pool[ia]
            diff_n = xn_pool[jb] - xn_pool[ia]
            if n_cols > k_eff:
                keep = torch.topk(diff_n.abs(), k_eff).indices
                mask_k = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
                mask_k[keep] = 1.0
                diff_raw = diff_raw * mask_k
            d_sq = float(diff_raw.square().sum().item())
            if d_sq <= 1e-8:
                continue
            w_sw = 1.6 * diff_raw / d_sq
            w_norm = float(w_sw.norm().item())
            if w_norm > max_row_norm:
                w_sw = w_sw * (max_row_norm / w_norm)
            b_sw = -float((w_sw @ x_pool[ia]).item()) + 0.1
            extra_w.append(w_sw)
            extra_b.append(b_sw)

    if not extra_w:
        return w_eff, b_eff, None, None
    w_ex = torch.stack(extra_w)
    b_ex = torch.tensor(extra_b, dtype=torch.float64, device=x_mat.device)
    return (
        torch.cat((w_eff, w_ex), dim=0),
        torch.cat((b_eff, b_ex), dim=0),
        w_ex,
        b_ex,
    )


def _gram_omp_select_dual(
    x_mat: torch.Tensor,
    raw_cands: Sequence[tuple[torch.Tensor, float, float]],
    r_target: torch.Tensor,
    z_target: torch.Tensor,
    out_dim: int,
    weights: torch.Tensor,
    *,
    alpha: float,
    max_row_norm: float,
    use_swim: bool,
    k_sparse: int,
    forced_cands: Sequence[tuple[torch.Tensor, float, float]] | None = None,
    taper_min: float = 1.0,
    taper_decay: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-GEMM projection + chunked float64 NPN weighted Block-OMP dual-target selector."""
    n_rows, n_cols = x_mat.shape
    forced_list = list(forced_cands) if forced_cands else []
    n_forced = min(len(forced_list), out_dim)
    if not raw_cands and not forced_list:
        eye_w = torch.eye(min(out_dim, n_cols), n_cols, dtype=torch.float64, device=x_mat.device)
        raw_list: list[tuple[torch.Tensor, float, float]] = [
            (eye_w[i], 0.0, 1.15) for i in range(eye_w.shape[0])
        ]
    else:
        raw_list = forced_list + list(raw_cands)

    w_mat = torch.stack([w for w, _, _ in raw_list])
    # Single float32 BLAS GEMM instead of two separate float64 GEMMs.
    proj_base = x_mat @ w_mat.T.to(dtype=x_mat.dtype)
    p_mean, p_std = _chunked_mean_std(proj_base)
    scales = torch.tensor([sc for _, _, sc in raw_list], dtype=torch.float64, device=x_mat.device)
    shifts = torch.tensor([sh for _, sh, _ in raw_list], dtype=torch.float64, device=x_mat.device)
    w_norms = w_mat.norm(dim=1).clamp_min(1e-12)
    gains = torch.minimum(scales / p_std, max_row_norm / w_norms)
    w_eff = w_mat * gains.unsqueeze(1)
    b_eff = -(gains * p_mean) + shifts

    w_swim: torch.Tensor | None = None
    b_swim: torch.Tensor | None = None
    if use_swim:
        w_eff, b_eff, w_swim, b_swim = _append_deterministic_swim_candidates(
            x_mat,
            w_eff,
            b_eff,
            (r_target, z_target),
            max_row_norm=max_row_norm,
            k_sparse=k_sparse,
        )

    w_extra_rows: list[torch.Tensor] = []
    b_extra_vals: list[float] = []
    if w_eff.shape[0] < out_dim:
        for idx in range(out_dim - w_eff.shape[0]):
            col = idx % n_cols
            ew = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
            ew[col] = min(max_row_norm, 0.25)
            w_extra_rows.append(ew)
            b_extra_vals.append(0.8 * ((idx % 3) - 1))
        w_ex = torch.stack(w_extra_rows)
        b_ex = torch.tensor(b_extra_vals, dtype=torch.float64, device=x_mat.device)
        w_eff = torch.cat((w_eff, w_ex), dim=0)
        b_eff = torch.cat((b_eff, b_ex), dim=0)
        w_swim = w_ex if w_swim is None else torch.cat((w_swim, w_ex), dim=0)
        b_swim = b_ex if b_swim is None else torch.cat((b_swim, b_ex), dim=0)

    proj_extra = None if w_swim is None else (x_mat @ w_swim.T.to(dtype=x_mat.dtype))
    n_cands = int(w_eff.shape[0])
    n_base = int(proj_base.shape[1])

    # Chunked NPN activation + float64 Gram & normalized target-correlation accumulation.
    w_sum = float(weights.sum().item())
    inv_w_sum = 1.0 / max(w_sum, 1e-12)
    r_c = r_target - float((weights * r_target).sum().item()) * inv_w_sum
    z_c = z_target - float((weights * z_target).sum().item()) * inv_w_sum
    r_scale = math.sqrt(max(float((weights * r_c.square()).sum().item()) * inv_w_sum, 1e-12))
    z_scale = math.sqrt(max(float((weights * z_c.square()).sum().item()) * inv_w_sum, 1e-12))
    wr = weights * (r_c / r_scale)
    wz = weights * (z_c / z_scale)

    phi_w_sum = torch.zeros(n_cands, dtype=torch.float64, device=x_mat.device)
    gram_raw = torch.zeros((n_cands, n_cands), dtype=torch.float64, device=x_mat.device)
    g_r = torch.zeros(n_cands, dtype=torch.float64, device=x_mat.device)
    g_z = torch.zeros(n_cands, dtype=torch.float64, device=x_mat.device)

    use_f32_npn = x_mat.dtype != torch.float64 and n_rows > _CHUNK_ROWS
    gains_c = gains.to(dtype=x_mat.dtype)
    b_base_c = b_eff[:n_base].to(dtype=x_mat.dtype)
    b_swim_c = None if b_swim is None else b_swim.to(dtype=x_mat.dtype)

    for start in range(0, n_rows, _CHUNK_ROWS):
        end = min(start + _CHUNK_ROWS, n_rows)
        if use_f32_npn:
            z_chunk32 = torch.empty((end - start, n_cands), dtype=x_mat.dtype, device=x_mat.device)
            z_chunk32[:, :n_base] = proj_base[start:end] * gains_c + b_base_c
            if proj_extra is not None and b_swim_c is not None:
                z_chunk32[:, n_base:] = proj_extra[start:end] + b_swim_c
            phi32, _ = npn_moments(z_chunk32, None, alpha=alpha)
            phi_chunk = phi32.to(dtype=torch.float64)
        else:
            z_chunk = torch.empty((end - start, n_cands), dtype=torch.float64, device=x_mat.device)
            z_chunk[:, :n_base] = (
                proj_base[start:end].to(dtype=torch.float64) * gains + b_eff[:n_base]
            )
            if proj_extra is not None and b_swim is not None:
                z_chunk[:, n_base:] = proj_extra[start:end].to(dtype=torch.float64) + b_swim
            phi_chunk, _ = npn_moments(z_chunk, None, alpha=alpha)
        wc = weights[start:end]
        phi_w = phi_chunk * wc.unsqueeze(1)
        phi_w_sum.add_(phi_w.sum(dim=0))
        gram_raw.addmm_(phi_w.T, phi_chunk)
        g_r.addmv_(phi_chunk.T, wr[start:end])
        g_z.addmv_(phi_chunk.T, wz[start:end])

    phi_w_mean = phi_w_sum * inv_w_sum
    gram = gram_raw - w_sum * torch.outer(phi_w_mean, phi_w_mean)
    gram = 0.5 * (gram + gram.T)
    diag_g = torch.diag(gram).clamp_min(1e-12)

    selected: list[int] = list(range(n_forced))
    used = set(selected)
    n_rem = out_dim - len(selected)
    n_mean = int(round(0.55 * n_rem))
    n_var = int(round(0.25 * n_rem))
    n_joint = n_rem - n_mean - n_var

    for mode in ("mean",) * n_mean + ("var",) * n_var + ("joint",) * n_joint:
        if selected:
            idx_s = torch.tensor(selected, dtype=torch.long, device=x_mat.device)
            diag_s = diag_g[idx_s]
            g_sub = gram[idx_s][:, idx_s]
            reg = 1e-3 * diag_s
            chol: torch.Tensor | None = None
            for jitter in (1.0, 10.0, 100.0, 1000.0):
                g_ss = g_sub + torch.diag(reg * jitter + 1e-9)
                chol_try, info = torch.linalg.cholesky_ex(g_ss)
                if int(info.item()) == 0:
                    chol = chol_try
                    break
            if chol is None:
                break
            g_js = gram[:, idx_s]
            inv_g = torch.cholesky_solve(g_js.T, chol)
            rem_norm = (diag_g - (g_js * inv_g.T).sum(dim=1)).clamp_min(1e-8)
            a_r = torch.cholesky_solve(g_r[idx_s].unsqueeze(1), chol).squeeze(1)
            a_z = torch.cholesky_solve(g_z[idx_s].unsqueeze(1), chol).squeeze(1)
            res_r = g_r - g_js @ a_r
            res_z = g_z - g_js @ a_z
        else:
            rem_norm = diag_g
            res_r = g_r
            res_z = g_z
        if mode == "mean":
            scores = res_r.square() / rem_norm
        elif mode == "var":
            scores = res_z.square() / rem_norm
        else:
            scores = (0.65 * res_r.square() + 0.35 * res_z.square()) / rem_norm
        for j in range(n_cands):
            if j in used or rem_norm[j] < 1e-3 * diag_g[j]:
                scores[j] = -1.0
        best_j = int(torch.argmax(scores).item())
        if float(scores[best_j].item()) <= 0.0:
            rem_cands = [(float(rem_norm[j].item()), j) for j in range(n_cands) if j not in used]
            if not rem_cands:
                break
            best_j = max(rem_cands)[1]
        selected.append(best_j)
        used.add(best_j)

    w_sel = w_eff[selected]
    b_sel = b_eff[selected]
    if taper_min < 1.0 and w_sel.shape[0] > 4:
        x_mean, _ = _chunked_mean_std(x_mat)
        n_sel = w_sel.shape[0]
        ranks = torch.arange(n_sel, dtype=torch.float64, device=w_sel.device)
        taper = float(taper_min) + (1.0 - float(taper_min)) * torch.exp(
            -float(taper_decay) * ranks / float(n_sel)
        )
        shift = (w_sel @ x_mean) + b_sel
        w_sel = w_sel * taper.unsqueeze(1)
        b_sel = shift - (w_sel @ x_mean)
    return w_sel, b_sel


def _program_wsp2_hidden_layer(
    layer: BayesianLinear,
    w_sel: torch.Tensor,
    b_sel: torch.Tensor,
    *,
    col_offset: int = 0,
    snr_target: float = 3.0,
) -> int:
    """Write sparse supervised weights and EB-aligned calibrated Laplace rho into a hidden layer."""
    n_used = int(w_sel.shape[0])
    in_used = int(w_sel.shape[1])
    layer.weight_mu.zero_()
    layer.bias_mu.zero_()
    layer.weight_mu[:n_used, col_offset : col_offset + in_used].copy_(
        w_sel.to(dtype=layer.weight_mu.dtype)
    )
    layer.bias_mu[:n_used].copy_(b_sel.to(dtype=layer.bias_mu.dtype))

    active_slice = (
        layer.weight_mu[:n_used, col_offset : col_offset + in_used].detach().to(dtype=torch.float64)
    )
    active_mask = active_slice.abs() > 1e-8
    in_sqrt = math.sqrt(float(max(layer.in_features, 1)))
    inact_std = (
        min(0.020, 0.39 / in_sqrt) if layer.in_features > 128 else min(0.026, 0.45 / in_sqrt)
    )
    active_std = (active_slice.abs() / snr_target).clamp(
        min=layer.std_floor + 5e-4,
        max=min(inact_std * 0.85, 0.015),
    )
    std_block = torch.where(active_mask, active_std, torch.full_like(active_slice, inact_std))
    std_full = torch.full(
        (layer.out_features, layer.in_features),
        inact_std,
        dtype=torch.float64,
        device=layer.weight_mu.device,
    )
    std_full[:n_used, col_offset : col_offset + in_used] = std_block
    eb_var = float(
        (layer.weight_mu.detach().to(dtype=torch.float64).square() + std_full.square())
        .mean()
        .item()
    )
    layer.prior_std.fill_(max(math.sqrt(eb_var), 0.012))
    layer._sync_prior_buffers()
    layer.weight_rho.copy_(_std_to_rho(std_full, layer.std_floor).to(dtype=layer.weight_rho.dtype))
    layer.bias_rho.fill_(_scalar_std_to_rho(0.05, layer.std_floor))
    _program_zero_unused_rows(layer, n_used, tight_std=2e-4)
    return n_used


def _compute_post_layer_oof_residuals(
    h_prev: torch.Tensor,
    s_x: torch.Tensor | None,
    v_x: torch.Tensor | None,
    y64: torch.Tensor,
    weights: torch.Tensor,
    *,
    lam_s: float,
    lam_v: float,
    ov_s: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute OOF mean/log-var residuals after hidden layer ``h_prev`` plus neuron importance."""
    n_rows, dh = h_prev.shape
    base_dtype = h_prev.dtype
    ones_base = torch.ones((n_rows, 1), dtype=base_dtype, device=y64.device)
    ds = int(s_x.shape[1]) if s_x is not None else 0
    dv = int(v_x.shape[1]) if v_x is not None else 0

    m_parts: list[torch.Tensor] = []
    pen_m_parts: list[torch.Tensor] = []
    if s_x is not None:
        m_parts.append(s_x)
        pen_m_parts.append(torch.full((ds,), lam_s, dtype=torch.float64, device=y64.device))
    m_parts.append(h_prev)
    pen_m_parts.append(
        torch.full(
            (dh,),
            max(lam_s * 2.0, 0.005 * ov_s * n_rows),
            dtype=torch.float64,
            device=y64.device,
        )
    )
    m_parts.append(ones_base)
    pen_m_parts.append(torch.tensor([1e-4], dtype=torch.float64, device=y64.device))
    des_m = torch.cat(m_parts, dim=1)
    pen_m = torch.cat(pen_m_parts)
    diag_pm = torch.diag(pen_m)

    n_folds = 4 if n_rows >= 32 else 1
    if n_folds == 1:
        g_all = _chunked_xt_w_x(des_m, weights)
        chol_m = torch.linalg.cholesky(g_all + diag_pm)
        th_m = torch.cholesky_solve(_chunked_xt_y(des_m, weights * y64).unsqueeze(-1), chol_m)
        th_m = th_m.squeeze(-1)
        oof_m = _chunked_matvec(des_m, th_m)
    else:
        bounds = [int(round(i * n_rows / n_folds)) for i in range(n_folds + 1)]
        wy = weights * y64
        g_f = [
            _chunked_xt_w_x(des_m[bounds[k] : bounds[k + 1]], weights[bounds[k] : bounds[k + 1]])
            for k in range(n_folds)
        ]
        r_f = [
            _chunked_xt_y(des_m[bounds[k] : bounds[k + 1]], wy[bounds[k] : bounds[k + 1]])
            for k in range(n_folds)
        ]
        g_t = sum(g_f[1:], g_f[0].clone())
        r_t = sum(r_f[1:], r_f[0].clone())
        oof_m = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
        for k in range(n_folds):
            a, b = bounds[k], bounds[k + 1]
            ch_k = torch.linalg.cholesky(g_t - g_f[k] + diag_pm)
            th_k = torch.cholesky_solve((r_t - r_f[k]).unsqueeze(-1), ch_k).squeeze(-1)
            oof_m[a:b] = _chunked_matvec(des_m[a:b], th_k)
        ch_full = torch.linalg.cholesky(g_t + diag_pm)
        th_m = torch.cholesky_solve(r_t.unsqueeze(-1), ch_full).squeeze(-1)

    r_after = y64 - oof_m
    z_raw = torch.log(r_after.square().clamp_min(1e-4)) + _LOG_CHI2_1_OFFSET

    v_parts: list[torch.Tensor] = []
    pen_v_parts: list[torch.Tensor] = []
    if s_x is not None:
        v_parts.append(s_x)
        pen_v_parts.append(torch.full((ds,), lam_v, dtype=torch.float64, device=y64.device))
    if v_x is not None:
        v_parts.append(v_x)
        pen_v_parts.append(torch.full((dv,), lam_v, dtype=torch.float64, device=y64.device))
    v_parts.append(h_prev)
    pen_v_parts.append(torch.full((dh,), 2.0 * lam_v, dtype=torch.float64, device=y64.device))
    v_parts.append(ones_base)
    pen_v_parts.append(torch.tensor([0.25], dtype=torch.float64, device=y64.device))
    des_v = torch.cat(v_parts, dim=1)
    pen_v = torch.cat(pen_v_parts)
    ch_v = torch.linalg.cholesky(_chunked_xt_w_x(des_v) + torch.diag(pen_v))
    th_v = torch.cholesky_solve(_chunked_xt_y(des_v, z_raw).unsqueeze(-1), ch_v).squeeze(-1)
    z_after = z_raw - _chunked_matvec(des_v, th_v)

    _, h_std = _chunked_mean_std(h_prev)
    imp_m = th_m[ds : ds + dh].abs() * h_std
    imp_v = th_v[ds + dv : ds + dv + dh].abs() * h_std
    return r_after, z_after, imp_m, imp_v


def _forward_layer0_moments_chunked(
    layer: BayesianLinear,
    x: torch.Tensor,
    input_sq: torch.Tensor | None,
    *,
    chunk_size: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    if input_sq is not None or len(x) <= chunk_size:
        return layer.forward_moments(x, None, input_sq=input_sq)
    n_rows = len(x)
    out_dim = layer.out_features
    out_mean = torch.empty((n_rows, out_dim), device=x.device, dtype=x.dtype)
    out_var = torch.empty((n_rows, out_dim), device=x.device, dtype=x.dtype)
    for start in range(0, n_rows, chunk_size):
        end = min(n_rows, start + chunk_size)
        z_m, z_v = layer.forward_moments(x[start:end], None, input_sq=None)
        out_mean[start:end].copy_(z_m)
        out_var[start:end].copy_(z_v)
    return out_mean, out_var


def _compile_wsp2_hidden_layers(
    model: BayesianReturnModel,
    flat_bounded: torch.Tensor,
    flat_bounded_sq: torch.Tensor | None,
    y64: torch.Tensor,
    r_skip: torch.Tensor,
    z_var: torch.Tensor,
    weights: torch.Tensor,
    *,
    s_x: torch.Tensor | None,
    v_x: torch.Tensor | None,
    lam_s: float,
    lam_v: float,
    ov_s: float,
    ret_idx: int,
    high_idx: int | None,
    low_idx: int | None,
    max_active_neurons: int | None,
    use_swim: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """2-layer supervised nonlinear circuits: PLS + SWIM + Block-OMP + OOF residual cascade."""
    num_bnn = len(model.bnn_layers)
    win_size = model.window_size
    n_dyn = model.num_features
    n_stat = model.num_static_features

    cur_act = flat_bounded
    cur_var: torch.Tensor | None = None
    cur_in_used = flat_bounded.shape[1]

    for l_idx in range(num_bnn - 1):
        layer_l = cast(BayesianLinear, model.bnn_layers[l_idx])
        h_l = layer_l.out_features
        cap_l = h_l if max_active_neurons is None else min(h_l, max_active_neurons)

        if l_idx == 0:
            x_in = flat_bounded
            n_rows, in_dim = x_in.shape
            k_pls = min(16, max(4, n_rows // 30))
            raw_cands = _build_sparse_pls_candidates(
                x_in,
                [(y64, 4, k_pls), (r_skip, 8, k_pls), (z_var, 6, k_pls), (r_skip.abs(), 4, k_pls)],
                weights,
                shifts=(0.0, 1.25, -1.25),
                scale=1.25,
            )
            w_short = max(2, win_size // 6)
            short_w = torch.zeros(in_dim, dtype=torch.float64)
            early_w = torch.zeros(in_dim, dtype=torch.float64)
            for t in range(w_short):
                early_w[t * n_dyn + ret_idx] = 1.0 / float(w_short)
            for t in range(win_size - w_short, win_size):
                short_w[t * n_dyn + ret_idx] = 1.0 / float(w_short)
            raw_cands.append((short_w, 0.0, 1.25))
            raw_cands.append((early_w, 0.0, 1.25))
            raw_cands.append((short_w - early_w, 0.0, 1.25))
            for lag in range(min(4, win_size)):
                t_bar = win_size - 1 - lag
                bw = torch.zeros(in_dim, dtype=torch.float64)
                bw[t_bar * n_dyn + ret_idx] = 1.0
                raw_cands.append((bw, 0.0, 1.25))
                raw_cands.append((bw, 1.2, 1.25))
                if high_idx is not None and low_idx is not None:
                    rw = torch.zeros(in_dim, dtype=torch.float64)
                    rw[t_bar * n_dyn + high_idx] = 1.0
                    rw[t_bar * n_dyn + low_idx] = -1.0
                    raw_cands.append((rw, 0.0, 1.25))
                    raw_cands.append((rw, 1.2, 1.25))
                    ww = torch.zeros(in_dim, dtype=torch.float64)
                    ww[t_bar * n_dyn + high_idx] = 1.0
                    ww[t_bar * n_dyn + low_idx] = 1.0
                    ww[t_bar * n_dyn + ret_idx] = -2.0
                    raw_cands.append((ww, 0.0, 1.2))
            for t_early in range(min(4, max(0, win_size - 4))):
                eb_w = torch.zeros(in_dim, dtype=torch.float64)
                eb_w[t_early * n_dyn + ret_idx] = 1.0
                raw_cands.append((eb_w, 0.0, 1.2))
            if n_stat > 0:
                s_off = win_size * n_dyn
                # Individual static feature nonlinear bells across ALL static channels.
                for i in range(n_stat):
                    sw = torch.zeros(in_dim, dtype=torch.float64)
                    sw[s_off + i] = 1.0
                    for sh in (-1.0, 0.0, 1.0):
                        raw_cands.append((sw, sh, 1.25))
                # Static contrasts across ALL static channels (bounded cleanly for wide static vectors).
                pair_span = 2 if n_stat > 24 else (4 if n_stat > 14 else 6)
                for i in range(n_stat):
                    for j in range(i + 1, min(n_stat, i + 1 + pair_span)):
                        cw = torch.zeros(in_dim, dtype=torch.float64)
                        cw[s_off + i] = 1.0
                        cw[s_off + j] = -1.0
                        raw_cands.append((cw, 0.0, 1.2))
                        raw_cands.append((cw, 1.2, 1.2))

            l0_norm = 0.85 if (n_stat == 0 or not model.use_summary_skip) else 0.76
            w_sel, b_sel = _gram_omp_select_dual(
                x_in,
                raw_cands,
                r_skip,
                z_var,
                cap_l,
                weights,
                alpha=model.stein_alpha,
                max_row_norm=l0_norm,
                use_swim=use_swim,
                k_sparse=k_pls,
                taper_min=0.14 if cap_l > 8 else 1.0,
                taper_decay=3.2 if cap_l > 8 else 0.0,
            )
            cur_in_used = _program_wsp2_hidden_layer(layer_l, w_sel, b_sel)
            z_mean, z_v = _forward_layer0_moments_chunked(layer_l, cur_act, flat_bounded_sq)
            cur_act, cur_var = model.activation.forward_moments(z_mean, z_v)
            continue

        h_prev = cur_act[:, :cur_in_used]
        r_after, z_after, imp_m, imp_v = _compute_post_layer_oof_residuals(
            h_prev,
            s_x,
            v_x,
            y64,
            weights,
            lam_s=lam_s,
            lam_v=lam_v,
            ov_s=ov_s,
        )

        top_m = torch.topk(imp_m, min(10, cur_in_used)).indices.tolist()
        top_v = torch.topk(imp_v, min(10, cur_in_used)).indices.tolist()

        # Explicit residual pass-through basis (deduplicated).
        forced_l: list[tuple[torch.Tensor, float, float]] = []
        n_pass = min(8, max(1, cap_l // 4), cur_in_used)
        seen_pass: set[int] = set()
        for ki in top_m[: max(1, n_pass - 2)] + top_v[:2] + top_m:
            if len(forced_l) >= n_pass:
                break
            if ki in seen_pass:
                continue
            seen_pass.add(ki)
            ew = torch.zeros(cur_in_used, dtype=torch.float64)
            ew[ki] = 1.0
            forced_l.append((ew, 0.0, 1.15))

        raw_cands_l: list[tuple[torch.Tensor, float, float]] = []
        for ki in set(top_m + top_v):
            ew = torch.zeros(cur_in_used, dtype=torch.float64)
            ew[ki] = 1.0
            for sh in (0.0, 1.1, -1.1):
                raw_cands_l.append((ew, sh, 1.25))
        # Explicit pairwise interaction basis across top mean and variance Layer 0 circuits.
        for ia in top_m[:6]:
            for ib in top_v[:6]:
                if ia != ib:
                    pw = torch.zeros(cur_in_used, dtype=torch.float64)
                    pw[ia] = 1.0 / math.sqrt(2.0)
                    pw[ib] = 1.0 / math.sqrt(2.0)
                    mw = torch.zeros(cur_in_used, dtype=torch.float64)
                    mw[ia] = 1.0 / math.sqrt(2.0)
                    mw[ib] = -1.0 / math.sqrt(2.0)
                    raw_cands_l.append((pw, 0.7, 1.25))
                    raw_cands_l.append((mw, -0.7, 1.25))
                    raw_cands_l.append((pw, 0.0, 1.25))
        for i_idx in range(min(5, len(top_m))):
            for j_idx in range(i_idx + 1, min(5, len(top_m))):
                ia, ib = top_m[i_idx], top_m[j_idx]
                pw = torch.zeros(cur_in_used, dtype=torch.float64)
                pw[ia] = 1.0 / math.sqrt(2.0)
                pw[ib] = 1.0 / math.sqrt(2.0)
                mw = torch.zeros(cur_in_used, dtype=torch.float64)
                mw[ia] = 1.0 / math.sqrt(2.0)
                mw[ib] = -1.0 / math.sqrt(2.0)
                raw_cands_l.append((pw, 0.0, 1.25))
                raw_cands_l.append((mw, 0.0, 1.25))
        raw_cands_l.extend(
            _build_sparse_pls_candidates(
                h_prev,
                [(r_after, 8, 12), (z_after, 6, 12), (r_skip, 4, 12)],
                weights,
                shifts=(0.0, 1.1, -1.1),
                scale=1.25,
            )
        )

        w_sel_l, b_sel_l = _gram_omp_select_dual(
            h_prev,
            raw_cands_l,
            r_after,
            z_after,
            cap_l,
            weights,
            alpha=model.stein_alpha,
            max_row_norm=0.85,
            use_swim=use_swim,
            k_sparse=12,
            forced_cands=forced_l,
        )
        # Ensure every active incoming neuron connects into Layer l with non-dead outgoing norm.
        col_l2 = w_sel_l.norm(dim=0)
        missing_cols = torch.where(col_l2 < 0.03)[0].tolist()
        if missing_cols and w_sel_l.shape[0] > 0:
            n_rows_l = int(w_sel_l.shape[0])
            for m_i, col_idx in enumerate(missing_cols):
                row_idx = (len(forced_l) + m_i) % n_rows_l
                w_sel_l[row_idx, col_idx] = 0.06 if (m_i % 2 == 0) else -0.06

        cur_in_used = _program_wsp2_hidden_layer(layer_l, w_sel_l, b_sel_l)
        z_mean, z_v = layer_l.forward_moments(cur_act, cur_var)
        cur_act, cur_var = model.activation.forward_moments(z_mean, z_v)

    return cur_act, cur_var, cur_in_used


def _align_head_eb_priors(model: BayesianReturnModel) -> None:
    """Align per-layer prior_std of active head modules via Empirical Bayes."""
    heads: list[BayesianLinear] = [cast(BayesianLinear, model.bnn_layers[-1])]
    if model.summary_skip is not None:
        heads.append(model.summary_skip)
    if model.vov_head is not None:
        heads.append(model.vov_head)
    for head in heads:
        w_mu = head.weight_mu.detach().to(dtype=torch.float64)
        w_std, _ = head.posterior_std()
        eb_var = float((w_mu.square() + w_std.to(dtype=torch.float64).square()).mean().item())
        head.prior_std.fill_(max(math.sqrt(eb_var), 0.05))


def _overlap_factor_from_config(config: RunConfig | ModelConfig | None) -> float:
    if isinstance(config, RunConfig):
        stride = max(int(config.resolved_train_stride), 1)
        return max(1.0, float(config.horizon) / float(stride))
    return 1.0


def _purged_block_cv_ridge_oof(
    design: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    candidates: Sequence[float],
    *,
    horizon_purge: int = 1,
    n_folds: int = 4,
    bias_pen: float = 1e-4,
) -> tuple[float, torch.Tensor]:
    """Select weighted ridge penalty by purged chronological blocked CV using chunked BLAS."""
    n_rows, n_cols = design.shape
    if n_rows < 32:
        lam = float(candidates[len(candidates) // 2])
        pen = torch.full((n_cols,), lam, dtype=torch.float64, device=design.device)
        pen[-1] = bias_pen
        g_all = _chunked_xt_w_x(design, weights)
        r_all = _chunked_xt_y(design, weights * target)
        chol = torch.linalg.cholesky(g_all + torch.diag(pen))
        th = torch.cholesky_solve(r_all.unsqueeze(-1), chol).squeeze(-1)
        return lam, _chunked_matvec(design, th)

    wy = weights * target
    bounds = [int(round(i * n_rows / n_folds)) for i in range(n_folds + 1)]
    purge = min(max(int(horizon_purge), 0), max(n_rows // (n_folds * 3), 0))
    g_folds = [
        _chunked_xt_w_x(design[bounds[k] : bounds[k + 1]], weights[bounds[k] : bounds[k + 1]])
        for k in range(n_folds)
    ]
    r_folds = [
        _chunked_xt_y(design[bounds[k] : bounds[k + 1]], wy[bounds[k] : bounds[k + 1]])
        for k in range(n_folds)
    ]
    g_tot = sum(g_folds[1:], g_folds[0].clone())
    r_tot = sum(r_folds[1:], r_folds[0].clone())

    best_lam = float(candidates[0])
    best_mse = float("inf")
    best_oof: torch.Tensor | None = None
    for lam in candidates:
        pen = torch.full((n_cols,), float(lam), dtype=torch.float64, device=design.device)
        pen[-1] = bias_pen
        diag_pen = torch.diag(pen)
        oof = torch.empty(n_rows, dtype=torch.float64, device=design.device)
        tot_se = 0.0
        tot_w = 0.0
        for k in range(n_folds):
            a, b = bounds[k], bounds[k + 1]
            g_tr = g_tot - g_folds[k]
            r_tr = r_tot - r_folds[k]
            if purge > 0:
                la = max(0, a - purge)
                if la < a:
                    g_tr = g_tr - _chunked_xt_w_x(design[la:a], weights[la:a])
                    r_tr = r_tr - _chunked_xt_y(design[la:a], wy[la:a])
                rb = min(n_rows, b + purge)
                if b < rb:
                    g_tr = g_tr - _chunked_xt_w_x(design[b:rb], weights[b:rb])
                    r_tr = r_tr - _chunked_xt_y(design[b:rb], wy[b:rb])
            chol = torch.linalg.cholesky(g_tr + diag_pen)
            th = torch.cholesky_solve(r_tr.unsqueeze(-1), chol).squeeze(-1)
            pred = _chunked_matvec(design[a:b], th)
            oof[a:b] = pred
            err = target[a:b] - pred
            tot_se += float((weights[a:b] * err.square()).sum().item())
            tot_w += float(weights[a:b].sum().item())
        mse = tot_se / max(tot_w, 1e-12)
        if mse < best_mse:
            best_mse = mse
            best_lam = float(lam)
            best_oof = oof
    assert best_oof is not None
    return best_lam, best_oof


def _select_var_ridge_oof_nll(
    des_v: torch.Tensor,
    e2_oof: torch.Tensor,
    eta_target: torch.Tensor,
    candidates: Sequence[float],
    *,
    variance_floor: float,
    horizon_purge: int = 1,
    n_folds: int = 4,
    max_cv_rows: int = 16384,
) -> float:
    """Select variance head ridge via purged chronological CV on out-of-fold Gaussian NLL."""
    n_rows, n_cols = des_v.shape
    if n_rows < 32:
        return float(candidates[len(candidates) // 2])
    if n_rows > max_cv_rows:
        step = max(1, n_rows // max_cv_rows)
        idx = torch.arange(0, n_rows, step, dtype=torch.long, device=des_v.device)[:max_cv_rows]
        dv_sub = des_v[idx].to(dtype=torch.float64)
        e2_sub = e2_oof[idx]
        eta_sub = eta_target[idx]
        scale_fac = float(n_rows) / float(dv_sub.shape[0])
        purge = min(
            max(int(math.ceil(horizon_purge / float(step))), 0),
            max(dv_sub.shape[0] // (n_folds * 3), 0),
        )
    else:
        dv_sub = des_v.to(dtype=torch.float64)
        e2_sub = e2_oof
        eta_sub = eta_target
        scale_fac = 1.0
        purge = min(max(int(horizon_purge), 0), max(n_rows // (n_folds * 3), 0))

    m_rows = dv_sub.shape[0]
    bounds = [int(round(i * m_rows / n_folds)) for i in range(n_folds + 1)]
    zeros_sub = torch.zeros(m_rows, dtype=torch.float64, device=des_v.device)

    # Precompute purged train slices per fold once outside the lambda loop.
    fold_slices: list[
        tuple[
            int,
            int,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ] = []
    for k in range(n_folds):
        a, b = bounds[k], bounds[k + 1]
        la = max(0, a - purge)
        rb = min(m_rows, b + purge)
        mask = torch.ones(m_rows, dtype=torch.bool, device=des_v.device)
        mask[la:rb] = False
        dv_tr = dv_sub[mask]
        e2_tr = e2_sub[mask]
        z_tr = zeros_sub[mask]
        g0_tr = dv_tr.T @ dv_tr
        r0_tr = dv_tr.T @ eta_sub[mask]
        fold_slices.append((a, b, dv_tr, e2_tr, z_tr, g0_tr, r0_tr, dv_sub[a:b]))

    best_lam = float(candidates[0])
    best_nll = float("inf")
    for lam in candidates:
        lam_sub = float(lam) / scale_fac
        pen = torch.full((n_cols,), lam_sub, dtype=torch.float64, device=des_v.device)
        pen[-1] = 1e-3
        diag_pen = torch.diag(pen)
        tot_nll = 0.0
        for a, b, dv_tr, e2_tr, z_tr, g0_tr, r0_tr, dv_val in fold_slices:
            chol0 = torch.linalg.cholesky(g0_tr + diag_pen)
            th = torch.cholesky_solve(r0_tr.unsqueeze(-1), chol0).squeeze(-1)
            for _ in range(3):
                eta = (dv_tr @ th).clamp(-15.0, 15.0)
                ale, d_ale = _lognormal_aleatoric_and_deriv(
                    eta, z_tr, variance_floor=variance_floor
                )
                ri = d_ale / ale
                grad = 0.5 * (dv_tr.T @ (ri * (1.0 - e2_tr / ale))) + pen * th
                fw = (0.5 * ri.square()).clamp_min(1e-6)
                h_mat = (dv_tr * fw.unsqueeze(1)).T @ dv_tr + diag_pen
                chol = torch.linalg.cholesky(h_mat)
                delta = torch.cholesky_solve(grad.unsqueeze(-1), chol).squeeze(-1)
                th = th - 0.75 * delta
            eta_val = (dv_val @ th).clamp(-15.0, 15.0)
            ale_val, _ = _lognormal_aleatoric_and_deriv(
                eta_val, zeros_sub[a:b], variance_floor=variance_floor
            )
            tot_nll += float(0.5 * (torch.log(ale_val) + e2_sub[a:b] / ale_val).sum().item())
        if tot_nll < best_nll:
            best_nll = tot_nll
            best_lam = float(lam)
    return best_lam


def _compile_wsp2_joint_heads_irls(
    model: BayesianReturnModel,
    pre: object,
    y64: torch.Tensor,
    *,
    config: RunConfig | ModelConfig | None,
    ret_idx: int,
    high_idx: int | None,
    low_idx: int | None,
    max_active_neurons: int | None,
    mean_ridge: float | None,
    mlp_ridge: float | None,
    vov_ridge: float,
    use_swim: bool,
) -> None:
    """Round 3+4+5: Chunked BLAS supervised hidden circuits + alternating IRLS joint heads."""
    from .model import PrecomputedInputs

    pre_in = cast(PrecomputedInputs, pre)
    n_rows = int(y64.shape[0])
    overlap = _overlap_factor_from_config(config)
    eff_h = max(1, int(math.ceil(overlap)))
    vfloor = float(model.variance_floor)

    has_skip = model.summary_skip is not None and pre_in.summary_x is not None
    has_vov = model.vov_head is not None and pre_in.vov_x is not None
    s_x = pre_in.summary_x if has_skip and pre_in.summary_x is not None else None
    v_x = pre_in.vov_x if has_vov and pre_in.vov_x is not None else None
    ds = int(s_x.shape[1]) if s_x is not None else 0
    dv = int(v_x.shape[1]) if v_x is not None else 0

    base_dtype = pre_in.flat_bounded.dtype
    ones_base = torch.ones((n_rows, 1), dtype=base_dtype, device=y64.device)
    unit_w = torch.ones(n_rows, dtype=torch.float64, device=y64.device)

    # 1. Initial skip mean + variance pass for precision weighting BEFORE hidden circuit compilation.
    ov_s = min(overlap, 20.0)
    ov_v = min(overlap, 50.0)
    lam_grid_s = [max(1.0, c * ov_s * n_rows) for c in (0.001, 0.004, 0.015)]
    lam_grid_v = [max(2.0, c * ov_v * n_rows) for c in (0.004, 0.015, 0.04, 0.12)]

    if s_x is not None:
        des_s = torch.cat((s_x, ones_base), dim=1)
        lam_s, oof_s0 = _purged_block_cv_ridge_oof(
            des_s,
            y64,
            unit_w,
            (float(mean_ridge),) if mean_ridge is not None else lam_grid_s,
            horizon_purge=eff_h,
        )
        r_oof0 = y64 - oof_s0
        z_var0 = torch.log(r_oof0.square().clamp_min(1e-4)) + _LOG_CHI2_1_OFFSET
    else:
        des_s = None
        lam_s = max(2.0, 0.01 * ov_s * n_rows)
        r_oof0 = y64
        z_var0 = torch.log(y64.square().clamp_min(1e-4)) + _LOG_CHI2_1_OFFSET

    v0_blocks: list[torch.Tensor] = []
    if s_x is not None:
        v0_blocks.append(s_x)
    if v_x is not None:
        v0_blocks.append(v_x)
    v0_blocks.append(ones_base)
    des_v0 = torch.cat(v0_blocks, dim=1)

    p_t0 = ((z_var0 - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE).clamp(1e-3, 1.0 - 1e-3)
    eta_t0 = torch.log(p_t0 / (1.0 - p_t0))
    lam_v = (
        float(vov_ridge)
        if vov_ridge != 5.0
        else _select_var_ridge_oof_nll(
            des_v0,
            r_oof0.square(),
            eta_t0,
            lam_grid_v,
            variance_floor=vfloor,
            horizon_purge=eff_h,
        )
    )
    pen_v0 = torch.full((des_v0.shape[1],), lam_v, dtype=torch.float64, device=y64.device)
    pen_v0[-1] = 0.25
    chol_v0 = torch.linalg.cholesky(_chunked_xt_w_x(des_v0) + torch.diag(pen_v0))
    th_v0 = torch.cholesky_solve(_chunked_xt_y(des_v0, eta_t0).unsqueeze(-1), chol_v0).squeeze(-1)
    s2_0 = (
        torch.exp(
            LOG_VARIANCE_MIN
            + LOG_VARIANCE_RANGE * torch.sigmoid(_chunked_matvec(des_v0, th_v0).clamp(-15.0, 15.0))
        )
        + vfloor
    )
    w_prec = (1.0 / s2_0).clamp(max=25.0)
    w_prec = w_prec / w_prec.mean().clamp_min(1e-12)

    if des_s is not None:
        lam_s, oof_s1 = _purged_block_cv_ridge_oof(
            des_s,
            y64,
            w_prec,
            (float(mean_ridge),) if mean_ridge is not None else lam_grid_s,
            horizon_purge=eff_h,
        )
        pen_s = torch.full((ds + 1,), lam_s, dtype=torch.float64, device=y64.device)
        pen_s[-1] = 1e-4
        chol_s = torch.linalg.cholesky(_chunked_xt_w_x(des_s, w_prec) + torch.diag(pen_s))
        th_s = torch.cholesky_solve(
            _chunked_xt_y(des_s, w_prec * y64).unsqueeze(-1), chol_s
        ).squeeze(-1)
        mu_skip = _chunked_matvec(des_s, th_s)
        r_skip = y64 - mu_skip
        r_oof = y64 - oof_s1
        z_var = torch.log(r_oof.square().clamp_min(1e-4)) + _LOG_CHI2_1_OFFSET
    else:
        mu_skip = torch.zeros_like(y64)
        r_skip = y64
        r_oof = y64
        z_var = z_var0

    # 2. Supervised PLS + domain + Deterministic-SWIM + Block-OMP hidden layers (returns h_pen, h_var).
    h_pen_raw, h_var, cur_in_used = _compile_wsp2_hidden_layers(
        model,
        pre_in.flat_bounded,
        pre_in.flat_bounded_sq,
        y64,
        r_skip,
        z_var,
        w_prec,
        s_x=s_x,
        v_x=v_x,
        lam_s=lam_s,
        lam_v=lam_v,
        ov_s=ov_s,
        ret_idx=ret_idx,
        high_idx=high_idx,
        low_idx=low_idx,
        max_active_neurons=max_active_neurons,
        use_swim=use_swim,
    )
    dh = int(h_pen_raw.shape[1])

    # Center hidden representation during head solve and absorb offset into output bias.
    h_mean, _ = _chunked_mean_std(h_pen_raw)
    h_feat = (h_pen_raw.to(dtype=torch.float64) - h_mean).to(dtype=base_dtype)

    n_folds = 4 if n_rows >= 32 else 1
    bounds = [int(round(i * n_rows / n_folds)) for i in range(n_folds + 1)]

    # 3. Alternating Heteroscedastic IRLS / Damped Gauss-Newton Joint Head Compilation (4 rounds).
    if mlp_ridge is not None:
        lam_mlp_m = float(mlp_ridge)
    else:
        lam_mlp_grid = [max(5.0, c * ov_s * n_rows) for c in (0.005, 0.02, 0.08, 0.30)]
        m_cv_blocks: list[torch.Tensor] = []
        if s_x is not None:
            m_cv_blocks.append(s_x)
        m_cv_blocks.append(h_feat)
        m_cv_blocks.append(ones_base)
        des_cv = torch.cat(m_cv_blocks, dim=1)
        if n_folds == 1:
            lam_mlp_m = lam_mlp_grid[0]
        else:
            wy_cv = w_prec * y64
            gm_f = [
                _chunked_xt_w_x(
                    des_cv[bounds[k] : bounds[k + 1]], w_prec[bounds[k] : bounds[k + 1]]
                )
                for k in range(n_folds)
            ]
            rm_f = [
                _chunked_xt_y(des_cv[bounds[k] : bounds[k + 1]], wy_cv[bounds[k] : bounds[k + 1]])
                for k in range(n_folds)
            ]
            gm_t = sum(gm_f[1:], gm_f[0].clone())
            rm_t = sum(rm_f[1:], rm_f[0].clone())
            best_mse = float("inf")
            lam_mlp_m = lam_mlp_grid[0]
            for l_cand in lam_mlp_grid:
                pen_parts_cv: list[torch.Tensor] = []
                if s_x is not None:
                    pen_parts_cv.append(
                        torch.full((ds,), lam_s, dtype=torch.float64, device=y64.device)
                    )
                pen_parts_cv.append(
                    torch.full((dh,), l_cand, dtype=torch.float64, device=y64.device)
                )
                pen_parts_cv.append(torch.tensor([1e-4], dtype=torch.float64, device=y64.device))
                dp_cv = torch.diag(torch.cat(pen_parts_cv))
                se_cv = 0.0
                tw_cv = 0.0
                for k in range(n_folds):
                    a, b = bounds[k], bounds[k + 1]
                    ch_cv = torch.linalg.cholesky(gm_t - gm_f[k] + dp_cv)
                    th_cv = torch.cholesky_solve((rm_t - rm_f[k]).unsqueeze(-1), ch_cv).squeeze(-1)
                    err_cv = y64[a:b] - _chunked_matvec(des_cv[a:b], th_cv)
                    se_cv += float((w_prec[a:b] * err_cv.square()).sum().item())
                    tw_cv += float(w_prec[a:b].sum().item())
                mse_cv = se_cv / max(tw_cv, 1e-12)
                if mse_cv < best_mse:
                    best_mse = mse_cv
                    lam_mlp_m = float(l_cand)

    m_blocks: list[torch.Tensor] = []
    pen_m_parts: list[torch.Tensor] = []
    if s_x is not None:
        m_blocks.append(s_x)
        pen_m_parts.append(torch.full((ds,), lam_s, dtype=torch.float64, device=y64.device))
    m_blocks.append(h_feat)
    pen_m_parts.append(torch.full((dh,), lam_mlp_m, dtype=torch.float64, device=y64.device))
    m_blocks.append(ones_base)
    pen_m_parts.append(torch.tensor([1e-4], dtype=torch.float64, device=y64.device))
    des_m = torch.cat(m_blocks, dim=1)
    pen_jm = torch.cat(pen_m_parts)
    diag_pjm = torch.diag(pen_jm)

    v_blocks: list[torch.Tensor] = []
    pen_v_parts: list[torch.Tensor] = []
    if s_x is not None:
        v_blocks.append(s_x)
        pen_v_parts.append(torch.full((ds,), lam_v, dtype=torch.float64, device=y64.device))
    if v_x is not None:
        v_blocks.append(v_x)
        pen_v_parts.append(torch.full((dv,), lam_v, dtype=torch.float64, device=y64.device))
    v_blocks.append(h_feat)
    pen_v_parts.append(
        torch.full(
            (dh,),
            4.0 * lam_v if (has_skip or has_vov) else lam_v,
            dtype=torch.float64,
            device=y64.device,
        )
    )
    v_blocks.append(ones_base)
    pen_v_parts.append(torch.tensor([0.25], dtype=torch.float64, device=y64.device))
    des_v = torch.cat(v_blocks, dim=1)
    pen_jv = torch.cat(pen_v_parts)
    diag_pjv = torch.diag(pen_jv)

    def _solve_joint_mean_oof(wp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wy = wp * y64
        if n_folds == 1:
            g_all = _chunked_xt_w_x(des_m, wp)
            chol = torch.linalg.cholesky(g_all + diag_pjm)
            th_full = torch.cholesky_solve(_chunked_xt_y(des_m, wy).unsqueeze(-1), chol).squeeze(-1)
            return th_full, (y64 - _chunked_matvec(des_m, th_full)).square(), torch.diagonal(g_all)
        g_f = [
            _chunked_xt_w_x(des_m[bounds[k] : bounds[k + 1]], wp[bounds[k] : bounds[k + 1]])
            for k in range(n_folds)
        ]
        r_f = [
            _chunked_xt_y(des_m[bounds[k] : bounds[k + 1]], wy[bounds[k] : bounds[k + 1]])
            for k in range(n_folds)
        ]
        g_t = sum(g_f[1:], g_f[0].clone())
        r_t = sum(r_f[1:], r_f[0].clone())
        oof = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
        for k in range(n_folds):
            a, b = bounds[k], bounds[k + 1]
            ch_k = torch.linalg.cholesky(g_t - g_f[k] + diag_pjm)
            th_k = torch.cholesky_solve((r_t - r_f[k]).unsqueeze(-1), ch_k).squeeze(-1)
            oof[a:b] = _chunked_matvec(des_m[a:b], th_k)
        ch_full = torch.linalg.cholesky(g_t + diag_pjm)
        th_full = torch.cholesky_solve(r_t.unsqueeze(-1), ch_full).squeeze(-1)
        return th_full, (y64 - oof).square(), torch.diagonal(g_t)

    th_m, e2_oof, gram_m_diag = _solve_joint_mean_oof(w_prec)
    th_v = torch.zeros(des_v.shape[1], dtype=torch.float64, device=y64.device)
    th_v[: ds + dv] = th_v0[:-1]
    th_v[-1] = th_v0[-1]
    epi_est = torch.zeros(n_rows, dtype=torch.float64, device=y64.device)
    rvv_est = torch.zeros(n_rows, dtype=torch.float64, device=y64.device)

    def _var_obj(
        tv: torch.Tensor,
        rvv_cur: torch.Tensor,
        epi_cur: torch.Tensor,
        e2_cur: torch.Tensor,
    ) -> tuple[float, torch.Tensor, torch.Tensor]:
        eta = _chunked_matvec(des_v, tv).clamp(-15.0, 15.0)
        ale, d_ale = _lognormal_aleatoric_and_deriv(eta, rvv_cur, variance_floor=vfloor)
        tot = (ale + epi_cur).clamp_min(1e-12)
        loss = 0.5 * (torch.log(tot) + e2_cur / tot).sum() + 0.5 * (pen_jv * tv.square()).sum()
        return float(loss.item()), d_ale, tot

    for irls_it in range(4):
        cur_loss, d_ale, tot = _var_obj(th_v, rvv_est, epi_est, e2_oof)
        for _ in range(3):
            r_i = d_ale / tot
            ratio = e2_oof / tot
            if irls_it < 2:
                ratio = 21.0 * ratio / (20.0 + ratio)
            grad = 0.5 * _chunked_xt_y(des_v, r_i * (1.0 - ratio)) + pen_jv * th_v
            fw = (0.5 * r_i.square()).clamp_min(1e-6)
            h_gn = _chunked_xt_w_x(des_v, fw) + diag_pjv
            chol = torch.linalg.cholesky(h_gn)
            delta = torch.cholesky_solve(grad.unsqueeze(-1), chol).squeeze(-1)
            step = 1.0
            accepted = False
            for _ in range(5):
                cand = th_v - step * delta
                cand_loss, cand_da, cand_tot = _var_obj(cand, rvv_est, epi_est, e2_oof)
                if cand_loss < cur_loss - 1e-9:
                    th_v, cur_loss, d_ale, tot = cand, cand_loss, cand_da, cand_tot
                    accepted = True
                    break
                step *= 0.5
            if not accepted or float(delta.norm().item()) < 1e-4:
                break

        prec_next = (1.0 / tot).clamp(max=50.0)
        th_m, e2_oof, gram_m_diag = _solve_joint_mean_oof(prec_next)

        if irls_it == 1 and h_var is not None:
            std_m_est = torch.rsqrt((gram_m_diag + pen_jm).clamp_min(1e-8))
            w_out_m = th_m[ds : ds + dh]
            std_out_m = std_m_est[ds : ds + dh]
            hv_w_m = _chunked_matvec(h_var, w_out_m.square() + std_out_m.square())
            epi_est = (hv_w_m + _chunked_xsq_matvec(des_m, std_m_est.square())).clamp_min(0.0)
            ri_e = d_ale / tot
            fw_e = (0.5 * ri_e.square()).clamp_min(1e-6)
            h_v_diag_e = torch.diagonal(_chunked_xt_w_x(des_v, fw_e))
            std_v_est = torch.rsqrt((h_v_diag_e + pen_jv).clamp_min(1e-8))
            w_out_v = th_v[ds + dv : ds + dv + dh]
            std_out_v = std_v_est[ds + dv : ds + dv + dh]
            hv_w_v = _chunked_matvec(h_var, w_out_v.square() + std_out_v.square())
            rvv_est = (hv_w_v + _chunked_xsq_matvec(des_v, std_v_est.square())).clamp_min(0.0)

    # 4. Final Laplace / Fisher posterior stds and write-back into head modules.
    std_m = torch.rsqrt((gram_m_diag + pen_jm).clamp_min(1e-8))
    ri_f = d_ale / tot
    fw_f = (0.5 * ri_f.square()).clamp_min(1e-6)
    h_v_diag_f = torch.diagonal(_chunked_xt_w_x(des_v, fw_f))
    std_v = torch.rsqrt((h_v_diag_f + pen_jv).clamp_min(1e-8))

    out_layer = cast(BayesianLinear, model.bnn_layers[-1])
    if s_x is not None and model.summary_skip is not None:
        skip = model.summary_skip
        skip.weight_mu[0].copy_(th_m[:ds].to(dtype=skip.weight_mu.dtype))
        skip.bias_mu[0] = float(th_m[-1].item())
        skip.weight_mu[1].copy_(th_v[:ds].to(dtype=skip.weight_mu.dtype))
        skip.bias_mu[1] = 0.0
        skip.weight_rho[0].copy_(
            _std_to_rho(std_m[:ds], skip.std_floor).to(dtype=skip.weight_rho.dtype)
        )
        skip.bias_rho[0] = _scalar_std_to_rho(float(std_m[-1].item()), skip.std_floor)
        skip.weight_rho[1].copy_(
            _std_to_rho(std_v[:ds], skip.std_floor).to(dtype=skip.weight_rho.dtype)
        )
        skip.bias_rho[1] = _scalar_std_to_rho(0.02, skip.std_floor)

    if v_x is not None and model.vov_head is not None:
        vov_head = model.vov_head
        vov_head.weight_mu[0].copy_(th_v[ds : ds + dv].to(dtype=vov_head.weight_mu.dtype))
        vov_head.bias_mu[0] = float(th_v[-1].item())
        vov_head.weight_rho[0].copy_(
            _std_to_rho(std_v[ds : ds + dv], vov_head.std_floor).to(dtype=vov_head.weight_rho.dtype)
        )
        vov_head.bias_rho[0] = _scalar_std_to_rho(float(std_v[-1].item()), vov_head.std_floor)

    w_out_m_final = th_m[ds : ds + dh].clone()
    w_out_v_final = th_v[ds + dv : ds + dv + dh].clone()
    std_out_m_final = std_m[ds : ds + dh].clone()
    std_out_v_final = std_v[ds + dv : ds + dv + dh].clone()

    # Keep unused columns [cur_in_used:] strictly zeroed when max_active_neurons < dh.
    if cur_in_used < dh:
        w_out_m_final[cur_in_used:].zero_()
        w_out_v_final[cur_in_used:].zero_()

    # Ensure every active penultimate neuron has non-dead outgoing SNR >= 1.2 & L2 >= 0.012.
    act_wm = w_out_m_final[:cur_in_used]
    act_wv = w_out_v_final[:cur_in_used]
    act_sm = std_out_m_final[:cur_in_used]
    act_sv = std_out_v_final[:cur_in_used]
    col_l2 = torch.sqrt(act_wm.square() + act_wv.square())
    col_snr = torch.maximum(
        act_wm.abs() / act_sm.clamp_min(1e-8), act_wv.abs() / act_sv.clamp_min(1e-8)
    )
    bad_cols = torch.where((col_l2 < 0.012) | (col_snr < 1.2))[0]
    for j_col in bad_cols.tolist():
        if float(col_l2[j_col].item()) < 0.012:
            sign_j = 1.0 if float(act_wm[j_col].item()) >= 0.0 else -1.0
            act_wm[j_col] = sign_j * 0.012
        act_sm[j_col] = min(float(act_sm[j_col].item()), float(act_wm[j_col].abs().item()) / 2.5)
        act_sm[j_col] = max(float(act_sm[j_col].item()), out_layer.std_floor + 5e-4)

    mean_bias_offset = float((h_mean @ w_out_m_final).item())
    var_bias_offset = float((h_mean @ w_out_v_final).item())

    out_layer.weight_mu[0].copy_(w_out_m_final.to(dtype=out_layer.weight_mu.dtype))
    out_layer.weight_mu[1].copy_(w_out_v_final.to(dtype=out_layer.weight_mu.dtype))
    out_layer.weight_rho[0].copy_(
        _std_to_rho(std_out_m_final, out_layer.std_floor).to(dtype=out_layer.weight_rho.dtype)
    )
    out_layer.weight_rho[1].copy_(
        _std_to_rho(std_out_v_final, out_layer.std_floor).to(dtype=out_layer.weight_rho.dtype)
    )
    if s_x is not None:
        out_layer.bias_mu[0] = -mean_bias_offset
        out_layer.bias_rho[0] = _scalar_std_to_rho(0.02, out_layer.std_floor)
    else:
        out_layer.bias_mu[0] = float(th_m[-1].item()) - mean_bias_offset
        out_layer.bias_rho[0] = _scalar_std_to_rho(float(std_m[-1].item()), out_layer.std_floor)

    if model.vov_head is not None:
        out_layer.bias_mu[1] = -var_bias_offset
        out_layer.bias_rho[1] = _scalar_std_to_rho(0.02, out_layer.std_floor)
    else:
        out_layer.bias_mu[1] = float(th_v[-1].item()) - var_bias_offset
        out_layer.bias_rho[1] = _scalar_std_to_rho(float(std_v[-1].item()), out_layer.std_floor)

    _align_head_eb_priors(model)


@torch.no_grad()
def compile_analytical_weights(
    window_x: torch.Tensor | np.ndarray,
    y: torch.Tensor | np.ndarray,
    static_x: torch.Tensor | np.ndarray | None = None,
    *,
    config: RunConfig | ModelConfig | None = None,
    feature_names: Sequence[str] | None = None,
    static_names: Sequence[str] | None = None,
    mean_ridge: float | None = None,
    mlp_ridge: float | None = None,
    vov_ridge: float = 5.0,
    max_active_neurons: int | None = None,
    hidden_sizes: tuple[int, ...] = (64, 32),
    use_summary_skip: bool = True,
    prior_std: float = 0.1,
    std_floor: float = 1e-4,
    variance_floor: float = 1e-6,
    stein_alpha: float = 0.10,
    input_leak: float = 0.05,
    method: Literal["wsp2", "wsp1"] = "wsp2",
    use_swim: bool = True,
) -> BayesianReturnModel:
    """Compile weights analytically via WSP-2 (supervised PLS+OMP+SWIM + EB) or WSP-1."""
    if method not in ("wsp1", "wsp2"):
        raise ValueError(f"method must be 'wsp1' or 'wsp2', got {method!r}")
    if (
        (mean_ridge is not None and mean_ridge <= 0.0)
        or (mlp_ridge is not None and mlp_ridge <= 0.0)
        or vov_ridge <= 0.0
    ):
        raise ValueError("ridge penalties must be positive")
    if max_active_neurons is not None and max_active_neurons <= 0:
        raise ValueError("max_active_neurons must be positive")

    win_t = _as_float_tensor(window_x, dtype=torch.float32)
    static_t = None if static_x is None else _as_float_tensor(static_x, dtype=torch.float32)
    if not torch.isfinite(win_t).all() or (
        static_t is not None and not torch.isfinite(static_t).all()
    ):
        raise ValueError("window_x and static_x must be finite")

    y64 = _validate_target_vector(y, win_t.shape[0], dtype=torch.float64)
    mcfg = _resolve_model_config(
        win_t,
        static_t,
        config,
        hidden_sizes=hidden_sizes,
        use_summary_skip=use_summary_skip,
        stein_alpha=stein_alpha,
        input_leak=input_leak,
        prior_std=prior_std,
        std_floor=std_floor,
        variance_floor=variance_floor,
    )
    model = _build_model_from_config(mcfg)
    model.eval()

    feat_names = _infer_feature_names(mcfg.dynamic_features, feature_names)
    _infer_static_names(mcfg.static_features, static_names, config)
    ret_idx, high_idx, low_idx = _find_return_feature_indices(feat_names)

    model.fit_summary_whitening(win_t, static_t)
    pre = model.precompute_inputs(win_t, static_t)

    num_bnn = len(model.bnn_layers)

    if method == "wsp2":
        _compile_wsp2_joint_heads_irls(
            model,
            pre,
            y64,
            config=config,
            ret_idx=ret_idx,
            high_idx=high_idx,
            low_idx=low_idx,
            max_active_neurons=max_active_neurons,
            mean_ridge=mean_ridge,
            mlp_ridge=mlp_ridge,
            vov_ridge=vov_ridge,
            use_swim=use_swim,
        )
        _sync_model(model)
        model.validate()
        return model

    # 1. WSP-1: Exact closed-form Bayesian Ridge posterior for summary_skip row 0.
    #    Solve in standardized raw-summary coordinates so ZCA whitening does not
    #    amplify low-variance collinear directions, then map into whitened weights.
    if model.summary_skip is not None and pre.summary_x is not None:
        s_x = pre.summary_x.to(dtype=torch.float64)
        whiten_64 = model.summary_whiten.detach().to(dtype=torch.float64)
        s_centered = s_x @ torch.linalg.inv(whiten_64)
        s_scale = s_centered.std(dim=0, unbiased=False).clamp_min(1e-3)
        s_std = s_centered / s_scale
        lam_mean = _select_ridge_gcv(s_std, y64) if mean_ridge is None else float(mean_ridge)
        w_std, b0, _, std_b0 = _solve_bayesian_ridge(
            s_std,
            y64,
            weight_ridge=lam_mean,
            bias_ridge=1e-4,
            variance_floor=mcfg.variance_floor,
        )
        w0 = torch.linalg.solve(whiten_64.T, w_std / s_scale)
        mu_skip = s_x @ w0 + b0
        resid_skip = y64 - mu_skip
        sigma_e2 = max(
            float(resid_skip.square().sum().item()) / max(float(len(y64) - s_x.shape[1]), 1.0),
            mcfg.variance_floor,
        )
        gram_diag = s_x.square().sum(dim=0) + max(lam_mean, 1.0)
        std_w0 = torch.sqrt((sigma_e2 / gram_diag).clamp_min(1e-12))

        skip = model.summary_skip
        skip.weight_mu[0].copy_(w0.to(dtype=skip.weight_mu.dtype))
        skip.bias_mu[0] = b0
        skip.weight_rho[0].copy_(
            _std_to_rho(std_w0, skip.std_floor).to(dtype=skip.weight_rho.dtype)
        )
        skip.bias_rho[0] = _scalar_std_to_rho(std_b0, skip.std_floor)
    else:
        mu_skip = torch.zeros_like(y64)

    r_skip = y64 - mu_skip

    # 2. WSP-1: Deterministic domain-structured + orthogonalized basis circuits in bnn_layers[0..L-2].
    D = mcfg.dynamic_features
    S = mcfg.static_features
    W = mcfg.window_size
    flat_b = pre.flat_bounded.to(dtype=torch.float64)
    n_samples, in_dim = flat_b.shape

    x_mean = flat_b.mean(dim=0, keepdim=True)
    x_std_vec = flat_b.std(dim=0, unbiased=False).clamp_min(1e-2)
    x_normed = (flat_b - x_mean) / x_std_vec

    raw_candidates: list[tuple[torch.Tensor, float, float]] = []

    def _add_basis(raw_w: torch.Tensor, shift: float, scale: float) -> None:
        raw_candidates.append((raw_w.to(dtype=torch.float64), float(shift), float(scale)))

    w_short = max(2, W // 6)
    w_mid = max(w_short + 1, W // 2)
    short_w = torch.zeros(in_dim, dtype=torch.float64)
    mid_w = torch.zeros(in_dim, dtype=torch.float64)
    full_w = torch.zeros(in_dim, dtype=torch.float64)
    for t in range(W):
        full_w[t * D + ret_idx] = 1.0 / float(W)
        if t >= W - w_mid:
            mid_w[t * D + ret_idx] = 1.0 / float(w_mid)
        if t >= W - w_short:
            short_w[t * D + ret_idx] = 1.0 / float(w_short)

    for shift in (0.0, 1.25, -1.25):
        _add_basis(short_w, shift, 1.4)
    _add_basis(short_w - mid_w, 0.0, 1.5)
    _add_basis(short_w - full_w, 1.2, 1.5)
    _add_basis(-short_w, 1.4, 1.5)

    for lag in range(min(4, W)):
        t = W - 1 - lag
        bar_w = torch.zeros(in_dim, dtype=torch.float64)
        bar_w[t * D + ret_idx] = 1.0
        _add_basis(bar_w, 0.0, 1.5)
        if lag == 0:
            _add_basis(bar_w, 1.1, 1.4)
    for t_early in range(min(2, max(0, W - 4))):
        eb_w = torch.zeros(in_dim, dtype=torch.float64)
        eb_w[t_early * D + ret_idx] = 1.0
        _add_basis(eb_w, 0.0, 1.5)

    if high_idx is not None and low_idx is not None:
        rng_w = torch.zeros(in_dim, dtype=torch.float64)
        for t in range(W - w_short, W):
            rng_w[t * D + high_idx] = 1.0 / float(w_short)
            rng_w[t * D + low_idx] = -1.0 / float(w_short)
        _add_basis(rng_w, 0.0, 1.5)
        _add_basis(rng_w, 1.2, 1.5)

    if S > 0:
        s_off = W * D
        for i in range(S):
            sw = torch.zeros(in_dim, dtype=torch.float64)
            sw[s_off + i] = 1.0
            _add_basis(sw, 0.0, 1.2)
            _add_basis(sw, 1.2, 1.3)
        for i in range(S):
            for j in range(i + 1, S):
                cw = torch.zeros(in_dim, dtype=torch.float64)
                cw[s_off + i] = 1.0
                cw[s_off + j] = -1.0
                _add_basis(cw, 0.0, 1.5)
                _add_basis(cw, 1.25, 1.4)

    channel_dirs_normed: list[torch.Tensor] = []
    for d in range(D):
        if d != ret_idx:
            dw = torch.zeros(in_dim, dtype=torch.float64)
            for t in range(W - w_short, W):
                dw[t * D + d] = 1.0 / float(w_short)
            channel_dirs_normed.append(dw * x_std_vec)

    layer0 = cast(BayesianLinear, model.bnn_layers[0])
    h0 = layer0.out_features
    cap0 = h0 if max_active_neurons is None else min(h0, max_active_neurons)

    svd_dirs = _canonical_svd_directions(x_normed, max_dirs=max(cap0, 8))
    all_ortho_normed = _gram_schmidt_directions(
        channel_dirs_normed + [svd_dirs[i] for i in range(svd_dirs.shape[0])]
    )
    for idx_o, u_norm in enumerate(all_ortho_normed):
        w_raw = u_norm / x_std_vec
        shift = 0.0 if idx_o % 3 == 0 else (1.1 if idx_o % 3 == 1 else -1.1)
        scale = 1.5 if idx_o < 4 else 1.25
        _add_basis(w_raw, shift, scale)
        if idx_o < 6:
            _add_basis(w_raw, 0.8 if idx_o % 2 == 0 else -0.8, 1.8)

    n_used0 = min(cap0, len(raw_candidates))
    layer0.weight_mu.zero_()
    layer0.bias_mu.zero_()
    active_mask0 = torch.zeros_like(layer0.weight_mu, dtype=torch.bool)
    for row in range(n_used0):
        raw_w, shift, scale = raw_candidates[row]
        proj = flat_b @ raw_w
        p_mean = float(proj.mean().item())
        p_std = max(float(proj.std(unbiased=False).item()), 1e-2)
        gain = scale / p_std
        w_scaled = (gain * raw_w).to(dtype=layer0.weight_mu.dtype)
        layer0.weight_mu[row].copy_(w_scaled)
        layer0.bias_mu[row] = float(-gain * p_mean + shift)
        active_mask0[row] = w_scaled.abs() > 0.0

    active_std0 = min(0.015, 0.15 / math.sqrt(float(max(in_dim, 1) * max(n_samples, 1))))
    _set_layer_rho_from_active_mask(
        layer0,
        active_mask0,
        active_std=max(active_std0, 5e-4),
        inactive_std=2e-4,
        bias_std=max(active_std0, 5e-4),
    )
    _program_zero_unused_rows(layer0, n_used0, tight_std=2e-4)

    cur_in_used = n_used0
    cur_act = pre.flat_bounded
    cur_var: torch.Tensor | None = None
    for l_idx in range(num_bnn - 1):
        layer_l = cast(BayesianLinear, model.bnn_layers[l_idx])
        if l_idx == 0:
            z_mean, z_var = _forward_layer0_moments_chunked(layer_l, cur_act, pre.flat_bounded_sq)
            cur_act, cur_var = model.activation.forward_moments(z_mean, z_var)
            continue

        h_prev = cur_act[:, :cur_in_used].to(dtype=torch.float64)
        h_l = layer_l.out_features
        cap_l = h_l if max_active_neurons is None else min(h_l, max_active_neurons)

        h_mean_vec = h_prev.mean(dim=0, keepdim=True)
        h_std_vec = h_prev.std(dim=0, unbiased=False).clamp_min(1e-2)
        h_normed = (h_prev - h_mean_vec) / h_std_vec

        cands_l: list[tuple[torch.Tensor, float, float]] = []
        col_spread = h_prev.std(dim=0, unbiased=False)
        top_order = torch.argsort(col_spread, descending=True).tolist()
        for k in top_order[: max(1, cap_l // 3)]:
            ew = torch.zeros(cur_in_used, dtype=torch.float64)
            ew[k] = 1.0
            cands_l.append((ew, 0.0, 1.25))

        n_pair_src = min(len(top_order), 6)
        for a_i in range(n_pair_src):
            for b_i in range(a_i + 1, n_pair_src):
                ia, ib = top_order[a_i], top_order[b_i]
                plus_w = torch.zeros(cur_in_used, dtype=torch.float64)
                plus_w[ia] = 1.0 / math.sqrt(2.0)
                plus_w[ib] = 1.0 / math.sqrt(2.0)
                minus_w = torch.zeros(cur_in_used, dtype=torch.float64)
                minus_w[ia] = 1.0 / math.sqrt(2.0)
                minus_w[ib] = -1.0 / math.sqrt(2.0)
                cands_l.append((plus_w, 0.5, 1.3))
                cands_l.append((minus_w, -0.5, 1.3))

        svd_l = _canonical_svd_directions(h_normed, max_dirs=cap_l)
        ortho_l = _gram_schmidt_directions([svd_l[i] for i in range(svd_l.shape[0])])
        for idx_o, u_norm in enumerate(ortho_l):
            w_raw = u_norm / h_std_vec.squeeze(0)
            shift = 0.0 if idx_o % 2 == 0 else (1.0 if idx_o % 4 == 1 else -1.0)
            cands_l.append((w_raw, shift, 1.35))

        n_used_l = min(cap_l, len(cands_l))
        layer_l.weight_mu.zero_()
        layer_l.bias_mu.zero_()
        mask_l = torch.zeros_like(layer_l.weight_mu, dtype=torch.bool)
        for row in range(n_used_l):
            raw_w, shift, scale = cands_l[row]
            proj = h_prev @ raw_w
            p_mean = float(proj.mean().item())
            p_std = max(float(proj.std(unbiased=False).item()), 1e-2)
            gain = scale / p_std
            w_scaled = (gain * raw_w).to(dtype=layer_l.weight_mu.dtype)
            layer_l.weight_mu[row, :cur_in_used].copy_(w_scaled)
            layer_l.bias_mu[row] = float(-gain * p_mean + shift)
            mask_l[row, :cur_in_used] = w_scaled.abs() > 0.0

        active_std_l = min(0.015, 0.15 / math.sqrt(float(max(cur_in_used, 1) * max(n_samples, 1))))
        _set_layer_rho_from_active_mask(
            layer_l,
            mask_l,
            active_std=max(active_std_l, 5e-4),
            inactive_std=2e-4,
            bias_std=max(active_std_l, 5e-4),
        )
        _program_zero_unused_rows(layer_l, n_used_l, tight_std=2e-4)
        cur_in_used = n_used_l
        z_mean, z_var = layer_l.forward_moments(cur_act, cur_var)
        cur_act, cur_var = model.activation.forward_moments(z_mean, z_var)

    h_val = pre.flat_bounded
    h_var: torch.Tensor | None = None
    for idx in range(num_bnn - 1):
        layer_m = cast(BayesianLinear, model.bnn_layers[idx])
        if idx == 0:
            h_val, h_var = _forward_layer0_moments_chunked(layer_m, h_val, pre.flat_bounded_sq)
        else:
            h_val, h_var = layer_m.forward_moments(h_val, h_var)
        h_val, h_var = model.activation.forward_moments(h_val, h_var)
    h_pen = h_val.to(dtype=torch.float64)

    # 4. Solve closed-form Bayesian Ridge for bnn_layers[-1] row 0 on skip residuals r_skip.
    out_layer = cast(BayesianLinear, model.bnn_layers[-1])
    if mlp_ridge is not None:
        lam_mlp = float(mlp_ridge)
    elif method == "wsp2":
        lam_mlp = _select_ridge_gcv(h_pen, r_skip, candidates=(2.0, 8.0, 25.0, 80.0, 250.0, 1000.0))
    else:
        lam_mlp = _select_ridge_gcv(h_pen, r_skip)
    w_out0, b_out0, std_w_out0, std_b_out0 = _solve_bayesian_ridge(
        h_pen,
        r_skip,
        weight_ridge=lam_mlp,
        bias_ridge=1e-4,
        variance_floor=mcfg.variance_floor,
    )
    out_layer.weight_mu[0].copy_(w_out0.to(dtype=out_layer.weight_mu.dtype))
    out_layer.bias_mu[0] = b_out0
    out_layer.weight_rho[0].copy_(
        _std_to_rho(std_w_out0, out_layer.std_floor).to(dtype=out_layer.weight_rho.dtype)
    )
    out_layer.bias_rho[0] = _scalar_std_to_rho(std_b_out0, out_layer.std_floor)

    # 5. Residual variance targets z_var = log(clamp(e^2, min=1e-6)) + 1.2703628454614782
    #    and heteroscedastic Fisher-scoring Ridge across [summary_x, vov_x, H].
    mu_total = mu_skip + (h_pen @ w_out0 + b_out0)
    e_sq = (y64 - mu_total).square()
    z_var = torch.log(e_sq.clamp_min(1e-6)) + _LOG_CHI2_1_OFFSET
    p_target = ((z_var - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE).clamp(1e-3, 1.0 - 1e-3)
    eta_target = torch.log(p_target / (1.0 - p_target))

    var_blocks: list[torch.Tensor] = []
    if model.summary_skip is not None and pre.summary_x is not None:
        var_blocks.append(pre.summary_x.to(dtype=torch.float64))
    if model.vov_head is not None and pre.vov_x is not None:
        var_blocks.append(pre.vov_x.to(dtype=torch.float64))
    var_blocks.append(h_pen)
    z_joint = torch.cat(var_blocks, dim=1)

    w_v, b_v, std_w_v, std_b_v = _fit_heteroscedastic_fisher_ridge(
        z_joint,
        e_sq,
        eta_target,
        weight_ridge=vov_ridge,
        bias_ridge=1e-3,
        variance_floor=mcfg.variance_floor,
    )

    offset = 0
    if model.summary_skip is not None and pre.summary_x is not None:
        ds = pre.summary_x.shape[1]
        skip = model.summary_skip
        skip.weight_mu[1].copy_(w_v[offset : offset + ds].to(dtype=skip.weight_mu.dtype))
        skip.bias_mu[1] = 0.0
        skip.weight_rho[1].copy_(
            _std_to_rho(std_w_v[offset : offset + ds], skip.std_floor).to(
                dtype=skip.weight_rho.dtype
            )
        )
        skip.bias_rho[1] = _scalar_std_to_rho(0.02, skip.std_floor)
        offset += ds

    if model.vov_head is not None and pre.vov_x is not None:
        dv = pre.vov_x.shape[1]
        vov_head = model.vov_head
        vov_head.weight_mu[0].copy_(w_v[offset : offset + dv].to(dtype=vov_head.weight_mu.dtype))
        vov_head.bias_mu[0] = b_v
        vov_head.weight_rho[0].copy_(
            _std_to_rho(std_w_v[offset : offset + dv], vov_head.std_floor).to(
                dtype=vov_head.weight_rho.dtype
            )
        )
        vov_head.bias_rho[0] = _scalar_std_to_rho(std_b_v, vov_head.std_floor)
        offset += dv

    dh = h_pen.shape[1]
    out_layer.weight_mu[1].copy_(w_v[offset : offset + dh].to(dtype=out_layer.weight_mu.dtype))
    out_layer.weight_rho[1].copy_(
        _std_to_rho(std_w_v[offset : offset + dh], out_layer.std_floor).to(
            dtype=out_layer.weight_rho.dtype
        )
    )
    if model.vov_head is not None:
        out_layer.bias_mu[1] = 0.0
        out_layer.bias_rho[1] = _scalar_std_to_rho(0.02, out_layer.std_floor)
    else:
        out_layer.bias_mu[1] = b_v
        out_layer.bias_rho[1] = _scalar_std_to_rho(std_b_v, out_layer.std_floor)

    if method == "wsp2":
        _align_head_eb_priors(model)

    _sync_model(model)
    model.validate()
    return model


def _predict_no_grad(
    model: BayesianReturnModel,
    window_x: torch.Tensor,
    static_x: torch.Tensor | None,
) -> ModelOutput:
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            return model(window_x, static_inputs=static_x)
    finally:
        model.train(was_training)


@torch.no_grad()
def _lognormal_aleatoric_and_deriv(
    raw_var_mean: torch.Tensor,
    raw_var_variance: torch.Tensor,
    *,
    variance_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form 11-node Gauss-Hermite E[sigma_ale^2] and d/d(raw_var_mean) E[sigma_ale^2]."""
    from .probability import _safe_sqrt

    rm = raw_var_mean.to(dtype=torch.float64)
    rv = raw_var_variance.to(dtype=torch.float64).clamp_min(0.0)
    if not bool(torch.any(rv > 0.0).item()):
        sig = torch.sigmoid(rm)
        ale_core = torch.exp(LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * sig)
        ale = ale_core + float(variance_floor)
        d_ale = LOG_VARIANCE_RANGE * sig * (1.0 - sig) * ale_core
        return ale, d_ale
    z_nodes, w_nodes = _gh_standard_normal_rule(11, rm.device, torch.float64)
    exp_min = math.exp(LOG_VARIANCE_MIN)
    vfloor = float(variance_floor)

    def _gh_chunk(rm_c: torch.Tensor, rv_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        std_c = _safe_sqrt(rv_c).unsqueeze(-1)
        sig_c = torch.sigmoid(rm_c.unsqueeze(-1) + std_c * z_nodes)
        ale_nodes_c = torch.exp(LOG_VARIANCE_RANGE * sig_c) * exp_min
        ale_c = torch.matmul(ale_nodes_c, w_nodes) + vfloor
        d_ale_nodes_c = LOG_VARIANCE_RANGE * sig_c * (1.0 - sig_c) * ale_nodes_c
        d_ale_c = torch.matmul(d_ale_nodes_c, w_nodes)
        return ale_c, d_ale_c

    chunk_size = 16384
    n = len(rm)
    if n <= chunk_size:
        return _gh_chunk(rm, rv)

    ale = torch.empty_like(rm)
    d_ale = torch.empty_like(rm)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        ale_c, d_ale_c = _gh_chunk(rm[start:end], rv[start:end])
        ale[start:end].copy_(ale_c)
        d_ale[start:end].copy_(d_ale_c)
    return ale, d_ale


@torch.no_grad()
def patch_model_weights(
    model: BayesianReturnModel,
    val_window_x: torch.Tensor | np.ndarray,
    val_y: torch.Tensor | np.ndarray,
    val_static_x: torch.Tensor | np.ndarray | None = None,
    *,
    prune_snr_threshold: float = 0.5,
    calibrate_mean_bias: bool = True,
    calibrate_variance: bool = True,
    variance_ridge: float = 1.0,
) -> tuple[BayesianReturnModel, WeightPatchReport]:
    """WSP-Patch: Surgical validation-only pruning and analytical bias/variance calibration."""
    if prune_snr_threshold < 0.0:
        raise ValueError("prune_snr_threshold must be non-negative")
    if variance_ridge <= 0.0:
        raise ValueError("variance_ridge must be positive")

    patched = copy.deepcopy(model)
    patched.eval()
    device = cast(BayesianLinear, patched.bnn_layers[0]).weight_mu.device
    dtype = cast(BayesianLinear, patched.bnn_layers[0]).weight_mu.dtype

    win_t = _as_float_tensor(val_window_x, dtype=dtype, device=device)
    static_t = (
        None if val_static_x is None else _as_float_tensor(val_static_x, dtype=dtype, device=device)
    )
    y_t = _validate_target_vector(val_y, win_t.shape[0], dtype=torch.float64, device=device)

    out_before = _predict_no_grad(patched, win_t, static_t)
    val_nll_before = float(
        gaussian_nll(
            out_before.mean.to(dtype=torch.float64),
            out_before.total_variance.to(dtype=torch.float64),
            y_t,
        ).item()
    )

    orig_params = [p.detach().clone() for p in patched.parameters()]
    total_params = sum(p.numel() for p in orig_params)

    # 1. Prune dead/low-SNR hidden neurons in bnn_layers[0..L-2].
    pruned_by_layer: dict[str, int] = {}
    pruned_total = 0
    if prune_snr_threshold > 0.0:
        sparse_guard = max(2.0, 2.0 * float(prune_snr_threshold))
        for idx in range(len(patched.bnn_layers) - 1):
            layer = cast(BayesianLinear, patched.bnn_layers[idx])
            next_layer = cast(BayesianLinear, patched.bnn_layers[idx + 1])
            w_std, _ = layer.posterior_std()
            snr = layer.weight_mu.abs() / w_std.clamp_min(1e-12)
            mean_snr = snr.mean(dim=1)
            max_snr = snr.max(dim=1).values
            # Prune neurons with low mean SNR that are not high-SNR sparse circuits.
            is_low = (mean_snr < prune_snr_threshold) & (max_snr < sparse_guard)
            # Only count neurons that are not already zeroed & tight.
            has_nonzero = (layer.weight_mu.abs().amax(dim=1) > 1e-9) | (
                next_layer.weight_mu.abs().amax(dim=0) > 1e-9
            )
            to_prune = is_low & has_nonzero
            count = int(to_prune.sum().item())
            if count > 0:
                pruned_by_layer[f"bnn_layers.{idx}"] = count
                pruned_total += count
                layer.weight_mu[to_prune, :] = 0.0
                layer.bias_mu[to_prune] = 0.0
                next_layer.weight_mu[:, to_prune] = 0.0
                rho_tight = _scalar_std_to_rho(layer.std_floor + 1e-4, layer.std_floor)
                rho_next_tight = _scalar_std_to_rho(
                    next_layer.std_floor + 1e-4, next_layer.std_floor
                )
                layer.weight_rho[to_prune, :] = rho_tight
                layer.bias_rho[to_prune] = rho_tight
                next_layer.weight_rho[:, to_prune] = rho_next_tight
        for l_mod in patched._all_bayesian_layers():
            l_mod._clear_caches()

    # 2. Analytically zero validation residual mean bias.
    mean_bias_shift = 0.0
    if calibrate_mean_bias:
        out_mid = _predict_no_grad(patched, win_t, static_t)
        mean_bias_shift = float((y_t - out_mid.mean.to(dtype=torch.float64)).mean().item())
        if patched.summary_skip is not None:
            patched.summary_skip.bias_mu[0] += mean_bias_shift
            patched.summary_skip._clear_caches()
        else:
            out_l = cast(BayesianLinear, patched.bnn_layers[-1])
            out_l.bias_mu[0] += mean_bias_shift
            out_l._clear_caches()

    # 3. Closed-form damped Gauss-Newton calibration of vov_head / variance bias on validation NLL.
    variance_bias_shift = 0.0
    vov_delta_norm = 0.0
    if calibrate_variance:
        mean_col, raw_var_mean, epi_col, raw_var_var = patched._moments(win_t, static_t)
        e_sq = (y_t - mean_col.to(dtype=torch.float64)).square()
        epi_64 = epi_col.clamp_min(0.0).to(dtype=torch.float64)
        base_var_mean = raw_var_mean.to(dtype=torch.float64)
        raw_var_var_64 = raw_var_var.clamp_min(0.0).to(dtype=torch.float64)

        if patched.vov_head is not None:
            typed_win = win_t
            bounded_win = patched._bound_inputs(typed_win)
            bounded_static = None if static_t is None else patched._bound_inputs(static_t)
            vov_x = patched._vov_features(bounded_win, bounded_static).to(dtype=torch.float64)
            vov_head = patched.vov_head
            w_orig = vov_head.weight_mu[0].detach().to(dtype=torch.float64).clone()
            b_orig = float(vov_head.bias_mu[0].detach().item())
            # Separate non-vov contribution so we optimize [w_vov, b_vov] directly.
            vov_orig_contrib = vov_x @ w_orig + b_orig
            non_vov_base = base_var_mean - vov_orig_contrib

            n_val, dv = vov_x.shape
            ones = torch.ones((n_val, 1), dtype=torch.float64, device=device)
            design = torch.cat((vov_x, ones), dim=1)
            theta_orig = torch.cat(
                (w_orig, torch.tensor([b_orig], dtype=torch.float64, device=device))
            )
            theta = theta_orig.clone()
            pen = torch.full(
                (dv + 1,),
                float(max(variance_ridge, 0.05 * n_val)),
                dtype=torch.float64,
                device=device,
            )
            pen[-1] = 1e-2

            def _val_nll(th: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
                eta = non_vov_base + design @ th
                ale, d_ale = _lognormal_aleatoric_and_deriv(
                    eta, raw_var_var_64, variance_floor=patched.variance_floor
                )
                tot = (ale + epi_64).clamp_min(1e-12)
                nll = float(
                    0.5 * (math.log(2.0 * math.pi) + torch.log(tot) + e_sq / tot).mean().item()
                )
                return nll, d_ale, tot

            cur_nll, d_ale, tot = _val_nll(theta)
            for _ in range(10):
                r_i = d_ale / tot
                grad_data = (0.5 / float(n_val)) * (design.T @ (r_i * (1.0 - e_sq / tot)))
                grad = grad_data + (pen / float(n_val)) * (theta - theta_orig)
                fisher_w = ((0.5 / float(n_val)) * r_i.square()).clamp_min(1e-7)
                h_gn = (design * fisher_w.unsqueeze(-1)).T @ design + torch.diag(pen / float(n_val))
                chol = torch.linalg.cholesky(h_gn)
                delta = torch.cholesky_solve(grad.unsqueeze(-1), chol).squeeze(-1)

                step = 1.0
                accepted = False
                for _ in range(8):
                    cand = theta - step * delta
                    cand_nll, cand_dale, cand_tot = _val_nll(cand)
                    if cand_nll < cur_nll - 1e-9:
                        theta = cand
                        cur_nll = cand_nll
                        d_ale = cand_dale
                        tot = cand_tot
                        accepted = True
                        break
                    step *= 0.5
                if not accepted or float(delta.norm().item()) < 1e-5:
                    break

            vov_head.weight_mu[0].copy_(theta[:-1].to(dtype=vov_head.weight_mu.dtype))
            vov_head.bias_mu[0] = float(theta[-1].item())
            vov_head._clear_caches()
            variance_bias_shift = float(theta[-1].item()) - b_orig
            vov_delta_norm = float((theta[:-1] - w_orig).norm().item())
        else:
            # 1D damped Gauss-Newton calibration on bnn_layers[-1].bias_mu[1].
            out_l = cast(BayesianLinear, patched.bnn_layers[-1])
            b_orig = float(out_l.bias_mu[1].detach().item())
            delta_b = 0.0

            def _val_nll_1d(db: float) -> tuple[float, torch.Tensor, torch.Tensor]:
                ale, d_ale = _lognormal_aleatoric_and_deriv(
                    base_var_mean + db, raw_var_var_64, variance_floor=patched.variance_floor
                )
                tot = (ale + epi_64).clamp_min(1e-12)
                nll = float(
                    0.5 * (math.log(2.0 * math.pi) + torch.log(tot) + e_sq / tot).mean().item()
                )
                return nll, d_ale, tot

            cur_nll, d_ale, tot = _val_nll_1d(delta_b)
            for _ in range(10):
                r_i = d_ale / tot
                g1 = float((0.5 * r_i * (1.0 - e_sq / tot)).mean().item()) + 1e-3 * delta_b
                h1 = max(float((0.5 * r_i.square()).mean().item()) + 1e-3, 1e-6)
                step_db = g1 / h1
                step = 1.0
                accepted = False
                for _ in range(8):
                    cand = delta_b - step * step_db
                    cand_nll, cand_dale, cand_tot = _val_nll_1d(cand)
                    if cand_nll < cur_nll - 1e-9:
                        delta_b = cand
                        cur_nll = cand_nll
                        d_ale = cand_dale
                        tot = cand_tot
                        accepted = True
                        break
                    step *= 0.5
                if not accepted or abs(step_db) < 1e-5:
                    break

            out_l.bias_mu[1] = b_orig + delta_b
            out_l._clear_caches()
            variance_bias_shift = float(delta_b)

    _sync_model(patched)
    patched.validate()

    out_after = _predict_no_grad(patched, win_t, static_t)
    val_nll_after = float(
        gaussian_nll(
            out_after.mean.to(dtype=torch.float64),
            out_after.total_variance.to(dtype=torch.float64),
            y_t,
        ).item()
    )

    modified_count = sum(
        int(((new_p.detach() - old_p).abs() > 1e-12).sum().item())
        for old_p, new_p in zip(orig_params, patched.parameters(), strict=True)
    )

    report = WeightPatchReport(
        pruned_neurons=pruned_total,
        pruned_neurons_by_layer=pruned_by_layer,
        mean_bias_shift=mean_bias_shift,
        variance_bias_shift=variance_bias_shift,
        vov_weight_delta_norm=vov_delta_norm,
        modified_parameter_count=modified_count,
        total_parameter_count=total_params,
        modified_parameter_fraction=(
            modified_count / float(total_params) if total_params > 0 else 0.0
        ),
        val_nll_before=val_nll_before,
        val_nll_after=val_nll_after,
        val_nll_improvement=val_nll_before - val_nll_after,
    )
    return patched, report


__all__ = [
    "LayerWeightAudit",
    "WeightAuditReport",
    "WeightPatchReport",
    "audit_model_weights",
    "compile_analytical_weights",
    "compile_domain_prior_weights",
    "patch_model_weights",
]
