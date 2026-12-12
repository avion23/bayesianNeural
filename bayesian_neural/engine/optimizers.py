"""Sampling-free BNN optimizer: Muon+NGVI and quintic Newton-Schulz orthogonalization."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import BayesianLinear

MuonLrMode = Literal["moonlight", "jordan", "none"]
NgviStepMode = Literal["fisher_rms", "newton"]
RhoUpdateMode = Literal["ngvi_corrected", "direct_adam", "fisher_exact"]

_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315


@dataclass(frozen=True, slots=True)
class _VariationalPair:
    """Metadata linking a variational mean parameter to its log-scale and prior."""

    mu: nn.Parameter
    rho: nn.Parameter
    inv_prior_var: torch.Tensor
    prior_mean: torch.Tensor | None
    std_floor: float


def newton_schulz_5(grad: torch.Tensor, *, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Compute 5-step quintic Newton-Schulz approximate orthogonalization (Jordan et al., Muon).

    Applies the quintic polynomial ``p(s) = 3.4445*s - 4.7750*s^3 + 2.0315*s^5``
    (note ``p(1) = 0.701``) iteratively to the Frobenius-normalized 2-D matrix.
    This acts as an approximate orthogonalization / spectral-compression heuristic
    for full-rank directions rather than exact polar factor equality ``U @ V.T``:
    zero/rank-deficient singular directions stay zero (``p(0) = 0``), and nonzero
    singular values are compressed into a narrow band around ~0.87 rather than
    normalized identically to 1.0.
    """
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 requires a 2-D matrix, got shape {tuple(grad.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be positive and finite, got {eps!r}")

    work_dtype = torch.float64 if grad.dtype == torch.float64 else torch.float32
    mat = grad.detach().to(dtype=work_dtype)
    transposed = mat.size(-2) > mat.size(-1)
    if transposed:
        mat = mat.mT
    mat = mat / (mat.norm() + eps)
    for _ in range(steps):
        gram = mat @ mat.mT
        poly = _NS5_B * gram + _NS5_C * (gram @ gram)
        mat = _NS5_A * mat + poly @ mat
    if transposed:
        mat = mat.mT
    return mat.to(dtype=grad.dtype)


def _std_to_rho(std: torch.Tensor, std_floor: float, *, min_excess: float = 1e-6) -> torch.Tensor:
    """Exact vectorized inverse of ``std_floor + softplus(rho)``."""
    excess = (std - float(std_floor)).clamp_min(min_excess)
    return torch.where(
        excess > 20.0,
        excess,
        torch.log(torch.expm1(excess).clamp_min(1e-30)),
    )


def _muon_aspect_scale(rows: int, cols: int, mode: MuonLrMode) -> float:
    if mode == "moonlight":
        return 0.2 * math.sqrt(float(max(rows, cols)))
    if mode == "jordan":
        return math.sqrt(max(1.0, float(rows) / float(cols)))
    if mode == "none":
        return 1.0
    raise ValueError(f"unsupported muon_lr_mode: {mode!r}")


def _extract_variational_metadata(
    module: nn.Module,
) -> tuple[dict[int, _VariationalPair], set[int]]:
    """Collect BayesianLinear mu/rho/prior pairs and hidden 2-D weight_mu IDs."""
    pairs: dict[int, _VariationalPair] = {}
    hidden_2d_ids: set[int] = set()

    bnn_layers = getattr(module, "bnn_layers", None)
    if isinstance(bnn_layers, nn.ModuleList) and len(bnn_layers) > 1:
        for layer in bnn_layers[:-1]:
            weight_mu = getattr(layer, "weight_mu", None)
            if isinstance(weight_mu, nn.Parameter) and weight_mu.ndim == 2:
                hidden_2d_ids.add(id(weight_mu))

    for sub in module.modules():
        if isinstance(sub, BayesianLinear):
            pairs[id(sub.weight_mu)] = _VariationalPair(
                mu=sub.weight_mu,
                rho=sub.weight_rho,
                inv_prior_var=sub._inv_prior_var,
                prior_mean=sub.weight_prior_mean,
                std_floor=sub.std_floor,
            )
            pairs[id(sub.bias_mu)] = _VariationalPair(
                mu=sub.bias_mu,
                rho=sub.bias_rho,
                inv_prior_var=sub._inv_bias_prior_var,
                prior_mean=None,
                std_floor=sub.std_floor,
            )
            if not hidden_2d_ids and not sub.is_output and sub.weight_mu.ndim == 2:
                hidden_2d_ids.add(id(sub.weight_mu))

    return pairs, hidden_2d_ids


def _build_bnn_param_groups(
    params_or_model: nn.Module | Iterable[nn.Parameter] | Iterable[Mapping[str, Any]],
    *,
    lr: float,
    matrix_lr: float | None,
    matrix_kind: Literal["muon", "none"],
    skip_mu_lr_scale: float,
    rho_lr_scale: float,
    weight_decay: float,
    include_all_2d_in_matrix: bool = False,
) -> tuple[list[dict[str, Any]], dict[int, _VariationalPair]]:
    """Partition model parameters into optimizer groups with explicit ``lr_scale``."""
    if isinstance(params_or_model, nn.Module):
        pairs, hidden_2d_ids = _extract_variational_metadata(params_or_model)
        matrix_params: list[nn.Parameter] = []
        base_mu: list[nn.Parameter] = []
        skip_mu: list[nn.Parameter] = []
        rho_params: list[nn.Parameter] = []
        deterministic: list[nn.Parameter] = []

        for name, param in params_or_model.named_parameters():
            if not param.requires_grad:
                continue
            is_hidden_matrix = id(param) in hidden_2d_ids
            is_any_2d_mu = param.ndim == 2 and name.endswith("weight_mu")
            if matrix_kind != "none" and (
                is_any_2d_mu if include_all_2d_in_matrix else is_hidden_matrix
            ):
                matrix_params.append(param)
            elif name.startswith("summary_skip.") and name.endswith("_mu"):
                skip_mu.append(param)
            elif name.endswith("_mu"):
                base_mu.append(param)
            elif name.endswith("_rho"):
                rho_params.append(param)
            else:
                deterministic.append(param)

        groups: list[dict[str, Any]] = []
        if matrix_params:
            eff_mat_lr = lr if matrix_lr is None else float(matrix_lr)
            groups.append(
                {
                    "params": matrix_params,
                    "lr": eff_mat_lr,
                    "lr_scale": eff_mat_lr / lr,
                    "weight_decay": weight_decay,
                    "group_kind": matrix_kind,
                }
            )
        if base_mu:
            groups.append(
                {
                    "params": base_mu,
                    "lr": lr,
                    "lr_scale": 1.0,
                    "weight_decay": weight_decay,
                    "group_kind": "mu",
                }
            )
        if skip_mu:
            groups.append(
                {
                    "params": skip_mu,
                    "lr": lr * skip_mu_lr_scale,
                    "lr_scale": skip_mu_lr_scale,
                    "weight_decay": weight_decay,
                    "group_kind": "mu",
                }
            )
        if rho_params:
            groups.append(
                {
                    "params": rho_params,
                    "lr": lr * rho_lr_scale,
                    "lr_scale": rho_lr_scale,
                    "weight_decay": 0.0,
                    "group_kind": "rho",
                }
            )
        if deterministic:
            groups.append(
                {
                    "params": deterministic,
                    "lr": lr,
                    "lr_scale": 1.0,
                    "weight_decay": weight_decay,
                    "group_kind": "deterministic",
                }
            )
        return groups, pairs

    raw_items = list(params_or_model)
    if not raw_items:
        raise ValueError("optimizer got an empty parameter list")
    if isinstance(raw_items[0], Mapping):
        groups = []
        for item in raw_items:
            group = dict(cast(Mapping[str, Any], item))
            group.setdefault("lr", lr)
            group.setdefault("lr_scale", float(group["lr"]) / lr)
            group.setdefault("weight_decay", weight_decay)
            group.setdefault("group_kind", "deterministic")
            groups.append(group)
        return groups, {}

    mat_list: list[nn.Parameter] = []
    other_list: list[nn.Parameter] = []
    for param_obj in raw_items:
        if not isinstance(param_obj, nn.Parameter):
            raise TypeError(f"expected nn.Parameter or dict, got {type(param_obj).__name__}")
        if not param_obj.requires_grad:
            continue
        if matrix_kind != "none" and param_obj.ndim == 2:
            mat_list.append(param_obj)
        else:
            other_list.append(param_obj)

    groups = []
    if mat_list:
        eff_mat_lr = lr if matrix_lr is None else float(matrix_lr)
        groups.append(
            {
                "params": mat_list,
                "lr": eff_mat_lr,
                "lr_scale": eff_mat_lr / lr,
                "weight_decay": weight_decay,
                "group_kind": matrix_kind,
            }
        )
    if other_list:
        groups.append(
            {
                "params": other_list,
                "lr": lr,
                "lr_scale": 1.0,
                "weight_decay": weight_decay,
                "group_kind": "deterministic",
            }
        )
    return groups, {}


def _adamw_update_param(
    param: nn.Parameter,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> None:
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(param)
        state["exp_avg_sq"] = torch.zeros_like(param)
    step_idx = int(state["step"])
    exp_avg = cast(torch.Tensor, state["exp_avg"])
    exp_avg_sq = cast(torch.Tensor, state["exp_avg_sq"])

    if weight_decay != 0.0:
        param.mul_(1.0 - lr * weight_decay)
    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    bias_corr1 = 1.0 - (beta1**step_idx)
    bias_corr2 = 1.0 - (beta2**step_idx)
    step_size = lr / bias_corr1
    denom = (exp_avg_sq / bias_corr2).sqrt().add_(eps)
    param.addcdiv_(exp_avg, denom, value=-step_size)


def _muon_update_param(
    param: nn.Parameter,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    lr_mode: MuonLrMode,
    weight_decay: float,
) -> None:
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros_like(param)
    buf = cast(torch.Tensor, state["momentum_buffer"])
    buf.mul_(momentum).add_(grad)
    update_mat = grad.add(buf, alpha=momentum) if nesterov else buf
    if param.ndim == 2:
        ortho = newton_schulz_5(update_mat, steps=ns_steps)
        aspect = _muon_aspect_scale(param.size(-2), param.size(-1), lr_mode)
    else:
        ortho = update_mat / (update_mat.norm() + 1e-7)
        aspect = 1.0
    if weight_decay != 0.0:
        param.mul_(1.0 - lr * weight_decay)
    param.add_(ortho, alpha=-lr * aspect)


def _validate_ngvi_hyperparams(
    *,
    kl_scale: float,
    curvature_batch_scale: float,
    ngvi_beta2: float,
    precision_ema: float,
    damping: float,
    eps: float,
    min_prior_std_ratio: float,
    max_precision_ratio: float | None,
) -> None:
    if kl_scale < 0.0 or not math.isfinite(kl_scale):
        raise ValueError(f"kl_scale must be non-negative and finite, got {kl_scale!r}")
    if curvature_batch_scale <= 0.0 or not math.isfinite(curvature_batch_scale):
        raise ValueError(
            f"curvature_batch_scale must be positive and finite, got {curvature_batch_scale!r}"
        )
    if not 0.0 < ngvi_beta2 < 1.0:
        raise ValueError(f"ngvi_beta2 must be in (0, 1), got {ngvi_beta2!r}")
    if not 0.0 < precision_ema <= 1.0:
        raise ValueError(f"precision_ema must be in (0, 1], got {precision_ema!r}")
    if damping <= 0.0 or not math.isfinite(damping):
        raise ValueError(f"damping must be positive and finite, got {damping!r}")
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be positive and finite, got {eps!r}")
    if not math.isfinite(min_prior_std_ratio) or not 0.0 <= min_prior_std_ratio <= 1.0:
        raise ValueError(
            f"min_prior_std_ratio must be in [0, 1] and finite, got {min_prior_std_ratio!r}"
        )
    if max_precision_ratio is not None and (
        not math.isfinite(max_precision_ratio) or max_precision_ratio < 1.0
    ):
        raise ValueError(
            f"max_precision_ratio must be >= 1.0 and finite, got {max_precision_ratio!r}"
        )


def _compute_max_precision(
    pair: _VariationalPair,
    *,
    min_prior_std_ratio: float,
    max_precision_ratio: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(inv_prior_var, max_precision)`` enforcing floor and prior-ratio caps."""
    inv_pv = pair.inv_prior_var.to(device=pair.mu.device, dtype=pair.mu.dtype)
    floor_max_prec = 1.0 / (float(pair.std_floor) * float(pair.std_floor))
    max_precision = torch.full_like(inv_pv, floor_max_prec)
    ratio_cap: float | None = None
    if min_prior_std_ratio > 0.0:
        ratio_from_std = 1.0 / max(min_prior_std_ratio * min_prior_std_ratio, 1e-30)
        ratio_cap = (
            ratio_from_std
            if max_precision_ratio is None
            else min(ratio_from_std, float(max_precision_ratio))
        )
    elif max_precision_ratio is not None:
        ratio_cap = float(max_precision_ratio)
    if ratio_cap is not None:
        max_precision = torch.minimum(inv_pv * ratio_cap, max_precision)
    return inv_pv, max_precision


def _clamp_rho_pair(
    pair: _VariationalPair,
    *,
    min_prior_std_ratio: float,
    max_precision_ratio: float | None,
) -> None:
    """Enforce ``std >= std_floor`` and ``std >= min_prior_std_ratio * prior_std`` on ``pair.rho``."""
    _, max_precision = _compute_max_precision(
        pair,
        min_prior_std_ratio=min_prior_std_ratio,
        max_precision_ratio=max_precision_ratio,
    )
    min_std = max_precision.rsqrt()
    min_rho = _std_to_rho(min_std, pair.std_floor).to(device=pair.rho.device, dtype=pair.rho.dtype)
    pair.rho.copy_(torch.maximum(pair.rho, min_rho))


def _ngvi_update_precision(
    pair: _VariationalPair,
    grad_mu: torch.Tensor,
    state: dict[str, Any],
    *,
    kl_scale: float,
    curvature_batch_scale: float,
    ngvi_beta2: float,
    precision_ema: float,
    min_prior_std_ratio: float = 0.05,
    max_precision_ratio: float | None = None,
    data_grad: torch.Tensor | None = None,
    fisher_diag_est: torch.Tensor | None = None,
    kl_active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update Fisher curvature EMA and bounded posterior precision ``S = prior_var^{-1} + gamma * s``."""
    step_idx = int(state["step"])
    if "curvature_ema" not in state:
        state["curvature_ema"] = torch.zeros_like(pair.mu)
    if "precision" not in state:
        init_std = pair.std_floor + F.softplus(pair.rho.detach())
        state["precision"] = init_std.square().reciprocal()

    inv_pv, max_precision = _compute_max_precision(
        pair,
        min_prior_std_ratio=min_prior_std_ratio,
        max_precision_ratio=max_precision_ratio,
    )
    curv_ema = cast(torch.Tensor, state["curvature_ema"])

    if fisher_diag_est is not None:
        if not torch.isfinite(fisher_diag_est).all():
            raise FloatingPointError("non-finite fisher_diag encountered in MuonNGVI")
        fisher_batch = (
            fisher_diag_est.detach().to(device=curv_ema.device, dtype=curv_ema.dtype).clamp_min(0.0)
        )
        # Exact or averaged per-example Fisher is already E_B[F_i]; do not multiply by batch_size.
        curv_ema.mul_(ngvi_beta2).add_(fisher_batch, alpha=1.0 - ngvi_beta2)
    else:
        if data_grad is not None:
            if not torch.isfinite(data_grad).all():
                raise FloatingPointError("non-finite data_grad encountered in MuonNGVI")
            g_data = data_grad.detach().to(device=curv_ema.device, dtype=curv_ema.dtype)
        else:
            diff = pair.mu if pair.prior_mean is None else (pair.mu - pair.prior_mean)
            kl_grad = kl_scale * inv_pv * diff
            if kl_active_mask is not None:
                if not torch.isfinite(kl_active_mask).all():
                    raise FloatingPointError("non-finite kl_active_mask encountered in MuonNGVI")
                kl_grad = kl_grad * kl_active_mask.detach().to(
                    device=kl_grad.device, dtype=kl_grad.dtype
                )
            g_data = grad_mu - kl_grad
        curv_ema.mul_(ngvi_beta2).addcmul_(
            g_data,
            g_data,
            value=(1.0 - ngvi_beta2) * curvature_batch_scale,
        )

    s_hat = curv_ema / (1.0 - (ngvi_beta2**step_idx))

    eff_kl = max(kl_scale, 1e-8)
    gamma = 1.0 / eff_kl
    precision_target = torch.minimum(inv_pv + gamma * s_hat, max_precision)

    precision = cast(torch.Tensor, state["precision"])
    precision.lerp_(precision_target, precision_ema)
    precision.clamp_min_(1e-6)
    precision.copy_(torch.minimum(precision, max_precision))

    new_std = precision.rsqrt()
    if min_prior_std_ratio > 0.0:
        min_std = torch.maximum(
            torch.full_like(inv_pv, float(pair.std_floor)),
            float(min_prior_std_ratio) * inv_pv.rsqrt(),
        )
        new_std = torch.maximum(new_std, min_std)
    pair.rho.copy_(_std_to_rho(new_std, pair.std_floor))
    return precision, inv_pv


def _ngvi_update_mu(
    pair: _VariationalPair,
    grad_mu: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    kl_scale: float,
    damping: float,
    step_mode: NgviStepMode,
    precision: torch.Tensor,
    inv_pv: torch.Tensor,
) -> None:
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(pair.mu)
    if "exp_avg_sq" not in state:
        state["exp_avg_sq"] = torch.zeros_like(pair.mu)

    step_idx = int(state["step"])
    exp_avg = cast(torch.Tensor, state["exp_avg"])
    exp_avg.mul_(beta1).add_(grad_mu, alpha=1.0 - beta1)
    m_hat = exp_avg / (1.0 - (beta1**step_idx))

    if step_mode == "fisher_rms":
        exp_avg_sq = cast(torch.Tensor, state["exp_avg_sq"])
        exp_avg_sq.mul_(beta2).addcmul_(grad_mu, grad_mu, value=1.0 - beta2)
        v_hat = exp_avg_sq / (1.0 - (beta2**step_idx))
        prior_curv = kl_scale * inv_pv
        denom = (v_hat + prior_curv.square()).sqrt().add_(eps)
        pair.mu.addcdiv_(m_hat, denom, value=-lr)
        return

    if step_mode == "newton":
        s_tilde = kl_scale * precision + damping
        step_dir = (m_hat / s_tilde).clamp(-5.0, 5.0)
        pair.mu.add_(step_dir, alpha=-lr)
        return

    raise ValueError(f"unsupported step_mode: {step_mode!r}")


def compute_empirical_fisher_diag(per_sample_grads: torch.Tensor) -> torch.Tensor:
    """Compute the unbiased mini-batch empirical Fisher diagonal without Monte Carlo sampling.

    Given per-example gradients ``g_i = grad_theta ell_i(theta)`` stacked along dim 0
    (shape ``[B, *param_shape]``), returns ``(1 / B) * sum_i g_i^2``. Unlike squaring
    the mini-batch mean gradient ``((1 / B) * sum_i g_i)^2``, opposite-sign per-example
    gradients such as ``[+1, -1]`` do not cancel and yield ``1.0`` directly.
    """
    if per_sample_grads.ndim < 1 or per_sample_grads.size(0) == 0:
        raise ValueError(
            "per_sample_grads must have a non-empty leading batch dimension, "
            f"got shape {tuple(per_sample_grads.shape)}"
        )
    return (per_sample_grads.detach() ** 2).mean(dim=0)


def _extract_gaussian_moments(output: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(output, "mean") and hasattr(output, "total_variance"):
        return cast(torch.Tensor, output.mean), cast(torch.Tensor, output.total_variance)
    if (
        hasattr(output, "mean")
        and hasattr(output, "aleatoric_variance")
        and hasattr(output, "epistemic_variance")
    ):
        return (
            cast(torch.Tensor, output.mean),
            cast(torch.Tensor, output.aleatoric_variance)
            + cast(torch.Tensor, output.epistemic_variance),
        )
    if hasattr(output, "return_mean") and hasattr(output, "return_total_variance"):
        return (
            torch.as_tensor(output.return_mean),
            torch.as_tensor(output.return_total_variance),
        )
    if isinstance(output, tuple) and len(output) == 2:
        return cast(torch.Tensor, output[0]), cast(torch.Tensor, output[1])
    raise TypeError(
        "compute_exact_gaussian_fisher_diag requires model output with (mean, total_variance) "
        f"or a (mean, var) tuple, got {type(output).__name__}"
    )


def compute_exact_gaussian_fisher_diag(
    model: Any,
    window_x: torch.Tensor,
    static_x: torch.Tensor | None = None,
) -> dict[int, torch.Tensor]:
    """Compute the analytical expected diagonal Fisher for predictive ``N(mu_i, V_i)``.

    Evaluates ``F_jj = (1 / B) * sum_i [ (d_j mu_i)^2 / V_i + 0.5 * (d_j log V_i)^2 ]``
    via per-example ``torch.autograd.grad`` without mutating any parameter ``.grad``
    buffers and with ZERO Monte Carlo sampling: expectation over ``y ~ N(mu_i, V_i)``
    is closed-form (``1 / V_i`` on ``mu_i`` and ``1 / 2`` on ``log V_i``), and summing
    squared per-example Jacobians avoids ``[+1, -1] -> 0`` mini-batch cancellation
    (yielding ``1.0`` instead).
    """
    if window_x.ndim < 1 or int(window_x.shape[0]) <= 0:
        raise ValueError(
            f"window_x must have a positive batch dimension, got shape {tuple(window_x.shape)}"
        )
    batch_size = int(window_x.shape[0])
    if static_x is not None and (static_x.ndim < 1 or int(static_x.shape[0]) != batch_size):
        raise ValueError(
            f"static_x batch dimension must match window_x ({batch_size}), "
            f"got shape {tuple(static_x.shape)}"
        )

    params = [p for p in model.parameters() if p.requires_grad]
    fisher_accum: dict[int, torch.Tensor] = {
        id(p): torch.zeros_like(p, dtype=p.dtype, device=p.device) for p in params
    }
    if not params:
        return fisher_accum

    with torch.enable_grad():
        if isinstance(model, BayesianLinear) and static_x is None:
            out: Any = model.forward_moments(window_x)
        else:
            out = model(window_x) if static_x is None else model(window_x, static_x)
        mu, var = _extract_gaussian_moments(out)
        if not torch.isfinite(mu).all() or not torch.isfinite(var).all():
            raise FloatingPointError("non-finite predictive moments in exact Gaussian Fisher")
        if int(mu.shape[0]) != batch_size:
            raise ValueError(
                f"model output batch dimension {int(mu.shape[0])} != input batch_size {batch_size}"
            )
        mu_2d = mu.reshape(batch_size, -1)
        var_2d = var.reshape(batch_size, -1)
        if var_2d.shape != mu_2d.shape:
            raise ValueError(
                f"mean shape {tuple(mu_2d.shape)} does not match variance shape {tuple(var_2d.shape)}"
            )

        safe_var = var_2d.clamp_min(1e-12)
        scaled_mu = mu_2d * safe_var.detach().rsqrt()
        log_var = torch.log(safe_var)

        terms: list[tuple[torch.Tensor, float]] = []
        num_outputs = int(mu_2d.size(1))
        if scaled_mu.requires_grad:
            for i in range(batch_size):
                for d in range(num_outputs):
                    terms.append((scaled_mu[i, d], 1.0))
        if log_var.requires_grad:
            for i in range(batch_size):
                for d in range(num_outputs):
                    terms.append((log_var[i, d], 0.5))

        total_terms = len(terms)
        for idx, (term, coeff) in enumerate(terms):
            grads = torch.autograd.grad(
                term,
                params,
                retain_graph=(idx + 1 < total_terms),
                allow_unused=True,
            )
            for p, g in zip(params, grads, strict=True):
                if g is not None:
                    fisher_accum[id(p)].addcmul_(g.detach(), g.detach(), value=coeff)

    inv_b = 1.0 / float(batch_size)
    for acc in fisher_accum.values():
        acc.mul_(inv_b)
    return fisher_accum


class MuonNGVI(torch.optim.Optimizer):
    """Hybrid Muon (on 2-D hidden ``weight_mu``) + NGVI Fisher precision (on ``*_rho``/1-D)."""

    def __init__(
        self,
        params_or_model: nn.Module | Iterable[nn.Parameter] | Iterable[Mapping[str, Any]],
        *,
        lr: float = 1e-3,
        muon_lr: float | None = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        muon_lr_mode: MuonLrMode = "moonlight",
        kl_scale: float = 1e-4,
        curvature_batch_scale: float = 256.0,
        betas: tuple[float, float] = (0.9, 0.999),
        ngvi_beta2: float = 0.99,
        precision_ema: float = 0.02,
        damping: float = 1e-2,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        skip_mu_lr_scale: float = 3.0,
        step_mode: NgviStepMode = "fisher_rms",
        min_prior_std_ratio: float = 0.05,
        max_precision_ratio: float | None = None,
        rho_update_mode: RhoUpdateMode = "ngvi_corrected",
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be positive and finite, got {lr!r}")
        if muon_lr is not None and (muon_lr <= 0.0 or not math.isfinite(muon_lr)):
            raise ValueError(f"muon_lr must be positive and finite, got {muon_lr!r}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be positive, got {ns_steps}")
        if rho_update_mode not in ("ngvi_corrected", "direct_adam", "fisher_exact"):
            raise ValueError(f"unsupported rho_update_mode: {rho_update_mode!r}")
        _validate_ngvi_hyperparams(
            kl_scale=kl_scale,
            curvature_batch_scale=curvature_batch_scale,
            ngvi_beta2=ngvi_beta2,
            precision_ema=precision_ema,
            damping=damping,
            eps=eps,
            min_prior_std_ratio=min_prior_std_ratio,
            max_precision_ratio=max_precision_ratio,
        )

        groups, pairs = _build_bnn_param_groups(
            params_or_model,
            lr=float(lr),
            matrix_lr=muon_lr,
            matrix_kind="muon",
            skip_mu_lr_scale=float(skip_mu_lr_scale),
            rho_lr_scale=1.0,
            weight_decay=float(weight_decay),
        )
        self._pairs_by_mu_id: dict[int, _VariationalPair] = pairs
        self._pairs_by_rho_id: dict[int, _VariationalPair] = {
            id(pair.rho): pair for pair in pairs.values()
        }
        self.kl_scale = float(kl_scale)
        self.rho_update_mode: RhoUpdateMode = rho_update_mode
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "muon_lr_mode": muon_lr_mode,
            "curvature_batch_scale": float(curvature_batch_scale),
            "betas": tuple(float(b) for b in betas),
            "ngvi_beta2": float(ngvi_beta2),
            "precision_ema": float(precision_ema),
            "damping": float(damping),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "step_mode": step_mode,
            "min_prior_std_ratio": float(min_prior_std_ratio),
            "max_precision_ratio": None
            if max_precision_ratio is None
            else float(max_precision_ratio),
        }
        super().__init__(groups, defaults)

    def set_kl_scale(self, kl_scale: float) -> None:
        """Update ``beta / effective_examples`` at epoch boundaries during KL warmup."""
        if kl_scale < 0.0 or not math.isfinite(kl_scale):
            raise ValueError(f"kl_scale must be non-negative and finite, got {kl_scale!r}")
        self.kl_scale = float(kl_scale)

    @torch.no_grad()
    def step(
        self,
        closure: Any = None,
        *,
        actual_batch_size: int | None = None,
        data_grads: dict[int, torch.Tensor] | None = None,
        fisher_diag: dict[int, torch.Tensor] | None = None,
        kl_active_masks: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        if actual_batch_size is not None and (
            isinstance(actual_batch_size, bool) or int(actual_batch_size) <= 0
        ):
            raise ValueError(
                f"actual_batch_size must be a positive integer, got {actual_batch_size!r}"
            )
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_ngvi_rho = self.rho_update_mode != "direct_adam"

        for group in self.param_groups:
            group_lr = float(group["lr"])
            kind = str(group.get("group_kind", "deterministic"))
            if kind == "rho" and self._pairs_by_mu_id and use_ngvi_rho:
                continue

            wd = float(group.get("weight_decay", 0.0))
            momentum = float(group.get("momentum", 0.95))
            nesterov = bool(group.get("nesterov", True))
            ns_steps = int(group.get("ns_steps", 5))
            lr_mode = cast(MuonLrMode, group.get("muon_lr_mode", "moonlight"))
            beta1, beta2 = cast(tuple[float, float], group.get("betas", (0.9, 0.999)))
            ngvi_beta2 = float(group.get("ngvi_beta2", 0.99))
            curv_scale = float(group.get("curvature_batch_scale", 256.0))
            batch_scale = float(actual_batch_size) if actual_batch_size is not None else curv_scale
            precision_ema = float(group.get("precision_ema", 0.02))
            damping = float(group.get("damping", 1e-2))
            eps = float(group.get("eps", 1e-8))
            step_mode = cast(NgviStepMode, group.get("step_mode", "fisher_rms"))
            min_prior_std_ratio = float(group.get("min_prior_std_ratio", 0.05))
            raw_max_prec = group.get("max_precision_ratio", None)
            max_precision_ratio = None if raw_max_prec is None else float(raw_max_prec)

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if not torch.isfinite(grad).all():
                    raise FloatingPointError("non-finite gradient encountered in MuonNGVI")
                state = self.state[param]
                state["step"] = int(state.get("step", 0)) + 1

                param_id = id(param)
                pair = self._pairs_by_mu_id.get(param_id)
                data_grad = None if data_grads is None else data_grads.get(param_id)
                fisher_est = None if fisher_diag is None else fisher_diag.get(param_id)
                kl_mask = None if kl_active_masks is None else kl_active_masks.get(param_id)

                if kind == "muon":
                    # Update precision before mutating param so mu and grad share the same timestamp.
                    if pair is not None and use_ngvi_rho:
                        _ngvi_update_precision(
                            pair,
                            grad,
                            state,
                            kl_scale=self.kl_scale,
                            curvature_batch_scale=batch_scale,
                            ngvi_beta2=ngvi_beta2,
                            precision_ema=precision_ema,
                            min_prior_std_ratio=min_prior_std_ratio,
                            max_precision_ratio=max_precision_ratio,
                            data_grad=data_grad,
                            fisher_diag_est=fisher_est,
                            kl_active_mask=kl_mask,
                        )
                    _muon_update_param(
                        param,
                        grad,
                        state,
                        lr=group_lr,
                        momentum=momentum,
                        nesterov=nesterov,
                        ns_steps=ns_steps,
                        lr_mode=lr_mode,
                        weight_decay=wd,
                    )
                elif pair is not None:
                    if use_ngvi_rho:
                        precision, inv_pv = _ngvi_update_precision(
                            pair,
                            grad,
                            state,
                            kl_scale=self.kl_scale,
                            curvature_batch_scale=batch_scale,
                            ngvi_beta2=ngvi_beta2,
                            precision_ema=precision_ema,
                            min_prior_std_ratio=min_prior_std_ratio,
                            max_precision_ratio=max_precision_ratio,
                            data_grad=data_grad,
                            fisher_diag_est=fisher_est,
                            kl_active_mask=kl_mask,
                        )
                    else:
                        inv_pv = pair.inv_prior_var.to(device=pair.mu.device, dtype=pair.mu.dtype)
                        cur_std = pair.std_floor + F.softplus(pair.rho.detach())
                        precision = cur_std.square().reciprocal()
                    _ngvi_update_mu(
                        pair,
                        grad,
                        state,
                        lr=group_lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        kl_scale=self.kl_scale,
                        damping=damping,
                        step_mode=step_mode,
                        precision=precision,
                        inv_pv=inv_pv,
                    )
                else:
                    _adamw_update_param(
                        param,
                        grad,
                        state,
                        lr=group_lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=wd,
                    )
                    if kind == "rho":
                        rho_pair = self._pairs_by_rho_id.get(param_id)
                        if rho_pair is not None:
                            _clamp_rho_pair(
                                rho_pair,
                                min_prior_std_ratio=min_prior_std_ratio,
                                max_precision_ratio=max_precision_ratio,
                            )
        return loss


__all__ = [
    "MuonLrMode",
    "MuonNGVI",
    "NgviStepMode",
    "RhoUpdateMode",
    "compute_empirical_fisher_diag",
    "compute_exact_gaussian_fisher_diag",
    "newton_schulz_5",
]
