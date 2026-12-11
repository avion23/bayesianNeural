"""Sampling-free BNN optimizers: Muon, Natural-Gradient VI, Muon+NGVI, and SOAP."""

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
SoapRhoMode = Literal["adamw", "ngvi"]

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
    """Compute 5-step quintic Newton-Schulz orthogonalization (Jordan et al., Muon).

    Maps a 2-D gradient or momentum matrix toward its nearest semi-orthogonal factor
    ``U @ V.T`` so every singular subspace receives equal update energy.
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
    matrix_kind: Literal["muon", "soap", "none"],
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update Fisher curvature EMA and bounded posterior precision ``S = prior_var^{-1} + gamma * s``."""
    step_idx = int(state["step"])
    if "curvature_ema" not in state:
        state["curvature_ema"] = torch.zeros_like(pair.mu)
    if "precision" not in state:
        init_std = pair.std_floor + F.softplus(pair.rho.detach())
        state["precision"] = init_std.square().reciprocal()

    diff = pair.mu if pair.prior_mean is None else (pair.mu - pair.prior_mean)
    g_data = grad_mu - kl_scale * pair.inv_prior_var * diff

    curv_ema = cast(torch.Tensor, state["curvature_ema"])
    curv_ema.mul_(ngvi_beta2).addcmul_(
        g_data,
        g_data,
        value=(1.0 - ngvi_beta2) * curvature_batch_scale,
    )
    s_hat = curv_ema / (1.0 - (ngvi_beta2**step_idx))

    eff_kl = max(kl_scale, 1e-8)
    gamma = 1.0 / eff_kl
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


def _soap_update_param(
    param: nn.Parameter,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    precondition_frequency: int,
    max_precond_dim: int,
    weight_decay: float,
) -> None:
    """SOAP (Vyas et al. 2024): Shampoo Kronecker eigenbasis + Adam moments in eigenbasis."""
    if param.ndim != 2 or max(param.shape) > max_precond_dim:
        _adamw_update_param(
            param,
            grad,
            state,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
        )
        return

    rows, cols = int(param.shape[0]), int(param.shape[1])
    step_idx = int(state["step"])
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(param)
        state["exp_avg_sq_eig"] = torch.zeros_like(param)
        state["left_cov"] = torch.zeros((rows, rows), device=param.device, dtype=param.dtype)
        state["right_cov"] = torch.zeros((cols, cols), device=param.device, dtype=param.dtype)
        state["q_left"] = torch.eye(rows, device=param.device, dtype=param.dtype)
        state["q_right"] = torch.eye(cols, device=param.device, dtype=param.dtype)

    exp_avg = cast(torch.Tensor, state["exp_avg"])
    exp_avg_sq_eig = cast(torch.Tensor, state["exp_avg_sq_eig"])
    left_cov = cast(torch.Tensor, state["left_cov"])
    right_cov = cast(torch.Tensor, state["right_cov"])

    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    left_cov.mul_(beta2).addmm_(grad, grad.mT, beta=1.0, alpha=1.0 - beta2)
    right_cov.mul_(beta2).addmm_(grad.mT, grad, beta=1.0, alpha=1.0 - beta2)

    if step_idx == 1 or (step_idx % precondition_frequency == 0):
        left_sym = (0.5 * (left_cov + left_cov.mT)).to(dtype=torch.float64)
        right_sym = (0.5 * (right_cov + right_cov.mT)).to(dtype=torch.float64)
        _, q_left = torch.linalg.eigh(left_sym)
        _, q_right = torch.linalg.eigh(right_sym)
        state["q_left"] = q_left.flip(-1).to(dtype=param.dtype).contiguous()
        state["q_right"] = q_right.flip(-1).to(dtype=param.dtype).contiguous()

    q_left = cast(torch.Tensor, state["q_left"])
    q_right = cast(torch.Tensor, state["q_right"])

    grad_eig = q_left.mT @ grad @ q_right
    exp_avg_sq_eig.mul_(beta2).addcmul_(grad_eig, grad_eig, value=1.0 - beta2)
    m_eig = q_left.mT @ exp_avg @ q_right

    bias_corr1 = 1.0 - (beta1**step_idx)
    bias_corr2 = 1.0 - (beta2**step_idx)
    m_hat = m_eig / bias_corr1
    v_hat = exp_avg_sq_eig / bias_corr2
    step_eig = m_hat / (v_hat.sqrt() + eps)
    update = q_left @ step_eig @ q_right.mT

    if weight_decay != 0.0:
        param.mul_(1.0 - lr * weight_decay)
    param.add_(update, alpha=-lr)


class MuonBNN(torch.optim.Optimizer):
    """Muon (Jordan et al.) on 2-D hidden ``weight_mu`` matrices + AdamW on remaining BNN params."""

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
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        skip_mu_lr_scale: float = 3.0,
        rho_lr_scale: float = 2.0,
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be positive and finite, got {lr!r}")
        if muon_lr is not None and (muon_lr <= 0.0 or not math.isfinite(muon_lr)):
            raise ValueError(f"muon_lr must be positive and finite, got {muon_lr!r}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be positive, got {ns_steps}")
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be positive and finite, got {eps!r}")

        groups, _ = _build_bnn_param_groups(
            params_or_model,
            lr=float(lr),
            matrix_lr=muon_lr,
            matrix_kind="muon",
            skip_mu_lr_scale=float(skip_mu_lr_scale),
            rho_lr_scale=float(rho_lr_scale),
            weight_decay=float(weight_decay),
        )
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "muon_lr_mode": muon_lr_mode,
            "betas": tuple(float(b) for b in betas),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            group_lr = float(group["lr"])
            kind = str(group.get("group_kind", "deterministic"))
            wd = float(group.get("weight_decay", 0.0))
            momentum = float(group.get("momentum", 0.95))
            nesterov = bool(group.get("nesterov", True))
            ns_steps = int(group.get("ns_steps", 5))
            lr_mode = cast(MuonLrMode, group.get("muon_lr_mode", "moonlight"))
            beta1, beta2 = cast(tuple[float, float], group.get("betas", (0.9, 0.999)))
            eps = float(group.get("eps", 1e-8))

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if not torch.isfinite(grad).all():
                    raise FloatingPointError("non-finite gradient encountered in MuonBNN")
                state = self.state[param]
                state["step"] = int(state.get("step", 0)) + 1

                if kind == "muon":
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
        return loss


class NaturalGradientVI(torch.optim.Optimizer):
    """Khan et al. closed-form Fisher precision NGVI for analytical Gaussian BNNs."""

    def __init__(
        self,
        params_or_model: nn.Module | Iterable[nn.Parameter] | Iterable[Mapping[str, Any]],
        *,
        lr: float = 1e-3,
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
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be positive and finite, got {lr!r}")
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
            matrix_lr=None,
            matrix_kind="none",
            skip_mu_lr_scale=float(skip_mu_lr_scale),
            rho_lr_scale=1.0,
            weight_decay=float(weight_decay),
        )
        self._pairs_by_mu_id: dict[int, _VariationalPair] = pairs
        self.kl_scale = float(kl_scale)
        defaults = {
            "lr": float(lr),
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
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            group_lr = float(group["lr"])
            kind = str(group.get("group_kind", "deterministic"))
            if kind == "rho" and self._pairs_by_mu_id:
                continue

            wd = float(group.get("weight_decay", 0.0))
            beta1, beta2 = cast(tuple[float, float], group.get("betas", (0.9, 0.999)))
            ngvi_beta2 = float(group.get("ngvi_beta2", 0.99))
            curv_scale = float(group.get("curvature_batch_scale", 256.0))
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
                    raise FloatingPointError("non-finite gradient encountered in NaturalGradientVI")
                state = self.state[param]
                state["step"] = int(state.get("step", 0)) + 1

                pair = self._pairs_by_mu_id.get(id(param))
                if pair is not None:
                    precision, inv_pv = _ngvi_update_precision(
                        pair,
                        grad,
                        state,
                        kl_scale=self.kl_scale,
                        curvature_batch_scale=curv_scale,
                        ngvi_beta2=ngvi_beta2,
                        precision_ema=precision_ema,
                        min_prior_std_ratio=min_prior_std_ratio,
                        max_precision_ratio=max_precision_ratio,
                    )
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
        return loss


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
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be positive and finite, got {lr!r}")
        if muon_lr is not None and (muon_lr <= 0.0 or not math.isfinite(muon_lr)):
            raise ValueError(f"muon_lr must be positive and finite, got {muon_lr!r}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be positive, got {ns_steps}")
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
        self.kl_scale = float(kl_scale)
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
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            group_lr = float(group["lr"])
            kind = str(group.get("group_kind", "deterministic"))
            if kind == "rho" and self._pairs_by_mu_id:
                continue

            wd = float(group.get("weight_decay", 0.0))
            momentum = float(group.get("momentum", 0.95))
            nesterov = bool(group.get("nesterov", True))
            ns_steps = int(group.get("ns_steps", 5))
            lr_mode = cast(MuonLrMode, group.get("muon_lr_mode", "moonlight"))
            beta1, beta2 = cast(tuple[float, float], group.get("betas", (0.9, 0.999)))
            ngvi_beta2 = float(group.get("ngvi_beta2", 0.99))
            curv_scale = float(group.get("curvature_batch_scale", 256.0))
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

                pair = self._pairs_by_mu_id.get(id(param))
                if kind == "muon":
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
                    if pair is not None:
                        _ngvi_update_precision(
                            pair,
                            grad,
                            state,
                            kl_scale=self.kl_scale,
                            curvature_batch_scale=curv_scale,
                            ngvi_beta2=ngvi_beta2,
                            precision_ema=precision_ema,
                            min_prior_std_ratio=min_prior_std_ratio,
                            max_precision_ratio=max_precision_ratio,
                        )
                elif pair is not None:
                    precision, inv_pv = _ngvi_update_precision(
                        pair,
                        grad,
                        state,
                        kl_scale=self.kl_scale,
                        curvature_batch_scale=curv_scale,
                        ngvi_beta2=ngvi_beta2,
                        precision_ema=precision_ema,
                        min_prior_std_ratio=min_prior_std_ratio,
                        max_precision_ratio=max_precision_ratio,
                    )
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
        return loss


class SOAPBNN(torch.optim.Optimizer):
    """SOAP (Vyas et al. 2024): Adam in Shampoo Kronecker eigenbasis for 2-D ``weight_mu``."""

    def __init__(
        self,
        params_or_model: nn.Module | Iterable[nn.Parameter] | Iterable[Mapping[str, Any]],
        *,
        lr: float = 1e-3,
        soap_lr: float | None = None,
        betas: tuple[float, float] = (0.9, 0.999),
        shampoo_beta: float = 0.95,
        precondition_frequency: int = 10,
        max_precond_dim: int = 1024,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        skip_mu_lr_scale: float = 3.0,
        rho_lr_scale: float = 2.0,
        rho_mode: SoapRhoMode = "adamw",
        kl_scale: float = 1e-4,
        curvature_batch_scale: float = 256.0,
        ngvi_beta2: float = 0.99,
        precision_ema: float = 0.02,
        damping: float = 1e-2,
        include_all_2d_in_matrix: bool = False,
        min_prior_std_ratio: float = 0.05,
        max_precision_ratio: float | None = None,
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be positive and finite, got {lr!r}")
        if soap_lr is not None and (soap_lr <= 0.0 or not math.isfinite(soap_lr)):
            raise ValueError(f"soap_lr must be positive and finite, got {soap_lr!r}")
        if not 0.0 <= shampoo_beta < 1.0:
            raise ValueError(f"shampoo_beta must be in [0, 1), got {shampoo_beta!r}")
        if precondition_frequency < 1:
            raise ValueError(
                f"precondition_frequency must be positive, got {precondition_frequency}"
            )
        if max_precond_dim < 1:
            raise ValueError(f"max_precond_dim must be positive, got {max_precond_dim}")
        if rho_mode not in ("adamw", "ngvi"):
            raise ValueError(f"rho_mode must be 'adamw' or 'ngvi', got {rho_mode!r}")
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

        eff_rho_scale = 1.0 if rho_mode == "ngvi" else float(rho_lr_scale)
        groups, pairs = _build_bnn_param_groups(
            params_or_model,
            lr=float(lr),
            matrix_lr=soap_lr,
            matrix_kind="soap",
            skip_mu_lr_scale=float(skip_mu_lr_scale),
            rho_lr_scale=eff_rho_scale,
            weight_decay=float(weight_decay),
            include_all_2d_in_matrix=include_all_2d_in_matrix,
        )
        self._pairs_by_mu_id: dict[int, _VariationalPair] = pairs
        self.rho_mode: SoapRhoMode = rho_mode
        self.kl_scale = float(kl_scale)
        defaults = {
            "lr": float(lr),
            "betas": tuple(float(b) for b in betas),
            "shampoo_beta": float(shampoo_beta),
            "precondition_frequency": int(precondition_frequency),
            "max_precond_dim": int(max_precond_dim),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "curvature_batch_scale": float(curvature_batch_scale),
            "ngvi_beta2": float(ngvi_beta2),
            "precision_ema": float(precision_ema),
            "damping": float(damping),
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
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_ngvi_rho = self.rho_mode == "ngvi" and bool(self._pairs_by_mu_id)
        for group in self.param_groups:
            group_lr = float(group["lr"])
            kind = str(group.get("group_kind", "deterministic"))
            if kind == "rho" and use_ngvi_rho:
                continue

            wd = float(group.get("weight_decay", 0.0))
            beta1, beta2 = cast(tuple[float, float], group.get("betas", (0.9, 0.999)))
            shampoo_beta = float(group.get("shampoo_beta", 0.95))
            precond_freq = int(group.get("precondition_frequency", 10))
            max_dim = int(group.get("max_precond_dim", 1024))
            eps = float(group.get("eps", 1e-8))
            ngvi_beta2 = float(group.get("ngvi_beta2", 0.99))
            curv_scale = float(group.get("curvature_batch_scale", 256.0))
            precision_ema = float(group.get("precision_ema", 0.02))
            damping = float(group.get("damping", 1e-2))
            min_prior_std_ratio = float(group.get("min_prior_std_ratio", 0.05))
            raw_max_prec = group.get("max_precision_ratio", None)
            max_precision_ratio = None if raw_max_prec is None else float(raw_max_prec)

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if not torch.isfinite(grad).all():
                    raise FloatingPointError("non-finite gradient encountered in SOAPBNN")
                state = self.state[param]
                state["step"] = int(state.get("step", 0)) + 1

                pair = self._pairs_by_mu_id.get(id(param))
                if kind == "soap":
                    _soap_update_param(
                        param,
                        grad,
                        state,
                        lr=group_lr,
                        beta1=beta1,
                        beta2=shampoo_beta,
                        eps=eps,
                        precondition_frequency=precond_freq,
                        max_precond_dim=max_dim,
                        weight_decay=wd,
                    )
                    if use_ngvi_rho and pair is not None:
                        _ngvi_update_precision(
                            pair,
                            grad,
                            state,
                            kl_scale=self.kl_scale,
                            curvature_batch_scale=curv_scale,
                            ngvi_beta2=ngvi_beta2,
                            precision_ema=precision_ema,
                            min_prior_std_ratio=min_prior_std_ratio,
                            max_precision_ratio=max_precision_ratio,
                        )
                elif use_ngvi_rho and pair is not None:
                    precision, inv_pv = _ngvi_update_precision(
                        pair,
                        grad,
                        state,
                        kl_scale=self.kl_scale,
                        curvature_batch_scale=curv_scale,
                        ngvi_beta2=ngvi_beta2,
                        precision_ema=precision_ema,
                        min_prior_std_ratio=min_prior_std_ratio,
                        max_precision_ratio=max_precision_ratio,
                    )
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
                        step_mode="fisher_rms",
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
        return loss


__all__ = [
    "MuonBNN",
    "MuonLrMode",
    "MuonNGVI",
    "NaturalGradientVI",
    "NgviStepMode",
    "SOAPBNN",
    "SoapRhoMode",
    "newton_schulz_5",
]
