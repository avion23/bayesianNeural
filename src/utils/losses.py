"""Shared loss functions for BNN training."""

import torch

from ..constants import EPS_SIGMA, RATIO_CEIL, SIGMA_CEIL


def _finite_inputs(
    pred: torch.Tensor,
    target: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Filter to finite, positive-weight samples.  Returns 1-D tensors."""
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    if sample_weight is not None:
        sample_weight = sample_weight.reshape(-1)
    valid = torch.isfinite(pred) & torch.isfinite(target)
    if sample_weight is not None:
        valid = valid & torch.isfinite(sample_weight) & (sample_weight > 0)
    pred = pred[valid]
    target = target[valid]
    if sample_weight is not None:
        sample_weight = sample_weight[valid]
    return pred, target, sample_weight


def _weighted_mean(per_sample: torch.Tensor, sample_weight: torch.Tensor | None) -> torch.Tensor:
    """Weighted mean handling edge cases (empty, zero-weight)."""
    per_sample = per_sample.reshape(-1)
    if sample_weight is not None:
        sample_weight = sample_weight.reshape(-1)
    if per_sample.numel() == 0:
        return per_sample.new_tensor(float("inf"))
    if sample_weight is None:
        return per_sample.mean()
    weight_sum = sample_weight.sum()
    if not torch.isfinite(weight_sum) or weight_sum <= 0:
        return per_sample.new_tensor(float("inf"))
    return (per_sample * sample_weight).sum() / weight_sum


def qlike_loss_fast(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """QLIKE loss assuming prevalidated finite inputs (no masking overhead)."""
    pred = pred.clamp(min=EPS_SIGMA, max=SIGMA_CEIL)
    ratio = (target / pred).square().clamp(min=1e-20, max=RATIO_CEIL)
    return (ratio - torch.log(ratio) - 1.0).mean()


def qlike_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """QLIKE on variance scale (Patton 2011): consistent scoring rule.

    Minimum at pred_var == target_var.  Heavily penalizes under-prediction.
    """
    pred, target, sample_weight = _finite_inputs(pred, target, sample_weight)
    if pred.numel() == 0:
        return pred.new_tensor(float("inf"))
    pred = pred.clamp(min=EPS_SIGMA, max=SIGMA_CEIL)
    target = target.clamp(min=EPS_SIGMA, max=SIGMA_CEIL)
    ratio = (target / pred).square().clamp(min=1e-20, max=RATIO_CEIL)
    per_sample = ratio - torch.log(ratio) - 1.0
    return _weighted_mean(per_sample, sample_weight)


def mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Plain MSE with clamping for numerical stability."""
    pred, target, sample_weight = _finite_inputs(pred, target, sample_weight)
    if pred.numel() == 0:
        return pred.new_tensor(float("inf"))
    max_val = torch.finfo(pred.dtype).max ** 0.25
    pred = pred.clamp(min=0.0, max=max_val)
    target = target.clamp(min=0.0, max=max_val)
    per_sample = (pred - target).square()
    return _weighted_mean(per_sample, sample_weight)


def log_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """MSE in log-space."""
    pred, target, sample_weight = _finite_inputs(pred, target, sample_weight)
    if pred.numel() == 0:
        return pred.new_tensor(float("inf"))
    finfo = torch.finfo(pred.dtype)
    max_val = finfo.max ** 0.25
    pred = pred.clamp(min=finfo.tiny, max=max_val)
    target = target.clamp(min=finfo.tiny, max=max_val)
    per_sample = (torch.log(pred) - torch.log(target)).square()
    return _weighted_mean(per_sample, sample_weight)


def beta_nll_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    beta: float = 0.5,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Beta-NLL: weights QLIKE by pred_var^beta (detached).

    Seitzer et al. 2022: prevents the model from explaining away regime
    changes by inflating variance.  beta=0.5 recommended default.
    """
    pred, target, sample_weight = _finite_inputs(pred, target, sample_weight)
    if pred.numel() == 0:
        return pred.new_tensor(float("inf"))
    finfo = torch.finfo(pred.dtype)
    max_val = finfo.max ** 0.25
    max_var = max_val * max_val
    pred = pred.clamp(min=finfo.tiny, max=max_val)
    target = target.clamp(min=finfo.tiny, max=max_val)
    pred_var = pred.square().clamp(min=finfo.tiny, max=max_var)
    ratio = (target / pred).square().clamp(min=1e-20, max=RATIO_CEIL)
    qlike = ratio - torch.log(ratio) - 1.0
    per_sample = qlike * pred_var.detach().pow(beta)
    return _weighted_mean(per_sample, sample_weight)
