"""KL-divergence gradient injection for BNN layers.

Standalone optimization pass: injects analytical KL gradients without
requiring a full autograd backward through the prior.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def add_kl_grads(layers: nn.ModuleList, scale: float) -> torch.Tensor:
    """Inject analytical KL-divergence gradients into BNN layer parameters.

    Uses a per-layer Python loop. For the small layer counts (n <= 5) and
    small tensors used here, the dispatch overhead of ``torch._foreach_*``
    exceeds the kernel-fusion savings, so the plain loop is faster.

    Returns the total KL divergence (scalar tensor) for stats tracking.
    Computes KL inline using already-cached vars, avoiding a redundant pass.

    Requires ``forward()`` to have run first on the same loader (so each
    layer's ``_cached_w_std/b_std`` is populated by ``_compute_var``).

    Falls back to the layer's own ``add_kl_grads_single`` on MPS.
    """
    n = len(layers)
    if n == 0:
        return torch.tensor(0.0)

    if layers[0].weight_mu.device.type == "mps":
        for layer in layers:
            layer.add_kl_grads_single(scale)
        with torch.no_grad():
            total_kl = sum(l.kl_from_cached() for l in layers)
        return total_kl

    # Per-layer loop: faster than _foreach_* for n <= 5 layers (dispatch
    # overhead exceeds the savings when batching only a couple of small
    # tensors).
    total_kl = torch.tensor(0.0, device=layers[0].weight_mu.device)
    for layer in layers:
        # Ensure caches are populated (forward() may not have called _compute_var)
        if not hasattr(layer, '_cached_w_std'):
            layer._compute_var()
        inv_pv = layer._inv_prior_var
        w_std = layer._cached_w_std
        b_std = layer._cached_b_std
        w_sig = torch.sigmoid(layer.weight_rho)
        b_sig = torch.sigmoid(layer.bias_rho)

        # mu grads
        if layer.weight_mu.grad is None:
            layer.weight_mu.grad = (layer.weight_mu * inv_pv * scale).reshape_as(layer.weight_mu)
        else:
            layer.weight_mu.grad.add_(layer.weight_mu * inv_pv * scale)
        if layer.bias_mu.grad is None:
            layer.bias_mu.grad = (layer.bias_mu * inv_pv * scale).reshape_as(layer.bias_mu)
        else:
            layer.bias_mu.grad.add_(layer.bias_mu * inv_pv * scale)

        # rho grads
        rho_w_grad = (inv_pv * w_std - 1.0 / w_std) * w_sig * scale
        rho_b_grad = (inv_pv * b_std - 1.0 / b_std) * b_sig * scale
        if layer.weight_rho.grad is None:
            layer.weight_rho.grad = rho_w_grad.reshape_as(layer.weight_rho)
        else:
            layer.weight_rho.grad.add_(rho_w_grad)
        if layer.bias_rho.grad is None:
            layer.bias_rho.grad = rho_b_grad.reshape_as(layer.bias_rho)
        else:
            layer.bias_rho.grad.add_(rho_b_grad)

        # KL for stats
        w_var = w_std.square()
        b_var = b_std.square()
        mu_sq_w = layer.weight_mu.square()
        mu_sq_b = layer.bias_mu.square()
        kl_w = 0.5 * (layer.prior_log_var - torch.log(w_var) + (w_var + mu_sq_w) * inv_pv - 1.0)
        kl_b = 0.5 * (layer.prior_log_var - torch.log(b_var) + (b_var + mu_sq_b) * inv_pv - 1.0)
        total_kl = total_kl + kl_w.sum() + kl_b.sum()
    return total_kl
