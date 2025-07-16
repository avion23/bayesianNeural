"""Muon optimizer: matrix orthogonalization via Newton-Schulz iteration for 2D weights"""
import torch
from torch.optim.optimizer import Optimizer
import math

def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Newton-Schulz iteration for matrix orthogonalization"""
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() / (G.norm(dtype=torch.float32) + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T 
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)

class Muon(Optimizer):
    """Muon optimizer with matrix orthogonalization for 2D parameters"""

    def __init__(
        self,
        params,
        lr=1e-3,
        momentum=0.95,
        nesterov=False,
        backend='newtonschulz5',
        orthog_steps=5,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum:
            raise ValueError(f"Invalid momentum value: {momentum}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            backend=backend,
            orthog_steps=orthog_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                
                state = self.state[p]
                
                if len(state) == 0:
                    state['step'] = 0
                    state['momentum_buffer'] = torch.zeros_like(p.data).float()

                buf = state['momentum_buffer']
                buf.mul_(group['momentum']).add_(grad)

                if group['nesterov']:
                    d_p = grad.add(buf, alpha=group['momentum'])
                else:
                    d_p = buf

                if len(p.shape) == 2:
                    d_p = zeropower_via_newtonschulz5(d_p, steps=group['orthog_steps'])

                p.data.add_(d_p, alpha=-group['lr'])
                state['step'] += 1

        return loss

class MuonWithAuxAdam(Optimizer):
    """Hybrid optimizer: Muon for 2D weights, Adam for 1D parameters"""
    
    def __init__(
        self,
        params,
        lr=1e-3,
        momentum=0.95,
        nesterov=False,
        backend='newtonschulz5',
        orthog_steps=5,
        # Adam params for auxiliary parameters
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.0,
        # Clipping and LR decay
        clip_norm=1.0,
        lrd=0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            backend=backend,
            orthog_steps=orthog_steps,
            adam_beta1=adam_beta1,
            adam_beta2=adam_beta2,
            adam_eps=adam_eps,
            weight_decay=weight_decay,
            clip_norm=clip_norm,
            lrd=lrd,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    if len(p.shape) == 2:
                        # Muon state for 2D parameters
                        state['momentum_buffer'] = torch.zeros_like(p.data).float()
                    else:
                        # Adam state for 1D parameters
                        state['exp_avg'] = torch.zeros_like(p.data).float()
                        state['exp_avg_sq'] = torch.zeros_like(p.data).float()

                state['step'] += 1

                # Apply weight decay
                if group['weight_decay'] != 0 and len(p.shape) >= 2:
                    grad.add_(p.data, alpha=group['weight_decay'])

                # Use Muon for 2D parameters, Adam for others
                if len(p.shape) == 2:
                    # Muon optimization for 2D parameters
                    buf = state['momentum_buffer']
                    buf.mul_(group['momentum']).add_(grad)

                    if group['nesterov']:
                        d_p = grad.add(buf, alpha=group['momentum'])
                    else:
                        d_p = buf

                    # Orthogonalize the update
                    d_p = zeropower_via_newtonschulz5(d_p, steps=group['orthog_steps'])
                    
                    # Apply learning rate decay
                    lr = group['lr']
                    if group['lrd'] != 0:
                        lr *= math.exp(group['lrd'] * state['step'])
                    
                    p.data.add_(d_p, alpha=-lr)
                else:
                    # Adam optimization for 1D parameters
                    exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                    beta1, beta2 = group['adam_beta1'], group['adam_beta2']

                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                    bias_correction1 = 1 - beta1 ** state['step']
                    bias_correction2 = 1 - beta2 ** state['step']

                    corrected_exp_avg = exp_avg / bias_correction1
                    corrected_exp_avg_sq = exp_avg_sq / bias_correction2

                    denom = corrected_exp_avg_sq.sqrt().add_(group['adam_eps'])
                    step_size = group['lr']
                    
                    # Apply learning rate decay
                    if group['lrd'] != 0:
                        step_size *= math.exp(group['lrd'] * state['step'])

                    p.data.addcdiv_(corrected_exp_avg, denom, value=-step_size)

        return loss