"""Weight-Space Programming (WSP) for analytical diagonal-PFP Bayesian neural networks.

Treats raw neural network parameters as transparent, inspectable, programmable
code:
- ``audit_model_weights`` (WSP-Audit): inspects SVD rank, neuron/weight SNR,
  KL decomposition, VoV slopes, and channel attributions.
- ``compile_analytical_weights`` (WSP-2): cross-fitted analytical initializer
  combining purged out-of-fold cross-fitting, supervised PLS +
  Deterministic-SWIM + Block-OMP, and Empirical-Bayes IRLS head initialization
  (zero backprop/epochs), with initialization heuristics (robust residual
  ratio clipping and minimum outgoing connectivity/SNR floors).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np
import torch

from .config import FEATURE_NAMES, ModelConfig, RunConfig
from .model import (
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianLinear,
    BayesianReturnModel,
)
from .probability import _gh_standard_normal_rule, inverse_softplus, npn_moments

# Pre-warm CPU GH rules outside torch.inference_mode so downstream inference_mode
# calls (e.g. model.predict) never cache inference tensors into _GH*_CACHE.
for _gh_nodes in (20, 11):
    try:
        _gh_standard_normal_rule(_gh_nodes, torch.device("cpu"), torch.float32)
        _gh_standard_normal_rule(_gh_nodes, torch.device("cpu"), torch.float64)
        break
    except ValueError:
        continue

# E[log(chi^2_1)] = -gamma - log(2); adding +1.2703628454614782 de-biases log(e^2).
_LOG_CHI2_1_OFFSET = 1.2703628454614782
_CHUNK_ROWS = 16384


class _RawNormalizedWindowSource:
    """Chunked raw-window normalizer yielding <= chunk_size float32 CPU tensors."""

    def __init__(
        self,
        window_x: torch.Tensor | np.ndarray,
        static_x: torch.Tensor | np.ndarray | None,
        *,
        normalize_inputs: Callable[[np.ndarray], np.ndarray],
        normalize_static: Callable[[np.ndarray], np.ndarray] | None,
        chunk_size: int = _CHUNK_ROWS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if window_x.ndim != 3:
            raise ValueError(f"window_x must be 3D [N, W, D], got {tuple(window_x.shape)}")
        self.window_x = window_x
        self.n_rows = int(window_x.shape[0])
        self.window_size = int(window_x.shape[1])
        self.num_features = int(window_x.shape[2])
        if self.n_rows < 1:
            raise ValueError("window_x must be non-empty")
        self.static_x: torch.Tensor | np.ndarray | None
        if static_x is None:
            self.static_x = None
            self.num_static = 0
        else:
            if static_x.ndim != 2 or static_x.shape[0] != self.n_rows:
                raise ValueError(
                    f"static_x must have shape [{self.n_rows}, S], got {tuple(static_x.shape)}"
                )
            self.num_static = int(static_x.shape[1])
            self.static_x = static_x if self.num_static > 0 else None
        self.normalize_inputs = normalize_inputs
        self.normalize_static = normalize_static
        self.chunk_size = int(chunk_size)

    @staticmethod
    def _to_numpy_slice(
        arr: torch.Tensor | np.ndarray,
        idx: slice | np.ndarray,
    ) -> np.ndarray:
        if isinstance(arr, torch.Tensor):
            sel: slice | torch.Tensor = (
                idx
                if isinstance(idx, slice)
                else torch.as_tensor(idx, dtype=torch.long, device=arr.device)
            )
            return arr[sel].detach().cpu().numpy()
        return np.asarray(arr[idx])

    @staticmethod
    def _to_cpu_f32_tensor(arr: np.ndarray) -> torch.Tensor:
        out = np.asarray(arr, dtype=np.float32)
        if not out.flags.c_contiguous or not out.flags.writeable:
            out = np.array(out, dtype=np.float32, copy=True, order="C")
        return torch.from_numpy(out)

    def _normalize_slice(
        self,
        idx: slice | np.ndarray,
        expected_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raw_win = self._to_numpy_slice(self.window_x, idx)
        win_t = self._to_cpu_f32_tensor(self.normalize_inputs(raw_win))
        if tuple(win_t.shape) != (expected_rows, self.window_size, self.num_features):
            raise ValueError(
                f"normalize_inputs returned shape {tuple(win_t.shape)}, "
                f"expected {(expected_rows, self.window_size, self.num_features)}"
            )
        if not torch.isfinite(win_t).all():
            raise ValueError("window_x and static_x must be finite")

        if self.static_x is None:
            return win_t, None

        raw_stat = self._to_numpy_slice(self.static_x, idx)
        norm_stat = raw_stat if self.normalize_static is None else self.normalize_static(raw_stat)
        stat_t = self._to_cpu_f32_tensor(norm_stat)
        if tuple(stat_t.shape) != (expected_rows, self.num_static):
            raise ValueError(
                f"normalize_static returned shape {tuple(stat_t.shape)}, "
                f"expected {(expected_rows, self.num_static)}"
            )
        if not torch.isfinite(stat_t).all():
            raise ValueError("window_x and static_x must be finite")
        return win_t, stat_t

    def get_chunk(self, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Slice raw [start:end], normalize in <= chunk_size rows, and return float32 CPU tensors."""
        if start < 0 or end < start or end > self.n_rows:
            raise ValueError(f"invalid chunk bounds [{start}, {end}) for n_rows={self.n_rows}")
        count = end - start
        if count > self.chunk_size:
            raise ValueError(f"chunk size {count} exceeds limit {self.chunk_size}")
        if count == 0:
            empty_w = torch.empty((0, self.window_size, self.num_features), dtype=torch.float32)
            empty_s = (
                None
                if self.static_x is None
                else torch.empty((0, self.num_static), dtype=torch.float32)
            )
            return empty_w, empty_s
        return self._normalize_slice(slice(start, end), count)

    def get_rows(
        self,
        indices: torch.Tensor | np.ndarray | Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gather and normalize only the requested raw rows in <= chunk_size batches."""
        idx_np = (
            indices.detach().cpu().numpy().astype(np.int64, copy=False)
            if isinstance(indices, torch.Tensor)
            else np.asarray(indices, dtype=np.int64)
        )
        total = int(idx_np.shape[0])
        if total == 0:
            empty_w = torch.empty((0, self.window_size, self.num_features), dtype=torch.float32)
            empty_s = (
                None
                if self.static_x is None
                else torch.empty((0, self.num_static), dtype=torch.float32)
            )
            return empty_w, empty_s
        if total <= self.chunk_size:
            return self._normalize_slice(idx_np, total)
        win_parts: list[torch.Tensor] = []
        stat_parts: list[torch.Tensor] = []
        for start in range(0, total, self.chunk_size):
            sub_idx = idx_np[start : min(total, start + self.chunk_size)]
            w_sub, s_sub = self._normalize_slice(sub_idx, int(sub_idx.shape[0]))
            win_parts.append(w_sub)
            if s_sub is not None:
                stat_parts.append(s_sub)
        return (
            torch.cat(win_parts, dim=0),
            torch.cat(stat_parts, dim=0) if self.static_x is not None else None,
        )


class _StreamingFlatSource:
    """Lazy bounded flat input [N, W*D + S] backed by _RawNormalizedWindowSource."""

    def __init__(
        self,
        raw_source: _RawNormalizedWindowSource,
        model: BayesianReturnModel,
        flat_mean: torch.Tensor,
        flat_std: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.raw_source = raw_source
        self.model = model
        self.flat_mean = flat_mean
        self.flat_std = flat_std
        self.n_rows = raw_source.n_rows
        self.n_cols = raw_source.window_size * raw_source.num_features + model.num_static_features
        self.dtype = dtype
        self.device = device

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_rows, self.n_cols)

    def _bound_flat(
        self,
        win_t: torch.Tensor,
        stat_t: torch.Tensor | None,
    ) -> torch.Tensor:
        typed_win = win_t.to(device=self.device, dtype=self.dtype)
        bounded_win = self.model._bound_inputs(typed_win)
        if stat_t is not None and self.model.num_static_features > 0:
            bounded_stat = self.model._bound_inputs(stat_t.to(device=self.device, dtype=self.dtype))
            return torch.cat((bounded_win.flatten(1), bounded_stat), dim=-1).contiguous()
        return bounded_win.flatten(1).contiguous()

    def iter_chunks(
        self,
        chunk_size: int | None = None,
    ) -> Iterable[tuple[int, int, torch.Tensor]]:
        step = (
            self.raw_source.chunk_size
            if chunk_size is None
            else min(chunk_size, self.raw_source.chunk_size)
        )
        for start in range(0, self.n_rows, step):
            end = min(self.n_rows, start + step)
            win_c, stat_c = self.raw_source.get_chunk(start, end)
            yield start, end, self._bound_flat(win_c, stat_c)

    def get_rows(self, indices: torch.Tensor | np.ndarray | Sequence[int]) -> torch.Tensor:
        win_r, stat_r = self.raw_source.get_rows(indices)
        return self._bound_flat(win_r, stat_r)


@dataclass(frozen=True, slots=True)
class _StreamingPrecomputedInputs:
    """Compact precomputed bundle holding streaming flat source + materialized summary/VoV."""

    flat_bounded: _StreamingFlatSource
    flat_bounded_sq: None = None
    summary_x: torch.Tensor | None = None
    summary_x_sq: None = None
    vov_x: torch.Tensor | None = None
    vov_x_sq: None = None


def _source_shape(x_mat: torch.Tensor | _StreamingFlatSource) -> tuple[int, int]:
    return int(x_mat.shape[0]), int(x_mat.shape[1])


def _source_mean_std(
    x_mat: torch.Tensor | _StreamingFlatSource,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(x_mat, _StreamingFlatSource):
        return x_mat.flat_mean, x_mat.flat_std
    return _chunked_mean_std(x_mat, chunk_size=chunk_size)


def _source_rows(
    x_mat: torch.Tensor | _StreamingFlatSource,
    indices: torch.Tensor,
) -> torch.Tensor:
    if isinstance(x_mat, _StreamingFlatSource):
        return x_mat.get_rows(indices)
    return x_mat[indices]


def _source_iter_chunks(
    x_mat: torch.Tensor | _StreamingFlatSource,
    chunk_size: int,
) -> Iterable[tuple[int, int, torch.Tensor]]:
    if isinstance(x_mat, _StreamingFlatSource):
        yield from x_mat.iter_chunks(chunk_size)
        return
    n_rows = int(x_mat.shape[0])
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        yield start, end, x_mat[start:end]


def _prepare_streaming_wsp2_inputs(
    model: BayesianReturnModel,
    raw_source: _RawNormalizedWindowSource,
    *,
    reg: float = 1e-3,
) -> _StreamingPrecomputedInputs:
    """Single-pass streaming whitening + compact summary/VoV + flat column moments."""
    n = raw_source.n_rows
    chunk_size = raw_source.chunk_size
    first_layer = cast(BayesianLinear, model.bnn_layers[0])
    device = first_layer.weight_mu.device
    dtype = first_layer.weight_mu.dtype
    in_dim = first_layer.in_features

    has_skip = model.summary_skip is not None
    has_vov = model.vov_head is not None
    sum_dim = int(model.summary_mean.shape[0]) if has_skip else 0
    vov_dim = model.vov_head.in_features if model.vov_head is not None else 0

    summary_raw = torch.empty((n, sum_dim), device=device, dtype=dtype) if has_skip else None
    sum_s = torch.zeros(sum_dim, dtype=torch.float64) if (has_skip and n >= 2) else None
    sum_ss = torch.zeros((sum_dim, sum_dim), dtype=torch.float64) if (has_skip and n >= 2) else None
    vov_x = torch.empty((n, vov_dim), device=device, dtype=dtype) if has_vov else None
    fb_sum_x = torch.zeros(in_dim, dtype=torch.float64, device=device)
    fb_sum_sq = torch.zeros(in_dim, dtype=torch.float64, device=device)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        win_c, stat_c = raw_source.get_chunk(start, end)
        typed_win = win_c.to(device=device, dtype=dtype)
        typed_stat = (
            None
            if (stat_c is None or model.num_static_features == 0)
            else stat_c.to(device=device, dtype=dtype)
        )
        del win_c, stat_c

        if has_skip:
            assert summary_raw is not None
            sum_c = model._summary_features(
                model._skip_source(typed_win),
                None if typed_stat is None else model._skip_source(typed_stat),
            )
            summary_raw[start:end].copy_(sum_c)
            if sum_s is not None and sum_ss is not None:
                sum_c64 = sum_c.to(device="cpu", dtype=torch.float64)
                sum_s.add_(sum_c64.sum(dim=0))
                sum_ss.add_(sum_c64.T @ sum_c64)
            del sum_c

        bounded_win = model._bound_inputs(typed_win)
        if typed_stat is not None:
            bounded_stat: torch.Tensor | None = model._bound_inputs(typed_stat)
            assert bounded_stat is not None
            fb_c = torch.cat((bounded_win.flatten(1), bounded_stat), dim=-1)
        else:
            bounded_stat = None
            fb_c = bounded_win.flatten(1)

        if has_vov:
            assert vov_x is not None
            vov_x[start:end].copy_(model._vov_features(bounded_win, bounded_stat))

        fb_c64 = fb_c.to(dtype=torch.float64)
        fb_sum_x.add_(fb_c64.sum(dim=0))
        fb_sum_sq.add_((fb_c64 * fb_c64).sum(dim=0))
        del typed_win, typed_stat, bounded_win, bounded_stat, fb_c, fb_c64

    summary_x: torch.Tensor | None = None
    if has_skip:
        assert summary_raw is not None
        if n >= 2 and sum_s is not None and sum_ss is not None:
            mean = sum_s / float(n)
            cov = (
                sum_ss / float(n)
                - torch.outer(mean, mean)
                + reg * torch.eye(sum_dim, dtype=torch.float64)
            )
            sym = 0.5 * (cov + cov.T)
            eigvals, eigvecs = torch.linalg.eigh(sym)
            whiten = (eigvecs @ torch.diag(eigvals.clamp_min(reg).rsqrt()) @ eigvecs.T).to(
                device=device, dtype=dtype
            )
            model.summary_mean.copy_(mean.to(device=device, dtype=dtype))
            model.summary_whiten.copy_(whiten)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            summary_raw[start:end].copy_(
                (summary_raw[start:end] - model.summary_mean) @ model.summary_whiten
            )
        summary_x = summary_raw

    inv_n = 1.0 / float(max(n, 1))
    flat_mean = fb_sum_x * inv_n
    flat_var = (fb_sum_sq * inv_n - flat_mean.square()).clamp_min(0.0)
    flat_std = torch.sqrt(flat_var).clamp_min(1e-2)
    flat_source = _StreamingFlatSource(
        raw_source,
        model,
        flat_mean,
        flat_std,
        device=device,
        dtype=dtype,
    )
    return _StreamingPrecomputedInputs(
        flat_bounded=flat_source,
        flat_bounded_sq=None,
        summary_x=summary_x,
        vov_x=vov_x,
    )


def _chunked_mean_std(
    x_mat: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float64 column mean and std in cache-sized chunks without full float64 copy."""
    n_rows, n_cols = x_mat.shape
    if n_rows == 0:
        zeros = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
        return zeros, torch.full((n_cols,), 1e-2, dtype=torch.float64, device=x_mat.device)
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        x64 = x_mat.to(dtype=torch.float64)
        mean = x64.mean(dim=0)
        std = x64.std(dim=0, unbiased=False).clamp_min(1e-2)
        return mean, std
    sum_x = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
    sum_sq = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
    for start in range(0, n_rows, chunk_size):
        chunk64 = x_mat[start : start + chunk_size].to(dtype=torch.float64)
        sum_x.add_(chunk64.sum(dim=0))
        sum_sq.add_((chunk64 * chunk64).sum(dim=0))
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
    """Compute float64 X^T diag(weights) X in cache-resident chunks (cast before multiply)."""
    n_rows, n_cols = x_mat.shape
    w64 = None if weights is None else weights.to(dtype=torch.float64)
    if n_rows == 0:
        return torch.zeros((n_cols, n_cols), dtype=torch.float64, device=x_mat.device)
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        x64 = x_mat.to(dtype=torch.float64)
        if w64 is None:
            return x64.T @ x64
        return (x64 * w64[:, None]).T @ x64
    gram = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=x_mat.device)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        xc = x_mat[start:end].to(dtype=torch.float64)
        if w64 is None:
            gram.add_(xc.T @ xc)
        else:
            wc = w64[start:end]
            gram.add_((xc * wc[:, None]).T @ xc)
    return gram


def _chunked_xt_y(
    x_mat: torch.Tensor,
    vec: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> torch.Tensor:
    """Compute float64 X^T vec in cache-sized chunks without full float64 copy of x_mat."""
    n_rows = x_mat.shape[0]
    v64 = vec.to(dtype=torch.float64)
    if n_rows == 0:
        return torch.zeros(x_mat.shape[1], dtype=torch.float64, device=x_mat.device)
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        return x_mat.to(dtype=torch.float64).T @ v64
    acc = torch.zeros(x_mat.shape[1], dtype=torch.float64, device=x_mat.device)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        xc = x_mat[start:end].to(dtype=torch.float64)
        acc.add_(xc.T @ v64[start:end])
    return acc


def _chunked_matvec(
    x_mat: torch.Tensor,
    vec: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> torch.Tensor:
    """Compute float64 X @ vec in cache-resident chunks without full float64 copy of x_mat."""
    n_rows = x_mat.shape[0]
    v64 = vec.to(dtype=torch.float64)
    if n_rows == 0:
        return torch.empty(0, dtype=torch.float64, device=x_mat.device)
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        return x_mat.to(dtype=torch.float64) @ v64
    out = torch.empty(n_rows, dtype=torch.float64, device=x_mat.device)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        out[start:end] = x_mat[start:end].to(dtype=torch.float64) @ v64
    return out


def _chunked_xsq_matvec(
    x_mat: torch.Tensor,
    vec: torch.Tensor,
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> torch.Tensor:
    """Compute float64 (X * X) @ vec in cache-resident chunks without full X^2 copy."""
    n_rows = x_mat.shape[0]
    v64 = vec.to(dtype=torch.float64)
    if n_rows == 0:
        return torch.empty(0, dtype=torch.float64, device=x_mat.device)
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        x64 = x_mat.to(dtype=torch.float64)
        return (x64 * x64) @ v64
    out = torch.empty(n_rows, dtype=torch.float64, device=x_mat.device)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        xc = x_mat[start:end].to(dtype=torch.float64)
        out[start:end] = (xc * xc) @ v64
    return out


def _solve_spd_ridge(
    gram_pen: torch.Tensor,
    rhs: torch.Tensor,
    *,
    cond_limit: float = 1e12,
) -> torch.Tensor:
    """Solve symmetric ridge system via Cholesky, falling back to SVD spectral filter on failure or high condition."""
    a = 0.5 * (gram_pen + gram_pen.T).to(dtype=torch.float64)
    b = rhs.to(dtype=torch.float64)
    is_vec = b.ndim == 1
    b_2d = b.unsqueeze(-1) if is_vec else b
    if a.numel() == 0:
        return torch.zeros_like(b)
    if not torch.isfinite(a).all() or not torch.isfinite(b_2d).all():
        raise ValueError("non-finite matrix or rhs in ridge solve")

    chol, info = torch.linalg.cholesky_ex(a)
    if int(info.item()) == 0:
        eye_a = torch.eye(a.shape[0], dtype=torch.float64, device=a.device)
        inv_chol = torch.linalg.solve_triangular(chol, eye_a, upper=False)
        cond_ub = float((chol.square().sum() * inv_chol.square().sum()).item())
        if math.isfinite(cond_ub) and (
            cond_ub <= cond_limit or float(torch.linalg.cond(a).item()) <= cond_limit
        ):
            sol = torch.cholesky_solve(b_2d, chol)
            return sol.squeeze(-1) if is_vec else sol

    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    s_max = float(s.max().item()) if s.numel() > 0 else 0.0
    if s_max <= 0.0:
        sol = torch.zeros_like(b_2d)
        return sol.squeeze(-1) if is_vec else sol
    lam_floor = max(s_max / float(cond_limit), 1e-15)
    reg_sq = lam_floor * lam_floor
    filt = s / (s.square() + reg_sq)
    sol = vh.T @ (filt.unsqueeze(-1) * (u.T @ b_2d))
    return sol.squeeze(-1) if is_vec else sol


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
    window_x: torch.Tensor | np.ndarray,
    static_x: torch.Tensor | np.ndarray | None,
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
    num_static_features: int | None = None,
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
    expected_static = (
        mcfg.static_features if num_static_features is None else int(num_static_features)
    )
    if expected_static != num_static:
        raise ValueError(
            f"static_x width {num_static} does not match config static_features {expected_static}"
        )
    if expected_static != mcfg.static_features:
        if (
            mcfg.num_rv_static_features is not None
            and mcfg.num_rv_static_features > expected_static
        ):
            raise ValueError(
                f"config num_rv_static_features ({mcfg.num_rv_static_features}) exceeds "
                f"resolved static_features ({expected_static})"
            )
        mcfg = replace(mcfg, static_features=expected_static)
    return mcfg


def _build_model_from_config(mcfg: ModelConfig) -> BayesianReturnModel:
    return BayesianReturnModel(
        window_size=mcfg.window_size,
        num_features=mcfg.dynamic_features,
        num_static_features=mcfg.static_features,
        num_rv_static_features=mcfg.num_rv_static_features,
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
        vov_names = _vov_channel_names(feat_names, model.num_rv_static_features)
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


def _resolve_purge_gap(
    *,
    horizon: int | None = None,
    stride: int | None = None,
    overlap_factor: float = 1.0,
    purge: int | None = None,
) -> int:
    """Compute exact integer purge gap: max(0, ceil(H / s) - 1) via integer ceiling division."""
    if purge is not None:
        if int(purge) < 0:
            raise ValueError(f"purge must be non-negative, got {purge}")
        return int(purge)
    if horizon is not None:
        h = max(int(horizon), 1)
        s = max(int(1 if stride is None else stride), 1)
        return max(0, (h + s - 1) // s - 1)
    if not math.isfinite(overlap_factor) or overlap_factor < 0.0:
        raise ValueError(f"overlap_factor must be finite and non-negative, got {overlap_factor}")
    # Tiny tolerance prevents float representation artifacts on exact integers (e.g. 10.0).
    return max(0, int(math.ceil(max(float(overlap_factor), 1.0) - 1e-12)) - 1)


def _build_purged_fold_specs(
    n_rows: int,
    *,
    n_folds: int = 4,
    purge: int = 0,
    min_train_rows: int = 4,
    allow_small_sample_fallback: bool = False,
) -> tuple[list[tuple[int, int, int, int]], int]:
    """Construct purged chronological OOF fold specs ``(a, b, la, rb)`` or raise on infeasibility."""
    if n_rows < 1:
        raise ValueError(f"n_rows must be positive, got {n_rows}")
    if purge < 0:
        raise ValueError(f"purge must be non-negative, got {purge}")
    if n_folds < 2:
        if not allow_small_sample_fallback:
            raise ValueError(f"purged OOF cross-fitting requires n_folds >= 2, got {n_folds}")
        return [(0, n_rows, 0, n_rows)], 1

    if n_rows < n_folds:
        if not allow_small_sample_fallback:
            raise ValueError(
                f"Cannot construct {n_folds} purged OOF folds on n_rows={n_rows} < n_folds"
            )
        return [(0, n_rows, 0, n_rows)], 1

    bounds = [int(round(i * n_rows / n_folds)) for i in range(n_folds + 1)]
    specs: list[tuple[int, int, int, int]] = []
    for k in range(n_folds):
        a, b = bounds[k], bounds[k + 1]
        la = max(0, a - purge)
        rb = min(n_rows, b + purge)
        n_train_k = la + (n_rows - rb)
        if b <= a or n_train_k < min_train_rows:
            if not allow_small_sample_fallback:
                raise ValueError(
                    f"Cannot construct {n_folds} valid purged OOF folds with purge={purge} "
                    f"on n_rows={n_rows}: fold {k} [{a}, {b}) purged to [{la}, {rb}) "
                    f"leaves {n_train_k} < {min_train_rows} training rows"
                )
            return [(0, n_rows, 0, n_rows)], 1
        specs.append((a, b, la, rb))
    return specs, n_folds


def _fold_train_mask(
    n_rows: int,
    la: int,
    rb: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.ones(n_rows, dtype=torch.bool, device=device)
    mask[la:rb] = False
    return mask


def _build_sparse_pls_candidates(
    x_mat: torch.Tensor | _StreamingFlatSource,
    targets: Sequence[tuple[torch.Tensor, int, int]],
    weights: torch.Tensor,
    *,
    shifts: tuple[float, ...] = (0.0, 1.25, -1.25),
    scale: float = 1.15,
    chunk_size: int = _CHUNK_ROWS,
) -> list[tuple[torch.Tensor, float, float]]:
    """Build sparse supervised PLS candidate directions with float64 chunked BLAS."""
    results, _ = _build_batched_sparse_pls_candidates(
        x_mat,
        [(None, weights, targets)],
        shifts=shifts,
        scale=scale,
        chunk_size=chunk_size,
    )
    return results[0]


def _build_batched_sparse_pls_candidates(
    x_mat: torch.Tensor | _StreamingFlatSource,
    bundles: Sequence[
        tuple[torch.Tensor | None, torch.Tensor, Sequence[tuple[torch.Tensor, int, int]]]
    ],
    *,
    shifts: tuple[float, ...] = (0.0, 1.25, -1.25),
    scale: float = 1.15,
    chunk_size: int = _CHUNK_ROWS,
) -> tuple[list[list[tuple[torch.Tensor, float, float]]], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Build sparse supervised PLS candidates across multiple fold/full bundles in shared chunk passes."""
    n_rows, n_cols = _source_shape(x_mat)
    n_bundles = len(bundles)
    global_mean, global_std = _source_mean_std(x_mat, chunk_size=chunk_size)

    # Prepare per-bundle centered targets strictly within each bundle's active mask.
    bundle_t_res: list[list[torch.Tensor]] = []
    bundle_cands: list[list[list[tuple[torch.Tensor, float, float]]]] = []
    bundle_active: list[list[bool]] = []
    bundle_counts: list[int] = []
    need_mask_stats = [mask is not None for mask, _, _ in bundles]
    sum_x_masks = [
        torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device) if need else None
        for need in need_mask_stats
    ]
    sum_sq_masks = [
        torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device) if need else None
        for need in need_mask_stats
    ]

    max_comp = 0
    for mask_m, _, targets_m in bundles:
        t_list: list[torch.Tensor] = []
        act_list: list[bool] = []
        for tgt, n_comp, _ in targets_m:
            max_comp = max(max_comp, int(n_comp))
            if mask_m is None:
                t_c = (tgt - tgt.mean()).clone()
            else:
                t_c = torch.zeros_like(tgt)
                if bool(mask_m.any().item()):
                    t_c[mask_m] = tgt[mask_m] - tgt[mask_m].mean()
            t_list.append(t_c)
            act_list.append(int(n_comp) > 0)
        bundle_t_res.append(t_list)
        bundle_cands.append([[] for _ in targets_m])
        bundle_active.append(act_list)
        bundle_counts.append(n_rows if mask_m is None else int(mask_m.sum().item()))

    bundle_moments: list[tuple[torch.Tensor, torch.Tensor] | None] = [
        None if mask is not None else (global_mean, global_std) for mask, _, _ in bundles
    ]

    for comp in range(max_comp):
        active_items: list[tuple[int, int, int, int]] = []
        for b_idx, (_, _, targets_m) in enumerate(bundles):
            for t_idx, (_, n_comp, k_sparse) in enumerate(targets_m):
                if bundle_active[b_idx][t_idx] and comp < n_comp:
                    active_items.append((b_idx, t_idx, n_comp, k_sparse))
        if not active_items and not (comp == 0 and any(m is None for m in bundle_moments)):
            break

        if active_items:
            wt_cols = [
                bundles[b_idx][1] * bundle_t_res[b_idx][t_idx]
                for b_idx, t_idx, _, _ in active_items
            ]
            wt_mat = torch.stack(wt_cols, dim=1)
            xt_wt_mat = torch.zeros(
                (n_cols, len(active_items)), dtype=torch.float64, device=x_mat.device
            )
        else:
            wt_mat = None
            xt_wt_mat = None

        collect_mask_moments = comp == 0 and any(need_mask_stats)
        for start, end, fb_c in _source_iter_chunks(x_mat, chunk_size):
            xc = fb_c.to(dtype=torch.float64)
            if xt_wt_mat is not None and wt_mat is not None:
                xt_wt_mat.addmm_(xc.T, wt_mat[start:end])
            if collect_mask_moments:
                for b_idx, (mask_m, _, _) in enumerate(bundles):
                    if mask_m is not None:
                        act = mask_m[start:end]
                        if bool(act.any().item()):
                            xc_act = xc[act]
                            sx = sum_x_masks[b_idx]
                            ssq = sum_sq_masks[b_idx]
                            assert sx is not None and ssq is not None
                            sx.add_(xc_act.sum(dim=0))
                            ssq.add_((xc_act * xc_act).sum(dim=0))

        if collect_mask_moments:
            for b_idx in range(n_bundles):
                if bundle_moments[b_idx] is None:
                    sx = sum_x_masks[b_idx]
                    ssq = sum_sq_masks[b_idx]
                    assert sx is not None and ssq is not None
                    inv_cnt = 1.0 / float(max(bundle_counts[b_idx], 1))
                    m_b = sx * inv_cnt
                    v_b = (ssq * inv_cnt - m_b.square()).clamp_min(0.0)
                    bundle_moments[b_idx] = (m_b, torch.sqrt(v_b).clamp_min(1e-2))

        if not active_items:
            break
        assert xt_wt_mat is not None and wt_mat is not None
        wt_sums = wt_mat.sum(dim=0)

        need_pred: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        for col_i, (b_idx, t_idx, n_comp, k_sparse) in enumerate(active_items):
            mom = bundle_moments[b_idx]
            assert mom is not None
            x_mean_b, x_std_b = mom
            corr = (xt_wt_mat[:, col_i] - x_mean_b * float(wt_sums[col_i].item())) / x_std_b
            k_eff = min(max(k_sparse, 1), n_cols)
            top_idx = torch.topk(corr.abs(), k_eff).indices
            c_top = corr[top_idx]
            c_norm = float(c_top.norm().item())
            if c_norm <= 1e-12:
                bundle_active[b_idx][t_idx] = False
                continue
            w_unit_sub = c_top / c_norm
            w_raw = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
            w_raw[top_idx] = w_unit_sub / x_std_b[top_idx]
            if float(w_raw.norm().item()) > 1e-12:
                for shift in shifts:
                    bundle_cands[b_idx][t_idx].append((w_raw, float(shift), float(scale)))
            if comp + 1 < n_comp:
                need_pred.append((b_idx, t_idx, top_idx, w_unit_sub))

        if need_pred:
            preds = [
                torch.empty(n_rows, dtype=torch.float64, device=x_mat.device) for _ in need_pred
            ]
            for start, end, fb_c in _source_iter_chunks(x_mat, chunk_size):
                xc = fb_c.to(dtype=torch.float64)
                for p_idx, (b_idx, _, top_idx, w_unit_sub) in enumerate(need_pred):
                    mom = bundle_moments[b_idx]
                    assert mom is not None
                    x_mean_b, x_std_b = mom
                    preds[p_idx][start:end] = (
                        (xc[:, top_idx] - x_mean_b[top_idx]) / x_std_b[top_idx]
                    ) @ w_unit_sub
            for p_idx, (b_idx, t_idx, _, _) in enumerate(need_pred):
                mask_m, weights_m, _ = bundles[b_idx]
                pred = preds[p_idx]
                if mask_m is not None:
                    pred = torch.where(mask_m, pred, torch.zeros_like(pred))
                pred_norm = float((pred * pred * weights_m).sum().item())
                if pred_norm > 1e-12:
                    t_res = bundle_t_res[b_idx][t_idx]
                    proj_coef = float((t_res * pred * weights_m).sum().item()) / pred_norm
                    t_res_next = t_res - proj_coef * pred
                    if mask_m is not None:
                        t_res_next = torch.where(mask_m, t_res_next, torch.zeros_like(t_res_next))
                    bundle_t_res[b_idx][t_idx] = t_res_next

    resolved_moments = [(global_mean, global_std) if mom is None else mom for mom in bundle_moments]
    flattened = [[cand for tc in per_t for cand in tc] for per_t in bundle_cands]
    return flattened, resolved_moments


def _append_deterministic_swim_candidates(
    x_mat: torch.Tensor | _StreamingFlatSource,
    w_eff: torch.Tensor,
    b_eff: torch.Tensor,
    targets: Sequence[torch.Tensor],
    *,
    max_row_norm: float,
    k_sparse: int,
    pool_size: int = 256,
    n_anchors: int = 16,
    valid_mask: torch.Tensor | None = None,
    x_moments: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Append deterministic-SWIM steepness-pair neurons (zero RNG / zero MC)."""
    n_rows, n_cols = _source_shape(x_mat)
    if n_rows < 4 or n_cols < 1:
        return w_eff, b_eff, None, None

    x_mean, x_std = _source_mean_std(x_mat) if x_moments is None else x_moments
    if valid_mask is None:
        step = max(1, n_rows // pool_size)
        idx_pool = torch.arange(0, n_rows, step, dtype=torch.long, device=x_mat.device)[:pool_size]
    else:
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        if valid_idx.numel() < 4:
            return w_eff, b_eff, None, None
        step = max(1, int(valid_idx.numel()) // pool_size)
        idx_pool = valid_idx[::step][:pool_size]

    x_pool = _source_rows(x_mat, idx_pool).to(dtype=torch.float64)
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


def _purged_fold_train_stats(
    design: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    *,
    n_folds: int,
    purge: int,
    allow_small_sample_fallback: bool = False,
) -> tuple[
    list[tuple[int, int]],
    list[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
    torch.Tensor,
]:
    """Compute purged fold training ``(X^T W X, X^T W y)`` without touching held-out labels."""
    n_rows, n_cols = design.shape
    fold_specs, eff_folds = _build_purged_fold_specs(
        n_rows,
        n_folds=n_folds,
        purge=purge,
        min_train_rows=4,
        allow_small_sample_fallback=allow_small_sample_fallback,
    )
    wy = weights.to(dtype=torch.float64) * target.to(dtype=torch.float64)
    if eff_folds == 1:
        g_tot = _chunked_xt_w_x(design, weights)
        r_tot = _chunked_xt_y(design, wy)
        sym_g = 0.5 * (g_tot + g_tot.T)
        return [(0, n_rows)], [(sym_g, r_tot)], sym_g, r_tot

    bounds = [spec[0] for spec in fold_specs] + [fold_specs[-1][1]]
    g_folds = [
        _chunked_xt_w_x(design[bounds[k] : bounds[k + 1]], weights[bounds[k] : bounds[k + 1]])
        for k in range(eff_folds)
    ]
    r_folds = [
        _chunked_xt_y(design[bounds[k] : bounds[k + 1]], wy[bounds[k] : bounds[k + 1]])
        for k in range(eff_folds)
    ]
    g_tot = torch.stack(g_folds, dim=0).sum(dim=0)
    r_tot = torch.stack(r_folds, dim=0).sum(dim=0)

    # Accumulate strictly from disjoint training blocks/slices outside [la, rb) so
    # held-out target[a:b] never enters g_tr or r_tr even via floating-point subtraction.
    fold_bounds: list[tuple[int, int]] = []
    fold_stats: list[tuple[torch.Tensor, torch.Tensor]] = []
    for k, (a, b, la, rb) in enumerate(fold_specs):
        fold_bounds.append((a, b))
        g_tr = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=design.device)
        r_tr = torch.zeros(n_cols, dtype=torch.float64, device=design.device)
        for j in range(eff_folds):
            if j == k:
                continue
            ja, jb = bounds[j], bounds[j + 1]
            if jb <= la or ja >= rb:
                g_tr.add_(g_folds[j])
                r_tr.add_(r_folds[j])
                continue
            if ja < la:
                g_tr.add_(_chunked_xt_w_x(design[ja:la], weights[ja:la]))
                r_tr.add_(_chunked_xt_y(design[ja:la], wy[ja:la]))
            if jb > rb:
                g_tr.add_(_chunked_xt_w_x(design[rb:jb], weights[rb:jb]))
                r_tr.add_(_chunked_xt_y(design[rb:jb], wy[rb:jb]))
        fold_stats.append((0.5 * (g_tr + g_tr.T), r_tr))
    return fold_bounds, fold_stats, 0.5 * (g_tot + g_tot.T), r_tot


def _omp_select_from_gram(
    gram: torch.Tensor,
    g_r: torch.Tensor,
    g_z: torch.Tensor,
    w_eff: torch.Tensor,
    b_eff: torch.Tensor,
    *,
    out_dim: int,
    n_forced: int,
    x_mean: torch.Tensor,
    taper_min: float = 1.0,
    taper_decay: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ``out_dim`` neurons via Gram Block-OMP with condition-checked ridge fallback."""
    n_cands = int(w_eff.shape[0])
    diag_g = torch.diag(gram).clamp_min(1e-12)
    selected: list[int] = list(range(n_forced))
    used = set(selected)
    n_rem = out_dim - len(selected)
    n_mean = int(round(0.55 * n_rem))
    n_var = int(round(0.25 * n_rem))
    n_joint = n_rem - n_mean - n_var

    for mode in ("mean",) * n_mean + ("var",) * n_var + ("joint",) * n_joint:
        if selected:
            idx_s = torch.tensor(selected, dtype=torch.long, device=gram.device)
            diag_s = diag_g[idx_s]
            g_sub = gram[idx_s][:, idx_s]
            reg = 1e-3 * diag_s
            chol: torch.Tensor | None = None
            diag_ratio = float(diag_s.max().item()) / float(diag_s.min().clamp_min(1e-30).item())
            for jitter in (1.0, 10.0, 100.0, 1000.0):
                g_ss = g_sub + torch.diag(reg * jitter + 1e-9)
                chol_try, info = torch.linalg.cholesky_ex(g_ss)
                if int(info.item()) == 0:
                    if diag_ratio <= 1e7 and len(selected) <= 1024:
                        chol = chol_try
                        break
                    eye_s = torch.eye(g_ss.shape[0], dtype=torch.float64, device=gram.device)
                    inv_l = torch.linalg.solve_triangular(chol_try, eye_s, upper=False)
                    cond_ub = float((chol_try.square().sum() * inv_l.square().sum()).item())
                    if math.isfinite(cond_ub) and (
                        cond_ub <= 1e12 or float(torch.linalg.cond(g_ss).item()) <= 1e12
                    ):
                        chol = chol_try
                        break
            g_js = gram[:, idx_s]
            rhs_all = torch.cat(
                (g_js.T, g_r[idx_s].unsqueeze(1), g_z[idx_s].unsqueeze(1)),
                dim=1,
            )
            if chol is not None:
                sol_all = torch.cholesky_solve(rhs_all, chol)
            else:
                sol_all = _solve_spd_ridge(g_sub + torch.diag(reg * 1000.0 + 1e-9), rhs_all)
            inv_g = sol_all[:, :-2]
            a_r = sol_all[:, -2]
            a_z = sol_all[:, -1]
            rem_norm = (diag_g - (g_js * inv_g.T).sum(dim=1)).clamp_min(1e-8)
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
        n_sel = w_sel.shape[0]
        ranks = torch.arange(n_sel, dtype=torch.float64, device=w_sel.device)
        taper = float(taper_min) + (1.0 - float(taper_min)) * torch.exp(
            -float(taper_decay) * ranks / float(n_sel)
        )
        shift = (w_sel @ x_mean) + b_sel
        w_sel = w_sel * taper.unsqueeze(1)
        b_sel = shift - (w_sel @ x_mean)
    return w_sel, b_sel


def _gram_omp_select_dual(
    x_mat: torch.Tensor | _StreamingFlatSource,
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
    chunk_size: int = _CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-GEMM / chunked float64 projection + NPN weighted Block-OMP dual-target selector."""
    x_mean, x_std = _source_mean_std(x_mat, chunk_size=chunk_size)
    res = _batched_gram_omp_select_dual(
        x_mat,
        shared_cands=(),
        bundle_specs=[
            (
                None,
                weights,
                r_target,
                z_target,
                raw_cands,
                forced_cands,
                (x_mean, x_std),
            )
        ],
        out_dim=out_dim,
        alpha=alpha,
        max_row_norm=max_row_norm,
        use_swim=use_swim,
        k_sparse=k_sparse,
        taper_min=taper_min,
        taper_decay=taper_decay,
        chunk_size=chunk_size,
    )
    return res[0]


def _batched_gram_omp_select_dual(
    x_mat: torch.Tensor | _StreamingFlatSource,
    *,
    shared_cands: Sequence[tuple[torch.Tensor, float, float]],
    bundle_specs: Sequence[
        tuple[
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Sequence[tuple[torch.Tensor, float, float]],
            Sequence[tuple[torch.Tensor, float, float]] | None,
            tuple[torch.Tensor, torch.Tensor],
        ]
    ],
    out_dim: int,
    alpha: float,
    max_row_norm: float,
    use_swim: bool,
    k_sparse: int,
    taper_min: float = 1.0,
    taper_decay: float = 0.0,
    chunk_size: int = _CHUNK_ROWS,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Batched float64 projection + NPN Block-OMP across fold and full bundles in shared chunk passes."""
    n_rows, n_cols = _source_shape(x_mat)
    n_bundles = len(bundle_specs)
    shared_list = list(shared_cands)

    # Prepare base candidate matrices per bundle: forced + shared + bundle_specific.
    bundle_raw: list[list[tuple[torch.Tensor, float, float]]] = []
    bundle_n_forced: list[int] = []
    bundle_w_mats: list[torch.Tensor] = []
    bundle_scales: list[torch.Tensor] = []
    bundle_shifts: list[torch.Tensor] = []
    bundle_w_norms: list[torch.Tensor] = []

    proj_blocks: list[torch.Tensor] = []
    shared_w_mat = (
        torch.stack([w for w, _, _ in shared_list]).to(dtype=torch.float64, device=x_mat.device)
        if shared_list
        else torch.empty((0, n_cols), dtype=torch.float64, device=x_mat.device)
    )
    n_shared = int(shared_w_mat.shape[0])
    if n_shared > 0:
        proj_blocks.append(shared_w_mat)

    bundle_slices: list[tuple[int, int, int, int]] = []
    col_cursor = n_shared
    for _, _, _, _, raw_cands_b, forced_cands_b, _ in bundle_specs:
        forced_list = list(forced_cands_b) if forced_cands_b else []
        n_forced = min(len(forced_list), out_dim)
        specific_list = forced_list + list(raw_cands_b)
        if not specific_list and not shared_list:
            eye_w = torch.eye(
                min(out_dim, n_cols), n_cols, dtype=torch.float64, device=x_mat.device
            )
            specific_list = [(eye_w[i], 0.0, 1.15) for i in range(eye_w.shape[0])]
        raw_list = specific_list + shared_list
        w_spec = (
            torch.stack([w for w, _, _ in specific_list]).to(
                dtype=torch.float64, device=x_mat.device
            )
            if specific_list
            else torch.empty((0, n_cols), dtype=torch.float64, device=x_mat.device)
        )
        n_spec = int(w_spec.shape[0])
        if n_spec > 0:
            proj_blocks.append(w_spec)
        w_mat_b = torch.cat((w_spec, shared_w_mat), dim=0) if n_shared > 0 else w_spec
        bundle_raw.append(raw_list)
        bundle_n_forced.append(n_forced)
        bundle_w_mats.append(w_mat_b)
        bundle_scales.append(
            torch.tensor([sc for _, _, sc in raw_list], dtype=torch.float64, device=x_mat.device)
        )
        bundle_shifts.append(
            torch.tensor([sh for _, sh, _ in raw_list], dtype=torch.float64, device=x_mat.device)
        )
        bundle_w_norms.append(w_mat_b.norm(dim=1).clamp_min(1e-12))
        bundle_slices.append((col_cursor, col_cursor + n_spec, 0, n_shared))
        col_cursor += n_spec

    w_proj_base = (
        torch.cat(proj_blocks, dim=0)
        if proj_blocks
        else torch.empty((0, n_cols), dtype=torch.float64, device=x_mat.device)
    )
    n_proj_base = int(w_proj_base.shape[0])

    # Pass 1: float64 projection moments (global X-only for shared_cands; mask_b for bundle-specific).
    sum_p_sh = torch.zeros(n_shared, dtype=torch.float64, device=x_mat.device)
    sum_sq_p_sh = torch.zeros(n_shared, dtype=torch.float64, device=x_mat.device)
    sum_p_spec = [
        torch.zeros(
            bundle_slices[b][1] - bundle_slices[b][0], dtype=torch.float64, device=x_mat.device
        )
        for b in range(n_bundles)
    ]
    sum_sq_p_spec = [
        torch.zeros(
            bundle_slices[b][1] - bundle_slices[b][0], dtype=torch.float64, device=x_mat.device
        )
        for b in range(n_bundles)
    ]
    counts_b = [
        n_rows if mask_b is None else int(mask_b.sum().item()) for mask_b, *_ in bundle_specs
    ]
    can_cache_proj = isinstance(x_mat, torch.Tensor) and n_rows <= chunk_size
    cached_p_base: torch.Tensor | None = None

    if n_proj_base > 0:
        w_proj_base_t = w_proj_base.T
        for start, end, x_chunk in _source_iter_chunks(x_mat, chunk_size):
            xc = x_chunk.to(dtype=torch.float64)
            p_chunk = xc @ w_proj_base_t
            if can_cache_proj:
                cached_p_base = p_chunk
            if n_shared > 0:
                p_sh = p_chunk[:, :n_shared]
                sum_p_sh.add_(p_sh.sum(dim=0))
                sum_sq_p_sh.add_((p_sh * p_sh).sum(dim=0))
            for b in range(n_bundles):
                s_start, s_end, _, _ = bundle_slices[b]
                if s_end <= s_start:
                    continue
                p_sp = p_chunk[:, s_start:s_end]
                mask_b = bundle_specs[b][0]
                if mask_b is not None:
                    act = mask_b[start:end]
                    if not bool(act.any().item()):
                        continue
                    p_sp = p_sp[act]
                sum_p_spec[b].add_(p_sp.sum(dim=0))
                sum_sq_p_spec[b].add_((p_sp * p_sp).sum(dim=0))

    # Build shared gains/shifts (X-only) and per-bundle w_eff, b_eff + SWIM + padding.
    if n_shared > 0:
        inv_n_all = 1.0 / float(max(n_rows, 1))
        p_mean_sh = sum_p_sh * inv_n_all
        p_std_sh = torch.sqrt(
            (sum_sq_p_sh * inv_n_all - p_mean_sh.square()).clamp_min(0.0)
        ).clamp_min(1e-2)
        scales_sh = torch.tensor(
            [sc for _, _, sc in shared_list], dtype=torch.float64, device=x_mat.device
        )
        shifts_sh = torch.tensor(
            [sh for _, sh, _ in shared_list], dtype=torch.float64, device=x_mat.device
        )
        w_norms_sh = shared_w_mat.norm(dim=1).clamp_min(1e-12)
        gains_sh = torch.minimum(scales_sh / p_std_sh, max_row_norm / w_norms_sh)
        b_eff_sh = -(gains_sh * p_mean_sh) + shifts_sh
    else:
        p_mean_sh = torch.empty(0, dtype=torch.float64, device=x_mat.device)
        p_std_sh = torch.empty(0, dtype=torch.float64, device=x_mat.device)
        gains_sh = torch.empty(0, dtype=torch.float64, device=x_mat.device)
        b_eff_sh = torch.empty(0, dtype=torch.float64, device=x_mat.device)

    bundle_w_eff: list[torch.Tensor] = []
    bundle_b_eff: list[torch.Tensor] = []
    bundle_gains_spec: list[torch.Tensor] = []
    bundle_b_spec: list[torch.Tensor] = []
    bundle_n_spec: list[int] = []
    bundle_extra_w: list[torch.Tensor | None] = []
    bundle_extra_b: list[torch.Tensor | None] = []
    extra_blocks: list[torch.Tensor] = []
    extra_slices: list[tuple[int, int]] = []
    extra_cursor = 0

    for b in range(n_bundles):
        mask_b, _, r_tgt_b, z_tgt_b, _, _, x_mom_b = bundle_specs[b]
        n_sp = bundle_slices[b][1] - bundle_slices[b][0]
        if n_sp > 0:
            inv_cnt = 1.0 / float(max(counts_b[b], 1))
            p_mean_sp = sum_p_spec[b] * inv_cnt
            p_std_sp = torch.sqrt(
                (sum_sq_p_spec[b] * inv_cnt - p_mean_sp.square()).clamp_min(0.0)
            ).clamp_min(1e-2)
            gains_sp = torch.minimum(
                bundle_scales[b][:n_sp] / p_std_sp, max_row_norm / bundle_w_norms[b][:n_sp]
            )
            b_eff_sp = -(gains_sp * p_mean_sp) + bundle_shifts[b][:n_sp]
        else:
            gains_sp = torch.empty(0, dtype=torch.float64, device=x_mat.device)
            b_eff_sp = torch.empty(0, dtype=torch.float64, device=x_mat.device)

        gains_b = torch.cat((gains_sp, gains_sh), dim=0) if n_shared > 0 else gains_sp
        b_eff_base = torch.cat((b_eff_sp, b_eff_sh), dim=0) if n_shared > 0 else b_eff_sp
        w_eff = bundle_w_mats[b] * gains_b.unsqueeze(1)
        b_eff = b_eff_base

        w_extra: torch.Tensor | None = None
        b_extra: torch.Tensor | None = None
        if use_swim:
            w_eff, b_eff, w_extra, b_extra = _append_deterministic_swim_candidates(
                x_mat,
                w_eff,
                b_eff,
                (r_tgt_b, z_tgt_b),
                max_row_norm=max_row_norm,
                k_sparse=k_sparse,
                valid_mask=mask_b,
                x_moments=x_mom_b,
            )
        if w_eff.shape[0] < out_dim:
            w_pad_rows: list[torch.Tensor] = []
            b_pad_vals: list[float] = []
            for idx in range(out_dim - w_eff.shape[0]):
                col = idx % n_cols
                ew = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
                ew[col] = min(max_row_norm, 0.25)
                w_pad_rows.append(ew)
                b_pad_vals.append(0.8 * ((idx % 3) - 1))
            w_pad = torch.stack(w_pad_rows)
            b_pad = torch.tensor(b_pad_vals, dtype=torch.float64, device=x_mat.device)
            w_eff = torch.cat((w_eff, w_pad), dim=0)
            b_eff = torch.cat((b_eff, b_pad), dim=0)
            w_extra = w_pad if w_extra is None else torch.cat((w_extra, w_pad), dim=0)
            b_extra = b_pad if b_extra is None else torch.cat((b_extra, b_pad), dim=0)

        bundle_w_eff.append(w_eff)
        bundle_b_eff.append(b_eff)
        bundle_gains_spec.append(gains_sp)
        bundle_b_spec.append(b_eff_sp)
        bundle_n_spec.append(n_sp)
        bundle_extra_w.append(w_extra)
        bundle_extra_b.append(b_extra)
        if w_extra is not None:
            n_ex = int(w_extra.shape[0])
            extra_blocks.append(w_extra)
            extra_slices.append((extra_cursor, extra_cursor + n_ex))
            extra_cursor += n_ex
        else:
            extra_slices.append((extra_cursor, extra_cursor))

    w_proj_extra = (
        torch.cat(extra_blocks, dim=0)
        if extra_blocks
        else torch.empty((0, n_cols), dtype=torch.float64, device=x_mat.device)
    )

    # Precompute centered/normalized target vectors per bundle strictly on each mask.
    w_sums: list[float] = []
    inv_w_sums: list[float] = []
    wr_list: list[torch.Tensor] = []
    wz_list: list[torch.Tensor] = []
    phi_w_sums: list[torch.Tensor] = []
    gram_raws: list[torch.Tensor] = []
    g_rs: list[torch.Tensor] = []
    g_zs: list[torch.Tensor] = []

    for b in range(n_bundles):
        mask_b, weights_b, r_tgt_b, z_tgt_b, *_ = bundle_specs[b]
        wb = weights_b.to(dtype=torch.float64)
        if mask_b is not None:
            wb = torch.where(mask_b, wb, torch.zeros_like(wb))
        w_sum = float(wb.sum().item())
        inv_w_sum = 1.0 / max(w_sum, 1e-12)
        r_c = r_tgt_b - float((wb * r_tgt_b).sum().item()) * inv_w_sum
        z_c = z_tgt_b - float((wb * z_tgt_b).sum().item()) * inv_w_sum
        if mask_b is not None:
            r_c = torch.where(mask_b, r_c, torch.zeros_like(r_c))
            z_c = torch.where(mask_b, z_c, torch.zeros_like(z_c))
        r_scale = math.sqrt(max(float((wb * r_c.square()).sum().item()) * inv_w_sum, 1e-12))
        z_scale = math.sqrt(max(float((wb * z_c.square()).sum().item()) * inv_w_sum, 1e-12))
        wr = wb * (r_c / r_scale)
        wz = wb * (z_c / z_scale)
        n_cands_b = int(bundle_w_eff[b].shape[0])
        w_sums.append(w_sum)
        inv_w_sums.append(inv_w_sum)
        wr_list.append(wr)
        wz_list.append(wz)
        phi_w_sums.append(torch.zeros(n_cands_b, dtype=torch.float64, device=x_mat.device))
        gram_raws.append(
            torch.zeros((n_cands_b, n_cands_b), dtype=torch.float64, device=x_mat.device)
        )
        g_rs.append(torch.zeros(n_cands_b, dtype=torch.float64, device=x_mat.device))
        g_zs.append(torch.zeros(n_cands_b, dtype=torch.float64, device=x_mat.device))

    # Pass 2: pure float64 NPN activation + Gram & correlation accumulation (shared phi computed once/chunk).
    if can_cache_proj and cached_p_base is not None:
        assert isinstance(x_mat, torch.Tensor)
        p_extra_full = (
            x_mat.to(dtype=torch.float64) @ w_proj_extra.T if w_proj_extra.shape[0] > 0 else None
        )
        phi_shared_full = (
            npn_moments(cached_p_base[:, :n_shared] * gains_sh + b_eff_sh, None, alpha=alpha)[0]
            if n_shared > 0
            else None
        )
        for b in range(n_bundles):
            s_start, s_end, _, _ = bundle_slices[b]
            e_start, e_end = extra_slices[b]
            n_sp = bundle_n_spec[b]
            n_ex = e_end - e_start
            mask_b, weights_b, *_ = bundle_specs[b]
            z_local_parts: list[torch.Tensor] = []
            if n_sp > 0:
                p_sp = cached_p_base[:, s_start:s_end]
                if mask_b is not None:
                    p_sp = p_sp[mask_b]
                z_local_parts.append(p_sp * bundle_gains_spec[b] + bundle_b_spec[b])
            if n_ex > 0 and p_extra_full is not None:
                p_ex = p_extra_full[:, e_start:e_end]
                if mask_b is not None:
                    p_ex = p_ex[mask_b]
                b_ex = bundle_extra_b[b]
                assert b_ex is not None
                z_local_parts.append(p_ex + b_ex)

            if z_local_parts:
                z_loc = (
                    z_local_parts[0] if len(z_local_parts) == 1 else torch.cat(z_local_parts, dim=1)
                )
                phi_loc, _ = npn_moments(z_loc, None, alpha=alpha)
                if phi_shared_full is not None:
                    phi_sh_b = phi_shared_full[mask_b] if mask_b is not None else phi_shared_full
                    if n_ex > 0 and n_sp > 0:
                        phi_c = torch.cat((phi_loc[:, :n_sp], phi_sh_b, phi_loc[:, n_sp:]), dim=1)
                    elif n_ex > 0:
                        phi_c = torch.cat((phi_sh_b, phi_loc), dim=1)
                    else:
                        phi_c = torch.cat((phi_loc, phi_sh_b), dim=1)
                else:
                    phi_c = phi_loc
            else:
                assert phi_shared_full is not None
                phi_c = phi_shared_full[mask_b] if mask_b is not None else phi_shared_full

            if mask_b is not None:
                wc = weights_b[mask_b].to(dtype=torch.float64)
                wr_c = wr_list[b][mask_b]
                wz_c = wz_list[b][mask_b]
            else:
                wc = weights_b.to(dtype=torch.float64)
                wr_c = wr_list[b]
                wz_c = wz_list[b]
            phi_w = phi_c * wc.unsqueeze(1)
            phi_w_sums[b].add_(phi_w.sum(dim=0))
            gram_raws[b].addmm_(phi_w.T, phi_c)
            g_rs[b].addmv_(phi_c.T, wr_c)
            g_zs[b].addmv_(phi_c.T, wz_c)
    else:
        w_all_proj = (
            torch.cat((w_proj_base, w_proj_extra), dim=0)
            if w_proj_extra.shape[0] > 0
            else w_proj_base
        )
        w_all_proj_t = w_all_proj.T
        for start, end, x_chunk in _source_iter_chunks(x_mat, chunk_size):
            xc = x_chunk.to(dtype=torch.float64)
            p_all = xc @ w_all_proj_t
            p_base_c = p_all[:, :n_proj_base]
            p_extra_c = p_all[:, n_proj_base:]
            phi_shared_c = (
                npn_moments(p_base_c[:, :n_shared] * gains_sh + b_eff_sh, None, alpha=alpha)[0]
                if n_shared > 0
                else None
            )
            for b in range(n_bundles):
                mask_b, weights_b, *_ = bundle_specs[b]
                if mask_b is not None:
                    act = mask_b[start:end]
                    if not bool(act.any().item()):
                        continue
                    pb_act = p_base_c[act]
                    pe_act = p_extra_c[act]
                    phi_sh_act = None if phi_shared_c is None else phi_shared_c[act]
                    wc = weights_b[start:end][act].to(dtype=torch.float64)
                    wr_c = wr_list[b][start:end][act]
                    wz_c = wz_list[b][start:end][act]
                else:
                    pb_act = p_base_c
                    pe_act = p_extra_c
                    phi_sh_act = phi_shared_c
                    wc = weights_b[start:end].to(dtype=torch.float64)
                    wr_c = wr_list[b][start:end]
                    wz_c = wz_list[b][start:end]

                s_start, s_end, _, _ = bundle_slices[b]
                e_start, e_end = extra_slices[b]
                n_sp = bundle_n_spec[b]
                n_ex = e_end - e_start
                z_local_parts = []
                if n_sp > 0:
                    z_local_parts.append(
                        pb_act[:, s_start:s_end] * bundle_gains_spec[b] + bundle_b_spec[b]
                    )
                if n_ex > 0:
                    b_ex = bundle_extra_b[b]
                    assert b_ex is not None
                    z_local_parts.append(pe_act[:, e_start:e_end] + b_ex)
                if z_local_parts:
                    z_loc = (
                        z_local_parts[0]
                        if len(z_local_parts) == 1
                        else torch.cat(z_local_parts, dim=1)
                    )
                    phi_loc, _ = npn_moments(z_loc, None, alpha=alpha)
                    if phi_sh_act is not None:
                        if n_ex > 0 and n_sp > 0:
                            phi_c = torch.cat(
                                (phi_loc[:, :n_sp], phi_sh_act, phi_loc[:, n_sp:]), dim=1
                            )
                        elif n_ex > 0:
                            phi_c = torch.cat((phi_sh_act, phi_loc), dim=1)
                        else:
                            phi_c = torch.cat((phi_loc, phi_sh_act), dim=1)
                    else:
                        phi_c = phi_loc
                else:
                    assert phi_sh_act is not None
                    phi_c = phi_sh_act

                phi_w = phi_c * wc.unsqueeze(1)
                phi_w_sums[b].add_(phi_w.sum(dim=0))
                gram_raws[b].addmm_(phi_w.T, phi_c)
                g_rs[b].addmv_(phi_c.T, wr_c)
                g_zs[b].addmv_(phi_c.T, wz_c)

    selected_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for b in range(n_bundles):
        phi_w_mean = phi_w_sums[b] * inv_w_sums[b]
        gram = gram_raws[b] - w_sums[b] * torch.outer(phi_w_mean, phi_w_mean)
        gram = 0.5 * (gram + gram.T)
        w_sel, b_sel = _omp_select_from_gram(
            gram,
            g_rs[b],
            g_zs[b],
            bundle_w_eff[b],
            bundle_b_eff[b],
            out_dim=out_dim,
            n_forced=bundle_n_forced[b],
            x_mean=bundle_specs[b][6][0],
            taper_min=taper_min,
            taper_decay=taper_decay,
        )
        selected_outputs.append((w_sel, b_sel))
    return selected_outputs


def _compute_wsp2_hidden_layer_params(
    w_sel: torch.Tensor,
    b_sel: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    std_floor: float,
    param_dtype: torch.dtype,
    col_offset: int = 0,
    snr_target: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compute WSP-2 hidden-layer mu, calibrated std, and EB prior scale."""
    n_used = int(w_sel.shape[0])
    in_used = int(w_sel.shape[1])
    device = w_sel.device
    w_mu = torch.zeros((out_features, in_features), dtype=param_dtype, device=device)
    b_mu = torch.zeros(out_features, dtype=param_dtype, device=device)
    w_mu[:n_used, col_offset : col_offset + in_used].copy_(w_sel.to(dtype=param_dtype))
    b_mu[:n_used].copy_(b_sel.to(dtype=param_dtype))

    active_slice = w_mu[:n_used, col_offset : col_offset + in_used].detach().to(dtype=torch.float64)
    active_mask = active_slice.abs() > 1e-8
    in_sqrt = math.sqrt(float(max(in_features, 1)))
    inact_std = min(0.020, 0.39 / in_sqrt) if in_features > 128 else min(0.026, 0.45 / in_sqrt)
    active_std = (active_slice.abs() / snr_target).clamp(
        min=std_floor + 5e-4,
        max=min(inact_std * 0.85, 0.015),
    )
    std_block = torch.where(active_mask, active_std, torch.full_like(active_slice, inact_std))
    std_full = torch.full(
        (out_features, in_features), inact_std, dtype=torch.float64, device=device
    )
    std_full[:n_used, col_offset : col_offset + in_used] = std_block
    eb_var = float(
        (w_mu.detach().to(dtype=torch.float64).square() + std_full.square()).mean().item()
    )
    prior_scale = max(math.sqrt(eb_var), 0.012)

    w_rho = _std_to_rho(std_full, std_floor).to(dtype=param_dtype)
    b_rho = torch.full(
        (out_features,),
        _scalar_std_to_rho(0.05, std_floor),
        dtype=param_dtype,
        device=device,
    )
    if n_used < out_features:
        tight_rho = _scalar_std_to_rho(std_floor + 2e-4, std_floor)
        w_rho[n_used:, :].fill_(tight_rho)
        b_rho[n_used:].fill_(tight_rho)
    return w_mu, b_mu, w_rho, b_rho, std_full, prior_scale


def _program_wsp2_hidden_layer(
    layer: BayesianLinear,
    w_sel: torch.Tensor,
    b_sel: torch.Tensor,
    *,
    col_offset: int = 0,
    snr_target: float = 3.0,
) -> int:
    """Write sparse supervised weights and EB-aligned calibrated Laplace rho into a hidden layer."""
    w_mu, b_mu, w_rho, b_rho, _, prior_scale = _compute_wsp2_hidden_layer_params(
        w_sel,
        b_sel,
        in_features=layer.in_features,
        out_features=layer.out_features,
        std_floor=layer.std_floor,
        param_dtype=layer.weight_mu.dtype,
        col_offset=col_offset,
        snr_target=snr_target,
    )
    layer.weight_mu.copy_(w_mu)
    layer.bias_mu.copy_(b_mu)
    layer.weight_rho.copy_(w_rho)
    layer.bias_rho.copy_(b_rho)
    layer.prior_std.fill_(prior_scale)
    layer._sync_prior_buffers()
    return int(w_sel.shape[0])


def _forward_virtual_hidden_moments(
    x: torch.Tensor,
    x_var: torch.Tensor | None,
    w_mu: torch.Tensor,
    b_mu: torch.Tensor,
    w_rho: torch.Tensor,
    b_rho: torch.Tensor,
    *,
    std_floor: float,
    x_sq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate Gaussian moment propagation through a parameterized linear layer without nn.Module allocation."""
    w_var = (std_floor + torch.nn.functional.softplus(w_rho)).square()
    b_var = (std_floor + torch.nn.functional.softplus(b_rho)).square()
    out_m = torch.nn.functional.linear(x, w_mu, b_mu)
    sq = x_sq if x_sq is not None else x.square()
    if x_var is None:
        out_v = torch.nn.functional.linear(sq, w_var, b_var)
    else:
        second_moment = w_mu.square() + w_var
        out_v = torch.nn.functional.linear(
            x_var.clamp_min(0.0), second_moment, b_var
        ) + torch.nn.functional.linear(sq, w_var)
    return out_m, out_v.clamp_min(0.0)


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
    overlap_factor: float = 1.0,
    horizon: int | None = None,
    stride: int | None = None,
    purge_bars: int | None = None,
    n_folds: int = 4,
    allow_small_sample_fallback: bool = False,
    oof_m_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute purged OOF mean/log-var residuals after hidden layer ``h_prev`` plus importance."""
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

    purge = _resolve_purge_gap(
        horizon=horizon,
        stride=stride,
        overlap_factor=overlap_factor,
        purge=purge_bars,
    )
    fold_specs, eff_folds = _build_purged_fold_specs(
        n_rows,
        n_folds=n_folds,
        purge=purge,
        min_train_rows=4,
        allow_small_sample_fallback=allow_small_sample_fallback,
    )
    if eff_folds == 1:
        g_all = _chunked_xt_w_x(des_m, weights)
        th_m = _solve_spd_ridge(g_all + diag_pm, _chunked_xt_y(des_m, weights * y64))
        oof_m = _chunked_matvec(des_m, th_m) if oof_m_override is None else oof_m_override
    else:
        fold_bounds, fold_stats, g_t, r_t = _purged_fold_train_stats(
            des_m,
            y64,
            weights,
            n_folds=eff_folds,
            purge=purge,
            allow_small_sample_fallback=allow_small_sample_fallback,
        )
        if oof_m_override is None:
            oof_m = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
            for (a, b), (g_tr, r_tr) in zip(fold_bounds, fold_stats, strict=True):
                th_k = _solve_spd_ridge(g_tr + diag_pm, r_tr)
                oof_m[a:b] = _chunked_matvec(des_m[a:b], th_k)
        else:
            oof_m = oof_m_override
        th_m = _solve_spd_ridge(g_t + diag_pm, r_t)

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
    diag_pv = torch.diag(pen_v)
    if eff_folds == 1:
        th_v = _solve_spd_ridge(_chunked_xt_w_x(des_v) + diag_pv, _chunked_xt_y(des_v, z_raw))
        z_after = z_raw - _chunked_matvec(des_v, th_v)
    else:
        unit_v = torch.ones_like(weights)
        v_bounds, v_stats, gv_t, rv_t = _purged_fold_train_stats(
            des_v,
            z_raw,
            unit_v,
            n_folds=eff_folds,
            purge=purge,
            allow_small_sample_fallback=allow_small_sample_fallback,
        )
        oof_v = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
        for (a, b), (gv_tr, rv_tr) in zip(v_bounds, v_stats, strict=True):
            th_vk = _solve_spd_ridge(gv_tr + diag_pv, rv_tr)
            oof_v[a:b] = _chunked_matvec(des_v[a:b], th_vk)
        th_v = _solve_spd_ridge(gv_t + diag_pv, rv_t)
        z_after = z_raw - oof_v

    _, h_std = _chunked_mean_std(h_prev)
    imp_m = th_m[ds : ds + dh].abs() * h_std
    imp_v = th_v[ds + dv : ds + dv + dh].abs() * h_std
    return r_after, z_after, imp_m, imp_v


def _forward_layer0_moments_chunked(
    layer: BayesianLinear,
    x: torch.Tensor | _StreamingFlatSource,
    input_sq: torch.Tensor | None,
    *,
    chunk_size: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(x, torch.Tensor):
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

    n_rows = x.n_rows
    out_dim = layer.out_features
    out_mean = torch.empty((n_rows, out_dim), device=x.device, dtype=x.dtype)
    out_var = torch.empty((n_rows, out_dim), device=x.device, dtype=x.dtype)
    for start, end, fb_c in x.iter_chunks(chunk_size):
        z_m, z_v = layer.forward_moments(fb_c, None, input_sq=None)
        out_mean[start:end].copy_(z_m)
        out_var[start:end].copy_(z_v)
    return out_mean, out_var


def _build_layer0_domain_candidates(
    *,
    win_size: int,
    n_dyn: int,
    n_stat: int,
    in_dim: int,
    ret_idx: int,
    high_idx: int | None,
    low_idx: int | None,
) -> list[tuple[torch.Tensor, float, float]]:
    """Construct target-independent domain/static Layer-0 candidate directions."""
    cands: list[tuple[torch.Tensor, float, float]] = []
    w_short = max(2, win_size // 6)
    short_w = torch.zeros(in_dim, dtype=torch.float64)
    early_w = torch.zeros(in_dim, dtype=torch.float64)
    for t in range(w_short):
        early_w[t * n_dyn + ret_idx] = 1.0 / float(w_short)
    for t in range(win_size - w_short, win_size):
        short_w[t * n_dyn + ret_idx] = 1.0 / float(w_short)
    cands.append((short_w, 0.0, 1.25))
    cands.append((early_w, 0.0, 1.25))
    cands.append((short_w - early_w, 0.0, 1.25))
    for lag in range(min(4, win_size)):
        t_bar = win_size - 1 - lag
        bw = torch.zeros(in_dim, dtype=torch.float64)
        bw[t_bar * n_dyn + ret_idx] = 1.0
        cands.append((bw, 0.0, 1.25))
        cands.append((bw, 1.2, 1.25))
        if high_idx is not None and low_idx is not None:
            rw = torch.zeros(in_dim, dtype=torch.float64)
            rw[t_bar * n_dyn + high_idx] = 1.0
            rw[t_bar * n_dyn + low_idx] = -1.0
            cands.append((rw, 0.0, 1.25))
            cands.append((rw, 1.2, 1.25))
            ww = torch.zeros(in_dim, dtype=torch.float64)
            ww[t_bar * n_dyn + high_idx] = 1.0
            ww[t_bar * n_dyn + low_idx] = 1.0
            ww[t_bar * n_dyn + ret_idx] = -2.0
            cands.append((ww, 0.0, 1.2))
    for t_early in range(min(4, max(0, win_size - 4))):
        eb_w = torch.zeros(in_dim, dtype=torch.float64)
        eb_w[t_early * n_dyn + ret_idx] = 1.0
        cands.append((eb_w, 0.0, 1.2))
    if n_stat > 0:
        s_off = win_size * n_dyn
        for i in range(n_stat):
            sw = torch.zeros(in_dim, dtype=torch.float64)
            sw[s_off + i] = 1.0
            for sh in (-1.0, 0.0, 1.0):
                cands.append((sw, sh, 1.25))
        pair_span = 2 if n_stat > 24 else (4 if n_stat > 14 else 6)
        for i in range(n_stat):
            for j in range(i + 1, min(n_stat, i + 1 + pair_span)):
                cw = torch.zeros(in_dim, dtype=torch.float64)
                cw[s_off + i] = 1.0
                cw[s_off + j] = -1.0
                cands.append((cw, 0.0, 1.2))
                cands.append((cw, 1.2, 1.2))
    return cands


def _build_deep_layer_candidates(
    h_prev: torch.Tensor,
    r_after: torch.Tensor,
    z_after: torch.Tensor,
    r_skip: torch.Tensor,
    weights: torch.Tensor,
    imp_m: torch.Tensor,
    imp_v: torch.Tensor,
    *,
    cap_l: int,
) -> tuple[list[tuple[torch.Tensor, float, float]], list[tuple[torch.Tensor, float, float]]]:
    """Construct pass-through, interaction, and PLS candidates for hidden layer l >= 1."""
    cur_in_used = int(h_prev.shape[1])
    top_m = torch.topk(imp_m, min(10, cur_in_used)).indices.tolist()
    top_v = torch.topk(imp_v, min(10, cur_in_used)).indices.tolist()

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
    return forced_l, raw_cands_l


def _enforce_outgoing_connectivity_heuristic(
    w_sel_l: torch.Tensor,
    *,
    n_forced: int,
) -> None:
    """Initialization heuristic: ensure active incoming neurons keep non-zero outgoing norm."""
    col_l2 = w_sel_l.norm(dim=0)
    missing_cols = torch.where(col_l2 < 0.03)[0].tolist()
    if missing_cols and w_sel_l.shape[0] > 0:
        n_rows_l = int(w_sel_l.shape[0])
        for m_i, col_idx in enumerate(missing_cols):
            row_idx = (n_forced + m_i) % n_rows_l
            w_sel_l[row_idx, col_idx] = 0.06 if (m_i % 2 == 0) else -0.06


def _forward_layer0_batched_moments(
    model: BayesianReturnModel,
    x: torch.Tensor | _StreamingFlatSource,
    input_sq: torch.Tensor | None,
    layer0_full: BayesianLinear,
    fold_params: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    chunk_size: int = _CHUNK_ROWS,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    list[tuple[torch.Tensor, torch.Tensor]],
]:
    """Forward Layer-0 moments for full model and all cross-fitting folds in one streaming pass."""
    n_rows, _ = _source_shape(x)
    out_dim = layer0_full.out_features
    device = layer0_full.weight_mu.device
    dtype = layer0_full.weight_mu.dtype
    std_floor = float(layer0_full.std_floor)

    if isinstance(x, torch.Tensor) and (input_sq is not None or n_rows <= chunk_size):
        zm_full, zv_full = layer0_full.forward_moments(x, None, input_sq=input_sq)
        full_act = model.activation.forward_moments(zm_full, zv_full)
        fold_acts: list[tuple[torch.Tensor, torch.Tensor]] = []
        x_sq_eff = input_sq if input_sq is not None else x.square()
        for w_mu, b_mu, w_rho, b_rho in fold_params:
            zm_k, zv_k = _forward_virtual_hidden_moments(
                x, None, w_mu, b_mu, w_rho, b_rho, std_floor=std_floor, x_sq=x_sq_eff
            )
            fold_acts.append(model.activation.forward_moments(zm_k, zv_k))
        return full_act, fold_acts

    full_m = torch.empty((n_rows, out_dim), device=device, dtype=dtype)
    full_v = torch.empty((n_rows, out_dim), device=device, dtype=dtype)
    fold_ms = [torch.empty((n_rows, out_dim), device=device, dtype=dtype) for _ in fold_params]
    fold_vs = [torch.empty((n_rows, out_dim), device=device, dtype=dtype) for _ in fold_params]

    for start, end, x_chunk in _source_iter_chunks(x, chunk_size):
        x_sq_c = x_chunk.square()
        zm_full, zv_full = layer0_full.forward_moments(x_chunk, None, input_sq=x_sq_c)
        am_full, av_full = model.activation.forward_moments(zm_full, zv_full)
        full_m[start:end].copy_(am_full)
        full_v[start:end].copy_(av_full)
        for k, (w_mu, b_mu, w_rho, b_rho) in enumerate(fold_params):
            zm_k, zv_k = _forward_virtual_hidden_moments(
                x_chunk, None, w_mu, b_mu, w_rho, b_rho, std_floor=std_floor, x_sq=x_sq_c
            )
            am_k, av_k = model.activation.forward_moments(zm_k, zv_k)
            fold_ms[k][start:end].copy_(am_k)
            fold_vs[k][start:end].copy_(av_k)

    return (full_m, full_v), list(zip(fold_ms, fold_vs, strict=True))


def _compile_wsp2_hidden_layers(
    model: BayesianReturnModel,
    flat_bounded: torch.Tensor | _StreamingFlatSource,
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
    overlap_factor: float = 1.0,
    purge: int = 0,
    ret_idx: int,
    high_idx: int | None,
    low_idx: int | None,
    max_active_neurons: int | None,
    use_swim: bool,
    fold_bundles: Sequence[
        tuple[
            tuple[int, int, int, int],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            float,
            float,
        ]
    ] = (),
    allow_small_sample_fallback: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    int,
    list[tuple[torch.Tensor, torch.Tensor | None]],
]:
    """Compile hidden layers for full model and cross-fitting folds without held-out leakage."""
    num_bnn = len(model.bnn_layers)
    win_size = model.window_size
    n_dyn = model.num_features
    n_stat = model.num_static_features
    n_folds = len(fold_bundles)

    cur_act: torch.Tensor | _StreamingFlatSource = flat_bounded
    cur_var: torch.Tensor | None = None
    _, cur_in_used = _source_shape(flat_bounded)
    fold_acts: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    for l_idx in range(num_bnn - 1):
        layer_l = cast(BayesianLinear, model.bnn_layers[l_idx])
        h_l = layer_l.out_features
        cap_l = h_l if max_active_neurons is None else min(h_l, max_active_neurons)

        if l_idx == 0:
            x_in = flat_bounded
            n_rows, in_dim = _source_shape(x_in)
            k_pls = min(16, max(4, n_rows // 30))
            domain_cands = _build_layer0_domain_candidates(
                win_size=win_size,
                n_dyn=n_dyn,
                n_stat=n_stat,
                in_dim=in_dim,
                ret_idx=ret_idx,
                high_idx=high_idx,
                low_idx=low_idx,
            )

            pls_bundles: list[
                tuple[torch.Tensor | None, torch.Tensor, Sequence[tuple[torch.Tensor, int, int]]]
            ] = []
            fold_masks: list[torch.Tensor] = []
            for (_, _, la_k, rb_k), wp_k, r_sk_k, z_v_k, _, _, _ in fold_bundles:
                mask_k = _fold_train_mask(n_rows, la_k, rb_k, device=y64.device)
                y_k = torch.where(mask_k, y64, torch.zeros_like(y64))
                fold_masks.append(mask_k)
                pls_bundles.append(
                    (
                        mask_k,
                        wp_k,
                        [
                            (y_k, 4, k_pls),
                            (r_sk_k, 8, k_pls),
                            (z_v_k, 6, k_pls),
                            (r_sk_k.abs(), 4, k_pls),
                        ],
                    )
                )
            pls_bundles.append(
                (
                    None,
                    weights,
                    [
                        (y64, 4, k_pls),
                        (r_skip, 8, k_pls),
                        (z_var, 6, k_pls),
                        (r_skip.abs(), 4, k_pls),
                    ],
                )
            )
            pls_cands_list, x_moments_list = _build_batched_sparse_pls_candidates(
                x_in,
                pls_bundles,
                shifts=(0.0, 1.25, -1.25),
                scale=1.25,
            )

            l0_norm = 0.85 if (n_stat == 0 or not model.use_summary_skip) else 0.76
            omp_specs: list[
                tuple[
                    torch.Tensor | None,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    Sequence[tuple[torch.Tensor, float, float]],
                    Sequence[tuple[torch.Tensor, float, float]] | None,
                    tuple[torch.Tensor, torch.Tensor],
                ]
            ] = []
            for k_idx, (_, wp_k, r_sk_k, z_v_k, _, _, _) in enumerate(fold_bundles):
                omp_specs.append(
                    (
                        fold_masks[k_idx],
                        wp_k,
                        r_sk_k,
                        z_v_k,
                        pls_cands_list[k_idx],
                        None,
                        x_moments_list[k_idx],
                    )
                )
            omp_specs.append(
                (
                    None,
                    weights,
                    r_skip,
                    z_var,
                    pls_cands_list[-1],
                    None,
                    x_moments_list[-1],
                )
            )
            sel_pairs = _batched_gram_omp_select_dual(
                x_in,
                shared_cands=domain_cands,
                bundle_specs=omp_specs,
                out_dim=cap_l,
                alpha=model.stein_alpha,
                max_row_norm=l0_norm,
                use_swim=use_swim,
                k_sparse=k_pls,
                taper_min=0.14 if cap_l > 8 else 1.0,
                taper_decay=3.2 if cap_l > 8 else 0.0,
            )

            w_sel_full, b_sel_full = sel_pairs[-1]
            cur_in_used = _program_wsp2_hidden_layer(layer_l, w_sel_full, b_sel_full)
            fold_param_tuples: list[
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ] = []
            for k_idx in range(n_folds):
                w_mu_k, b_mu_k, w_rho_k, b_rho_k, _, _ = _compute_wsp2_hidden_layer_params(
                    sel_pairs[k_idx][0],
                    sel_pairs[k_idx][1],
                    in_features=layer_l.in_features,
                    out_features=layer_l.out_features,
                    std_floor=layer_l.std_floor,
                    param_dtype=layer_l.weight_mu.dtype,
                )
                fold_param_tuples.append((w_mu_k, b_mu_k, w_rho_k, b_rho_k))

            if fold_param_tuples:
                (cur_act, cur_var), fold_l0_acts = _forward_layer0_batched_moments(
                    model,
                    cur_act,
                    flat_bounded_sq,
                    layer_l,
                    fold_param_tuples,
                )
                fold_acts = [(act_k, var_k) for act_k, var_k in fold_l0_acts]
            else:
                z_mean, z_v = _forward_layer0_moments_chunked(layer_l, cur_act, flat_bounded_sq)
                cur_act, cur_var = model.activation.forward_moments(z_mean, z_v)
            continue

        assert isinstance(cur_act, torch.Tensor)
        n_rows_cur = int(cur_act.shape[0])
        h_prev_full = cur_act[:, :cur_in_used]

        # Cross-fit Layer l on each fold's purged training set T_k and evaluate on T_k U I_k.
        oof_m_post = (
            torch.empty(n_rows_cur, dtype=torch.float64, device=y64.device) if n_folds > 0 else None
        )
        next_fold_acts: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        for k_idx, ((a_k, b_k, la_k, rb_k), wp_k, r_sk_k, _, _, lam_s_k, lam_v_k) in enumerate(
            fold_bundles
        ):
            act_k_prev, var_k_prev = fold_acts[k_idx]
            mask_k = _fold_train_mask(n_rows_cur, la_k, rb_k, device=y64.device)
            tr_idx_k = torch.nonzero(mask_k, as_tuple=False).squeeze(1)
            h_tr_k = act_k_prev[tr_idx_k, :cur_in_used]
            s_tr_k = None if s_x is None else s_x[tr_idx_k]
            v_tr_k = None if v_x is None else v_x[tr_idx_k]
            y_tr_k = y64[tr_idx_k]
            w_tr_k = wp_k[tr_idx_k]
            r_sk_tr_k = r_sk_k[tr_idx_k]

            r_after_k, z_after_k, imp_m_k, imp_v_k = _compute_post_layer_oof_residuals(
                h_tr_k,
                s_tr_k,
                v_tr_k,
                y_tr_k,
                w_tr_k,
                lam_s=lam_s_k,
                lam_v=lam_v_k,
                ov_s=ov_s,
                purge_bars=purge,
                allow_small_sample_fallback=True,
            )
            if oof_m_post is not None:
                # Fit fold-k post-layer ridge strictly on T_k to predict I_k without leakage.
                ones_tr_k = torch.ones(
                    (int(tr_idx_k.shape[0]), 1), dtype=h_tr_k.dtype, device=y64.device
                )
                ones_val_k = torch.ones((b_k - a_k, 1), dtype=h_tr_k.dtype, device=y64.device)
                ds_k = int(s_tr_k.shape[1]) if s_tr_k is not None else 0
                pen_parts_k: list[torch.Tensor] = []
                m_tr_parts_k: list[torch.Tensor] = []
                m_val_parts_k: list[torch.Tensor] = []
                if s_tr_k is not None and s_x is not None:
                    m_tr_parts_k.append(s_tr_k)
                    m_val_parts_k.append(s_x[a_k:b_k])
                    pen_parts_k.append(
                        torch.full((ds_k,), lam_s_k, dtype=torch.float64, device=y64.device)
                    )
                m_tr_parts_k.append(h_tr_k)
                m_val_parts_k.append(act_k_prev[a_k:b_k, :cur_in_used])
                pen_parts_k.append(
                    torch.full(
                        (cur_in_used,),
                        max(lam_s_k * 2.0, 0.005 * ov_s * int(tr_idx_k.shape[0])),
                        dtype=torch.float64,
                        device=y64.device,
                    )
                )
                m_tr_parts_k.append(ones_tr_k)
                m_val_parts_k.append(ones_val_k)
                pen_parts_k.append(torch.tensor([1e-4], dtype=torch.float64, device=y64.device))
                des_tr_k = torch.cat(m_tr_parts_k, dim=1)
                des_val_k = torch.cat(m_val_parts_k, dim=1)
                th_post_k = _solve_spd_ridge(
                    _chunked_xt_w_x(des_tr_k, w_tr_k) + torch.diag(torch.cat(pen_parts_k)),
                    _chunked_xt_y(des_tr_k, w_tr_k * y_tr_k),
                )
                oof_m_post[a_k:b_k] = _chunked_matvec(des_val_k, th_post_k)

            forced_k, raw_cands_k = _build_deep_layer_candidates(
                h_tr_k, r_after_k, z_after_k, r_sk_tr_k, w_tr_k, imp_m_k, imp_v_k, cap_l=cap_l
            )
            w_sel_k, b_sel_k = _gram_omp_select_dual(
                h_tr_k,
                raw_cands_k,
                r_after_k,
                z_after_k,
                cap_l,
                w_tr_k,
                alpha=model.stein_alpha,
                max_row_norm=0.85,
                use_swim=use_swim,
                k_sparse=12,
                forced_cands=forced_k,
            )
            _enforce_outgoing_connectivity_heuristic(w_sel_k, n_forced=len(forced_k))
            w_mu_k, b_mu_k, w_rho_k, b_rho_k, _, _ = _compute_wsp2_hidden_layer_params(
                w_sel_k,
                b_sel_k,
                in_features=layer_l.in_features,
                out_features=layer_l.out_features,
                std_floor=layer_l.std_floor,
                param_dtype=layer_l.weight_mu.dtype,
            )
            zm_k, zv_k = _forward_virtual_hidden_moments(
                act_k_prev,
                var_k_prev,
                w_mu_k,
                b_mu_k,
                w_rho_k,
                b_rho_k,
                std_floor=layer_l.std_floor,
            )
            next_fold_acts.append(model.activation.forward_moments(zm_k, zv_k))

        r_after, z_after, imp_m, imp_v = _compute_post_layer_oof_residuals(
            h_prev_full,
            s_x,
            v_x,
            y64,
            weights,
            lam_s=lam_s,
            lam_v=lam_v,
            ov_s=ov_s,
            overlap_factor=overlap_factor,
            purge_bars=purge,
            allow_small_sample_fallback=allow_small_sample_fallback,
            oof_m_override=oof_m_post,
        )

        forced_l, raw_cands_l = _build_deep_layer_candidates(
            h_prev_full, r_after, z_after, r_skip, weights, imp_m, imp_v, cap_l=cap_l
        )
        w_sel_l, b_sel_l = _gram_omp_select_dual(
            h_prev_full,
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
        _enforce_outgoing_connectivity_heuristic(w_sel_l, n_forced=len(forced_l))

        assert isinstance(cur_act, torch.Tensor)
        cur_in_used = _program_wsp2_hidden_layer(layer_l, w_sel_l, b_sel_l)
        z_mean, z_v = layer_l.forward_moments(cur_act, cur_var)
        cur_act, cur_var = model.activation.forward_moments(z_mean, z_v)
        fold_acts = next_fold_acts

    assert isinstance(cur_act, torch.Tensor)
    return cur_act, cur_var, cur_in_used, fold_acts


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


def _purge_gap_from_config(config: RunConfig | ModelConfig | None) -> int:
    if isinstance(config, RunConfig):
        return _resolve_purge_gap(
            horizon=int(config.horizon),
            stride=max(int(config.resolved_train_stride), 1),
        )
    return 0


def _purged_block_cv_ridge_oof(
    design: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    candidates: Sequence[float],
    *,
    horizon_purge: int = 1,
    n_folds: int = 4,
    bias_pen: float = 1e-4,
    allow_small_sample_fallback: bool = False,
) -> tuple[float, torch.Tensor]:
    """Select weighted ridge penalty by purged chronological blocked CV without label leakage."""
    n_rows, n_cols = design.shape
    purge = max(int(horizon_purge), 0)
    fold_specs, eff_folds = _build_purged_fold_specs(
        n_rows,
        n_folds=n_folds,
        purge=purge,
        min_train_rows=4,
        allow_small_sample_fallback=allow_small_sample_fallback,
    )
    if eff_folds == 1:
        lam = float(candidates[len(candidates) // 2])
        pen = torch.full((n_cols,), lam, dtype=torch.float64, device=design.device)
        pen[-1] = bias_pen
        g_all = _chunked_xt_w_x(design, weights)
        r_all = _chunked_xt_y(design, weights * target)
        th = _solve_spd_ridge(g_all + torch.diag(pen), r_all)
        return lam, _chunked_matvec(design, th)

    fold_bounds, fold_stats, _, _ = _purged_fold_train_stats(
        design,
        target,
        weights,
        n_folds=eff_folds,
        purge=purge,
        allow_small_sample_fallback=allow_small_sample_fallback,
    )

    cand_list = [float(lam) for lam in candidates]
    best_lam = cand_list[0]
    best_mse = float("inf")
    oof_by_lam: list[torch.Tensor] = []
    for lam in cand_list:
        pen = torch.full((n_cols,), lam, dtype=torch.float64, device=design.device)
        pen[-1] = bias_pen
        diag_pen = torch.diag(pen)
        oof_lam = torch.empty(n_rows, dtype=torch.float64, device=design.device)
        tot_se = 0.0
        tot_w = 0.0
        for (a, b), (g_tr, r_tr) in zip(fold_bounds, fold_stats, strict=True):
            th = _solve_spd_ridge(g_tr + diag_pen, r_tr)
            pred = _chunked_matvec(design[a:b], th)
            oof_lam[a:b] = pred
            err = target[a:b] - pred
            tot_se += float((weights[a:b] * err.square()).sum().item())
            tot_w += float(weights[a:b].sum().item())
        oof_by_lam.append(oof_lam)
        mse = tot_se / max(tot_w, 1e-12)
        if mse < best_mse:
            best_mse = mse
            best_lam = lam

    if len(cand_list) == 1:
        return best_lam, oof_by_lam[0]

    # Select each fold's OOF lambda strictly inside its purged training set T_k so
    # oof[a:b] has 0.0 sensitivity to target[a:b].
    oof_pure = torch.empty(n_rows, dtype=torch.float64, device=design.device)
    for a, b, la, rb in fold_specs:
        tr_mask = _fold_train_mask(n_rows, la, rb, device=design.device)
        tr_idx = torch.nonzero(tr_mask, as_tuple=False).squeeze(1)
        n_tr_k = int(tr_idx.shape[0])
        inner_specs, inner_folds = _build_purged_fold_specs(
            n_tr_k,
            n_folds=3,
            purge=purge,
            min_train_rows=4,
            allow_small_sample_fallback=True,
        )
        if inner_folds == 1:
            lam_idx_k = len(cand_list) // 2
        else:
            des_tr_k = design[tr_idx]
            tgt_tr_k = target[tr_idx]
            w_tr_k = weights[tr_idx]
            in_bounds, in_stats, _, _ = _purged_fold_train_stats(
                des_tr_k,
                tgt_tr_k,
                w_tr_k,
                n_folds=inner_folds,
                purge=purge,
                allow_small_sample_fallback=True,
            )
            best_in_mse = float("inf")
            lam_idx_k = 0
            for c_idx, lam in enumerate(cand_list):
                pen_in = torch.full((n_cols,), lam, dtype=torch.float64, device=design.device)
                pen_in[-1] = bias_pen
                dp_in = torch.diag(pen_in)
                se_in = 0.0
                tw_in = 0.0
                for (ia, ib), (ig_tr, ir_tr) in zip(in_bounds, in_stats, strict=True):
                    th_in = _solve_spd_ridge(ig_tr + dp_in, ir_tr)
                    err_in = tgt_tr_k[ia:ib] - _chunked_matvec(des_tr_k[ia:ib], th_in)
                    se_in += float((w_tr_k[ia:ib] * err_in.square()).sum().item())
                    tw_in += float(w_tr_k[ia:ib].sum().item())
                mse_in = se_in / max(tw_in, 1e-12)
                if mse_in < best_in_mse:
                    best_in_mse = mse_in
                    lam_idx_k = c_idx
        oof_pure[a:b] = oof_by_lam[lam_idx_k][a:b]
    return best_lam, oof_pure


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
    allow_small_sample_fallback: bool = False,
) -> float:
    """Select variance head ridge via purged chronological CV on out-of-fold Gaussian NLL."""
    n_rows, n_cols = des_v.shape
    raw_purge = max(int(horizon_purge), 0)
    if n_rows > max_cv_rows:
        step = max(1, n_rows // max_cv_rows)
        idx = torch.arange(0, n_rows, step, dtype=torch.long, device=des_v.device)[:max_cv_rows]
        dv_sub = des_v[idx].to(dtype=torch.float64)
        e2_sub = e2_oof[idx]
        eta_sub = eta_target[idx]
        scale_fac = float(n_rows) / float(dv_sub.shape[0])
        purge = (raw_purge + step - 1) // step
    else:
        dv_sub = des_v.to(dtype=torch.float64)
        e2_sub = e2_oof
        eta_sub = eta_target
        scale_fac = 1.0
        purge = raw_purge

    m_rows = dv_sub.shape[0]
    fold_specs, eff_folds = _build_purged_fold_specs(
        m_rows,
        n_folds=n_folds,
        purge=purge,
        min_train_rows=4,
        allow_small_sample_fallback=allow_small_sample_fallback,
    )
    if eff_folds == 1:
        return float(candidates[len(candidates) // 2])

    zeros_sub = torch.zeros(m_rows, dtype=torch.float64, device=des_v.device)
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
    for a, b, la, rb in fold_specs:
        mask = _fold_train_mask(m_rows, la, rb, device=des_v.device)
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
            th = _solve_spd_ridge(g0_tr + diag_pen, r0_tr)
            for _ in range(3):
                eta = (dv_tr @ th).clamp(-15.0, 15.0)
                ale, d_ale = _lognormal_aleatoric_and_deriv(
                    eta, z_tr, variance_floor=variance_floor
                )
                ri = d_ale / ale
                grad = 0.5 * (dv_tr.T @ (ri * (1.0 - e2_tr / ale))) + pen * th
                fw = (0.5 * ri.square()).clamp_min(1e-6)
                h_mat = (dv_tr * fw.unsqueeze(1)).T @ dv_tr + diag_pen
                delta = _solve_spd_ridge(h_mat, grad)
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


def _fit_skip_and_precision_on_subset(
    des_s: torch.Tensor | None,
    des_v0: torch.Tensor,
    y64: torch.Tensor,
    *,
    lam_grid_s: Sequence[float],
    lam_grid_v: Sequence[float],
    mean_ridge: float | None,
    vov_ridge: float,
    ov_s: float,
    vfloor: float,
    purge: int,
    allow_small_sample_fallback: bool,
    subset_indices: torch.Tensor | None = None,
) -> tuple[
    float,
    float,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Fit initial skip mean/variance and precision weights on either a fold subset or full data."""
    if subset_indices is not None:
        y_sub = y64[subset_indices]
        des_s_sub = None if des_s is None else des_s[subset_indices]
        des_v0_sub = des_v0[subset_indices]
        fb_cv = True
    else:
        y_sub = y64
        des_s_sub = des_s
        des_v0_sub = des_v0
        fb_cv = allow_small_sample_fallback

    n_sub = int(y_sub.shape[0])
    unit_w = torch.ones(n_sub, dtype=torch.float64, device=y64.device)
    if des_s_sub is not None:
        ds_p1 = int(des_s_sub.shape[1])
        lam_s, oof_s0 = _purged_block_cv_ridge_oof(
            des_s_sub,
            y_sub,
            unit_w,
            (float(mean_ridge),) if mean_ridge is not None else lam_grid_s,
            horizon_purge=purge,
            allow_small_sample_fallback=fb_cv,
        )
        r_oof0 = y_sub - oof_s0
        z_var0 = torch.log(r_oof0.square().clamp_min(1e-4)) + _LOG_CHI2_1_OFFSET
    else:
        ds_p1 = 0
        lam_s = float(mean_ridge) if mean_ridge is not None else max(2.0, 0.01 * ov_s * n_sub)
        r_oof0 = y_sub
        z_var0 = torch.log(y_sub.square().clamp_min(1e-4)) + _LOG_CHI2_1_OFFSET

    p_t0 = ((z_var0 - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE).clamp(1e-3, 1.0 - 1e-3)
    eta_t0 = torch.log(p_t0 / (1.0 - p_t0))
    lam_v = (
        float(vov_ridge)
        if vov_ridge != 5.0
        else _select_var_ridge_oof_nll(
            des_v0_sub,
            r_oof0.square(),
            eta_t0,
            lam_grid_v,
            variance_floor=vfloor,
            horizon_purge=purge,
            max_cv_rows=4096,
            allow_small_sample_fallback=fb_cv,
        )
    )
    pen_v0 = torch.full((des_v0_sub.shape[1],), lam_v, dtype=torch.float64, device=y64.device)
    pen_v0[-1] = 0.25
    th_v0 = _solve_spd_ridge(
        _chunked_xt_w_x(des_v0_sub) + torch.diag(pen_v0),
        _chunked_xt_y(des_v0_sub, eta_t0),
    )
    s2_0 = (
        torch.exp(
            LOG_VARIANCE_MIN
            + LOG_VARIANCE_RANGE
            * torch.sigmoid(_chunked_matvec(des_v0_sub, th_v0).clamp(-15.0, 15.0))
        )
        + vfloor
    )
    w_prec_sub = (1.0 / s2_0).clamp(max=25.0)
    w_prec_sub = w_prec_sub / w_prec_sub.mean().clamp_min(1e-12)

    if des_s_sub is not None:
        lam_s, oof_s1 = _purged_block_cv_ridge_oof(
            des_s_sub,
            y_sub,
            w_prec_sub,
            (float(mean_ridge),) if mean_ridge is not None else lam_grid_s,
            horizon_purge=purge,
            allow_small_sample_fallback=fb_cv,
        )
        pen_s = torch.full((ds_p1,), lam_s, dtype=torch.float64, device=y64.device)
        pen_s[-1] = 1e-4
        th_s: torch.Tensor | None = _solve_spd_ridge(
            _chunked_xt_w_x(des_s_sub, w_prec_sub) + torch.diag(pen_s),
            _chunked_xt_y(des_s_sub, w_prec_sub * y_sub),
        )
        assert th_s is not None
        mu_skip = _chunked_matvec(des_s_sub, th_s)
        r_skip_sub = y_sub - mu_skip
        r_oof = y_sub - oof_s1
        z_var_sub = torch.log(r_oof.square().clamp_min(1e-4)) + _LOG_CHI2_1_OFFSET
    else:
        th_s = None
        r_skip_sub = y_sub
        z_var_sub = z_var0

    if subset_indices is None:
        return lam_s, lam_v, w_prec_sub, r_skip_sub, z_var_sub, th_v0, z_var0, th_s

    n_total = int(y64.shape[0])
    w_prec_full = torch.zeros(n_total, dtype=torch.float64, device=y64.device)
    r_skip_full = torch.zeros(n_total, dtype=torch.float64, device=y64.device)
    z_var_full = torch.zeros(n_total, dtype=torch.float64, device=y64.device)
    w_prec_full[subset_indices] = w_prec_sub
    r_skip_full[subset_indices] = r_skip_sub
    z_var_full[subset_indices] = z_var_sub
    return lam_s, lam_v, w_prec_full, r_skip_full, z_var_full, th_v0, z_var0, th_s


def _run_joint_head_irls(
    des_m: torch.Tensor,
    des_v: torch.Tensor,
    y64: torch.Tensor,
    w_prec: torch.Tensor,
    *,
    pen_jm: torch.Tensor,
    pen_jv: torch.Tensor,
    th_v0: torch.Tensor,
    h_var: torch.Tensor | None,
    ds: int,
    dv: int,
    dh: int,
    vfloor: float,
    e2_oof_fixed: torch.Tensor | None,
    purge: int,
    n_folds_inner: int,
    allow_small_sample_fallback: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 4-round heteroscedastic IRLS with consistent Student-t/Gaussian line-search objective."""
    n_rows = int(y64.shape[0])
    diag_pjm = torch.diag(pen_jm)
    diag_pjv = torch.diag(pen_jv)

    def _solve_mean(wp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_all = _chunked_xt_w_x(des_m, wp)
        th_full = _solve_spd_ridge(g_all + diag_pjm, _chunked_xt_y(des_m, wp * y64))
        if e2_oof_fixed is not None:
            return th_full, e2_oof_fixed, torch.diagonal(g_all)
        if n_folds_inner <= 1:
            return th_full, (y64 - _chunked_matvec(des_m, th_full)).square(), torch.diagonal(g_all)
        fold_bounds, fold_stats, g_t, r_t = _purged_fold_train_stats(
            des_m,
            y64,
            wp,
            n_folds=n_folds_inner,
            purge=purge,
            allow_small_sample_fallback=allow_small_sample_fallback,
        )
        if len(fold_bounds) == 1:
            return th_full, (y64 - _chunked_matvec(des_m, th_full)).square(), torch.diagonal(g_t)
        oof = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
        for (a, b), (g_tr, r_tr) in zip(fold_bounds, fold_stats, strict=True):
            th_k = _solve_spd_ridge(g_tr + diag_pjm, r_tr)
            oof[a:b] = _chunked_matvec(des_m[a:b], th_k)
        return th_full, (y64 - oof).square(), torch.diagonal(g_t)

    th_m, e2_cur, gram_m_diag = _solve_mean(w_prec)
    th_v = torch.zeros(des_v.shape[1], dtype=torch.float64, device=y64.device)
    th_v[: ds + dv] = th_v0[:-1]
    th_v[-1] = th_v0[-1]
    epi_est = torch.zeros(n_rows, dtype=torch.float64, device=y64.device)
    rvv_est = torch.zeros(n_rows, dtype=torch.float64, device=y64.device)

    def _var_obj(
        tv: torch.Tensor,
        rvv_cur: torch.Tensor,
        epi_cur: torch.Tensor,
        e2_val: torch.Tensor,
        *,
        robust: bool,
    ) -> tuple[float, torch.Tensor, torch.Tensor]:
        eta = _chunked_matvec(des_v, tv).clamp(-15.0, 15.0)
        ale, d_ale = _lognormal_aleatoric_and_deriv(eta, rvv_cur, variance_floor=vfloor)
        tot = (ale + epi_cur).clamp_min(1e-12)
        if robust:
            # Exact Student-t (nu=20) NLL matching the robust IRLS gradient 1 - 21*u/(20+u).
            nll_terms = torch.log(tot) + 21.0 * torch.log1p(e2_val / (20.0 * tot))
        else:
            nll_terms = torch.log(tot) + e2_val / tot
        loss = 0.5 * nll_terms.sum() + 0.5 * (pen_jv * tv.square()).sum()
        return float(loss.item()), d_ale, tot

    d_ale = torch.zeros(n_rows, dtype=torch.float64, device=y64.device)
    tot = torch.ones(n_rows, dtype=torch.float64, device=y64.device)
    for irls_it in range(4):
        # Initialization heuristic: use Student-t (nu=20) robust objective in early rounds.
        use_robust = irls_it < 2
        cur_loss, d_ale, tot = _var_obj(th_v, rvv_est, epi_est, e2_cur, robust=use_robust)
        for _ in range(3):
            r_i = d_ale / tot
            ratio = e2_cur / tot
            if use_robust:
                ratio = 21.0 * ratio / (20.0 + ratio)
            grad = 0.5 * _chunked_xt_y(des_v, r_i * (1.0 - ratio)) + pen_jv * th_v
            fw = (0.5 * r_i.square()).clamp_min(1e-6)
            h_gn = _chunked_xt_w_x(des_v, fw) + diag_pjv
            delta = _solve_spd_ridge(h_gn, grad)
            step = 1.0
            accepted = False
            for _ in range(5):
                cand = th_v - step * delta
                cand_loss, cand_da, cand_tot = _var_obj(
                    cand, rvv_est, epi_est, e2_cur, robust=use_robust
                )
                if cand_loss < cur_loss - 1e-9:
                    th_v, cur_loss, d_ale, tot = cand, cand_loss, cand_da, cand_tot
                    accepted = True
                    break
                step *= 0.5
            if not accepted or float(delta.norm().item()) < 1e-4:
                break

        prec_next = (1.0 / tot).clamp(max=50.0)
        th_m, e2_cur, gram_m_diag = _solve_mean(prec_next)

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

    return th_m, th_v, gram_m_diag


@torch.no_grad()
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
    allow_small_sample_fallback: bool = False,
) -> torch.Tensor:
    """Cross-fitted WSP-2 hidden circuit + alternating IRLS joint head initializer; returns OOF predictions."""
    from .model import PrecomputedInputs

    pre_in = cast("PrecomputedInputs | _StreamingPrecomputedInputs", pre)
    n_rows = int(y64.shape[0])
    overlap = _overlap_factor_from_config(config)
    purge = _purge_gap_from_config(config)
    vfloor = float(model.variance_floor)

    fold_specs, eff_folds = _build_purged_fold_specs(
        n_rows,
        n_folds=4,
        purge=purge,
        min_train_rows=4,
        allow_small_sample_fallback=allow_small_sample_fallback,
    )

    has_skip = model.summary_skip is not None and pre_in.summary_x is not None
    has_vov = model.vov_head is not None and pre_in.vov_x is not None
    s_x = pre_in.summary_x if has_skip and pre_in.summary_x is not None else None
    v_x = pre_in.vov_x if has_vov and pre_in.vov_x is not None else None
    ds = int(s_x.shape[1]) if s_x is not None else 0
    dv = int(v_x.shape[1]) if v_x is not None else 0

    base_dtype = pre_in.flat_bounded.dtype
    ones_base = torch.ones((n_rows, 1), dtype=base_dtype, device=y64.device)
    des_s = torch.cat((s_x, ones_base), dim=1) if s_x is not None else None
    v0_blocks: list[torch.Tensor] = []
    if s_x is not None:
        v0_blocks.append(s_x)
    if v_x is not None:
        v0_blocks.append(v_x)
    v0_blocks.append(ones_base)
    des_v0 = torch.cat(v0_blocks, dim=1)

    ov_s = min(overlap, 20.0)
    ov_v = min(overlap, 50.0)
    lam_grid_s = [max(1.0, c * ov_s * n_rows) for c in (0.001, 0.004, 0.015)]
    lam_grid_v = [max(2.0, c * ov_v * n_rows) for c in (0.004, 0.015, 0.04, 0.12)]

    # 1. Cross-fitted skip mean + precision weights per fold T_k (zero held-out label leakage).
    fold_bundles: list[
        tuple[
            tuple[int, int, int, int],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            float,
            float,
        ]
    ] = []
    fold_tr_indices: list[torch.Tensor] = []
    oof_s1_from_folds = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
    if eff_folds >= 2:
        for spec in fold_specs:
            a_k, b_k, la_k, rb_k = spec
            mask_k = _fold_train_mask(n_rows, la_k, rb_k, device=y64.device)
            tr_idx_k = torch.nonzero(mask_k, as_tuple=False).squeeze(1)
            fold_tr_indices.append(tr_idx_k)
            n_tr_k = int(tr_idx_k.shape[0])
            lam_grid_s_k = [max(1.0, c * ov_s * n_tr_k) for c in (0.001, 0.004, 0.015)]
            lam_grid_v_k = [max(2.0, c * ov_v * n_tr_k) for c in (0.004, 0.015, 0.04, 0.12)]
            lam_s_k, lam_v_k, wp_k, r_sk_k, z_v_k, th_v0_k, _, th_s_k = (
                _fit_skip_and_precision_on_subset(
                    des_s,
                    des_v0,
                    y64,
                    lam_grid_s=lam_grid_s_k,
                    lam_grid_v=lam_grid_v_k,
                    mean_ridge=mean_ridge,
                    vov_ridge=vov_ridge,
                    ov_s=ov_s,
                    vfloor=vfloor,
                    purge=purge,
                    allow_small_sample_fallback=True,
                    subset_indices=tr_idx_k,
                )
            )
            if des_s is not None and th_s_k is not None:
                oof_s1_from_folds[a_k:b_k] = _chunked_matvec(des_s[a_k:b_k], th_s_k)
            fold_bundles.append((spec, wp_k, r_sk_k, z_v_k, th_v0_k, lam_s_k, lam_v_k))

    lam_s, lam_v, w_prec, r_skip, z_var_full, th_v0, z_var0_full, _ = (
        _fit_skip_and_precision_on_subset(
            des_s,
            des_v0,
            y64,
            lam_grid_s=lam_grid_s,
            lam_grid_v=lam_grid_v,
            mean_ridge=mean_ridge,
            vov_ridge=vov_ridge,
            ov_s=ov_s,
            vfloor=vfloor,
            purge=purge,
            allow_small_sample_fallback=allow_small_sample_fallback,
            subset_indices=None,
        )
    )
    if eff_folds >= 2 and des_s is not None:
        r_oof = y64 - oof_s1_from_folds
        z_var = torch.log(r_oof.square().clamp_min(1e-4)) + _LOG_CHI2_1_OFFSET
    else:
        z_var = z_var_full if des_s is not None else z_var0_full

    # 2. Supervised PLS + domain + Deterministic-SWIM + Block-OMP hidden layers (full + folds).
    h_pen_raw, h_var, cur_in_used, fold_acts = _compile_wsp2_hidden_layers(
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
        overlap_factor=overlap,
        purge=purge,
        ret_idx=ret_idx,
        high_idx=high_idx,
        low_idx=low_idx,
        max_active_neurons=max_active_neurons,
        use_swim=use_swim,
        fold_bundles=fold_bundles,
        allow_small_sample_fallback=allow_small_sample_fallback,
    )
    dh = int(h_pen_raw.shape[1])

    def _select_mlp_ridge(
        des_cv: torch.Tensor,
        y_cv: torch.Tensor,
        wp_cv: torch.Tensor,
        lam_s_val: float,
        fb_flag: bool,
    ) -> float:
        if mlp_ridge is not None:
            return float(mlp_ridge)
        n_cv = int(y_cv.shape[0])
        lam_mlp_grid = [max(5.0, c * ov_s * n_cv) for c in (0.005, 0.02, 0.08, 0.30)]
        specs_cv, folds_cv = _build_purged_fold_specs(
            n_cv,
            n_folds=4,
            purge=purge,
            min_train_rows=4,
            allow_small_sample_fallback=fb_flag,
        )
        if folds_cv == 1:
            return lam_mlp_grid[0]
        del specs_cv
        fold_bounds_cv, fold_stats_cv, _, _ = _purged_fold_train_stats(
            des_cv,
            y_cv,
            wp_cv,
            n_folds=folds_cv,
            purge=purge,
            allow_small_sample_fallback=fb_flag,
        )
        best_mse = float("inf")
        best_lam = lam_mlp_grid[0]
        for l_cand in lam_mlp_grid:
            pen_parts_cv: list[torch.Tensor] = []
            if s_x is not None:
                pen_parts_cv.append(
                    torch.full((ds,), lam_s_val, dtype=torch.float64, device=y64.device)
                )
            pen_parts_cv.append(torch.full((dh,), l_cand, dtype=torch.float64, device=y64.device))
            pen_parts_cv.append(torch.tensor([1e-4], dtype=torch.float64, device=y64.device))
            dp_cv = torch.diag(torch.cat(pen_parts_cv))
            se_cv = 0.0
            tw_cv = 0.0
            for (a, b), (g_tr_cv, r_tr_cv) in zip(fold_bounds_cv, fold_stats_cv, strict=True):
                th_cv = _solve_spd_ridge(g_tr_cv + dp_cv, r_tr_cv)
                err_cv = y_cv[a:b] - _chunked_matvec(des_cv[a:b], th_cv)
                se_cv += float((wp_cv[a:b] * err_cv.square()).sum().item())
                tw_cv += float(wp_cv[a:b].sum().item())
            mse_cv = se_cv / max(tw_cv, 1e-12)
            if mse_cv < best_mse:
                best_mse = mse_cv
                best_lam = float(l_cand)
        return best_lam

    def _build_head_designs(
        s_sub: torch.Tensor | None,
        v_sub: torch.Tensor | None,
        h_feat_sub: torch.Tensor,
        lam_s_val: float,
        lam_v_val: float,
        lam_mlp_val: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ones_sub = torch.ones((int(h_feat_sub.shape[0]), 1), dtype=base_dtype, device=y64.device)
        m_blocks: list[torch.Tensor] = []
        pen_m_parts: list[torch.Tensor] = []
        if s_sub is not None:
            m_blocks.append(s_sub)
            pen_m_parts.append(torch.full((ds,), lam_s_val, dtype=torch.float64, device=y64.device))
        m_blocks.append(h_feat_sub)
        pen_m_parts.append(torch.full((dh,), lam_mlp_val, dtype=torch.float64, device=y64.device))
        m_blocks.append(ones_sub)
        pen_m_parts.append(torch.tensor([1e-4], dtype=torch.float64, device=y64.device))
        des_m_out = torch.cat(m_blocks, dim=1)
        pen_jm_out = torch.cat(pen_m_parts)

        v_blocks: list[torch.Tensor] = []
        pen_v_parts: list[torch.Tensor] = []
        if s_sub is not None:
            v_blocks.append(s_sub)
            pen_v_parts.append(torch.full((ds,), lam_v_val, dtype=torch.float64, device=y64.device))
        if v_sub is not None:
            v_blocks.append(v_sub)
            pen_v_parts.append(torch.full((dv,), lam_v_val, dtype=torch.float64, device=y64.device))
        v_blocks.append(h_feat_sub)
        pen_v_parts.append(
            torch.full(
                (dh,),
                4.0 * lam_v_val if (has_skip or has_vov) else lam_v_val,
                dtype=torch.float64,
                device=y64.device,
            )
        )
        v_blocks.append(ones_sub)
        pen_v_parts.append(torch.tensor([0.25], dtype=torch.float64, device=y64.device))
        des_v_out = torch.cat(v_blocks, dim=1)
        pen_jv_out = torch.cat(pen_v_parts)
        return des_m_out, des_v_out, pen_jm_out, pen_jv_out

    # 3a. Cross-fit Joint Head IRLS strictly inside each fold T_k -> uncontaminated oof_pred[I_k].
    oof_pred = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
    e2_oof_genuine: torch.Tensor | None = None
    if eff_folds >= 2:
        for k_idx, ((a_k, b_k, _, _), wp_k, _, _, th_v0_k, lam_s_k, lam_v_k) in enumerate(
            fold_bundles
        ):
            tr_idx_k = fold_tr_indices[k_idx]
            h_pen_k, h_var_k = fold_acts[k_idx]
            h_tr_raw = h_pen_k[tr_idx_k]
            h_mean_k, _ = _chunked_mean_std(h_tr_raw)
            h_feat_tr_k = (h_tr_raw.to(dtype=torch.float64) - h_mean_k).to(dtype=base_dtype)
            h_feat_val_k = (h_pen_k[a_k:b_k].to(dtype=torch.float64) - h_mean_k).to(
                dtype=base_dtype
            )

            s_tr_k = None if s_x is None else s_x[tr_idx_k]
            v_tr_k = None if v_x is None else v_x[tr_idx_k]
            y_tr_k = y64[tr_idx_k]
            wp_tr_k = wp_k[tr_idx_k]
            h_var_tr_k = None if h_var_k is None else h_var_k[tr_idx_k]

            ones_tr_k = torch.ones((int(tr_idx_k.shape[0]), 1), dtype=base_dtype, device=y64.device)
            cv_blocks_k = ([s_tr_k] if s_tr_k is not None else []) + [h_feat_tr_k, ones_tr_k]
            lam_mlp_k = _select_mlp_ridge(
                torch.cat(cv_blocks_k, dim=1), y_tr_k, wp_tr_k, lam_s_k, True
            )
            des_m_tr_k, des_v_tr_k, pen_jm_k, pen_jv_k = _build_head_designs(
                s_tr_k, v_tr_k, h_feat_tr_k, lam_s_k, lam_v_k, lam_mlp_k
            )
            th_m_k, _, _ = _run_joint_head_irls(
                des_m_tr_k,
                des_v_tr_k,
                y_tr_k,
                wp_tr_k,
                pen_jm=pen_jm_k,
                pen_jv=pen_jv_k,
                th_v0=th_v0_k,
                h_var=h_var_tr_k,
                ds=ds,
                dv=dv,
                dh=dh,
                vfloor=vfloor,
                e2_oof_fixed=None,
                purge=purge,
                n_folds_inner=1,
                allow_small_sample_fallback=True,
            )

            ones_val_k = torch.ones((b_k - a_k, 1), dtype=base_dtype, device=y64.device)
            val_blocks_k = ([s_x[a_k:b_k]] if s_x is not None else []) + [h_feat_val_k, ones_val_k]
            des_m_val_k = torch.cat(val_blocks_k, dim=1)
            oof_pred[a_k:b_k] = _chunked_matvec(des_m_val_k, th_m_k)
        e2_oof_genuine = (y64 - oof_pred).square()

    # 3b. Final full-data Joint Head IRLS using genuine uncontaminated OOF variance targets e2_oof.
    h_mean, _ = _chunked_mean_std(h_pen_raw)
    h_feat = (h_pen_raw.to(dtype=torch.float64) - h_mean).to(dtype=base_dtype)
    cv_blocks_full = ([s_x] if s_x is not None else []) + [h_feat, ones_base]
    lam_mlp_m = _select_mlp_ridge(
        torch.cat(cv_blocks_full, dim=1),
        y64,
        w_prec,
        lam_s,
        allow_small_sample_fallback,
    )
    des_m, des_v, pen_jm, pen_jv = _build_head_designs(s_x, v_x, h_feat, lam_s, lam_v, lam_mlp_m)
    th_m, th_v, gram_m_diag = _run_joint_head_irls(
        des_m,
        des_v,
        y64,
        w_prec,
        pen_jm=pen_jm,
        pen_jv=pen_jv,
        th_v0=th_v0,
        h_var=h_var,
        ds=ds,
        dv=dv,
        dh=dh,
        vfloor=vfloor,
        e2_oof_fixed=e2_oof_genuine,
        purge=purge,
        n_folds_inner=eff_folds,
        allow_small_sample_fallback=allow_small_sample_fallback,
    )
    if e2_oof_genuine is None:
        oof_pred = _chunked_matvec(des_m, th_m)

    # 4. Final Laplace / Fisher posterior stds and write-back into head modules.
    std_m = torch.rsqrt((gram_m_diag + pen_jm).clamp_min(1e-8))
    eta_f = _chunked_matvec(des_v, th_v).clamp(-15.0, 15.0)
    ale_f, d_ale_f = _lognormal_aleatoric_and_deriv(
        eta_f, torch.zeros(n_rows, dtype=torch.float64, device=y64.device), variance_floor=vfloor
    )
    ri_f = d_ale_f / ale_f.clamp_min(1e-12)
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

    # Initialization heuristic: enforce minimum outgoing L2/SNR floor on active penultimate units.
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
    return oof_pred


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
    method: Literal["wsp2"] = "wsp2",
    use_swim: bool = True,
    num_static_features: int | None = None,
    normalize_inputs: Callable[[np.ndarray], np.ndarray] | None = None,
    normalize_static: Callable[[np.ndarray], np.ndarray] | None = None,
    allow_small_sample_fallback: bool = False,
) -> BayesianReturnModel:
    """Initialize BNN weights analytically via WSP-2 cross-fitted initialization (no backprop).

    Uses purged chronological K-fold cross-fitting to estimate uncontaminated out-of-fold
    variance targets alongside supervised PLS, Deterministic-SWIM, Block-OMP, and
    Empirical-Bayes IRLS with initialization heuristics (robust residual ratio clipping
    and outgoing connectivity/SNR floors).
    """
    if method != "wsp2":
        raise ValueError(f"method must be 'wsp2', got {method!r}")
    if (
        (mean_ridge is not None and mean_ridge <= 0.0)
        or (mlp_ridge is not None and mlp_ridge <= 0.0)
        or vov_ridge <= 0.0
    ):
        raise ValueError("ridge penalties must be positive")
    if max_active_neurons is not None and max_active_neurons <= 0:
        raise ValueError("max_active_neurons must be positive")
    if normalize_inputs is None and normalize_static is not None:
        raise ValueError("normalize_static requires normalize_inputs")

    if normalize_inputs is None:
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
            num_static_features=num_static_features,
        )
        model = _build_model_from_config(mcfg)
        model.eval()

        feat_names = _infer_feature_names(mcfg.dynamic_features, feature_names)
        _infer_static_names(mcfg.static_features, static_names, config)
        ret_idx, high_idx, low_idx = _find_return_feature_indices(feat_names)

        model.fit_summary_whitening(win_t, static_t)
        pre: object = model.precompute_inputs(win_t, static_t)
    else:
        raw_win: torch.Tensor | np.ndarray = (
            window_x if isinstance(window_x, (torch.Tensor, np.ndarray)) else np.asarray(window_x)
        )
        raw_static: torch.Tensor | np.ndarray | None = (
            None
            if static_x is None
            else (
                static_x
                if isinstance(static_x, (torch.Tensor, np.ndarray))
                else np.asarray(static_x)
            )
        )
        mcfg = _resolve_model_config(
            raw_win,
            raw_static,
            config,
            hidden_sizes=hidden_sizes,
            use_summary_skip=use_summary_skip,
            stein_alpha=stein_alpha,
            input_leak=input_leak,
            prior_std=prior_std,
            std_floor=std_floor,
            variance_floor=variance_floor,
            num_static_features=num_static_features,
        )
        y64 = _validate_target_vector(
            y,
            int(raw_win.shape[0]),
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        model = _build_model_from_config(mcfg)
        model.eval()

        feat_names = _infer_feature_names(mcfg.dynamic_features, feature_names)
        _infer_static_names(mcfg.static_features, static_names, config)
        ret_idx, high_idx, low_idx = _find_return_feature_indices(feat_names)

        raw_source = _RawNormalizedWindowSource(
            raw_win,
            raw_static,
            normalize_inputs=normalize_inputs,
            normalize_static=normalize_static,
            chunk_size=_CHUNK_ROWS,
        )
        pre = _prepare_streaming_wsp2_inputs(model, raw_source)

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
        allow_small_sample_fallback=allow_small_sample_fallback,
    )
    _sync_model(model)
    model.validate()
    return model


@torch.no_grad()
def _lognormal_aleatoric_and_deriv(
    raw_var_mean: torch.Tensor,
    raw_var_variance: torch.Tensor,
    *,
    variance_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Hermite E[sigma_ale^2] and d/d(raw_var_mean) E[sigma_ale^2], matching probability.py."""
    from .probability import _safe_sqrt

    rm = raw_var_mean.to(dtype=torch.float64)
    rv = raw_var_variance.to(dtype=torch.float64).clamp_min(0.0)
    if not bool(torch.any(rv > 0.0).item()):
        sig = torch.sigmoid(rm)
        ale_core = torch.exp(LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * sig)
        ale = ale_core + float(variance_floor)
        d_ale = LOG_VARIANCE_RANGE * sig * (1.0 - sig) * ale_core
        return ale, d_ale
    try:
        z_nodes, w_nodes = _gh_standard_normal_rule(20, rm.device, torch.float64)
    except ValueError:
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


__all__ = [
    "LayerWeightAudit",
    "WeightAuditReport",
    "audit_model_weights",
    "compile_analytical_weights",
]
