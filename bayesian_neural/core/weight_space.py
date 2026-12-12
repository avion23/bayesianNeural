"""Weight-Space Programming (WSP) for analytical diagonal-PFP Bayesian neural networks.

Treats raw neural network parameters as transparent, inspectable, programmable
code:
- ``audit_model_weights`` (WSP-Audit): inspects SVD rank, neuron/weight SNR,
  KL decomposition, VoV slopes, and channel attributions.
- ``compile_analytical_weights`` (WSP-2): analytical supervised PLS +
  Deterministic-SWIM + Block-OMP + Empirical-Bayes IRLS weight-space
  compilation (zero backprop/epochs).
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
_gh_standard_normal_rule(11, torch.device("cpu"), torch.float32)
_gh_standard_normal_rule(11, torch.device("cpu"), torch.float64)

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

        fb_sum_x.add_(fb_c.sum(dim=0, dtype=torch.float64))
        fb_sum_sq.add_((fb_c * fb_c).sum(dim=0, dtype=torch.float64))
        del typed_win, typed_stat, bounded_win, bounded_stat, fb_c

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
    """Compute float64 X^T vec in cache-sized chunks without full float64 copy of x_mat."""
    n_rows = x_mat.shape[0]
    if x_mat.dtype == torch.float64 or n_rows <= chunk_size:
        return x_mat.to(dtype=torch.float64).T @ vec.to(dtype=torch.float64)
    acc = torch.zeros(x_mat.shape[1], dtype=torch.float64, device=x_mat.device)
    v_cast = vec.to(dtype=x_mat.dtype)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        acc.add_((x_mat[start:end].T @ v_cast[start:end]).to(dtype=torch.float64))
    return acc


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


def _build_sparse_pls_candidates(
    x_mat: torch.Tensor | _StreamingFlatSource,
    targets: Sequence[tuple[torch.Tensor, int, int]],
    weights: torch.Tensor,
    *,
    shifts: tuple[float, ...] = (0.0, 1.25, -1.25),
    scale: float = 1.15,
    chunk_size: int = _CHUNK_ROWS,
) -> list[tuple[torch.Tensor, float, float]]:
    """Build sparse supervised PLS candidate directions with zero-copy chunked BLAS."""
    n_rows, n_cols = _source_shape(x_mat)
    x_mean, x_std = _source_mean_std(x_mat, chunk_size=chunk_size)
    inv_std = x_std

    if isinstance(x_mat, torch.Tensor):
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

    # Streaming mode: batch active targets per component step so each chunk is normalized once per step.
    t_res_list = [(tgt - tgt.mean()).clone() for tgt, _, _ in targets]
    per_target_cands: list[list[tuple[torch.Tensor, float, float]]] = [[] for _ in targets]
    active = [n_comp > 0 for _, n_comp, _ in targets]
    max_comp = max((n_comp for _, n_comp, _ in targets), default=0)

    for comp in range(max_comp):
        active_ids = [i for i, (_, n_comp, _) in enumerate(targets) if active[i] and comp < n_comp]
        if not active_ids:
            break
        wt_list = [weights * t_res_list[i] for i in active_ids]
        xt_wt_list = [
            torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device) for _ in active_ids
        ]
        for start, end, fb_c in x_mat.iter_chunks(chunk_size):
            if n_rows <= chunk_size:
                fb_64_t = fb_c.to(dtype=torch.float64).T
                for j, wt_j in enumerate(wt_list):
                    xt_wt_list[j].add_(fb_64_t @ wt_j[start:end])
            else:
                fb_t = fb_c.T
                for j, wt_j in enumerate(wt_list):
                    xt_wt_list[j].add_(
                        (fb_t @ wt_j[start:end].to(dtype=fb_c.dtype)).to(dtype=torch.float64)
                    )

        need_pred: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        for j, t_idx in enumerate(active_ids):
            _, n_comp, k_sparse = targets[t_idx]
            wt = wt_list[j]
            corr = (xt_wt_list[j] - x_mean * float(wt.sum().item())) / x_std
            k_eff = min(max(k_sparse, 1), n_cols)
            top_idx = torch.topk(corr.abs(), k_eff).indices
            c_top = corr[top_idx]
            c_norm = float(c_top.norm().item())
            if c_norm <= 1e-12:
                active[t_idx] = False
                continue
            w_unit_sub = c_top / c_norm
            w_raw = torch.zeros(n_cols, dtype=torch.float64, device=x_mat.device)
            w_raw[top_idx] = w_unit_sub / inv_std[top_idx]
            if float(w_raw.norm().item()) > 1e-12:
                for shift in shifts:
                    per_target_cands[t_idx].append((w_raw, float(shift), float(scale)))
            if comp + 1 < n_comp:
                need_pred.append((t_idx, top_idx, w_unit_sub))

        if need_pred:
            preds = [
                torch.empty(n_rows, dtype=torch.float64, device=x_mat.device) for _ in need_pred
            ]
            for start, end, fb_c in x_mat.iter_chunks(chunk_size):
                for p_idx, (_, top_idx, w_unit_sub) in enumerate(need_pred):
                    x_sub = fb_c[:, top_idx].to(dtype=torch.float64)
                    preds[p_idx][start:end] = (
                        (x_sub - x_mean[top_idx]) / x_std[top_idx]
                    ) @ w_unit_sub
            for p_idx, (t_idx, _, _) in enumerate(need_pred):
                pred = preds[p_idx]
                pred_norm = float((pred * pred * weights).sum().item())
                if pred_norm > 1e-12:
                    proj_coef = float((t_res_list[t_idx] * pred * weights).sum().item()) / pred_norm
                    t_res_list[t_idx] = t_res_list[t_idx] - proj_coef * pred

    return [cand for tc in per_target_cands for cand in tc]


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Append deterministic-SWIM steepness-pair neurons (zero RNG / zero MC)."""
    n_rows, n_cols = _source_shape(x_mat)
    if n_rows < 4 or n_cols < 1:
        return w_eff, b_eff, None, None

    x_mean, x_std = _source_mean_std(x_mat)
    step = max(1, n_rows // pool_size)
    idx_pool = torch.arange(0, n_rows, step, dtype=torch.long, device=x_mat.device)[:pool_size]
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
) -> tuple[
    list[tuple[int, int]],
    list[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
    torch.Tensor,
]:
    """Compute purged fold training ``(X^T W X, X^T W y)`` and full totals for blocked CV."""
    n_rows = int(design.shape[0])
    bounds = [int(round(i * n_rows / n_folds)) for i in range(n_folds + 1)]
    wy = weights * target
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

    min_tr = max(4, min(16, n_rows // 8))
    max_safe_purge = max(n_rows // (n_folds * 3), 0)
    fold_bounds: list[tuple[int, int]] = []
    fold_stats: list[tuple[torch.Tensor, torch.Tensor]] = []
    for k in range(n_folds):
        a, b = bounds[k], bounds[k + 1]
        fold_bounds.append((a, b))
        la = max(0, a - purge)
        rb = min(n_rows, b + purge)
        eff_purge = purge if (n_rows - (rb - la)) >= min_tr else min(purge, max_safe_purge)
        la = max(0, a - eff_purge)
        rb = min(n_rows, b + eff_purge)
        if (n_rows - (rb - la)) < 4:
            la, rb = a, b
        if eff_purge > n_rows // 6:
            tr_mask = torch.ones(n_rows, dtype=torch.bool, device=design.device)
            tr_mask[la:rb] = False
            g_tr = _chunked_xt_w_x(design[tr_mask], weights[tr_mask])
            r_tr = _chunked_xt_y(design[tr_mask], wy[tr_mask])
        else:
            g_tr = g_tot - g_folds[k]
            r_tr = r_tot - r_folds[k]
            if la < a:
                g_tr = g_tr - _chunked_xt_w_x(design[la:a], weights[la:a])
                r_tr = r_tr - _chunked_xt_y(design[la:a], wy[la:a])
            if b < rb:
                g_tr = g_tr - _chunked_xt_w_x(design[b:rb], weights[b:rb])
                r_tr = r_tr - _chunked_xt_y(design[b:rb], wy[b:rb])
        fold_stats.append((0.5 * (g_tr + g_tr.T), r_tr))
    return fold_bounds, fold_stats, g_tot, r_tot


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
    """Single-GEMM / chunked projection + chunked float64 NPN weighted Block-OMP dual-target selector."""
    n_rows, n_cols = _source_shape(x_mat)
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
    w_base_t = w_mat.T.to(dtype=x_mat.dtype)
    if isinstance(x_mat, torch.Tensor) and n_rows <= chunk_size:
        proj_base: torch.Tensor | None = x_mat @ w_base_t
        p_mean, p_std = _chunked_mean_std(proj_base, chunk_size=chunk_size)
    else:
        proj_base = None
        sum_p = torch.zeros(w_mat.shape[0], dtype=torch.float64, device=x_mat.device)
        sum_sq_p = torch.zeros(w_mat.shape[0], dtype=torch.float64, device=x_mat.device)
        for _, _, x_chunk in _source_iter_chunks(x_mat, chunk_size):
            p_chunk = x_chunk @ w_base_t
            sum_p.add_(p_chunk.sum(dim=0, dtype=torch.float64))
            sum_sq_p.add_((p_chunk * p_chunk).sum(dim=0, dtype=torch.float64))
        inv_n = 1.0 / float(max(n_rows, 1))
        p_mean = sum_p * inv_n
        p_var = (sum_sq_p * inv_n - p_mean.square()).clamp_min(0.0)
        p_std = torch.sqrt(p_var).clamp_min(1e-2)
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

    n_cands = int(w_eff.shape[0])
    n_base = int(w_mat.shape[0])
    proj_extra = (
        None
        if (w_swim is None or proj_base is None or not isinstance(x_mat, torch.Tensor))
        else (x_mat @ w_swim.T.to(dtype=x_mat.dtype))
    )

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

    use_f32_npn = x_mat.dtype != torch.float64 and n_rows > chunk_size
    w_eff_t_c = w_eff.T.to(dtype=x_mat.dtype) if proj_base is None else None
    b_eff_c = b_eff.to(dtype=x_mat.dtype) if proj_base is None else None
    w_eff_t64 = w_eff.T if (proj_base is None and not use_f32_npn) else None

    for start, end, x_chunk in _source_iter_chunks(x_mat, chunk_size):
        if proj_base is not None:
            z_chunk = torch.empty((end - start, n_cands), dtype=torch.float64, device=x_mat.device)
            z_chunk[:, :n_base] = (
                proj_base[start:end].to(dtype=torch.float64) * gains + b_eff[:n_base]
            )
            if proj_extra is not None and b_swim is not None:
                z_chunk[:, n_base:] = proj_extra[start:end].to(dtype=torch.float64) + b_swim
            phi_chunk, _ = npn_moments(z_chunk, None, alpha=alpha)
        elif use_f32_npn:
            assert w_eff_t_c is not None and b_eff_c is not None
            z_chunk32 = x_chunk @ w_eff_t_c + b_eff_c
            phi32, _ = npn_moments(z_chunk32, None, alpha=alpha)
            phi_chunk = phi32.to(dtype=torch.float64)
        else:
            assert w_eff_t64 is not None
            z_chunk = x_chunk.to(dtype=torch.float64) @ w_eff_t64 + b_eff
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
        x_mean, _ = _source_mean_std(x_mat, chunk_size=chunk_size)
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
    overlap_factor: float = 1.0,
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

    purge = max(0, int(round(overlap_factor)) - 1)
    n_folds = 4 if n_rows >= 32 else 1
    if n_folds == 1:
        g_all = _chunked_xt_w_x(des_m, weights)
        chol_m = torch.linalg.cholesky(g_all + diag_pm)
        th_m = torch.cholesky_solve(_chunked_xt_y(des_m, weights * y64).unsqueeze(-1), chol_m)
        th_m = th_m.squeeze(-1)
        oof_m = _chunked_matvec(des_m, th_m)
    else:
        fold_bounds, fold_stats, g_t, r_t = _purged_fold_train_stats(
            des_m, y64, weights, n_folds=n_folds, purge=purge
        )
        oof_m = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
        for (a, b), (g_tr, r_tr) in zip(fold_bounds, fold_stats, strict=True):
            ch_k = torch.linalg.cholesky(g_tr + diag_pm)
            th_k = torch.cholesky_solve(r_tr.unsqueeze(-1), ch_k).squeeze(-1)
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

    cur_act: torch.Tensor | _StreamingFlatSource = flat_bounded
    cur_var: torch.Tensor | None = None
    _, cur_in_used = _source_shape(flat_bounded)

    for l_idx in range(num_bnn - 1):
        layer_l = cast(BayesianLinear, model.bnn_layers[l_idx])
        h_l = layer_l.out_features
        cap_l = h_l if max_active_neurons is None else min(h_l, max_active_neurons)

        if l_idx == 0:
            x_in = flat_bounded
            n_rows, in_dim = _source_shape(x_in)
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

        assert isinstance(cur_act, torch.Tensor)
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
            overlap_factor=overlap_factor,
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

        assert isinstance(cur_act, torch.Tensor)
        cur_in_used = _program_wsp2_hidden_layer(layer_l, w_sel_l, b_sel_l)
        z_mean, z_v = layer_l.forward_moments(cur_act, cur_var)
        cur_act, cur_var = model.activation.forward_moments(z_mean, z_v)

    assert isinstance(cur_act, torch.Tensor)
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

    pre_in = cast("PrecomputedInputs | _StreamingPrecomputedInputs", pre)
    n_rows = int(y64.shape[0])
    overlap = _overlap_factor_from_config(config)
    eff_h = max(1, int(math.ceil(overlap)))
    purge = max(0, int(round(overlap)) - 1)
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
        overlap_factor=overlap,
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
            fold_bounds_cv, fold_stats_cv, _, _ = _purged_fold_train_stats(
                des_cv, y64, w_prec, n_folds=n_folds, purge=purge
            )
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
                for (a, b), (g_tr_cv, r_tr_cv) in zip(fold_bounds_cv, fold_stats_cv, strict=True):
                    ch_cv = torch.linalg.cholesky(g_tr_cv + dp_cv)
                    th_cv = torch.cholesky_solve(r_tr_cv.unsqueeze(-1), ch_cv).squeeze(-1)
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
        fold_bounds, fold_stats, g_t, r_t = _purged_fold_train_stats(
            des_m, y64, wp, n_folds=n_folds, purge=purge
        )
        oof = torch.empty(n_rows, dtype=torch.float64, device=y64.device)
        for (a, b), (g_tr, r_tr) in zip(fold_bounds, fold_stats, strict=True):
            ch_k = torch.linalg.cholesky(g_tr + diag_pjm)
            th_k = torch.cholesky_solve(r_tr.unsqueeze(-1), ch_k).squeeze(-1)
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
    method: Literal["wsp2"] = "wsp2",
    use_swim: bool = True,
    num_static_features: int | None = None,
    normalize_inputs: Callable[[np.ndarray], np.ndarray] | None = None,
    normalize_static: Callable[[np.ndarray], np.ndarray] | None = None,
) -> BayesianReturnModel:
    """Compile weights analytically via WSP-2 (supervised PLS+OMP+SWIM + EB)."""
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


__all__ = [
    "LayerWeightAudit",
    "WeightAuditReport",
    "audit_model_weights",
    "compile_analytical_weights",
]
