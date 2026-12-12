"""Training loop, validation selection, and metrics for the MLX backend."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .kernels import (
    _INPUT_SOFT_CLIP,
    _INV_SQRT_2,
    _INV_SQRT_2PI,
    _INV_SQRT_PI,
    _LOG_TWO_PI,
    _LOSS_MODES,
    _OPTIMIZERS,
    _require_mlx,
    _resolve_stream,
    _skip_source,
    _softplus,
    _summary_features_mx,
)
from .model import (
    _EB_BURNIN_EPOCHS,
    _RHO_UPDATE_MODES,
    MlxBNN,
    MlxModelConfig,
    MlxPrecomputedInputs,
)

_SHUFFLE_EPOCH_STRIDE = 1_000_003
_STREAMING_CHUNK_SIZE = 16384


@dataclass(frozen=True, slots=True)
class MlxTrainingResult:
    """Result summary from MLX training, mirroring CPU/PyTorch metrics."""

    model: MlxBNN
    best_epoch: int
    best_val_score: float
    duration_seconds: float
    train_seconds: float
    eval_seconds: float
    epochs_ran: int
    history: tuple[dict[str, float], ...]
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    validation_predictions: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    test_predictions: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _train_ranges(count: int, size: int) -> Iterable[tuple[int, int]]:
    """Mini-batch ranges merging any tiny trailing remainder (< size // 2)."""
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


def _predictive_nll_np(mean: np.ndarray, total_var: np.ndarray, target: np.ndarray) -> float:
    m = mean.astype(np.float64, copy=False)
    v = np.maximum(total_var.astype(np.float64, copy=False), np.finfo(np.float64).tiny)
    t = target.astype(np.float64, copy=False)
    diff = t - m
    return float(0.5 * np.mean(_LOG_TWO_PI + np.log(v) + (diff * diff) / v))


def _predictive_crps_np(mean: np.ndarray, total_var: np.ndarray, target: np.ndarray) -> float:
    from scipy.special import erf  # type: ignore[import-untyped]

    m = mean.astype(np.float64, copy=False)
    s = np.sqrt(np.maximum(total_var.astype(np.float64, copy=False), np.finfo(np.float64).tiny))
    t = target.astype(np.float64, copy=False)
    z = (t - m) / s
    pdf = np.exp(-0.5 * z * z) * _INV_SQRT_2PI
    cdf = 0.5 * (1.0 + erf(z * _INV_SQRT_2))
    return float(np.mean(s * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - _INV_SQRT_PI)))


def _eval_split_metrics(
    mean: np.ndarray,
    ale_var: np.ndarray,
    epi_var: np.ndarray,
    tot_var: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    nll = _predictive_nll_np(mean, tot_var, target)
    m64 = mean.astype(np.float64, copy=False)
    t64 = target.astype(np.float64, copy=False)
    corr = 0.0
    if np.std(m64) > 1e-12 and np.std(t64) > 1e-12:
        corr = float(np.nan_to_num(np.corrcoef(m64, t64)[0, 1]))
    rmse = float(np.sqrt(np.mean((t64 - m64) ** 2)))
    return {
        "nll_normalized": nll,
        "correlation": corr,
        "rmse_normalized": rmse,
        "mean_aleatoric_var": float(np.mean(ale_var)),
        "mean_epistemic_var": float(np.mean(epi_var)),
    }


def _score_selection_mx(
    model: MlxBNN,
    pre_sel: MlxPrecomputedInputs,
    dev_sel_target: Any,
    eval_batch_size: int,
    *,
    loss_mode: str,
    hybrid_crps_weight: float = 0.5,
    device: str,
) -> tuple[float, float]:
    """Compute validation NLL and loss-matched selection score via compiled MLX graph."""
    mx = model.mx
    total = int(pre_sel.flat_bounded.shape[0])
    stream = _resolve_stream(mx, device, batch_size=total)
    device_key = "cpu" if stream == mx.cpu else "gpu"
    cache_tup = model._get_eval_cache_tuple()
    eval_fn = model._get_compiled_eval_selection(
        loss_mode=loss_mode,
        hybrid_crps_weight=hybrid_crps_weight,
        device_key=device_key,
    )
    nll_sum = mx.array(0.0, dtype=mx.float32)
    sel_sum = mx.array(0.0, dtype=mx.float32)
    with mx.stream(stream):
        for start in range(0, total, eval_batch_size):
            end = min(total, start + eval_batch_size)
            bp = pre_sel.slice_batch(start, end)
            b_nll, b_sel = eval_fn(
                cache_tup,
                bp.flat_bounded,
                bp.summary_x,
                bp.vov_x,
                dev_sel_target[start:end],
            )
            nll_sum = nll_sum + b_nll
            sel_sum = sel_sum + b_sel
    mx.eval(nll_sum, sel_sum)
    inv_total = 1.0 / float(total)
    return float(nll_sum.item()) * inv_total, float(sel_sum.item()) * inv_total


def _validate_train_mlx_args(
    *,
    loss_mode: str,
    optimizer: str,
    hybrid_crps_weight: float,
    skip_mu_lr_scale: float,
    rho_lr_scale: float,
    muon_lr_scale: float,
    eb_burnin_epochs: int,
    eb_prior_floor: float,
    free_bits_per_neuron: float,
    rho_update_mode: str = "ngvi_corrected",
) -> None:
    if loss_mode not in _LOSS_MODES:
        raise ValueError(f"loss_mode must be one of: {', '.join(_LOSS_MODES)}")
    if optimizer not in _OPTIMIZERS:
        raise ValueError(f"optimizer must be one of: {', '.join(_OPTIMIZERS)}")
    if rho_update_mode not in _RHO_UPDATE_MODES:
        raise ValueError(f"rho_update_mode must be one of: {', '.join(_RHO_UPDATE_MODES)}")
    if not math.isfinite(hybrid_crps_weight) or not 0.0 <= hybrid_crps_weight <= 1.0:
        raise ValueError("hybrid_crps_weight must be finite and in [0, 1]")
    if not math.isfinite(skip_mu_lr_scale) or skip_mu_lr_scale <= 0.0:
        raise ValueError("skip_mu_lr_scale must be positive and finite")
    if not math.isfinite(rho_lr_scale) or rho_lr_scale <= 0.0:
        raise ValueError("rho_lr_scale must be positive and finite")
    if not math.isfinite(muon_lr_scale) or muon_lr_scale <= 0.0:
        raise ValueError("muon_lr_scale must be positive and finite")
    if eb_burnin_epochs < 0:
        raise ValueError("eb_burnin_epochs must be non-negative")
    if not math.isfinite(eb_prior_floor) or eb_prior_floor < 0.0:
        raise ValueError("eb_prior_floor must be non-negative and finite")
    if not math.isfinite(free_bits_per_neuron) or free_bits_per_neuron < 0.0:
        raise ValueError("free_bits_per_neuron must be non-negative and finite")


def _normalize_static_slice(
    static: np.ndarray | None,
    start: int,
    end: int,
    *,
    normalize_static: Callable[[np.ndarray], np.ndarray] | None,
) -> np.ndarray | None:
    if static is None or static.shape[1] == 0:
        return None
    s_raw = static[start:end]
    if normalize_static is not None:
        return np.asarray(normalize_static(s_raw), dtype=np.float32)
    return np.asarray(s_raw, dtype=np.float32)


def _fit_summary_whitening_streaming(
    model: MlxBNN,
    train_win: np.ndarray,
    train_static: np.ndarray | None,
    *,
    normalize_inputs: Callable[[np.ndarray], np.ndarray],
    normalize_static: Callable[[np.ndarray], np.ndarray] | None,
    reg: float = 1e-3,
    chunk_size: int = _STREAMING_CHUNK_SIZE,
) -> None:
    """Fit centered ZCA Mahalanobis whitening over chunked normalized slices (float64 cov)."""
    if not model.config.use_summary_skip:
        return
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    n_rows = len(train_win)
    if n_rows < 2:
        return
    has_static = train_static is not None and train_static.shape[1] > 0
    if model.config.num_static_features > 0 and not has_static:
        raise ValueError(
            f"expected static_inputs [B, {model.config.num_static_features}], got "
            f"{None if train_static is None else tuple(train_static.shape)}"
        )

    mx = model.mx
    use_gpu = n_rows >= 1024 and mx.metal.is_available()
    d_sum = model.config.summary_dim
    sum_s = np.zeros((d_sum,), dtype=np.float64)
    sum_ss = np.zeros((d_sum, d_sum), dtype=np.float64)

    for start in range(0, n_rows, chunk_size):
        end = min(n_rows, start + chunk_size)
        w_slice = np.asarray(normalize_inputs(train_win[start:end]), dtype=np.float32)
        s_slice = _normalize_static_slice(
            train_static, start, end, normalize_static=normalize_static
        )
        if use_gpu:
            w_arr, s_arr = model._validate_inputs_np_or_mx(w_slice, s_slice)
            with mx.stream(mx.gpu):
                win_skip = _skip_source(mx, w_arr)
                static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
                summary_mx = _summary_features_mx(mx, win_skip, static_skip)
            mx.eval(summary_mx)
            s_chunk_64 = np.array(summary_mx, dtype=np.float64)
            del w_arr, s_arr, win_skip, static_skip, summary_mx
        else:
            w_np = np.asarray(w_slice, dtype=np.float64)
            w_skip = _INPUT_SOFT_CLIP * np.arcsinh(w_np / _INPUT_SOFT_CLIP)
            win_mean = w_skip.mean(axis=1)
            win_log_rms = 0.5 * np.log(np.mean(w_skip * w_skip, axis=1) + 1e-4)
            win_latest = w_skip[:, -1, :]
            if model.config.num_static_features > 0:
                if s_slice is None:
                    raise ValueError("static_inputs required when num_static_features > 0")
                s_np = np.asarray(s_slice, dtype=np.float64)
                s_skip = _INPUT_SOFT_CLIP * np.arcsinh(s_np / _INPUT_SOFT_CLIP)
                s_log_rms = 0.5 * np.log(s_skip * s_skip + 1e-4)
                s_chunk_64 = np.concatenate(
                    [win_mean, win_log_rms, win_latest, s_skip, s_log_rms], axis=-1
                )
            else:
                if s_slice is not None:
                    raise ValueError(
                        f"expected empty static_inputs when num_static_features=0, got {s_slice.shape}"
                    )
                s_chunk_64 = np.concatenate([win_mean, win_log_rms, win_latest], axis=-1)
        sum_s += s_chunk_64.sum(axis=0)
        sum_ss += s_chunk_64.T @ s_chunk_64
        del w_slice, s_slice, s_chunk_64

    s_mean_1d = sum_s / float(n_rows)
    cov = (
        sum_ss / float(n_rows)
        - np.outer(s_mean_1d, s_mean_1d)
        + reg * np.eye(d_sum, dtype=np.float64)
    )
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, reg))
    whiten = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T

    model.summary_mean = mx.array(s_mean_1d.astype(np.float32), dtype=mx.float32)
    model.summary_whiten = mx.array(whiten.astype(np.float32), dtype=mx.float32)
    mx.eval(model.summary_mean, model.summary_whiten)


def _precompute_normalized_split(
    model: MlxBNN,
    win: np.ndarray,
    static: np.ndarray | None,
    *,
    normalize_inputs: Callable[[np.ndarray], np.ndarray],
    normalize_static: Callable[[np.ndarray], np.ndarray] | None,
    device: str,
    chunk_size: int = _STREAMING_CHUNK_SIZE,
) -> MlxPrecomputedInputs:
    """Normalize and precompute a split in bounded chunks without holding full normalized arrays."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    n_rows = len(win)
    if n_rows <= chunk_size:
        w_norm = np.asarray(normalize_inputs(win), dtype=np.float32)
        s_norm = _normalize_static_slice(static, 0, n_rows, normalize_static=normalize_static)
        pre = model.precompute_inputs(w_norm, s_norm, device=device, chunk_size=chunk_size)
        del w_norm, s_norm
        return pre

    chunks: list[MlxPrecomputedInputs] = []
    for start in range(0, n_rows, chunk_size):
        end = min(n_rows, start + chunk_size)
        w_norm = np.asarray(normalize_inputs(win[start:end]), dtype=np.float32)
        s_norm = _normalize_static_slice(static, start, end, normalize_static=normalize_static)
        chunks.append(model.precompute_inputs(w_norm, s_norm, device=device, chunk_size=chunk_size))
        del w_norm, s_norm

    mx = model.mx
    stream = _resolve_stream(mx, device)
    with mx.stream(stream):
        flat_bounded = mx.concatenate([c.flat_bounded for c in chunks], axis=0)
        summary_x = (
            mx.concatenate([c.summary_x for c in chunks], axis=0)
            if chunks[0].summary_x is not None
            else None
        )
        vov_x = (
            mx.concatenate([c.vov_x for c in chunks], axis=0)
            if chunks[0].vov_x is not None
            else None
        )
    to_eval = [arr for arr in (flat_bounded, summary_x, vov_x) if arr is not None]
    mx.eval(*to_eval)
    chunks.clear()
    mx.clear_cache()
    return MlxPrecomputedInputs(
        flat_bounded=flat_bounded,
        summary_x=summary_x,
        vov_x=vov_x,
    )


def train_mlx(
    *,
    train_win: np.ndarray,
    train_static: np.ndarray | None,
    train_target: np.ndarray,
    val_win: np.ndarray,
    val_static: np.ndarray | None,
    val_target: np.ndarray,
    test_win: np.ndarray,
    test_static: np.ndarray | None,
    test_target: np.ndarray,
    config: MlxModelConfig,
    horizon: int,
    train_stride: int = 0,
    batch_size: int = 256,
    epochs: int = 50,
    patience: int = 20,
    min_epochs: int = 5,
    learning_rate: float = 1e-3,
    gradient_clip: float = 10.0,
    kl_weight: float = 0.5,
    kl_warmup_epochs: int = 5,
    eb_enabled: bool = True,
    loss_mode: str = "elbo_gaussian",
    hybrid_crps_weight: float = 0.5,
    skip_mu_lr_scale: float = 3.0,
    rho_lr_scale: float = 2.0,
    eb_burnin_epochs: int = _EB_BURNIN_EPOCHS,
    eb_prior_floor: float = 0.0,
    hidden_prior_floors: Sequence[float] | None = None,
    free_bits_per_neuron: float = 0.0,
    optimizer: str = "adamw",
    muon_lr_scale: float = 1.0,
    rho_update_mode: str | None = None,
    initial_state_dict: Mapping[str, np.ndarray] | None = None,
    effective_sample_size: float = 0.0,
    selection_val_tail_fraction: float = 1.0,
    seed: int = 0,
    device: str = "auto",
    eval_every_batches: int = 64,
    async_eval: bool = True,
    normalize_inputs: Callable[[np.ndarray], np.ndarray] | None = None,
    normalize_static: Callable[[np.ndarray], np.ndarray] | None = None,
) -> MlxTrainingResult:
    """End-to-end compiled MLX training + validation selection + test evaluation."""
    resolved_rho_mode = config.rho_update_mode if rho_update_mode is None else rho_update_mode
    _validate_train_mlx_args(
        loss_mode=loss_mode,
        optimizer=optimizer,
        hybrid_crps_weight=hybrid_crps_weight,
        skip_mu_lr_scale=skip_mu_lr_scale,
        rho_lr_scale=rho_lr_scale,
        muon_lr_scale=muon_lr_scale,
        eb_burnin_epochs=eb_burnin_epochs,
        eb_prior_floor=eb_prior_floor,
        free_bits_per_neuron=free_bits_per_neuron,
        rho_update_mode=resolved_rho_mode,
    )
    mx = _require_mlx()
    stream = _resolve_stream(mx, device)
    device_key = "cpu" if stream == mx.cpu else "gpu"

    started = time.perf_counter()
    model = MlxBNN(config, seed=seed)
    need_whitening = config.use_summary_skip and (
        initial_state_dict is None
        or "summary_mean" not in initial_state_dict
        or "summary_whiten" not in initial_state_dict
    )
    if need_whitening:
        if normalize_inputs is not None:
            _fit_summary_whitening_streaming(
                model,
                train_win,
                train_static,
                normalize_inputs=normalize_inputs,
                normalize_static=normalize_static,
            )
        else:
            model.fit_summary_whitening(train_win, train_static)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict)

    if normalize_inputs is not None:
        pre_train = _precompute_normalized_split(
            model,
            train_win,
            train_static,
            normalize_inputs=normalize_inputs,
            normalize_static=normalize_static,
            device=device,
        )
    else:
        pre_train = model.precompute_inputs(train_win, train_static, device=device)

    val_count = len(val_target)
    tail_count = (
        math.ceil(selection_val_tail_fraction * val_count)
        if selection_val_tail_fraction < 1.0
        else val_count
    )
    sel_start = val_count - tail_count
    sel_win = val_win[sel_start:]
    sel_static = None if val_static is None else val_static[sel_start:]
    sel_target_np = np.asarray(val_target[sel_start:], dtype=np.float32).reshape(-1)
    if normalize_inputs is not None:
        pre_sel = _precompute_normalized_split(
            model,
            sel_win,
            sel_static,
            normalize_inputs=normalize_inputs,
            normalize_static=normalize_static,
            device=device,
        )
    else:
        pre_sel = model.precompute_inputs(sel_win, sel_static, device=device)
    del sel_win, sel_static

    with mx.stream(stream):
        dev_train_target = mx.array(
            np.asarray(train_target, dtype=np.float32).reshape(-1), dtype=mx.float32
        )
        dev_sel_target = mx.array(sel_target_np, dtype=mx.float32)
    mx.eval(dev_train_target, dev_sel_target)

    param_keys = model._param_key_order()
    p_tup = tuple(model.params[k] for k in param_keys)
    is_muon_ngvi = optimizer == "muon_ngvi"
    use_direct_adam_rho = is_muon_ngvi and resolved_rho_mode == "direct_adam"
    scalar_zero = mx.array(0.0, dtype=mx.float32)
    m_list: list[Any] = []
    v_list: list[Any] = []
    curv_list: list[Any] = []
    prec_list: list[Any] = []
    for idx, k in enumerate(param_keys):
        is_rho = k.endswith("_rho")
        is_hidden_muon = (
            is_muon_ngvi
            and k.startswith("bnn_")
            and not k.startswith(f"bnn_{model.num_bnn_layers - 1}_")
            and k.endswith("_w_mu")
        )
        if is_rho and is_muon_ngvi:
            m_list.append(mx.zeros_like(p_tup[idx]) if use_direct_adam_rho else scalar_zero)
            v_list.append(mx.zeros_like(p_tup[idx]) if use_direct_adam_rho else scalar_zero)
            curv_list.append(scalar_zero)
            prec_list.append(scalar_zero)
        else:
            m_list.append(mx.zeros_like(p_tup[idx]))
            v_list.append(scalar_zero if is_hidden_muon else mx.zeros_like(p_tup[idx]))
            if is_muon_ngvi and not use_direct_adam_rho:
                curv_list.append(mx.zeros_like(p_tup[idx]))
                init_std = config.std_floor + _softplus(mx, p_tup[idx + 1])
                prec_list.append(1.0 / (init_std * init_std))
            else:
                curv_list.append(scalar_zero)
                prec_list.append(scalar_zero)
    m_tup = tuple(m_list)
    v_tup = tuple(v_list)
    curv_tup = tuple(curv_list)
    prec_tup = tuple(prec_list)
    b1_pow = mx.array(1.0, dtype=mx.float32)
    b2_pow = mx.array(1.0, dtype=mx.float32)
    ngvi_b2_pow = mx.array(1.0, dtype=mx.float32)
    if is_muon_ngvi:
        mx.eval(*p_tup, *m_tup, *v_tup, *curv_tup, *prec_tup, b1_pow, b2_pow, ngvi_b2_pow)
    else:
        mx.eval(*p_tup, *m_tup, *v_tup, b1_pow, b2_pow)

    total_examples = len(train_target)
    resolved_stride = train_stride or horizon
    stride_ratio = min(1.0, resolved_stride / float(horizon))
    eff_examples = (
        float(effective_sample_size)
        if effective_sample_size > 0.0
        else max(1.0, total_examples * stride_ratio)
    )

    best_params: dict[str, Any] | None = None
    best_priors: dict[str, Any] | None = None
    best_prior_stds: dict[str, float] | None = None
    best_metric = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []

    train_elapsed = 0.0
    eval_elapsed = 0.0
    epochs_ran = 0
    batch_ranges = list(_train_ranges(total_examples, batch_size))
    with mx.stream(stream):
        batch_size_arrays = {
            sz: mx.array(float(sz), dtype=mx.float32)
            for sz in {end - start for start, end in batch_ranges}
        }
    if batch_size_arrays:
        mx.eval(*batch_size_arrays.values())
    eval_batch_size = max(batch_size, 4096)
    gather_fn = (
        model._get_compiled_epoch_gather(
            use_summary_skip=config.use_summary_skip,
            device_key=device_key,
        )
        if total_examples > batch_size
        else None
    )
    target_chunk_rows = 16384
    chunk_groups: list[tuple[int, int, int, int]] = []
    if gather_fn is None:
        chunk_groups.append((0, len(batch_ranges), 0, total_examples))
    else:
        cur_b = 0
        while cur_b < len(batch_ranges):
            g_start = batch_ranges[cur_b][0]
            b1 = cur_b + 1
            while b1 < len(batch_ranges) and (batch_ranges[b1][1] - g_start) <= target_chunk_rows:
                b1 += 1
            chunk_groups.append((cur_b, b1, g_start, batch_ranges[b1 - 1][1]))
            cur_b = b1

    prior_tup: tuple[Any, ...] = ()
    prior_mean_tup: tuple[Any | None, ...] = ()

    for epoch in range(1, epochs + 1):
        epochs_ran = epoch
        t_ep0 = time.perf_counter()
        if epochs <= 1:
            epoch_lr = learning_rate
        else:
            prog = min(max(epoch - 1, 0), epochs - 1) / float(epochs - 1)
            min_lr = 0.05 * learning_rate
            epoch_lr = min_lr + 0.5 * (learning_rate - min_lr) * (1.0 + math.cos(math.pi * prog))
        beta = kl_weight * min(1.0, epoch / kl_warmup_epochs) if kl_warmup_epochs > 0 else kl_weight
        compute_kl = beta != 0.0
        prior_tup, prior_mean_tup = model._prior_tuple_and_means()
        has_prior_means = any(pm is not None for pm in prior_mean_tup)
        if is_muon_ngvi:
            step_fn = model._get_compiled_tuple_ngvi_train_step(
                loss_mode=loss_mode,
                gradient_clip=gradient_clip,
                compute_kl=compute_kl,
                has_prior_means=has_prior_means,
                device_key=device_key,
                hybrid_crps_weight=hybrid_crps_weight,
                free_bits_per_neuron=free_bits_per_neuron,
                optimizer="muon_ngvi",
                muon_lr_scale=muon_lr_scale,
                skip_mu_lr_scale=skip_mu_lr_scale,
                rho_lr_scale=rho_lr_scale,
                curvature_batch_scale=float(batch_size),
                rho_update_mode=resolved_rho_mode,
            )
        else:
            step_fn = model._get_compiled_tuple_train_step(
                loss_mode=loss_mode,
                gradient_clip=gradient_clip,
                compute_kl=compute_kl,
                has_prior_means=has_prior_means,
                device_key=device_key,
                hybrid_crps_weight=hybrid_crps_weight,
                free_bits_per_neuron=free_bits_per_neuron,
                skip_mu_lr_scale=skip_mu_lr_scale,
                rho_lr_scale=rho_lr_scale,
            )

        with mx.stream(stream):
            lr_arr = mx.array(epoch_lr, dtype=mx.float32)
            beta_eff_arr = mx.array(beta / eff_examples, dtype=mx.float32)

            nll_accum = mx.array(0.0, dtype=mx.float32)
            kl_accum = mx.array(0.0, dtype=mx.float32)
            b_idx = 0

            if gather_fn is not None:
                perm_mx = mx.random.permutation(
                    total_examples,
                    key=mx.random.key(seed + _SHUFFLE_EPOCH_STRIDE * epoch),
                )
                mx.async_eval(perm_mx)
            else:
                perm_mx = None

            for _b_start, b_end, g_start, g_end in chunk_groups:
                if gather_fn is not None:
                    assert perm_mx is not None
                    perm_slice = perm_mx[g_start:g_end]
                    if config.use_summary_skip:
                        fb, sx, vx, chunk_tgt = gather_fn(
                            pre_train.flat_bounded,
                            pre_train.summary_x,
                            pre_train.vov_x,
                            dev_train_target,
                            perm_slice,
                        )
                        chunk_pre: MlxPrecomputedInputs = MlxPrecomputedInputs(fb, sx, vx)
                        mx.async_eval(fb, sx, vx, chunk_tgt)
                        del fb, sx, vx
                    else:
                        fb, chunk_tgt = gather_fn(
                            pre_train.flat_bounded,
                            dev_train_target,
                            perm_slice,
                        )
                        chunk_pre = MlxPrecomputedInputs(fb)
                        mx.async_eval(fb, chunk_tgt)
                        del fb
                    del perm_slice
                else:
                    chunk_pre = pre_train
                    chunk_tgt = dev_train_target

                while b_idx < b_end:
                    raw_start, raw_end = batch_ranges[b_idx]
                    start = raw_start - g_start
                    end = raw_end - g_start
                    weight = (raw_end - raw_start) / float(total_examples)
                    batch_pre = chunk_pre.slice_batch(start, end)
                    batch_tgt = chunk_tgt[start:end]
                    s_args: tuple[Any, ...] = (
                        (p_tup, prior_tup, prior_mean_tup)
                        if has_prior_means
                        else (p_tup, prior_tup)
                    )
                    if is_muon_ngvi:
                        (
                            p_tup,
                            m_tup,
                            v_tup,
                            curv_tup,
                            prec_tup,
                            b1_pow,
                            b2_pow,
                            ngvi_b2_pow,
                            b_nll,
                            b_kl,
                            _,
                        ) = step_fn(
                            *s_args,
                            m_tup,
                            v_tup,
                            curv_tup,
                            prec_tup,
                            b1_pow,
                            b2_pow,
                            ngvi_b2_pow,
                            lr_arr,
                            beta_eff_arr,
                            batch_pre.flat_bounded,
                            batch_pre.summary_x,
                            batch_pre.vov_x,
                            batch_tgt,
                            batch_size_arrays[raw_end - raw_start],
                        )
                    else:
                        p_tup, m_tup, v_tup, b1_pow, b2_pow, b_nll, b_kl, _ = step_fn(
                            *s_args,
                            m_tup,
                            v_tup,
                            b1_pow,
                            b2_pow,
                            lr_arr,
                            beta_eff_arr,
                            batch_pre.flat_bounded,
                            batch_pre.summary_x,
                            batch_pre.vov_x,
                            batch_tgt,
                        )
                    del batch_pre, batch_tgt
                    nll_accum = nll_accum + b_nll * weight
                    kl_accum = kl_accum + b_kl * weight
                    b_idx += 1
                    if eval_every_batches > 0 and b_idx % eval_every_batches == 0:
                        eval_fn = mx.async_eval if async_eval else mx.eval
                        if is_muon_ngvi:
                            eval_fn(
                                nll_accum,
                                kl_accum,
                                b1_pow,
                                b2_pow,
                                ngvi_b2_pow,
                                *p_tup,
                                *m_tup,
                                *v_tup,
                                *curv_tup,
                                *prec_tup,
                            )
                        else:
                            eval_fn(
                                nll_accum,
                                kl_accum,
                                b1_pow,
                                b2_pow,
                                *p_tup,
                                *m_tup,
                                *v_tup,
                            )

                del chunk_pre, chunk_tgt
            del perm_mx

        if is_muon_ngvi:
            mx.eval(
                nll_accum,
                kl_accum,
                b1_pow,
                b2_pow,
                ngvi_b2_pow,
                *p_tup,
                *m_tup,
                *v_tup,
                *curv_tup,
                *prec_tup,
            )
        else:
            mx.eval(
                nll_accum,
                kl_accum,
                b1_pow,
                b2_pow,
                *p_tup,
                *m_tup,
                *v_tup,
            )
        model.params = dict(zip(param_keys, p_tup, strict=True))
        train_nll = float(nll_accum.item())
        kl_val = float(kl_accum.item())
        obj_val = train_nll + (beta / eff_examples) * kl_val if compute_kl else train_nll
        if not (math.isfinite(train_nll) and math.isfinite(kl_val) and math.isfinite(obj_val)):
            raise FloatingPointError(f"non-finite objective at epoch {epoch}")

        if eb_enabled and epoch >= eb_burnin_epochs:
            model.eb_update(
                max(beta, 0.05),
                eb_prior_floor=eb_prior_floor,
                hidden_prior_floors=hidden_prior_floors,
            )
        model.invalidate_eval_cache()
        train_elapsed += time.perf_counter() - t_ep0

        t_ev0 = time.perf_counter()
        sel_nll, sel_score = _score_selection_mx(
            model,
            pre_sel,
            dev_sel_target,
            eval_batch_size,
            loss_mode=loss_mode,
            hybrid_crps_weight=hybrid_crps_weight,
            device=device,
        )
        if not math.isfinite(sel_score):
            raise FloatingPointError(f"non-finite selection score at epoch {epoch}")
        eval_elapsed += time.perf_counter() - t_ev0

        history.append(
            {
                "epoch": float(epoch),
                "train_nll": train_nll,
                "objective": obj_val,
                "kl": kl_val,
                "kl_weight": float(beta),
                "validation_nll": sel_nll,
                "selection_metric": sel_score,
                "learning_rate": float(epoch_lr),
            }
        )
        if epoch >= min_epochs:
            if sel_score < best_metric:
                best_metric = sel_score
                best_epoch = epoch
                stale = 0
                best_params = model.clone_params()
                best_priors = {k: mx.array(v) for k, v in model.priors.items()}
                best_prior_stds = {
                    p: float(model._layer_meta[p]["prior_std"]) for p in model._layer_keys
                }
            else:
                stale += 1
        if epoch >= min_epochs and stale >= patience:
            break

    if best_params is not None:
        model.restore_params(best_params)
    if best_priors is not None:
        model.priors = {k: mx.array(v) for k, v in best_priors.items()}
        mx.eval(*model.priors.values())
    if best_prior_stds is not None:
        for p, std_v in best_prior_stds.items():
            model._layer_meta[p]["prior_std"] = std_v
    if best_epoch == 0:
        best_epoch = epochs_ran

    del (
        pre_train,
        dev_train_target,
        dev_sel_target,
        m_tup,
        v_tup,
        curv_tup,
        prec_tup,
        p_tup,
        best_params,
        best_priors,
        prior_tup,
        prior_mean_tup,
    )
    mx.clear_cache()

    t_fin0 = time.perf_counter()
    if sel_start == 0:
        pre_val = pre_sel
    elif normalize_inputs is not None:
        pre_val = _precompute_normalized_split(
            model,
            val_win,
            val_static,
            normalize_inputs=normalize_inputs,
            normalize_static=normalize_static,
            device=device,
        )
    else:
        pre_val = model.precompute_inputs(val_win, val_static, device=device)
    val_preds = model.predict_split(pre_val, eval_batch_size, device=device)
    val_metrics = _eval_split_metrics(
        *val_preds, np.asarray(val_target, dtype=np.float32).reshape(-1)
    )
    del pre_val, pre_sel
    mx.clear_cache()

    if normalize_inputs is not None:
        pre_test = _precompute_normalized_split(
            model,
            test_win,
            test_static,
            normalize_inputs=normalize_inputs,
            normalize_static=normalize_static,
            device=device,
        )
    else:
        pre_test = model.precompute_inputs(test_win, test_static, device=device)
    test_preds = model.predict_split(pre_test, eval_batch_size, device=device)
    test_metrics = _eval_split_metrics(
        *test_preds, np.asarray(test_target, dtype=np.float32).reshape(-1)
    )
    del pre_test
    mx.clear_cache()
    eval_elapsed += time.perf_counter() - t_fin0

    return MlxTrainingResult(
        model=model,
        best_epoch=best_epoch,
        best_val_score=best_metric if math.isfinite(best_metric) else val_metrics["nll_normalized"],
        duration_seconds=time.perf_counter() - started,
        train_seconds=train_elapsed,
        eval_seconds=eval_elapsed,
        epochs_ran=epochs_ran,
        history=tuple(history),
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        validation_predictions=val_preds,
        test_predictions=test_preds,
    )
