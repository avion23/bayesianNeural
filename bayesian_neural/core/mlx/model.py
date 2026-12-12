"""Model configuration, precomputed container, and MlxBNN class."""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .kernels import (
    _F32_TINY,
    _GH11_PROB_NP,
    _GH11_Z_NP,
    _INPUT_SOFT_CLIP,
    _NGVI_MIN_PRIOR_STD_RATIO,
    _OPTIMIZERS,
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    _bound_inputs,
    _compute_input_variances_mx,
    _elbo_loss_mx,
    _forward_eval_cached_tuple,
    _forward_precomputed_train_seq,
    _get_raw_features_metal_fn,
    _layer_lr_scale,
    _layer_moments_and_kl,
    _lognormal_aleatoric_moments_mx,
    _newton_schulz_5_mx,
    _ngvi_update_mu_mx,
    _npn_moments_and_offdiag_utri_mx,
    _npn_moments_mx,
    _predictive_gaussian_nll_mx,
    _predictive_nll_crps_hybrid_mx,
    _require_mlx,
    _resolve_stream,
    _skip_source,
    _softplus,
    _std_to_rho_mx,
    _summary_features_mx,
    _vov_features_mx,
)

_EB_A0 = 2.0
_EB_ALPHA = 0.15
_EB_LAMBDA_MIN = 1e-8
_EB_BURNIN_EPOCHS = 3
_RHO_UPDATE_MODES: tuple[str, ...] = ("ngvi_corrected", "direct_adam", "fisher_exact")


def _analytical_kl_and_grads_mx(
    mx: Any,
    param_tup: tuple[Any, ...],
    prior_tup: tuple[Any, ...],
    prior_mean_tup: tuple[Any | None, ...],
    *,
    layer_keys: Sequence[str],
    has_summary_x: bool,
    has_vov_x: bool,
    std_floor: float,
    beta_over_eff: Any,
    free_bits_per_neuron: float,
) -> tuple[Any, list[Any]]:
    """Compute scalar KL and exact analytical ``beta_over_eff * dKL/dparam`` per layer."""
    total_kl = mx.array(0.0, dtype=mx.float32)
    kl_grads: list[Any] = []
    for layer_i, prefix in enumerate(layer_keys):
        base = layer_i * 4
        w_mu = param_tup[base]
        w_rho = param_tup[base + 1]
        b_mu = param_tup[base + 2]
        b_rho = param_tup[base + 3]
        if (prefix == "skip" and not has_summary_x) or (prefix == "vov" and not has_vov_x):
            zero = mx.array(0.0, dtype=mx.float32)
            kl_grads.extend((zero, zero, zero, zero))
            continue

        inv_w_pv = prior_tup[base]
        log_w_pv = prior_tup[base + 1]
        inv_b_pv = prior_tup[base + 2]
        log_b_pv = prior_tup[base + 3]
        w_prior_mean = prior_mean_tup[layer_i]

        w_std = std_floor + _softplus(mx, w_rho)
        b_std = std_floor + _softplus(mx, b_rho)
        w_var = w_std * w_std
        b_var = b_std * b_std
        w_diff = w_mu - w_prior_mean if w_prior_mean is not None else w_mu

        kl_w = 0.5 * (log_w_pv - mx.log(w_var) + (w_var + w_diff * w_diff) * inv_w_pv - 1.0)
        kl_b = 0.5 * (log_b_pv - mx.log(b_var) + (b_var + b_mu * b_mu) * inv_b_pv - 1.0)

        if free_bits_per_neuron <= 0.0:
            layer_kl = mx.sum(kl_w) + mx.sum(kl_b)
            scale_w = beta_over_eff
            scale_b = beta_over_eff
        else:
            kl_neuron = mx.sum(kl_w, axis=-1) + kl_b
            layer_kl = mx.sum(mx.maximum(kl_neuron, free_bits_per_neuron))
            active = (kl_neuron > free_bits_per_neuron).astype(mx.float32)
            scale_b = beta_over_eff * active
            scale_w = scale_b[:, None]

        total_kl = total_kl + layer_kl
        kl_grads.extend(
            (
                scale_w * (w_diff * inv_w_pv),
                scale_w * (w_std * inv_w_pv - 1.0 / w_std) * mx.sigmoid(w_rho),
                scale_b * (b_mu * inv_b_pv),
                scale_b * (b_std * inv_b_pv - 1.0 / b_std) * mx.sigmoid(b_rho),
            )
        )
    return total_kl, kl_grads


def _ngvi_precision_step_mx(
    mx: Any,
    curv_signal: Any,
    curv_prev: Any,
    prec_prev: Any,
    inv_pv: Any,
    *,
    kl_scale: Any,
    ngvi_bias_corr2: Any,
    ngvi_beta2: float,
    precision_ema: float,
    std_floor: float,
    min_prior_std_ratio: float,
) -> tuple[Any, Any, Any]:
    """Update Fisher curvature EMA, bounded precision, and ``rho`` from a Fisher signal."""
    curv = ngvi_beta2 * curv_prev + (1.0 - ngvi_beta2) * curv_signal
    s_hat = curv / ngvi_bias_corr2
    eff_kl = mx.maximum(kl_scale, 1e-8)
    inv_std_floor_sq = 1.0 / (std_floor * std_floor)
    if min_prior_std_ratio > 0.0:
        max_prec = mx.minimum(
            inv_std_floor_sq, inv_pv / (min_prior_std_ratio * min_prior_std_ratio)
        )
    else:
        max_prec = inv_std_floor_sq
    prec_target = mx.minimum(inv_pv + (1.0 / eff_kl) * s_hat, max_prec)
    prec = prec_prev + precision_ema * (prec_target - prec_prev)
    prec = mx.clip(prec, 1e-6, max_prec)
    new_std = mx.rsqrt(prec)
    if min_prior_std_ratio > 0.0:
        min_std = mx.maximum(std_floor, min_prior_std_ratio * mx.rsqrt(inv_pv))
        new_std = mx.maximum(new_std, min_std)
    new_rho = _std_to_rho_mx(mx, new_std, std_floor)
    return prec, curv, new_rho


@dataclass(frozen=True, slots=True)
class MlxModelConfig:
    """Architecture and hyperparameter specification for MlxBNN."""

    window_size: int = 61
    num_features: int = 6
    num_static_features: int = 0
    hidden_sizes: tuple[int, ...] = (64, 32)
    use_summary_skip: bool = True
    stein_alpha: float = 0.10
    input_leak: float = 0.05
    prior_std: float = 0.1
    rho_init: float = -4.0
    std_floor: float = 1e-4
    variance_floor: float = 1e-6
    num_rv_static_features: int | None = None
    rho_update_mode: str = "ngvi_corrected"

    def __post_init__(self) -> None:
        if self.window_size <= 0 or self.num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if self.num_static_features < 0:
            raise ValueError("num_static_features must be non-negative")
        if self.num_rv_static_features is not None:
            if isinstance(self.num_rv_static_features, bool):
                raise ValueError("num_rv_static_features must be an integer or None")
            try:
                rv_count = int(operator.index(self.num_rv_static_features))
            except TypeError as exc:
                raise ValueError("num_rv_static_features must be an integer or None") from exc
            if not 0 <= rv_count <= self.num_static_features:
                raise ValueError(
                    f"num_rv_static_features ({rv_count}) must be in [0, {self.num_static_features}]"
                )
            object.__setattr__(self, "num_rv_static_features", rv_count)
        if not self.hidden_sizes or any(w <= 0 for w in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive widths")
        if self.prior_std <= 0.0 or self.std_floor <= 0.0 or self.variance_floor <= 0.0:
            raise ValueError("prior_std, std_floor, and variance_floor must be positive")
        if not math.isfinite(self.stein_alpha) or self.stein_alpha < 0.0:
            raise ValueError("stein_alpha must be non-negative")
        if not math.isfinite(self.input_leak) or not 0.0 <= self.input_leak < 1.0:
            raise ValueError("input_leak must be in [0, 1)")
        if self.rho_update_mode not in _RHO_UPDATE_MODES:
            raise ValueError(f"rho_update_mode must be one of: {', '.join(_RHO_UPDATE_MODES)}")

    @property
    def layer0_width(self) -> int:
        return self.window_size * self.num_features + self.num_static_features

    @property
    def effective_width0(self) -> int:
        return self.window_size * (self.num_features + self.num_static_features)

    @property
    def summary_dim(self) -> int:
        return 3 * self.num_features + 2 * self.num_static_features

    @property
    def resolved_rv_static_features(self) -> int:
        return (
            self.num_static_features
            if self.num_rv_static_features is None
            else self.num_rv_static_features
        )

    @property
    def vov_dim(self) -> int:
        return 2 * self.num_features + (3 if self.resolved_rv_static_features > 0 else 0)

    @classmethod
    def from_run_config(
        cls,
        config: Any,
        *,
        num_static_features: int | None = None,
    ) -> MlxModelConfig:
        """Build from a v2 or v3 RunConfig without importing config.py."""
        if hasattr(config, "resolved_dynamic_features") and hasattr(
            config, "resolved_static_features"
        ):
            dyn = int(config.resolved_dynamic_features)
            static = (
                int(config.resolved_static_features)
                if num_static_features is None
                else int(num_static_features)
            )
        elif hasattr(config, "dynamic_features") and hasattr(config, "static_features"):
            dyn = int(config.dynamic_features)
            static = (
                int(config.static_features)
                if num_static_features is None
                else int(num_static_features)
            )
        else:
            static = (
                len(getattr(config, "rv_horizons", ()))
                + len(getattr(config, "gk_horizons", ()))
                + len(getattr(config, "semivariance_horizons", ()))
            )
            total = int(getattr(config, "resolved_input_features", 6 + static))
            dyn = total - static if static > 0 else min(total, 6)
            if static == 0 and total > 6:
                static = total - 6
                dyn = 6
            if num_static_features is not None:
                static = int(num_static_features)
        raw_rv = getattr(config, "num_rv_static_features", None)
        if raw_rv is not None:
            rv_static: int | None = int(raw_rv)
        elif hasattr(config, "rv_horizons"):
            rv_horizons = getattr(config, "rv_horizons", ())
            rv_count = len(rv_horizons)
            rv_static = rv_count if 0 <= rv_count <= static else None
        else:
            rv_static = None
        return cls(
            window_size=int(config.window_size),
            num_features=dyn,
            num_static_features=static,
            hidden_sizes=tuple(int(w) for w in config.hidden_sizes),
            use_summary_skip=bool(config.use_summary_skip),
            stein_alpha=float(config.stein_alpha),
            input_leak=float(config.input_leak),
            prior_std=float(config.prior_std),
            rho_init=float(config.rho_init),
            std_floor=float(config.std_floor),
            variance_floor=float(config.variance_floor),
            num_rv_static_features=rv_static,
            rho_update_mode=str(getattr(config, "rho_update_mode", "ngvi_corrected")),
        )


@dataclass(frozen=True, slots=True)
class MlxPrecomputedInputs:
    """Contiguous pre-transformed MLX arrays for zero-redundancy epoch/eval loops."""

    flat_bounded: Any
    summary_x: Any | None = None
    vov_x: Any | None = None

    def slice_batch(self, start: int, end: int) -> MlxPrecomputedInputs:
        return MlxPrecomputedInputs(
            flat_bounded=self.flat_bounded[start:end],
            summary_x=None if self.summary_x is None else self.summary_x[start:end],
            vov_x=None if self.vov_x is None else self.vov_x[start:end],
        )

    def gather(self, indices: Any) -> MlxPrecomputedInputs:
        return MlxPrecomputedInputs(
            flat_bounded=self.flat_bounded[indices],
            summary_x=None if self.summary_x is None else self.summary_x[indices],
            vov_x=None if self.vov_x is None else self.vov_x[indices],
        )


@dataclass(frozen=True, slots=True)
class MlxModelOutput:
    """Gaussian predictive moments in normalized target units."""

    mean: Any
    aleatoric_variance: Any
    epistemic_variance: Any
    total_variance: Any


class MlxBNN:
    """Data-oriented MLX analytical Stein-Weierstrass BNN (Architecture v3)."""

    def __init__(self, config: MlxModelConfig, *, seed: int = 0) -> None:
        mx = _require_mlx()
        self.mx = mx
        self.config = config
        self._rng = np.random.default_rng(seed)

        widths = (config.layer0_width, *config.hidden_sizes, 2)
        self.widths = widths
        self.num_bnn_layers = len(widths) - 1

        self.params: dict[str, Any] = {}
        self.priors: dict[str, Any] = {}
        self._layer_keys: list[str] = []
        self._layer_meta: dict[str, dict[str, Any]] = {}

        for idx in range(self.num_bnn_layers):
            in_f, out_f = widths[idx], widths[idx + 1]
            is_out = idx == self.num_bnn_layers - 1
            prior_fan_in = config.effective_width0 if idx == 0 else in_f
            layer_prior_std = (
                float(config.prior_std)
                if is_out
                else min(float(config.prior_std) * 2.0, 1.0 / math.sqrt(prior_fan_in))
            )
            self._init_layer(
                f"bnn_{idx}",
                in_f,
                out_f,
                prior_std=layer_prior_std,
                bias_prior_std=1.0,
                rho_init=config.rho_init,
                is_output=is_out,
                zero_mu=False,
            )

        if config.use_summary_skip:
            skip_prior = max(float(config.prior_std), 0.25)
            self._init_layer(
                "skip",
                config.summary_dim,
                2,
                prior_std=skip_prior,
                bias_prior_std=1.0,
                rho_init=config.rho_init,
                is_output=True,
                zero_mu=True,
            )
            self._init_layer(
                "vov",
                config.vov_dim,
                1,
                prior_std=skip_prior,
                bias_prior_std=1.0,
                rho_init=config.rho_init,
                is_output=True,
                zero_mu=True,
            )
            self.summary_mean = mx.zeros((config.summary_dim,), dtype=mx.float32)
            self.summary_whiten = mx.eye(config.summary_dim, dtype=mx.float32)
        else:
            self.summary_mean = None
            self.summary_whiten = None

        penultimate_idx = self.num_bnn_layers - 2
        if penultimate_idx >= 0 and 1 < widths[penultimate_idx + 1] <= 128:
            d_pen = widths[penultimate_idx + 1]
            ii, jj = np.triu_indices(d_pen, k=1)
            self.utri_idx_i = mx.array(ii.astype(np.int32), dtype=mx.int32)
            self.utri_idx_j = mx.array(jj.astype(np.int32), dtype=mx.int32)
        else:
            self.utri_idx_i = None
            self.utri_idx_j = None

        self._z11_nodes = mx.array(_GH11_Z_NP, dtype=mx.float32)
        self._w11_nodes = mx.array(_GH11_PROB_NP, dtype=mx.float32)

        self._eval_cache: dict[str, Any] | None = None
        self._eval_cache_tuple: tuple[Any, ...] | None = None
        self._compiled_raw_predict: dict[str, Any] = {}
        self._compiled_precomputed_predict: dict[str, Any] = {}
        self._compiled_eval_selection: dict[tuple[Any, ...], Any] = {}
        self._compiled_tuple_train_steps: dict[tuple[Any, ...], Any] = {}
        self._compiled_tuple_ngvi_train_steps: dict[tuple[Any, ...], Any] = {}
        self._compiled_epoch_gather: dict[tuple[bool, str], Any] = {}

    def _init_layer(
        self,
        prefix: str,
        in_features: int,
        out_features: int,
        *,
        prior_std: float,
        bias_prior_std: float,
        rho_init: float,
        is_output: bool,
        zero_mu: bool,
    ) -> None:
        mx = self.mx
        fan_std = 1.0 / math.sqrt(in_features)

        def _init_weights(std: float) -> np.ndarray:
            shape = (out_features, in_features)
            u1 = np.clip(self._rng.uniform(0.0, 1.0, size=shape), 1e-7, 1.0 - 1e-7)
            u2 = self._rng.uniform(0.0, 2.0 * math.pi, size=shape)
            return (std * np.sqrt(-2.0 * np.log(u1)) * np.cos(u2)).astype(np.float32)

        if zero_mu:
            w_mu_np = np.zeros((out_features, in_features), dtype=np.float32)
            b_mu_np = np.zeros((out_features,), dtype=np.float32)
        elif is_output:
            w_mu_np = _init_weights(0.05 * fan_std)
            b_mu_np = np.zeros((out_features,), dtype=np.float32)
            if out_features >= 2:
                p0 = (0.0 - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE
                b_mu_np[1] = math.log(p0 / (1.0 - p0))
        else:
            w_mu_np = _init_weights(fan_std)
            b_mu_np = self._rng.uniform(-1.0, 1.0, size=(out_features,)).astype(np.float32)

        self.params[f"{prefix}_w_mu"] = mx.array(w_mu_np, dtype=mx.float32)
        self.params[f"{prefix}_w_rho"] = mx.full(
            (out_features, in_features), float(rho_init), dtype=mx.float32
        )
        self.params[f"{prefix}_b_mu"] = mx.array(b_mu_np, dtype=mx.float32)
        self.params[f"{prefix}_b_rho"] = mx.full((out_features,), float(rho_init), dtype=mx.float32)

        p_var = prior_std * prior_std
        bp_var = bias_prior_std * bias_prior_std
        self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var, dtype=mx.float32)
        self.priors[f"{prefix}_log_w"] = mx.array(math.log(p_var), dtype=mx.float32)
        self.priors[f"{prefix}_inv_b"] = mx.array(1.0 / bp_var, dtype=mx.float32)
        self.priors[f"{prefix}_log_b"] = mx.array(math.log(bp_var), dtype=mx.float32)

        self._layer_keys.append(prefix)
        self._layer_meta[prefix] = {
            "prior_std": float(prior_std),
            "bias_prior_std": float(bias_prior_std),
            "explicit_bias_prior": True,
            "has_prior_std_map": False,
            "eb_b0": p_var * (_EB_A0 + 1.0),
        }

    def invalidate_eval_cache(self) -> None:
        self._eval_cache = None
        self._eval_cache_tuple = None

    def _get_eval_cache_tuple(self) -> tuple[Any, ...]:
        if self._eval_cache_tuple is not None:
            return self._eval_cache_tuple
        cache = self._get_eval_cache()
        items: list[Any] = []
        for prefix in self._layer_keys:
            items.extend(
                (
                    cache[f"{prefix}_w_mu_t"],
                    cache[f"{prefix}_b_mu"],
                    cache[f"{prefix}_w_var_t"],
                    cache[f"{prefix}_b_var"],
                    cache[f"{prefix}_var_pair_t"],
                )
            )
        if self.utri_idx_i is not None and self.utri_idx_j is not None:
            items.extend((cache["p_utri_t"], cache["w_out_utri_t"]))
        tup = tuple(items)
        self._eval_cache_tuple = tup
        return tup

    def _get_eval_cache(self) -> dict[str, Any]:
        if self._eval_cache is not None:
            return self._eval_cache
        mx = self.mx
        cache: dict[str, Any] = {}
        for prefix in self._layer_keys:
            w_mu = self.params[f"{prefix}_w_mu"]
            w_rho = self.params[f"{prefix}_w_rho"]
            b_mu = self.params[f"{prefix}_b_mu"]
            b_rho = self.params[f"{prefix}_b_rho"]
            w_std = self.config.std_floor + _softplus(mx, w_rho)
            b_std = self.config.std_floor + _softplus(mx, b_rho)
            w_var = w_std * w_std
            b_var = b_std * b_std
            second_moment = w_mu * w_mu + w_var
            cache[f"{prefix}_w_mu_t"] = mx.contiguous(w_mu.T)
            cache[f"{prefix}_b_mu"] = b_mu
            cache[f"{prefix}_w_var_t"] = mx.contiguous(w_var.T)
            cache[f"{prefix}_b_var"] = b_var
            cache[f"{prefix}_var_pair_t"] = mx.contiguous(
                mx.concatenate([second_moment, w_var], axis=1).T
            )
        if self.utri_idx_i is not None and self.utri_idx_j is not None:
            pen_prefix = f"bnn_{self.num_bnn_layers - 2}"
            out_prefix = f"bnn_{self.num_bnn_layers - 1}"
            w_pen = self.params[f"{pen_prefix}_w_mu"]
            w_out = self.params[f"{out_prefix}_w_mu"]
            cache["p_utri_t"] = mx.contiguous((w_pen[self.utri_idx_i] * w_pen[self.utri_idx_j]).T)
            cache["w_out_utri_t"] = mx.contiguous(
                (w_out[:, self.utri_idx_i] * w_out[:, self.utri_idx_j]).T
            )
        mx.eval(*cache.values())
        self._eval_cache = cache
        return cache

    def _layer_name_pairs(self) -> list[tuple[str, str]]:
        pairs = [(f"bnn_layers.{idx}", f"bnn_{idx}") for idx in range(self.num_bnn_layers)]
        if self.config.use_summary_skip:
            pairs.extend((("summary_skip", "skip"), ("vov_head", "vov")))
        return pairs

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Load weights/buffers from a PyTorch or NumPy state dict (v3 layout)."""
        mx = self.mx

        def _to_np(val: Any) -> np.ndarray:
            if hasattr(val, "detach"):
                return val.detach().cpu().numpy()
            return np.asarray(val)

        for pt_prefix, prefix in self._layer_name_pairs():
            self.params[f"{prefix}_w_mu"] = mx.array(
                _to_np(state_dict[f"{pt_prefix}.weight_mu"]), dtype=mx.float32
            )
            self.params[f"{prefix}_w_rho"] = mx.array(
                _to_np(state_dict[f"{pt_prefix}.weight_rho"]), dtype=mx.float32
            )
            self.params[f"{prefix}_b_mu"] = mx.array(
                _to_np(state_dict[f"{pt_prefix}.bias_mu"]), dtype=mx.float32
            )
            self.params[f"{prefix}_b_rho"] = mx.array(
                _to_np(state_dict[f"{pt_prefix}.bias_rho"]), dtype=mx.float32
            )
            if f"{pt_prefix}.weight_prior_std_map" in state_dict:
                std_map_np = _to_np(state_dict[f"{pt_prefix}.weight_prior_std_map"]).astype(
                    np.float32
                )
                p_var_map = std_map_np * std_map_np
                self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var_map, dtype=mx.float32)
                self.priors[f"{prefix}_log_w"] = mx.array(np.log(p_var_map), dtype=mx.float32)
                self.priors[f"{prefix}_w_prior_std_map"] = mx.array(std_map_np, dtype=mx.float32)
                self._layer_meta[prefix]["has_prior_std_map"] = True
            elif f"{pt_prefix}.prior_std" in state_dict:
                p_std = float(_to_np(state_dict[f"{pt_prefix}.prior_std"]).item())
                p_var = p_std * p_std
                self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var, dtype=mx.float32)
                self.priors[f"{prefix}_log_w"] = mx.array(math.log(p_var), dtype=mx.float32)
                self.priors.pop(f"{prefix}_w_prior_std_map", None)
                self._layer_meta[prefix]["prior_std"] = p_std
                self._layer_meta[prefix]["has_prior_std_map"] = False
            if f"{pt_prefix}.weight_prior_mean" in state_dict:
                self.priors[f"{prefix}_w_prior_mean"] = mx.array(
                    _to_np(state_dict[f"{pt_prefix}.weight_prior_mean"]),
                    dtype=mx.float32,
                )

        if (
            self.config.use_summary_skip
            and "summary_mean" in state_dict
            and "summary_whiten" in state_dict
        ):
            self.summary_mean = mx.array(_to_np(state_dict["summary_mean"]), dtype=mx.float32)
            self.summary_whiten = mx.array(_to_np(state_dict["summary_whiten"]), dtype=mx.float32)

        mx.eval(*self.params.values(), *self.priors.values())
        if self.summary_mean is not None:
            mx.eval(self.summary_mean, self.summary_whiten)
        self.invalidate_eval_cache()

    def state_dict(self) -> dict[str, np.ndarray]:
        """Export parameters and buffers as NumPy float32 arrays (v3 keys)."""
        out: dict[str, np.ndarray] = {}
        for pt_prefix, prefix in self._layer_name_pairs():
            out[f"{pt_prefix}.weight_mu"] = np.array(self.params[f"{prefix}_w_mu"])
            out[f"{pt_prefix}.weight_rho"] = np.array(self.params[f"{prefix}_w_rho"])
            out[f"{pt_prefix}.bias_mu"] = np.array(self.params[f"{prefix}_b_mu"])
            out[f"{pt_prefix}.bias_rho"] = np.array(self.params[f"{prefix}_b_rho"])
            out[f"{pt_prefix}.prior_std"] = np.array(
                self._layer_meta[prefix]["prior_std"], dtype=np.float32
            )
        if self.config.use_summary_skip:
            out["summary_mean"] = np.array(self.summary_mean)
            out["summary_whiten"] = np.array(self.summary_whiten)
        return out

    def clone_params(self) -> dict[str, Any]:
        mx = self.mx
        mx.eval(*self.params.values())
        return {k: mx.array(v) for k, v in self.params.items()}

    def restore_params(self, snapshot: Mapping[str, Any]) -> None:
        mx = self.mx
        self.params = {k: mx.array(v) for k, v in snapshot.items()}
        mx.eval(*self.params.values())
        self.invalidate_eval_cache()

    def _validate_inputs_np_or_mx(
        self, window_inputs: Any, static_inputs: Any | None
    ) -> tuple[Any, Any | None]:
        mx = self.mx
        if isinstance(window_inputs, mx.array):
            w_arr = (
                window_inputs
                if window_inputs.dtype == mx.float32
                else window_inputs.astype(mx.float32)
            )
        else:
            w_raw = (
                window_inputs.detach().cpu().numpy()
                if hasattr(window_inputs, "detach")
                else window_inputs
            )
            w_arr = mx.array(np.asarray(w_raw, dtype=np.float32), dtype=mx.float32)
        if w_arr.ndim != 3 or tuple(w_arr.shape[1:]) != (
            self.config.window_size,
            self.config.num_features,
        ):
            raise ValueError(
                f"expected window_inputs [B, {self.config.window_size}, {self.config.num_features}], "
                f"got {tuple(w_arr.shape)}"
            )
        batch = int(w_arr.shape[0])
        if self.config.num_static_features == 0:
            if static_inputs is not None:
                if isinstance(static_inputs, mx.array):
                    s_shape = tuple(static_inputs.shape)
                else:
                    s_raw = (
                        static_inputs.detach().cpu().numpy()
                        if hasattr(static_inputs, "detach")
                        else static_inputs
                    )
                    s_shape = tuple(np.asarray(s_raw).shape)
                if len(s_shape) != 2 or s_shape != (batch, 0):
                    raise ValueError(
                        f"expected empty static_inputs ({batch}, 0) when num_static_features=0, "
                        f"got {s_shape}"
                    )
            return w_arr, None
        if static_inputs is None:
            raise ValueError(
                f"expected static_inputs [B, {self.config.num_static_features}], got None"
            )
        if isinstance(static_inputs, mx.array):
            s_arr = (
                static_inputs
                if static_inputs.dtype == mx.float32
                else static_inputs.astype(mx.float32)
            )
        else:
            s_raw = (
                static_inputs.detach().cpu().numpy()
                if hasattr(static_inputs, "detach")
                else static_inputs
            )
            s_arr = mx.array(np.asarray(s_raw, dtype=np.float32), dtype=mx.float32)
        if s_arr.ndim != 2 or tuple(s_arr.shape) != (
            batch,
            self.config.num_static_features,
        ):
            raise ValueError(
                f"expected static_inputs [{batch}, {self.config.num_static_features}], "
                f"got {tuple(s_arr.shape)}"
            )
        return w_arr, s_arr

    def _validate_variance_array(
        self,
        arr: Any,
        expected_shape: tuple[int, ...],
        name: str,
    ) -> Any:
        mx = self.mx
        if isinstance(arr, mx.array):
            v_arr = arr if arr.dtype == mx.float32 else arr.astype(mx.float32)
            if tuple(v_arr.shape) != expected_shape:
                raise ValueError(
                    f"{name} shape {tuple(v_arr.shape)} must match expected {expected_shape}"
                )
            if v_arr.size > 0:
                is_valid = mx.all(mx.isfinite(v_arr) & (v_arr >= 0.0))
                mx.eval(is_valid)
                if not bool(is_valid.item()):
                    raise ValueError(f"{name} must be finite and non-negative")
            return v_arr
        np_raw = arr.detach().cpu().numpy() if hasattr(arr, "detach") else arr
        np_arr = np.asarray(np_raw, dtype=np.float32)
        if tuple(np_arr.shape) != expected_shape:
            raise ValueError(
                f"{name} shape {tuple(np_arr.shape)} must match expected {expected_shape}"
            )
        if not (np.isfinite(np_arr).all() and np.all(np_arr >= 0.0)):
            raise ValueError(f"{name} must be finite and non-negative")
        return mx.array(np_arr, dtype=mx.float32)

    def fit_summary_whitening(
        self,
        window_inputs: np.ndarray | Any,
        static_inputs: np.ndarray | Any | None = None,
        reg: float = 1e-3,
        chunk_size: int = 16384,
    ) -> None:
        """Fit centered ZCA Mahalanobis whitening via chunked accumulation (float64 cov)."""
        if not self.config.use_summary_skip:
            return
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        n_rows = len(window_inputs)
        if n_rows < 2:
            return
        mx = self.mx
        use_gpu = n_rows >= 1024 and mx.metal.is_available()
        d_sum = self.config.summary_dim
        sum_s = np.zeros((d_sum,), dtype=np.float64)
        sum_ss = np.zeros((d_sum, d_sum), dtype=np.float64)

        for start in range(0, n_rows, chunk_size):
            end = min(n_rows, start + chunk_size)
            w_slice = window_inputs[start:end]
            s_slice = None if static_inputs is None else static_inputs[start:end]
            if use_gpu:
                w_arr, s_arr = self._validate_inputs_np_or_mx(w_slice, s_slice)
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
                if self.config.num_static_features > 0:
                    if s_slice is None:
                        raise ValueError("static_inputs required when num_static_features > 0")
                    s_np = np.asarray(s_slice, dtype=np.float64)
                    s_skip = _INPUT_SOFT_CLIP * np.arcsinh(s_np / _INPUT_SOFT_CLIP)
                    s_log_rms = 0.5 * np.log(s_skip * s_skip + 1e-4)
                    s_chunk_64 = np.concatenate(
                        [win_mean, win_log_rms, win_latest, s_skip, s_log_rms], axis=-1
                    )
                else:
                    s_chunk_64 = np.concatenate([win_mean, win_log_rms, win_latest], axis=-1)
            sum_s += s_chunk_64.sum(axis=0)
            sum_ss += s_chunk_64.T @ s_chunk_64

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

        self.summary_mean = mx.array(s_mean_1d.astype(np.float32), dtype=mx.float32)
        self.summary_whiten = mx.array(whiten.astype(np.float32), dtype=mx.float32)
        mx.eval(self.summary_mean, self.summary_whiten)

    def precompute_inputs(
        self,
        window_inputs: np.ndarray | Any,
        static_inputs: np.ndarray | Any | None = None,
        *,
        device: str = "auto",
        chunk_size: int = 32768,
    ) -> MlxPrecomputedInputs:
        """Transform dataset inputs once outside multi-epoch training/eval loops."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        mx = self.mx
        stream = _resolve_stream(mx, device)

        def _precompute_chunk(w_slice: Any, s_slice: Any | None) -> MlxPrecomputedInputs:
            w_arr, s_arr = self._validate_inputs_np_or_mx(w_slice, s_slice)
            use_raw_metal = (
                stream != mx.cpu
                and mx.metal.is_available()
                and int(w_arr.shape[0]) > 0
                and self.config.num_static_features <= 256
            )
            with mx.stream(stream):
                if use_raw_metal:
                    raw_fn = _get_raw_features_metal_fn(
                        self.config.window_size,
                        self.config.num_features,
                        self.config.num_static_features,
                        self.config.resolved_rv_static_features,
                        self.config.input_leak,
                        self.config.use_summary_skip,
                    )
                    flat_bounded, summary_x, vov_x = raw_fn(
                        w_arr, s_arr, self.summary_mean, self.summary_whiten
                    )
                else:
                    bounded_win = _bound_inputs(mx, w_arr, self.config.input_leak)
                    flat_win = bounded_win.reshape(w_arr.shape[0], -1)
                    if s_arr is not None:
                        bounded_static = _bound_inputs(mx, s_arr, self.config.input_leak)
                        flat_bounded = mx.concatenate([flat_win, bounded_static], axis=-1)
                    else:
                        bounded_static = None
                        flat_bounded = flat_win

                    summary_x = None
                    vov_x = None
                    if self.config.use_summary_skip:
                        assert self.summary_mean is not None and self.summary_whiten is not None
                        win_skip = _skip_source(mx, w_arr)
                        static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
                        summary_raw = (
                            _summary_features_mx(mx, win_skip, static_skip) - self.summary_mean
                        )
                        summary_x = summary_raw @ self.summary_whiten
                        vov_x = _vov_features_mx(
                            mx,
                            bounded_win,
                            bounded_static,
                            num_rv_static=self.config.resolved_rv_static_features,
                        )

            to_eval = [arr for arr in (flat_bounded, summary_x, vov_x) if arr is not None]
            mx.eval(*to_eval)
            return MlxPrecomputedInputs(
                flat_bounded=flat_bounded,
                summary_x=summary_x,
                vov_x=vov_x,
            )

        n_rows = len(window_inputs)
        if n_rows <= chunk_size:
            return _precompute_chunk(window_inputs, static_inputs)

        chunks: list[MlxPrecomputedInputs] = []
        for start in range(0, n_rows, chunk_size):
            end = min(n_rows, start + chunk_size)
            s_slice = None if static_inputs is None else static_inputs[start:end]
            chunks.append(_precompute_chunk(window_inputs[start:end], s_slice))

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
        return MlxPrecomputedInputs(
            flat_bounded=flat_bounded,
            summary_x=summary_x,
            vov_x=vov_x,
        )

    def _get_compiled_raw_predict(
        self, device_key: str, *, has_w_var: bool, has_s_var: bool
    ) -> Any:
        cache_key = f"{device_key}_w{int(has_w_var)}_s{int(has_s_var)}"
        fn = self._compiled_raw_predict.get(cache_key)
        if fn is not None:
            return fn
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        use_metal = device_key == "gpu" and mx.metal.is_available()
        use_raw_metal = (
            use_metal and not has_w_var and not has_s_var and cfg.num_static_features <= 256
        )
        raw_fn = (
            _get_raw_features_metal_fn(
                cfg.window_size,
                cfg.num_features,
                cfg.num_static_features,
                cfg.resolved_rv_static_features,
                cfg.input_leak,
                cfg.use_summary_skip,
            )
            if use_raw_metal
            else None
        )

        def _predict_raw(
            cache_tup: tuple[Any, ...],
            w_arr: Any,
            s_arr: Any | None,
            summary_mean: Any | None,
            summary_whiten: Any | None,
            w_var_arr: Any | None,
            s_var_arr: Any | None,
        ) -> tuple[Any, Any, Any, Any]:
            if raw_fn is not None and int(w_arr.shape[0]) > 0:
                flat_bounded, summary_x, vov_x = raw_fn(w_arr, s_arr, summary_mean, summary_whiten)
                flat_var, summary_var = None, None
            else:
                bounded_win = _bound_inputs(mx, w_arr, cfg.input_leak)
                flat_win = bounded_win.reshape(w_arr.shape[0], -1)
                if s_arr is not None:
                    bounded_static = _bound_inputs(mx, s_arr, cfg.input_leak)
                    flat_bounded = mx.concatenate([flat_win, bounded_static], axis=-1)
                else:
                    bounded_static = None
                    flat_bounded = flat_win

                if cfg.use_summary_skip:
                    assert summary_mean is not None and summary_whiten is not None
                    win_skip = _skip_source(mx, w_arr)
                    static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
                    summary_raw = _summary_features_mx(mx, win_skip, static_skip) - summary_mean
                    summary_x = summary_raw @ summary_whiten
                    vov_x = _vov_features_mx(
                        mx,
                        bounded_win,
                        bounded_static,
                        num_rv_static=cfg.resolved_rv_static_features,
                    )
                else:
                    win_skip = None
                    static_skip = None
                    summary_x = None
                    vov_x = None

                flat_var, summary_var = _compute_input_variances_mx(
                    mx,
                    w_arr,
                    s_arr,
                    w_var_arr,
                    s_var_arr,
                    win_skip,
                    static_skip,
                    summary_whiten,
                    input_leak=cfg.input_leak,
                    use_summary_skip=cfg.use_summary_skip,
                )

            return _forward_eval_cached_tuple(
                mx,
                cache_tup,
                flat_bounded,
                summary_x,
                vov_x,
                flat_var,
                summary_var,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                use_metal=use_metal,
            )

        def _predict_raw_no_var(
            cache_tup: tuple[Any, ...],
            w_arr: Any,
            s_arr: Any | None,
            summary_mean: Any | None,
            summary_whiten: Any | None,
        ) -> tuple[Any, Any, Any, Any]:
            return _predict_raw(cache_tup, w_arr, s_arr, summary_mean, summary_whiten, None, None)

        compiled = mx.compile(_predict_raw if (has_w_var or has_s_var) else _predict_raw_no_var)
        self._compiled_raw_predict[cache_key] = compiled
        return compiled

    def _get_compiled_precomputed_predict(self, device_key: str) -> Any:
        fn = self._compiled_precomputed_predict.get(device_key)
        if fn is not None:
            return fn
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        use_metal = device_key == "gpu" and mx.metal.is_available()

        def _predict_pre(
            cache_tup: tuple[Any, ...],
            flat_bounded: Any,
            summary_x: Any | None,
            vov_x: Any | None,
        ) -> tuple[Any, Any, Any, Any]:
            return _forward_eval_cached_tuple(
                mx,
                cache_tup,
                flat_bounded,
                summary_x,
                vov_x,
                None,
                None,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                use_metal=use_metal,
            )

        compiled = mx.compile(_predict_pre)
        self._compiled_precomputed_predict[device_key] = compiled
        return compiled

    def _get_compiled_eval_selection(
        self,
        *,
        loss_mode: str,
        hybrid_crps_weight: float = 0.5,
        device_key: str,
    ) -> Any:
        cache_key = (loss_mode, float(hybrid_crps_weight), device_key)
        fn = self._compiled_eval_selection.get(cache_key)
        if fn is not None:
            return fn
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        use_metal = device_key == "gpu" and mx.metal.is_available()
        crps_w = float(hybrid_crps_weight)

        def _eval_sel(
            cache_tup: tuple[Any, ...],
            flat_bounded: Any,
            summary_x: Any | None,
            vov_x: Any | None,
            target: Any,
        ) -> tuple[Any, Any]:
            mean, ale, epi, _ = _forward_eval_cached_tuple(
                mx,
                cache_tup,
                flat_bounded,
                summary_x,
                vov_x,
                None,
                None,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                use_metal=use_metal,
            )
            batch_count = float(target.shape[0])
            nll_sum = _predictive_gaussian_nll_mx(mx, mean, ale, epi, target) * batch_count
            if loss_mode in ("elbo_gaussian", "predictive_gaussian"):
                sel_sum = nll_sum
            elif loss_mode == "hybrid_predictive_crps":
                sel_sum = (
                    _predictive_nll_crps_hybrid_mx(
                        mx,
                        mean,
                        ale,
                        epi,
                        target,
                        crps_weight=crps_w,
                    )
                    * batch_count
                )
            else:
                raise ValueError(f"unsupported loss_mode: {loss_mode!r}")
            return nll_sum, sel_sum

        compiled = mx.compile(_eval_sel)
        self._compiled_eval_selection[cache_key] = compiled
        return compiled

    def _predict_uncertain_composite_mx(
        self,
        cache_tup: tuple[Any, ...],
        w_arr: Any,
        s_arr: Any | None,
        w_var_arr: Any | None,
        s_var_arr: Any | None,
        *,
        use_metal: bool,
    ) -> tuple[Any, Any, Any, Any]:
        """Uncertain-input forward matching PyTorch composite Jacobian delta-method parity."""
        mx = self.mx
        cfg = self.config
        batch = int(w_arr.shape[0])
        d_feat = cfg.num_features
        w_len = cfg.window_size
        inv_w = 1.0 / float(w_len)
        tanh_w = mx.tanh(w_arr / _INPUT_SOFT_CLIP)
        bounded_win = _INPUT_SOFT_CLIP * tanh_w
        win_deriv = 1.0 - tanh_w * tanh_w
        if cfg.input_leak > 0.0:
            bounded_win = bounded_win + cfg.input_leak * mx.clip(w_arr, -1.0e4, 1.0e4)
            win_deriv = win_deriv + cfg.input_leak * mx.where(mx.abs(w_arr) < 1.0e4, 1.0, 0.0)

        flat_win = bounded_win.reshape(batch, -1)
        if s_arr is not None:
            tanh_s = mx.tanh(s_arr / _INPUT_SOFT_CLIP)
            bounded_static = _INPUT_SOFT_CLIP * tanh_s
            static_deriv = 1.0 - tanh_s * tanh_s
            if cfg.input_leak > 0.0:
                bounded_static = bounded_static + cfg.input_leak * mx.clip(s_arr, -1.0e4, 1.0e4)
                static_deriv = static_deriv + cfg.input_leak * mx.where(
                    mx.abs(s_arr) < 1.0e4, 1.0, 0.0
                )
            flat_bounded = mx.concatenate([flat_win, bounded_static], axis=-1)
        else:
            bounded_static = None
            static_deriv = None
            flat_bounded = flat_win

        assert self.summary_mean is not None and self.summary_whiten is not None
        win_skip = _skip_source(mx, w_arr)
        static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
        summary_x = (_summary_features_mx(mx, win_skip, static_skip) - self.summary_mean) @ (
            self.summary_whiten
        )
        vov_x = _vov_features_mx(
            mx,
            bounded_win,
            bounded_static,
            num_rv_static=cfg.resolved_rv_static_features,
        )

        value = flat_bounded
        value_sq = flat_bounded * flat_bounded
        variance: Any | None = None
        last_idx = self.num_bnn_layers - 1
        penultimate_idx = last_idx - 1
        offdiag_cov_utri: Any | None = None
        has_utri = self.utri_idx_i is not None and self.utri_idx_j is not None
        utri_base = (self.num_bnn_layers + (2 if cfg.use_summary_skip else 0)) * 5
        h_mean = flat_bounded
        act_derivs: list[Any] = []
        for idx in range(self.num_bnn_layers):
            off = idx * 5
            w_mu_t = cache_tup[off]
            b_mu = cache_tup[off + 1]
            w_var_t = cache_tup[off + 2]
            b_var = cache_tup[off + 3]
            prev_var = variance
            out_mean = value @ w_mu_t + b_mu
            if variance is None:
                out_var = value_sq @ w_var_t + b_var
            else:
                var_pair_t = cache_tup[off + 4]
                out_var = (
                    mx.concatenate([mx.maximum(variance, 0.0), value_sq], axis=-1) @ var_pair_t
                    + b_var
                )
            value = out_mean
            variance = mx.maximum(out_var, 0.0)
            z_mean = h_mean @ w_mu_t + b_mu
            if idx < last_idx:
                if idx == penultimate_idx and prev_var is not None and has_utri:
                    p_utri_t = cache_tup[utri_base]
                    cov_z_utri = mx.maximum(prev_var, 0.0) @ p_utri_t
                    value, variance, offdiag_cov_utri = _npn_moments_and_offdiag_utri_mx(
                        mx,
                        value,
                        variance,
                        cov_z_utri,
                        self.utri_idx_i,
                        self.utri_idx_j,
                        r=1.0,
                        q=2.0,
                        tau=1.0,
                        alpha=cfg.stein_alpha,
                        use_metal=use_metal,
                    )
                else:
                    value, variance = _npn_moments_mx(
                        mx,
                        value,
                        variance,
                        r=1.0,
                        q=2.0,
                        tau=1.0,
                        alpha=cfg.stein_alpha,
                        use_metal=use_metal,
                    )
                value_sq = value * value
                exp_t = mx.exp(-0.5 * z_mean * z_mean)
                h_mean = 1.0 - 2.0 * exp_t + (cfg.stein_alpha * z_mean if cfg.stein_alpha else 0.0)
                act_derivs.append(2.0 * z_mean * exp_t + cfg.stein_alpha)
            elif offdiag_cov_utri is not None and has_utri:
                w_out_utri_t = cache_tup[utri_base + 1]
                offdiag_out_var = 2.0 * (offdiag_cov_utri @ w_out_utri_t)
                variance = mx.maximum(variance + offdiag_out_var, 0.0)
        assert variance is not None

        s_off = self.num_bnn_layers * 5
        sw_mu_t = cache_tup[s_off]
        sb_mu = cache_tup[s_off + 1]
        sw_var_t = cache_tup[s_off + 2]
        sb_var = cache_tup[s_off + 3]
        s_mean = summary_x @ sw_mu_t + sb_mu
        s_var = (summary_x * summary_x) @ sw_var_t + sb_var
        value = value + s_mean
        variance = variance + mx.maximum(s_var, 0.0)

        mean_col = value[:, 0]
        raw_var_mean = value[:, 1]
        raw_epistemic = variance[:, 0]
        raw_var_variance = variance[:, 1]

        v_off = (self.num_bnn_layers + 1) * 5
        vw_mu_t = cache_tup[v_off]
        vb_mu = cache_tup[v_off + 1]
        vw_var_t = cache_tup[v_off + 2]
        vb_var = cache_tup[v_off + 3]
        v_mean = vov_x @ vw_mu_t + vb_mu
        v_var = (vov_x * vov_x) @ vw_var_t + vb_var
        raw_var_mean = raw_var_mean + v_mean[:, 0]
        raw_var_variance = raw_var_variance + v_var[:, 0]

        # Composite Jacobian J * D * J^T matching BayesianReturnModel._composite_input_variance.
        w_out = self.params[f"bnn_{last_idx}_w_mu"]
        g_trunk = mx.broadcast_to(w_out[None, :, :], (batch, 2, w_out.shape[1]))
        for idx in range(last_idx - 1, -1, -1):
            w_l = self.params[f"bnn_{idx}_w_mu"]
            g_trunk = (g_trunk * act_derivs[idx][:, None, :]) @ w_l

        win_dim = w_len * d_feat
        g_win = g_trunk[:, :, :win_dim].reshape(batch, 2, w_len, d_feat) * win_deriv[:, None, :, :]
        g_stat = g_trunk[:, :, win_dim:] * static_deriv[:, None, :] if s_arr is not None else None

        g_raw = self.params["skip_w_mu"] @ self.summary_whiten.T
        win_msq = mx.mean(win_skip * win_skip, axis=1, keepdims=True) + 1e-4
        win_skip_deriv = mx.rsqrt(1.0 + mx.square(w_arr / _INPUT_SOFT_CLIP))
        k_mean_w = win_skip_deriv * inv_w
        k_lrms_w = (win_skip * (inv_w / win_msq)) * win_skip_deriv
        g_win_skip = (
            g_raw[:, :d_feat].reshape(1, 2, 1, d_feat) * k_mean_w[:, None, :, :]
            + g_raw[:, d_feat : 2 * d_feat].reshape(1, 2, 1, d_feat) * k_lrms_w[:, None, :, :]
        )
        latest_w = g_raw[:, 2 * d_feat : 3 * d_feat].reshape(1, 2, 1, d_feat)
        if w_len > 1:
            latest_w = mx.pad(latest_w, [(0, 0), (0, 0), (w_len - 1, 0), (0, 0)])
        g_win = g_win + g_win_skip + latest_w * win_skip_deriv[:, None, :, :]

        skip_w_var = sw_var_t.T
        sum_var = mx.zeros((batch, int(self.summary_whiten.shape[1])), dtype=mx.float32)
        if w_var_arr is not None:
            k_lat_parts = (
                [mx.zeros((batch, w_len - 1, d_feat), dtype=mx.float32)] if w_len > 1 else []
            )
            k_lat_parts.append(win_skip_deriv[:, -1:, :])
            k_lat_w = (
                k_lat_parts[0] if len(k_lat_parts) == 1 else mx.concatenate(k_lat_parts, axis=1)
            )
            a00 = mx.sum(w_var_arr * k_mean_w * k_mean_w, axis=1)
            a11 = mx.sum(w_var_arr * k_lrms_w * k_lrms_w, axis=1)
            a22 = mx.sum(w_var_arr * k_lat_w * k_lat_w, axis=1)
            a01 = mx.sum(w_var_arr * k_mean_w * k_lrms_w, axis=1)
            a02 = mx.sum(w_var_arr * k_mean_w * k_lat_w, axis=1)
            a12 = mx.sum(w_var_arr * k_lrms_w * k_lat_w, axis=1)
            w0 = self.summary_whiten[:d_feat]
            w1 = self.summary_whiten[d_feat : 2 * d_feat]
            w2 = self.summary_whiten[2 * d_feat : 3 * d_feat]
            sum_var = (
                sum_var
                + a00 @ (w0 * w0)
                + a11 @ (w1 * w1)
                + a22 @ (w2 * w2)
                + 2.0 * (a01 @ (w0 * w1) + a02 @ (w0 * w2) + a12 @ (w1 * w2))
            )

        if s_arr is not None:
            assert static_skip is not None and g_stat is not None
            s_feat = cfg.num_static_features
            off_s = 3 * d_feat
            stat_msq = static_skip * static_skip + 1e-4
            stat_skip_deriv = mx.rsqrt(1.0 + mx.square(s_arr / _INPUT_SOFT_CLIP))
            k_s0 = stat_skip_deriv
            k_s1 = (static_skip / stat_msq) * stat_skip_deriv
            g_stat_skip = (
                g_raw[None, :, off_s : off_s + s_feat] * k_s0[:, None, :]
                + g_raw[None, :, off_s + s_feat : off_s + 2 * s_feat] * k_s1[:, None, :]
            )
            g_stat = g_stat + g_stat_skip
            if s_var_arr is not None:
                b00 = s_var_arr * k_s0 * k_s0
                b11 = s_var_arr * k_s1 * k_s1
                b01 = s_var_arr * k_s0 * k_s1
                ws0 = self.summary_whiten[off_s : off_s + s_feat]
                ws1 = self.summary_whiten[off_s + s_feat : off_s + 2 * s_feat]
                sum_var = (
                    sum_var + b00 @ (ws0 * ws0) + b11 @ (ws1 * ws1) + 2.0 * (b01 @ (ws0 * ws1))
                )
        skip_var_out = mx.maximum(sum_var, 0.0) @ skip_w_var.T

        w_vov = self.params["vov_w_mu"][0]
        vov_w_var = vw_var_t[:, 0]
        abs_bx = mx.abs(bounded_win)
        sign_bx = mx.sign(bounded_win)
        dev = abs_bx - mx.mean(abs_bx, axis=1, keepdims=True)
        var_abs = mx.mean(dev * dev, axis=1, keepdims=True) + 1e-4
        rms = mx.sqrt(mx.mean(bounded_win * bounded_win, axis=1, keepdims=True) + 1e-4)
        max_abs = mx.max(abs_bx, axis=1, keepdims=True)
        is_max = (abs_bx == max_abs).astype(mx.float32)
        amax_mask = is_max / mx.maximum(mx.sum(is_max, axis=1, keepdims=True), 1.0)
        j_vov0 = (2.0 * dev * (inv_w / var_abs)) * sign_bx * win_deriv
        j_vov1 = (amax_mask * sign_bx - bounded_win * (inv_w / rms)) * win_deriv
        g_vov_win = (
            w_vov[:d_feat].reshape(1, 1, d_feat) * j_vov0
            + w_vov[d_feat : 2 * d_feat].reshape(1, 1, d_feat) * j_vov1
        )
        g_win = mx.stack([g_win[:, 0], g_win[:, 1] + g_vov_win], axis=1)
        vov_var_acc = mx.zeros((batch,), dtype=mx.float32)
        if w_var_arr is not None:
            v0_var = mx.sum(j_vov0 * j_vov0 * w_var_arr, axis=1)
            v1_var = mx.sum(j_vov1 * j_vov1 * w_var_arr, axis=1)
            vov_var_acc = (
                vov_var_acc + v0_var @ vov_w_var[:d_feat] + v1_var @ vov_w_var[d_feat : 2 * d_feat]
            )

        r_cnt = cfg.resolved_rv_static_features
        if r_cnt > 0:
            assert bounded_static is not None and static_deriv is not None and g_stat is not None
            rv_static = bounded_static[:, :r_cnt]
            inv_rv = 1.0 / float(r_cnt)
            rv_dev = rv_static - mx.mean(rv_static, axis=-1, keepdims=True)
            rv_std = mx.sqrt(mx.mean(rv_dev * rv_dev, axis=-1, keepdims=True) + 1e-4)
            abs_rv_dev = mx.abs(rv_dev)
            rv_max_val = mx.max(abs_rv_dev, axis=-1, keepdims=True)
            is_rv_max = (abs_rv_dev == rv_max_val).astype(mx.float32)
            rv_max_mask = is_rv_max / mx.maximum(mx.sum(is_rv_max, axis=-1, keepdims=True), 1.0)
            u_rv = rv_max_mask * mx.sign(rv_dev)
            d_rv_max = u_rv - mx.mean(u_rv, axis=-1, keepdims=True)

            j_rv_std = (rv_dev * (inv_rv / rv_std)) * static_deriv[:, :r_cnt]
            j_rv_max = d_rv_max * static_deriv[:, :r_cnt]
            g_rv_raw = w_vov[2 * d_feat] * j_rv_std + w_vov[2 * d_feat + 2] * j_rv_max
            j_rv_slope = None
            if r_cnt > 1:
                s_sgn = mx.sign(rv_static[:, 0] - rv_static[:, -1])[:, None]
                if r_cnt == 2:
                    slope_unit = mx.concatenate([s_sgn, -s_sgn], axis=-1)
                else:
                    slope_unit = mx.concatenate(
                        [s_sgn, mx.zeros((batch, r_cnt - 2), dtype=mx.float32), -s_sgn],
                        axis=-1,
                    )
                j_rv_slope = slope_unit * static_deriv[:, :r_cnt]
                g_rv_raw = g_rv_raw + w_vov[2 * d_feat + 1] * j_rv_slope
            g_vov_stat = (
                mx.pad(g_rv_raw, [(0, 0), (0, cfg.num_static_features - r_cnt)])
                if r_cnt < cfg.num_static_features
                else g_rv_raw
            )
            g_stat = mx.stack([g_stat[:, 0], g_stat[:, 1] + g_vov_stat], axis=1)
            if s_var_arr is not None:
                sv_r = s_var_arr[:, :r_cnt]
                vov_var_acc = (
                    vov_var_acc
                    + vov_w_var[2 * d_feat] * mx.sum(j_rv_std * j_rv_std * sv_r, axis=1)
                    + vov_w_var[2 * d_feat + 2] * mx.sum(j_rv_max * j_rv_max * sv_r, axis=1)
                )
                if j_rv_slope is not None:
                    vov_var_acc = vov_var_acc + vov_w_var[2 * d_feat + 1] * mx.sum(
                        j_rv_slope * j_rv_slope * sv_r, axis=1
                    )

        in_var = mx.zeros((batch, 2), dtype=mx.float32)
        if w_var_arr is not None:
            in_var = in_var + mx.sum(g_win * g_win * w_var_arr[:, None, :, :], axis=(2, 3))
        if s_arr is not None and s_var_arr is not None:
            assert g_stat is not None
            in_var = in_var + mx.sum(g_stat * g_stat * s_var_arr[:, None, :], axis=2)
        in_var = in_var + skip_var_out

        raw_epistemic = raw_epistemic + in_var[:, 0]
        raw_var_variance = raw_var_variance + in_var[:, 1] + vov_var_acc
        clamped_var_variance = mx.maximum(raw_var_variance, 0.0)
        aleatoric = _lognormal_aleatoric_moments_mx(
            mx,
            raw_var_mean,
            clamped_var_variance,
            self._z11_nodes,
            self._w11_nodes,
            variance_floor=cfg.variance_floor,
            use_metal=use_metal,
        )
        epistemic = mx.maximum(raw_epistemic, 0.0)
        return mean_col, aleatoric, epistemic, aleatoric + epistemic

    def predict(
        self,
        window_inputs: np.ndarray | Any,
        static_inputs: np.ndarray | Any | None = None,
        *,
        window_variance: np.ndarray | Any | None = None,
        static_variance: np.ndarray | Any | None = None,
        device: str = "auto",
        compiled: bool = True,
        sync: bool = True,
    ) -> MlxModelOutput:
        """Run analytical Stein-Weierstrass forward inference."""
        mx = self.mx
        w_arr, s_arr = self._validate_inputs_np_or_mx(window_inputs, static_inputs)
        stream = _resolve_stream(mx, device, batch_size=int(w_arr.shape[0]))
        device_key = "cpu" if stream == mx.cpu else "gpu"
        w_var_arr = None
        s_var_arr = None
        batch = int(w_arr.shape[0])
        if window_variance is not None:
            w_var_arr = self._validate_variance_array(
                window_variance, tuple(w_arr.shape), "window_variance"
            )
        if static_variance is not None:
            if self.config.num_static_features == 0:
                if isinstance(static_variance, mx.array):
                    sv_shape = tuple(static_variance.shape)
                else:
                    sv_raw = (
                        static_variance.detach().cpu().numpy()
                        if hasattr(static_variance, "detach")
                        else static_variance
                    )
                    sv_shape = tuple(np.asarray(sv_raw).shape)
                if len(sv_shape) != 2 or sv_shape != (batch, 0):
                    raise ValueError(
                        f"expected empty static_variance ({batch}, 0) when "
                        f"num_static_features=0, got {sv_shape}"
                    )
            else:
                assert s_arr is not None
                s_var_arr = self._validate_variance_array(
                    static_variance, tuple(s_arr.shape), "static_variance"
                )

        cache_tup = self._get_eval_cache_tuple()
        if self.config.use_summary_skip and (w_var_arr is not None or s_var_arr is not None):
            with mx.stream(stream):
                mean, ale, epi, tot = self._predict_uncertain_composite_mx(
                    cache_tup,
                    w_arr,
                    s_arr,
                    w_var_arr,
                    s_var_arr,
                    use_metal=(device_key == "gpu"),
                )
        elif compiled:
            has_wv = w_var_arr is not None
            has_sv = s_var_arr is not None
            fn = self._get_compiled_raw_predict(
                device_key,
                has_w_var=has_wv,
                has_s_var=has_sv,
            )
            with mx.stream(stream):
                if has_wv or has_sv:
                    mean, ale, epi, tot = fn(
                        cache_tup,
                        w_arr,
                        s_arr,
                        self.summary_mean,
                        self.summary_whiten,
                        w_var_arr,
                        s_var_arr,
                    )
                else:
                    mean, ale, epi, tot = fn(
                        cache_tup,
                        w_arr,
                        s_arr,
                        self.summary_mean,
                        self.summary_whiten,
                    )
        else:
            with mx.stream(stream):
                bounded_win = _bound_inputs(mx, w_arr, self.config.input_leak)
                flat_win = bounded_win.reshape(w_arr.shape[0], -1)
                if s_arr is not None:
                    bounded_static = _bound_inputs(mx, s_arr, self.config.input_leak)
                    flat_bounded = mx.concatenate([flat_win, bounded_static], axis=-1)
                else:
                    bounded_static = None
                    flat_bounded = flat_win
                if self.config.use_summary_skip:
                    assert self.summary_mean is not None and self.summary_whiten is not None
                    win_skip = _skip_source(mx, w_arr)
                    static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
                    summary_raw = (
                        _summary_features_mx(mx, win_skip, static_skip) - self.summary_mean
                    )
                    summary_x = summary_raw @ self.summary_whiten
                    vov_x = _vov_features_mx(
                        mx,
                        bounded_win,
                        bounded_static,
                        num_rv_static=self.config.resolved_rv_static_features,
                    )
                else:
                    win_skip = None
                    static_skip = None
                    summary_x = None
                    vov_x = None
                flat_var, summary_var = _compute_input_variances_mx(
                    mx,
                    w_arr,
                    s_arr,
                    w_var_arr,
                    s_var_arr,
                    win_skip,
                    static_skip,
                    self.summary_whiten,
                    input_leak=self.config.input_leak,
                    use_summary_skip=self.config.use_summary_skip,
                )
                mean, ale, epi, tot = _forward_eval_cached_tuple(
                    mx,
                    cache_tup,
                    flat_bounded,
                    summary_x,
                    vov_x,
                    flat_var,
                    summary_var,
                    num_bnn_layers=self.num_bnn_layers,
                    use_summary_skip=self.config.use_summary_skip,
                    variance_floor=self.config.variance_floor,
                    stein_alpha=self.config.stein_alpha,
                    utri_idx_i=self.utri_idx_i,
                    utri_idx_j=self.utri_idx_j,
                    z11_nodes=self._z11_nodes,
                    w11_nodes=self._w11_nodes,
                    use_metal=(device_key == "gpu"),
                )
        if sync:
            mx.eval(mean, ale, epi, tot)
        return MlxModelOutput(mean, ale, epi, tot)

    def predict_precomputed(
        self,
        precomputed: MlxPrecomputedInputs,
        *,
        device: str = "auto",
        sync: bool = True,
    ) -> MlxModelOutput:
        """Compiled inference on already-precomputed arrays."""
        mx = self.mx
        stream = _resolve_stream(mx, device, batch_size=int(precomputed.flat_bounded.shape[0]))
        device_key = "cpu" if stream == mx.cpu else "gpu"
        cache_tup = self._get_eval_cache_tuple()
        fn = self._get_compiled_precomputed_predict(device_key)
        with mx.stream(stream):
            mean, ale, epi, tot = fn(
                cache_tup,
                precomputed.flat_bounded,
                precomputed.summary_x,
                precomputed.vov_x,
            )
        if sync:
            mx.eval(mean, ale, epi, tot)
        return MlxModelOutput(mean, ale, epi, tot)

    def predict_split(
        self,
        precomputed: MlxPrecomputedInputs,
        batch_size: int,
        *,
        device: str = "auto",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict an entire split in batches, returning NumPy float32 arrays."""
        mx = self.mx
        total = int(precomputed.flat_bounded.shape[0])
        stream = _resolve_stream(mx, device, batch_size=total)
        device_resolved = "cpu" if stream == mx.cpu else "gpu"
        means: list[Any] = []
        ales: list[Any] = []
        epis: list[Any] = []
        tots: list[Any] = []
        with mx.stream(stream):
            for start in range(0, total, batch_size):
                end = min(total, start + batch_size)
                out = self.predict_precomputed(
                    precomputed.slice_batch(start, end),
                    device=device_resolved,
                    sync=False,
                )
                means.append(out.mean)
                ales.append(out.aleatoric_variance)
                epis.append(out.epistemic_variance)
                tots.append(out.total_variance)
            cat_mean = means[0] if len(means) == 1 else mx.concatenate(means, axis=0)
            cat_ale = ales[0] if len(ales) == 1 else mx.concatenate(ales, axis=0)
            cat_epi = epis[0] if len(epis) == 1 else mx.concatenate(epis, axis=0)
            cat_tot = tots[0] if len(tots) == 1 else mx.concatenate(tots, axis=0)
        mx.eval(cat_mean, cat_ale, cat_epi, cat_tot)
        return (
            np.array(cat_mean, dtype=np.float32),
            np.array(cat_ale, dtype=np.float32),
            np.array(cat_epi, dtype=np.float32),
            np.array(cat_tot, dtype=np.float32),
        )

    def kl_divergence(self, *, free_bits_per_neuron: float = 0.0) -> Any:
        """Compute total analytical KL divergence across all Bayesian layers."""
        mx = self.mx
        total_kl = mx.array(0.0, dtype=mx.float32)
        for prefix in self._layer_keys:
            _, _, layer_kl = _layer_moments_and_kl(
                mx,
                self.params[f"{prefix}_w_mu"],
                self.params[f"{prefix}_w_rho"],
                self.params[f"{prefix}_b_mu"],
                self.params[f"{prefix}_b_rho"],
                std_floor=self.config.std_floor,
                inv_w_prior_var=self.priors[f"{prefix}_inv_w"],
                log_w_prior_var=self.priors[f"{prefix}_log_w"],
                inv_b_prior_var=self.priors[f"{prefix}_inv_b"],
                log_b_prior_var=self.priors[f"{prefix}_log_b"],
                w_prior_mean=self.priors.get(f"{prefix}_w_prior_mean"),
                compute_kl=True,
                free_bits_per_neuron=free_bits_per_neuron,
            )
            total_kl = total_kl + layer_kl
        mx.eval(total_kl)
        return total_kl

    def eb_update(
        self,
        beta: float = 1.0,
        *,
        eb_prior_floor: float = 0.0,
        hidden_prior_floors: Sequence[float] | None = None,
    ) -> list[float]:
        """Closed-form damped Empirical-Bayes update of per-layer prior_std."""
        mx = self.mx
        half_beta = 0.5 * max(float(beta), 0.0)
        sq_sums = []
        counts = []
        for prefix in self._layer_keys:
            w_mu = self.params[f"{prefix}_w_mu"]
            w_rho = self.params[f"{prefix}_w_rho"]
            w_std = self.config.std_floor + _softplus(mx, w_rho)
            w_prior_mean = self.priors.get(f"{prefix}_w_prior_mean")
            w_diff = w_mu - w_prior_mean if w_prior_mean is not None else w_mu
            sq_sum = mx.sum(w_diff * w_diff + w_std * w_std)
            sq_sums.append(sq_sum)
            counts.append(float(w_mu.size))

        mx.eval(*sq_sums)
        floor = float(eb_prior_floor)
        hidden_count = max(self.num_bnn_layers - 1, 0)
        new_stds: list[float] = []
        to_eval: list[Any] = []
        for idx, prefix in enumerate(self._layer_keys):
            meta = self._layer_meta[prefix]
            if meta.get("has_prior_std_map", False):
                new_stds.append(float(meta["prior_std"]))
                continue
            second_moment_sum = float(sq_sums[idx].item())
            count = counts[idx]
            lambda_hat = max(
                (meta["eb_b0"] + half_beta * second_moment_sum)
                / (_EB_A0 + half_beta * count + 1.0),
                _EB_LAMBDA_MIN,
            )
            lambda_old = meta["prior_std"] ** 2
            lambda_new = max(
                (1.0 - _EB_ALPHA) * lambda_old + _EB_ALPHA * lambda_hat,
                _EB_LAMBDA_MIN,
            )
            new_std = math.sqrt(lambda_new)
            layer_floor = (
                min(floor, float(hidden_prior_floors[idx]))
                if hidden_prior_floors is not None and idx < hidden_count
                else floor
            )
            if floor > 0.0 and new_std < layer_floor:
                new_std = layer_floor
                lambda_new = layer_floor * layer_floor
            meta["prior_std"] = new_std
            inv_arr = mx.array(1.0 / lambda_new, dtype=mx.float32)
            log_arr = mx.array(math.log(lambda_new), dtype=mx.float32)
            self.priors[f"{prefix}_inv_w"] = inv_arr
            self.priors[f"{prefix}_log_w"] = log_arr
            to_eval.extend((inv_arr, log_arr))
            new_stds.append(new_std)
        if to_eval:
            mx.eval(*to_eval)
        return new_stds

    def loss_and_grads(
        self,
        precomputed: MlxPrecomputedInputs,
        target: np.ndarray | Any,
        *,
        loss_mode: str = "elbo_gaussian",
        beta: float = 0.5,
        effective_examples: float = 1000.0,
        hybrid_crps_weight: float = 0.5,
        free_bits_per_neuron: float = 0.0,
    ) -> tuple[float, float, float, dict[str, np.ndarray]]:
        """Evaluate objective loss + KL via tuple-seq forward and return unclipped gradients."""
        mx = self.mx
        t_arr = (
            target
            if isinstance(target, mx.array)
            else mx.array(np.asarray(target, dtype=np.float32), dtype=mx.float32)
        )
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        compute_kl = beta != 0.0
        use_metal = mx.default_device() == mx.gpu and mx.metal.is_available()
        param_keys = self._param_key_order()
        param_tup = tuple(self.params[k] for k in param_keys)
        prior_tup, prior_mean_tup = self._prior_tuple_and_means()

        def _loss_fn(p_tup: tuple[Any, ...]) -> tuple[Any, tuple[Any, Any]]:
            mean, ale, epi, kl = _forward_precomputed_train_seq(
                mx,
                p_tup,
                prior_tup,
                prior_mean_tup,
                precomputed.flat_bounded,
                precomputed.summary_x,
                precomputed.vov_x,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                std_floor=cfg.std_floor,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                compute_kl=compute_kl,
                use_metal=use_metal,
                free_bits_per_neuron=free_bits_per_neuron,
            )
            nll = _elbo_loss_mx(
                mx,
                mean,
                ale,
                epi,
                t_arr,
                loss_mode=loss_mode,
                hybrid_crps_weight=hybrid_crps_weight,
            )
            obj = nll + (beta / effective_examples) * kl
            return obj, (nll, kl)

        (obj, (nll, kl)), grads_tup = mx.value_and_grad(_loss_fn)(param_tup)
        mx.eval(obj, nll, kl, *grads_tup)
        grads = dict(zip(param_keys, grads_tup, strict=True))
        pt_grads: dict[str, np.ndarray] = {}
        for pt_p, p in self._layer_name_pairs():
            pt_grads[f"{pt_p}.weight_mu"] = np.array(grads[f"{p}_w_mu"])
            pt_grads[f"{pt_p}.weight_rho"] = np.array(grads[f"{p}_w_rho"])
            pt_grads[f"{pt_p}.bias_mu"] = np.array(grads[f"{p}_b_mu"])
            pt_grads[f"{pt_p}.bias_rho"] = np.array(grads[f"{p}_b_rho"])
        return float(obj.item()), float(nll.item()), float(kl.item()), pt_grads

    def _param_key_order(self) -> tuple[str, ...]:
        keys: list[str] = []
        for prefix in self._layer_keys:
            keys.extend(
                (
                    f"{prefix}_w_mu",
                    f"{prefix}_w_rho",
                    f"{prefix}_b_mu",
                    f"{prefix}_b_rho",
                )
            )
        return tuple(keys)

    def _prior_tuple_and_means(self) -> tuple[tuple[Any, ...], tuple[Any | None, ...]]:
        pr_list: list[Any] = []
        pm_list: list[Any | None] = []
        for prefix in self._layer_keys:
            pr_list.extend(
                (
                    self.priors[f"{prefix}_inv_w"],
                    self.priors[f"{prefix}_log_w"],
                    self.priors[f"{prefix}_inv_b"],
                    self.priors[f"{prefix}_log_b"],
                )
            )
            pm_list.append(self.priors.get(f"{prefix}_w_prior_mean"))
        return tuple(pr_list), tuple(pm_list)

    def _get_compiled_epoch_gather(
        self,
        *,
        use_summary_skip: bool,
        device_key: str,
    ) -> Any:
        cache_key = (use_summary_skip, device_key)
        fn = self._compiled_epoch_gather.get(cache_key)
        if fn is not None:
            return fn
        mx = self.mx

        if use_summary_skip:

            def _gather_with_skip(
                flat_bounded: Any,
                summary_x: Any,
                vov_x: Any,
                target: Any,
                perm: Any,
            ) -> tuple[Any, Any, Any, Any]:
                return (
                    flat_bounded[perm],
                    summary_x[perm],
                    vov_x[perm],
                    target[perm],
                )

            compiled = mx.compile(_gather_with_skip)
        else:

            def _gather_no_skip(
                flat_bounded: Any,
                target: Any,
                perm: Any,
            ) -> tuple[Any, Any]:
                return flat_bounded[perm], target[perm]

            compiled = mx.compile(_gather_no_skip)

        self._compiled_epoch_gather[cache_key] = compiled
        return compiled

    def _build_fisher_exact_fn(self, *, device_key: str) -> Any:
        """Build an uncompiled ``mx.vmap`` diagonal Fisher evaluator for ``mu`` parameters."""
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        use_metal = device_key == "gpu" and mx.metal.is_available()
        dummy_priors = tuple(
            mx.array(1.0, dtype=mx.float32) for _ in range(len(self._layer_keys) * 4)
        )
        dummy_pm = tuple(None for _ in self._layer_keys)

        def _assemble(mu_t: tuple[Any, ...], rho_t: tuple[Any, ...]) -> tuple[Any, ...]:
            out: list[Any] = []
            for m_val, r_val in zip(mu_t, rho_t, strict=True):
                out.append(m_val)
                out.append(r_val)
            return tuple(out)

        def _single_skip(
            mu_t: tuple[Any, ...], rho_t: tuple[Any, ...], fb: Any, sx: Any, vx: Any, *, is_lv: bool
        ) -> Any:
            mean, ale, epi, _ = _forward_precomputed_train_seq(
                mx,
                _assemble(mu_t, rho_t),
                dummy_priors,
                dummy_pm,
                fb[None, :],
                sx[None, :],
                vx[None, :],
                num_bnn_layers=num_layers,
                use_summary_skip=True,
                std_floor=cfg.std_floor,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                compute_kl=False,
                use_metal=False,
            )
            if is_lv:
                return mx.log(mx.maximum(ale[0] + epi[0], _F32_TINY))
            return mean[0]

        def _single_noskip(
            mu_t: tuple[Any, ...], rho_t: tuple[Any, ...], fb: Any, *, is_lv: bool
        ) -> Any:
            mean, ale, epi, _ = _forward_precomputed_train_seq(
                mx,
                _assemble(mu_t, rho_t),
                dummy_priors,
                dummy_pm,
                fb[None, :],
                None,
                None,
                num_bnn_layers=num_layers,
                use_summary_skip=False,
                std_floor=cfg.std_floor,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                compute_kl=False,
                use_metal=False,
            )
            if is_lv:
                return mx.log(mx.maximum(ale[0] + epi[0], _F32_TINY))
            return mean[0]

        vm_mu_skip = mx.vmap(
            mx.grad(
                lambda m_t, r_t, fb, sx, vx: _single_skip(m_t, r_t, fb, sx, vx, is_lv=False),
                argnums=0,
            ),
            in_axes=(None, None, 0, 0, 0),
        )
        vm_lv_skip = mx.vmap(
            mx.grad(
                lambda m_t, r_t, fb, sx, vx: _single_skip(m_t, r_t, fb, sx, vx, is_lv=True),
                argnums=0,
            ),
            in_axes=(None, None, 0, 0, 0),
        )
        vm_mu_noskip = mx.vmap(
            mx.grad(lambda m_t, r_t, fb: _single_noskip(m_t, r_t, fb, is_lv=False), argnums=0),
            in_axes=(None, None, 0),
        )
        vm_lv_noskip = mx.vmap(
            mx.grad(lambda m_t, r_t, fb: _single_noskip(m_t, r_t, fb, is_lv=True), argnums=0),
            in_axes=(None, None, 0),
        )

        def _compute_fisher(
            param_tup: tuple[Any, ...],
            flat_bounded: Any,
            summary_x: Any | None,
            vov_x: Any | None,
        ) -> tuple[Any, ...]:
            _, ale_b, epi_b, _ = _forward_precomputed_train_seq(
                mx,
                param_tup,
                dummy_priors,
                dummy_pm,
                flat_bounded,
                summary_x,
                vov_x,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                std_floor=cfg.std_floor,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                compute_kl=False,
                use_metal=use_metal,
            )
            inv_v = 1.0 / mx.maximum(ale_b + epi_b, _F32_TINY)
            mu_t = param_tup[0::2]
            rho_t = param_tup[1::2]
            if cfg.use_summary_skip and summary_x is not None and vov_x is not None:
                gm = vm_mu_skip(mu_t, rho_t, flat_bounded, summary_x, vov_x)
                glv = vm_lv_skip(mu_t, rho_t, flat_bounded, summary_x, vov_x)
            else:
                gm = vm_mu_noskip(mu_t, rho_t, flat_bounded)
                glv = vm_lv_noskip(mu_t, rho_t, flat_bounded)
            out: list[Any] = []
            for g1, g2 in zip(gm, glv, strict=True):
                iv = inv_v.reshape((inv_v.shape[0],) + (1,) * (g1.ndim - 1))
                out.append(mx.mean(iv * (g1 * g1) + 0.5 * (g2 * g2), axis=0))
            return tuple(out)

        return _compute_fisher

    def _build_tuple_step_core(
        self,
        *,
        loss_mode: str,
        gradient_clip: float,
        compute_kl: bool,
        device_key: str = "gpu",
        hybrid_crps_weight: float = 0.5,
        free_bits_per_neuron: float = 0.0,
        optimizer: str = "adamw",
        muon_lr_scale: float = 1.0,
        skip_mu_lr_scale: float = 3.0,
        rho_lr_scale: float = 2.0,
        curvature_batch_scale: float = 256.0,
        min_prior_std_ratio: float = _NGVI_MIN_PRIOR_STD_RATIO,
        rho_update_mode: str = "ngvi_corrected",
        accept_fisher_arg: bool = False,
    ) -> Any:
        if optimizer not in _OPTIMIZERS:
            raise ValueError(f"optimizer must be one of: {', '.join(_OPTIMIZERS)}")
        if rho_update_mode not in _RHO_UPDATE_MODES:
            raise ValueError(f"rho_update_mode must be one of: {', '.join(_RHO_UPDATE_MODES)}")
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        use_metal = device_key == "gpu" and mx.metal.is_available()
        layer_keys = tuple(self._layer_keys)
        param_keys = self._param_key_order()
        n_params = len(param_keys)
        n_layers = len(layer_keys)
        is_muon_ngvi = optimizer == "muon_ngvi"
        is_muon_flags = tuple(
            is_muon_ngvi
            and k.startswith("bnn_")
            and not k.startswith(f"bnn_{num_layers - 1}_")
            and k.endswith("_w_mu")
            for k in param_keys
        )
        param_shapes = tuple(tuple(int(d) for d in self.params[k].shape) for k in param_keys)
        lr_scales = tuple(
            _layer_lr_scale(
                k,
                skip_mu_lr_scale=skip_mu_lr_scale,
                rho_lr_scale=rho_lr_scale,
                is_muon=is_muon_flags[idx],
                muon_lr_scale=muon_lr_scale,
            )
            for idx, k in enumerate(param_keys)
        )
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        muon_momentum = 0.95
        ngvi_beta2 = 0.99
        ngvi_precision_ema = 0.02
        fisher_fn = (
            self._build_fisher_exact_fn(device_key=device_key)
            if is_muon_ngvi and rho_update_mode == "fisher_exact" and not accept_fisher_arg
            else None
        )

        def _data_loss_inner(
            p_tup: tuple[Any, ...],
            prior_tup: tuple[Any, ...],
            prior_mean_tup: tuple[Any | None, ...],
            flat_bounded: Any,
            summary_x: Any | None,
            vov_x: Any | None,
            target: Any,
        ) -> Any:
            mean, ale, epi, _ = _forward_precomputed_train_seq(
                mx,
                p_tup,
                prior_tup,
                prior_mean_tup,
                flat_bounded,
                summary_x,
                vov_x,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                std_floor=cfg.std_floor,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                compute_kl=False,
                use_metal=use_metal,
                free_bits_per_neuron=0.0,
            )
            return _elbo_loss_mx(
                mx,
                mean,
                ale,
                epi,
                target,
                loss_mode=loss_mode,
                hybrid_crps_weight=hybrid_crps_weight,
            )

        def _loss_and_separated_grads(
            param_tup: tuple[Any, ...],
            prior_tup: tuple[Any, ...],
            prior_mean_tup: tuple[Any | None, ...],
            beta_over_eff: Any,
            flat_bounded: Any,
            summary_x: Any | None,
            vov_x: Any | None,
            target: Any,
        ) -> tuple[Any, Any, Any, list[Any], tuple[Any, ...]]:
            nll, data_grads = mx.value_and_grad(_data_loss_inner)(
                param_tup,
                prior_tup,
                prior_mean_tup,
                flat_bounded,
                summary_x,
                vov_x,
                target,
            )
            if compute_kl:
                kl, kl_grads = _analytical_kl_and_grads_mx(
                    mx,
                    param_tup,
                    prior_tup,
                    prior_mean_tup,
                    layer_keys=layer_keys,
                    has_summary_x=cfg.use_summary_skip and summary_x is not None,
                    has_vov_x=cfg.use_summary_skip and vov_x is not None,
                    std_floor=cfg.std_floor,
                    beta_over_eff=beta_over_eff,
                    free_bits_per_neuron=free_bits_per_neuron,
                )
                total_grads = [dg + kg for dg, kg in zip(data_grads, kl_grads, strict=True)]
                obj = nll + beta_over_eff * kl
            else:
                kl = mx.array(0.0, dtype=mx.float32)
                total_grads = list(data_grads)
                obj = nll

            if gradient_clip > 0.0:
                total_sq = mx.array(0.0, dtype=mx.float32)
                for g in total_grads:
                    total_sq = total_sq + mx.sum(g * g)
                clip_coef = mx.minimum(gradient_clip / (mx.sqrt(total_sq) + 1e-6), 1.0)
                clipped = [g * clip_coef for g in total_grads]
            else:
                clipped = total_grads
            return obj, nll, kl, clipped, data_grads

        if not is_muon_ngvi:

            def _step_core_adamw(
                param_tup: tuple[Any, ...],
                prior_tup: tuple[Any, ...],
                prior_mean_tup: tuple[Any | None, ...],
                m_tup: tuple[Any, ...],
                v_tup: tuple[Any, ...],
                b1_pow: Any,
                b2_pow: Any,
                lr: Any,
                beta_over_eff: Any,
                flat_bounded: Any,
                summary_x: Any | None,
                vov_x: Any | None,
                target: Any,
            ) -> tuple[
                tuple[Any, ...],
                tuple[Any, ...],
                tuple[Any, ...],
                Any,
                Any,
                Any,
                Any,
                Any,
            ]:
                obj, nll, kl, grads, _ = _loss_and_separated_grads(
                    param_tup,
                    prior_tup,
                    prior_mean_tup,
                    beta_over_eff,
                    flat_bounded,
                    summary_x,
                    vov_x,
                    target,
                )
                next_b1_pow = b1_pow * beta1
                next_b2_pow = b2_pow * beta2
                bias_corr1 = 1.0 - next_b1_pow
                bias_corr2_sqrt = mx.sqrt(1.0 - next_b2_pow)

                new_p: list[Any] = []
                new_m: list[Any] = []
                new_v: list[Any] = []
                for idx in range(n_params):
                    g = grads[idx]
                    m_k = beta1 * m_tup[idx] + (1.0 - beta1) * g
                    v_k = beta2 * v_tup[idx] + (1.0 - beta2) * (g * g)
                    step_size = (lr * lr_scales[idx]) / bias_corr1
                    denom = (mx.sqrt(v_k) / bias_corr2_sqrt) + eps
                    new_p.append(param_tup[idx] - step_size * (m_k / denom))
                    new_m.append(m_k)
                    new_v.append(v_k)

                return (
                    tuple(new_p),
                    tuple(new_m),
                    tuple(new_v),
                    next_b1_pow,
                    next_b2_pow,
                    nll,
                    kl,
                    obj,
                )

            return _step_core_adamw

        def _step_core_muon_ngvi(
            param_tup: tuple[Any, ...],
            prior_tup: tuple[Any, ...],
            prior_mean_tup: tuple[Any | None, ...],
            m_tup: tuple[Any, ...],
            v_tup: tuple[Any, ...],
            curv_tup: tuple[Any, ...],
            prec_tup: tuple[Any, ...],
            b1_pow: Any,
            b2_pow: Any,
            ngvi_b2_pow: Any,
            lr: Any,
            beta_over_eff: Any,
            flat_bounded: Any,
            summary_x: Any | None,
            vov_x: Any | None,
            target: Any,
            actual_batch_size: Any | None = None,
            fisher_tup: tuple[Any, ...] | None = None,
        ) -> tuple[
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[Any, ...],
            Any,
            Any,
            Any,
            Any,
            Any,
            Any,
        ]:
            obj, nll, kl, grads, data_grads = _loss_and_separated_grads(
                param_tup,
                prior_tup,
                prior_mean_tup,
                beta_over_eff,
                flat_bounded,
                summary_x,
                vov_x,
                target,
            )
            resolved_fisher = (
                fisher_tup
                if fisher_tup is not None
                else (
                    fisher_fn(param_tup, flat_bounded, summary_x, vov_x)
                    if fisher_fn is not None
                    else None
                )
            )
            batch_scale = curvature_batch_scale if actual_batch_size is None else actual_batch_size
            next_b1_pow = b1_pow * beta1
            next_b2_pow = b2_pow * beta2
            next_ngvi_b2_pow = ngvi_b2_pow * ngvi_beta2
            bias_corr1 = 1.0 - next_b1_pow
            bias_corr2 = 1.0 - next_b2_pow
            bias_corr2_sqrt = mx.sqrt(bias_corr2)
            ngvi_bias_corr2 = 1.0 - next_ngvi_b2_pow

            new_p: list[Any] = [None] * n_params
            new_m: list[Any] = list(m_tup)
            new_v: list[Any] = list(v_tup)
            new_curv: list[Any] = list(curv_tup)
            new_prec: list[Any] = list(prec_tup)

            for layer_i in range(n_layers):
                base = layer_i * 4
                pairs = (
                    (base, base + 1, prior_tup[base]),
                    (base + 2, base + 3, prior_tup[base + 2]),
                )
                for mu_idx, rho_idx, inv_pv in pairs:
                    g_mu = grads[mu_idx]
                    cur_mu = param_tup[mu_idx]
                    mu_for_prec = cur_mu
                    if is_muon_flags[mu_idx]:
                        rows, cols = param_shapes[mu_idx]
                        buf = muon_momentum * m_tup[mu_idx] + g_mu
                        upd = g_mu + muon_momentum * buf
                        ortho = _newton_schulz_5_mx(mx, upd, rows=rows, cols=cols)
                        aspect = 0.2 * math.sqrt(float(max(rows, cols)))
                        updated_mu = mu_for_prec - (lr * lr_scales[mu_idx] * aspect) * ortho
                        m_next = buf
                        v_next = v_tup[mu_idx]
                    else:
                        updated_mu, m_next, v_next = _ngvi_update_mu_mx(
                            mx,
                            mu_for_prec,
                            g_mu,
                            m_tup[mu_idx],
                            v_tup[mu_idx],
                            inv_pv,
                            lr=lr * lr_scales[mu_idx],
                            kl_scale=beta_over_eff,
                            bias_corr1=bias_corr1,
                            bias_corr2=bias_corr2,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                        )
                    new_p[mu_idx] = updated_mu
                    new_m[mu_idx] = m_next
                    new_v[mu_idx] = v_next

                    if rho_update_mode == "direct_adam":
                        g_rho = grads[rho_idx]
                        cur_rho = param_tup[rho_idx]
                        m_rho = beta1 * m_tup[rho_idx] + (1.0 - beta1) * g_rho
                        v_rho = beta2 * v_tup[rho_idx] + (1.0 - beta2) * (g_rho * g_rho)
                        step_size_rho = (lr * lr_scales[rho_idx]) / bias_corr1
                        denom_rho = (mx.sqrt(v_rho) / bias_corr2_sqrt) + eps
                        updated_rho = cur_rho - step_size_rho * (m_rho / denom_rho)
                        if min_prior_std_ratio > 0.0:
                            min_std = mx.maximum(
                                cfg.std_floor, min_prior_std_ratio * mx.rsqrt(inv_pv)
                            )
                            updated_rho = mx.maximum(
                                updated_rho, _std_to_rho_mx(mx, min_std, cfg.std_floor)
                            )
                        new_p[rho_idx] = updated_rho
                        new_m[rho_idx] = m_rho
                        new_v[rho_idx] = v_rho
                    else:
                        if rho_update_mode == "fisher_exact":
                            assert resolved_fisher is not None
                            curv_signal = resolved_fisher[mu_idx // 2]
                        else:
                            dg_mu = data_grads[mu_idx]
                            curv_signal = batch_scale * (dg_mu * dg_mu)
                        prec_k, curv_k, updated_rho = _ngvi_precision_step_mx(
                            mx,
                            curv_signal,
                            curv_tup[mu_idx],
                            prec_tup[mu_idx],
                            inv_pv,
                            kl_scale=beta_over_eff,
                            ngvi_bias_corr2=ngvi_bias_corr2,
                            ngvi_beta2=ngvi_beta2,
                            precision_ema=ngvi_precision_ema,
                            std_floor=cfg.std_floor,
                            min_prior_std_ratio=min_prior_std_ratio,
                        )
                        new_p[rho_idx] = updated_rho
                        new_curv[mu_idx] = curv_k
                        new_prec[mu_idx] = prec_k

            return (
                tuple(new_p),
                tuple(new_m),
                tuple(new_v),
                tuple(new_curv),
                tuple(new_prec),
                next_b1_pow,
                next_b2_pow,
                next_ngvi_b2_pow,
                nll,
                kl,
                obj,
            )

        return _step_core_muon_ngvi

    def _get_compiled_tuple_train_step(
        self,
        *,
        loss_mode: str,
        gradient_clip: float,
        compute_kl: bool,
        has_prior_means: bool,
        device_key: str,
        hybrid_crps_weight: float = 0.5,
        free_bits_per_neuron: float = 0.0,
        skip_mu_lr_scale: float = 3.0,
        rho_lr_scale: float = 2.0,
    ) -> Any:
        cache_key = (
            loss_mode,
            float(hybrid_crps_weight),
            float(free_bits_per_neuron),
            float(skip_mu_lr_scale),
            float(rho_lr_scale),
            float(gradient_clip),
            compute_kl,
            has_prior_means,
            device_key,
        )
        fn = self._compiled_tuple_train_steps.get(cache_key)
        if fn is not None:
            return fn

        mx = self.mx
        empty_pm = tuple(None for _ in self._layer_keys)
        _step_core = self._build_tuple_step_core(
            loss_mode=loss_mode,
            gradient_clip=gradient_clip,
            compute_kl=compute_kl,
            device_key=device_key,
            hybrid_crps_weight=hybrid_crps_weight,
            free_bits_per_neuron=free_bits_per_neuron,
            optimizer="adamw",
            skip_mu_lr_scale=skip_mu_lr_scale,
            rho_lr_scale=rho_lr_scale,
        )

        if has_prior_means:
            compiled = mx.compile(_step_core)
        else:

            def _step_no_pm(
                param_tup: tuple[Any, ...],
                prior_tup: tuple[Any, ...],
                m_tup: tuple[Any, ...],
                v_tup: tuple[Any, ...],
                b1_pow: Any,
                b2_pow: Any,
                lr: Any,
                beta_over_eff: Any,
                flat_bounded: Any,
                summary_x: Any | None,
                vov_x: Any | None,
                target: Any,
            ) -> tuple[
                tuple[Any, ...],
                tuple[Any, ...],
                tuple[Any, ...],
                Any,
                Any,
                Any,
                Any,
                Any,
            ]:
                return _step_core(
                    param_tup,
                    prior_tup,
                    empty_pm,
                    m_tup,
                    v_tup,
                    b1_pow,
                    b2_pow,
                    lr,
                    beta_over_eff,
                    flat_bounded,
                    summary_x,
                    vov_x,
                    target,
                )

            compiled = mx.compile(_step_no_pm)
        self._compiled_tuple_train_steps[cache_key] = compiled
        return compiled

    def _get_compiled_tuple_ngvi_train_step(
        self,
        *,
        loss_mode: str,
        gradient_clip: float,
        compute_kl: bool,
        has_prior_means: bool,
        device_key: str,
        hybrid_crps_weight: float = 0.5,
        free_bits_per_neuron: float = 0.0,
        optimizer: str = "muon_ngvi",
        muon_lr_scale: float = 1.0,
        skip_mu_lr_scale: float = 3.0,
        rho_lr_scale: float = 2.0,
        curvature_batch_scale: float = 256.0,
        min_prior_std_ratio: float = _NGVI_MIN_PRIOR_STD_RATIO,
        rho_update_mode: str = "ngvi_corrected",
    ) -> Any:
        if optimizer != "muon_ngvi":
            raise ValueError(f"NGVI step supports only 'muon_ngvi', got {optimizer!r}")
        if rho_update_mode not in _RHO_UPDATE_MODES:
            raise ValueError(f"rho_update_mode must be one of: {', '.join(_RHO_UPDATE_MODES)}")
        cache_key = (
            loss_mode,
            float(hybrid_crps_weight),
            float(free_bits_per_neuron),
            optimizer,
            float(muon_lr_scale),
            float(skip_mu_lr_scale),
            float(rho_lr_scale),
            float(curvature_batch_scale),
            float(min_prior_std_ratio),
            rho_update_mode,
            float(gradient_clip),
            compute_kl,
            has_prior_means,
            device_key,
        )
        fn = self._compiled_tuple_ngvi_train_steps.get(cache_key)
        if fn is not None:
            return fn

        mx = self.mx
        empty_pm = tuple(None for _ in self._layer_keys)
        is_fisher_exact = rho_update_mode == "fisher_exact"
        _step_core = self._build_tuple_step_core(
            loss_mode=loss_mode,
            gradient_clip=gradient_clip,
            compute_kl=compute_kl,
            device_key=device_key,
            hybrid_crps_weight=hybrid_crps_weight,
            free_bits_per_neuron=free_bits_per_neuron,
            optimizer=optimizer,
            muon_lr_scale=muon_lr_scale,
            skip_mu_lr_scale=skip_mu_lr_scale,
            rho_lr_scale=rho_lr_scale,
            curvature_batch_scale=curvature_batch_scale,
            min_prior_std_ratio=min_prior_std_ratio,
            rho_update_mode=rho_update_mode,
            accept_fisher_arg=is_fisher_exact,
        )

        if has_prior_means:
            compiled = mx.compile(_step_core)
        else:

            def _step_no_pm(
                param_tup: tuple[Any, ...],
                prior_tup: tuple[Any, ...],
                m_tup: tuple[Any, ...],
                v_tup: tuple[Any, ...],
                curv_tup: tuple[Any, ...],
                prec_tup: tuple[Any, ...],
                b1_pow: Any,
                b2_pow: Any,
                ngvi_b2_pow: Any,
                lr: Any,
                beta_over_eff: Any,
                flat_bounded: Any,
                summary_x: Any | None,
                vov_x: Any | None,
                target: Any,
                actual_batch_size: Any | None = None,
                fisher_tup: tuple[Any, ...] | None = None,
            ) -> Any:
                return _step_core(
                    param_tup,
                    prior_tup,
                    empty_pm,
                    m_tup,
                    v_tup,
                    curv_tup,
                    prec_tup,
                    b1_pow,
                    b2_pow,
                    ngvi_b2_pow,
                    lr,
                    beta_over_eff,
                    flat_bounded,
                    summary_x,
                    vov_x,
                    target,
                    actual_batch_size,
                    fisher_tup,
                )

            compiled = mx.compile(_step_no_pm)

        if is_fisher_exact:
            fisher_fn = self._build_fisher_exact_fn(device_key=device_key)

            def _fisher_step_wrapper(*args: Any) -> Any:
                if has_prior_means:
                    param_tup = args[0]
                    flat_bounded = args[12]
                    summary_x = args[13]
                    vov_x = args[14]
                    actual_bs = args[16] if len(args) > 16 else None
                    base_args = args[:16]
                else:
                    param_tup = args[0]
                    flat_bounded = args[11]
                    summary_x = args[12]
                    vov_x = args[13]
                    actual_bs = args[15] if len(args) > 15 else None
                    base_args = args[:15]
                fisher_tup = fisher_fn(param_tup, flat_bounded, summary_x, vov_x)
                return compiled(*base_args, actual_bs, fisher_tup)

            self._compiled_tuple_ngvi_train_steps[cache_key] = _fisher_step_wrapper
            return _fisher_step_wrapper

        self._compiled_tuple_ngvi_train_steps[cache_key] = compiled
        return compiled
