"""Analytical pairing of return and log-realized-volatility BNNs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from scipy.special import polygamma

from .model import BayesianReturnModel, ModelOutput

_LOG_ALE_MIN = -80.0
_LOG_ALE_MAX = 40.0


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _require_finite_float(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _require_positive_float(value: float, name: str) -> float:
    val = _require_finite_float(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return val


def _require_bool(value: bool, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {value!r}")
    return value


def _check_finite(value: torch.Tensor | float, name: str, *, non_negative: bool = False) -> None:
    if isinstance(value, torch.Tensor):
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} contains non-finite values")
        if non_negative and bool(torch.any(value < 0.0)):
            raise ValueError(f"{name} must be non-negative")
    else:
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {value!r}")
        if non_negative and val < 0.0:
            raise ValueError(f"{name} must be non-negative, got {value!r}")


def _extract_scalar(value: torch.Tensor | float, index: int, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            if index != 0:
                raise IndexError(f"{name} is scalar; index {index} out of range")
            return float(value.item())
        if value.ndim == 1:
            return float(value[index].item())
        raise ValueError(f"{name} must be 0-D or 1-D to extract scalar, got {tuple(value.shape)}")
    if index != 0:
        raise IndexError(f"{name} is scalar; index {index} out of range")
    return float(value)


def _as_batched_window(
    window: torch.Tensor,
    static: torch.Tensor | None,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if window.ndim == 2:
        win = window.unsqueeze(0)
        if static is not None and static.ndim == 1:
            stat: torch.Tensor | None = static.unsqueeze(0)
        else:
            stat = static
        return win, stat
    if window.ndim == 3:
        return window, static
    raise ValueError(f"{name} must be 2-D [W, D] or 3-D [B, W, D], got {tuple(window.shape)}")


@dataclass(frozen=True, slots=True)
class JointForecastOutput:
    """Analytical joint return and log-realized-volatility forecast in raw units."""

    return_mean: torch.Tensor | float
    return_aleatoric_variance: torch.Tensor | float
    return_epistemic_variance: torch.Tensor | float
    return_total_variance: torch.Tensor | float
    vol_log_var_mean: torch.Tensor | float
    vol_log_var_std: torch.Tensor | float
    horizon: int | None = None

    def __post_init__(self) -> None:
        if self.horizon is not None:
            object.__setattr__(self, "horizon", _require_positive_int(self.horizon, "horizon"))
        fields = (
            ("return_mean", self.return_mean, False),
            ("return_aleatoric_variance", self.return_aleatoric_variance, True),
            ("return_epistemic_variance", self.return_epistemic_variance, True),
            ("return_total_variance", self.return_total_variance, True),
            ("vol_log_var_mean", self.vol_log_var_mean, False),
            ("vol_log_var_std", self.vol_log_var_std, True),
        )
        shapes: set[tuple[int, ...]] = set()
        has_tensor = False
        for name, val, non_neg in fields:
            _check_finite(val, name, non_negative=non_neg)
            if isinstance(val, torch.Tensor):
                has_tensor = True
                shapes.add(tuple(val.shape))
        if has_tensor and len(shapes) != 1:
            raise ValueError("JointForecastOutput tensor fields must have equal shapes")
        if has_tensor and any(not isinstance(val, torch.Tensor) for _, val, _ in fields):
            raise ValueError("JointForecastOutput fields must all be floats or all be tensors")

    @property
    def mean(self) -> torch.Tensor | float:
        return self.return_mean

    @property
    def location(self) -> torch.Tensor | float:
        return self.return_mean

    @property
    def aleatoric_variance(self) -> torch.Tensor | float:
        return self.return_aleatoric_variance

    @property
    def epistemic_variance(self) -> torch.Tensor | float:
        return self.return_epistemic_variance

    @property
    def total_variance(self) -> torch.Tensor | float:
        return self.return_total_variance

    @property
    def total_std(self) -> torch.Tensor | float:
        if isinstance(self.return_total_variance, torch.Tensor):
            return torch.sqrt(self.return_total_variance)
        return math.sqrt(self.return_total_variance)

    @property
    def log_sigma_std(self) -> torch.Tensor | float:
        return 0.5 * self.vol_log_var_std


def joint_output_from_model_outputs(
    return_output: ModelOutput,
    vol_output: ModelOutput,
    *,
    horizon: int,
    return_target_scale: float = 1.0,
    return_target_center: float = 0.0,
    vol_target_scale: float = 1.0,
    vol_target_center: float = 0.0,
    subtract_rv_measurement_noise: bool = False,
) -> JointForecastOutput:
    """Combine normalized return and log-RV outputs analytically via Law of Total Variance.

    Assumes ``R = M + eps`` with ``M ~ N(mu_R, sigma_epi^2)`` and
    ``eps | V ~ N(0, H * exp(V))`` for ``V ~ N(mu_V, sigma_V^2)``, yielding
    ``E[Var(R | M, V)] = H * exp(mu_V + 0.5 * sigma_V^2)`` and
    ``Var(E[R | M, V]) = sigma_epi^2``. Scaling the per-bar variance ``exp(V)`` by
    ``H`` assumes conditionally uncorrelated, zero-drift sub-bar returns across the
    ``H`` bars (zero autocovariance and zero sub-bar drift contribution); this
    identity is exact under zero-mean uncorrelated increments and an approximation
    when momentum, mean reversion, or non-trivial conditional drift variance is
    present.

    Finite-``H`` RV measurement noise note (``R | Q`` vs ``R | sigma^2``):
    The log-RV BNN targets ``V = log Q`` where ``Q = (1 / H) * sum_{t=1}^H r_t^2``.
    Under ``r_t | sigma^2 ~ N(0, sigma^2)`` i.i.d., ``Q ~ (sigma^2 / H) * chi^2_H``,
    so ``log Q = log sigma^2 + log(chi^2_H / H)`` carries finite-sample chi-square
    measurement variance ``psi_1(H / 2)`` (e.g., ``pi^2 / 2`` at ``H = 1``,
    ``~0.1426`` at ``H = 15``). Conditioning on realized variance ``Q`` differs
    from conditioning on latent variance ``sigma^2`` at small ``H``: ``R = sum r_t``
    and ``Q`` share the same sub-bar innovations so ``|R| <= H * sqrt(Q)`` (at
    ``H = 1``, ``R | Q`` is supported only on ``{-sqrt(Q), +sqrt(Q)}``, not
    Gaussian), whereas ``R | sigma^2 ~ N(0, H * sigma^2)`` is Gaussian. When
    ``subtract_rv_measurement_noise=True``, ``psi_1(H / 2)`` is subtracted from
    ``vol_log_var_var`` (clamped at ``0.0``) to separate finite-``H`` RV
    sampling noise from latent volatility uncertainty ``Var(log sigma^2)``.
    """
    resolved_horizon = _require_positive_int(horizon, "horizon")
    ret_scale = _require_positive_float(return_target_scale, "return_target_scale")
    ret_center = _require_finite_float(return_target_center, "return_target_center")
    vol_scale = _require_positive_float(vol_target_scale, "vol_target_scale")
    vol_center = _require_finite_float(vol_target_center, "vol_target_center")
    subtract_noise = _require_bool(subtract_rv_measurement_noise, "subtract_rv_measurement_noise")

    if return_output.mean.shape != vol_output.mean.shape:
        raise ValueError(
            "return_output and vol_output shapes must match, "
            f"got {tuple(return_output.mean.shape)} vs {tuple(vol_output.mean.shape)}"
        )
    if return_output.mean.device != vol_output.mean.device:
        raise ValueError(
            "return_output and vol_output devices must match, "
            f"got {return_output.mean.device} vs {vol_output.mean.device}"
        )

    ret_mean = return_output.mean.to(dtype=torch.float64) * ret_scale + ret_center
    ret_epi_var = return_output.epistemic_variance.to(dtype=torch.float64).clamp_min(0.0) * (
        ret_scale * ret_scale
    )

    vol_log_var_mean = vol_output.mean.to(dtype=torch.float64) * vol_scale + vol_center
    vol_log_var_var = vol_output.total_variance.to(dtype=torch.float64).clamp_min(0.0) * (
        vol_scale * vol_scale
    )
    if subtract_noise:
        rv_meas_var = float(polygamma(1, float(resolved_horizon) / 2.0))
        vol_log_var_var = (vol_log_var_var - rv_meas_var).clamp_min(0.0)
    vol_log_var_std = torch.sqrt(vol_log_var_var)

    # For R = M + eps with M ~ N(mu_R, sigma_epi^2), eps | V ~ N(0, H * exp(V)),
    # and V ~ N(mu_V, sigma_V^2):
    #   E[Var(R | M, V)] = H * exp(mu_V + 0.5 * sigma_V^2)
    #   Var(E[R | M, V]) = Var(M) = sigma_epi^2
    # Assumes conditionally uncorrelated, zero-drift sub-bar returns across the H bars
    # (zero autocovariance and zero sub-bar drift contribution; exact under zero-mean
    # uncorrelated increments, an approximation when momentum, mean reversion, or
    # non-trivial conditional drift variance is present).
    log_ale_arg = (vol_log_var_mean + 0.5 * vol_log_var_var).clamp(_LOG_ALE_MIN, _LOG_ALE_MAX)
    ret_ale_var = float(resolved_horizon) * torch.exp(log_ale_arg)
    ret_tot_var = ret_ale_var + ret_epi_var

    return JointForecastOutput(
        return_mean=ret_mean,
        return_aleatoric_variance=ret_ale_var,
        return_epistemic_variance=ret_epi_var,
        return_total_variance=ret_tot_var,
        vol_log_var_mean=vol_log_var_mean,
        vol_log_var_std=vol_log_var_std,
        horizon=resolved_horizon,
    )


class PairedReturnVolatilityModel(nn.Module):
    """Analytical pairing of a return BNN and a log-realized-volatility BNN.

    Composes return predictive mean/epistemic moments with log-realized-volatility
    moments into raw ``H``-bar log-return units via the Law of Total Variance:
    ``E[Var(R | M, V)] = H * exp(mu_V + 0.5 * sigma_V^2)`` and
    ``Var(R) = E[Var(R | M, V)] + sigma_epi^2``.

    Honesty contract: aggregating per-bar variance by ``H`` assumes conditionally
    uncorrelated, zero-drift sub-bar returns across the ``H`` bars (zero
    autocovariance and zero sub-bar drift contribution). This is exact under
    zero-mean uncorrelated increments and an approximation when momentum, mean
    reversion, or non-trivial conditional drift variance is present. Additionally,
    because ``Q = RV_H`` includes finite-``H`` chi-square sampling noise relative
    to latent variance ``sigma^2`` (``R | Q`` is bounded ``|R| <= H * sqrt(Q)``
    and non-Gaussian at small ``H`` whereas ``R | sigma^2 ~ N(0, H * sigma^2)``),
    setting ``subtract_rv_measurement_noise=True`` subtracts ``psi_1(H / 2)``
    from ``vol_log_var_var`` (clamped at ``0.0``) to isolate latent volatility
    uncertainty.
    """

    def __init__(
        self,
        return_model: BayesianReturnModel,
        vol_model: BayesianReturnModel,
        *,
        horizon: int | None = None,
        return_target_scale: float = 1.0,
        return_target_center: float = 0.0,
        vol_target_scale: float = 1.0,
        vol_target_center: float = 0.0,
        subtract_rv_measurement_noise: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(return_model, BayesianReturnModel):
            raise TypeError("return_model must be a BayesianReturnModel")
        if not isinstance(vol_model, BayesianReturnModel):
            raise TypeError("vol_model must be a BayesianReturnModel")
        self.return_model = return_model
        self.vol_model = vol_model
        self._explicit_horizon = horizon is not None
        self.horizon = 1 if horizon is None else _require_positive_int(horizon, "horizon")
        self.return_target_scale = _require_positive_float(
            return_target_scale, "return_target_scale"
        )
        self.return_target_center = _require_finite_float(
            return_target_center, "return_target_center"
        )
        self.vol_target_scale = _require_positive_float(vol_target_scale, "vol_target_scale")
        self.vol_target_center = _require_finite_float(vol_target_center, "vol_target_center")
        self.subtract_rv_measurement_noise = _require_bool(
            subtract_rv_measurement_noise, "subtract_rv_measurement_noise"
        )

    def forward_joint(
        self,
        window_x: torch.Tensor,
        static_x: torch.Tensor | None = None,
        *,
        vol_window_x: torch.Tensor | None = None,
        vol_static_x: torch.Tensor | None = None,
        input_variance: torch.Tensor | None = None,
        static_variance: torch.Tensor | None = None,
        vol_input_variance: torch.Tensor | None = None,
        vol_static_variance: torch.Tensor | None = None,
        horizon: int | None = None,
        subtract_rv_measurement_noise: bool | None = None,
    ) -> JointForecastOutput:
        """Propagate moments through return and volatility BNNs analytically."""
        if horizon is None:
            resolved_horizon = self.horizon
        else:
            resolved_horizon = _require_positive_int(horizon, "horizon")
            if self._explicit_horizon and resolved_horizon != self.horizon:
                raise ValueError(
                    f"horizon mismatch: model={self.horizon} vs requested={resolved_horizon}"
                )
        resolved_subtract_noise = (
            self.subtract_rv_measurement_noise
            if subtract_rv_measurement_noise is None
            else _require_bool(subtract_rv_measurement_noise, "subtract_rv_measurement_noise")
        )

        ret_win, ret_static = _as_batched_window(window_x, static_x, "window_x")
        ret_out = self.return_model(
            ret_win,
            ret_static,
            input_variance=input_variance,
            static_variance=static_variance,
        )

        if vol_window_x is None:
            v_win, v_static_default = ret_win, ret_static
        else:
            v_win, v_static_default = _as_batched_window(vol_window_x, vol_static_x, "vol_window_x")
            if v_win.shape[0] != ret_win.shape[0]:
                raise ValueError(
                    f"batch size mismatch: window_x={ret_win.shape[0]} vs vol_window_x={v_win.shape[0]}"
                )

        if vol_static_x is not None:
            if window_x.ndim == 2 and vol_window_x is None and vol_static_x.ndim == 1:
                v_static: torch.Tensor | None = vol_static_x.unsqueeze(0)
            else:
                _, v_static = _as_batched_window(v_win, vol_static_x, "vol_window_x")
        elif self.vol_model.num_static_features == 0:
            v_static = None
        else:
            v_static = v_static_default

        vol_out = self.vol_model(
            v_win,
            v_static,
            input_variance=vol_input_variance,
            static_variance=vol_static_variance,
        )
        return joint_output_from_model_outputs(
            ret_out,
            vol_out,
            horizon=resolved_horizon,
            return_target_scale=self.return_target_scale,
            return_target_center=self.return_target_center,
            vol_target_scale=self.vol_target_scale,
            vol_target_center=self.vol_target_center,
            subtract_rv_measurement_noise=resolved_subtract_noise,
        )

    def forward(
        self,
        window_x: torch.Tensor,
        static_x: torch.Tensor | None = None,
        *,
        vol_window_x: torch.Tensor | None = None,
        vol_static_x: torch.Tensor | None = None,
        input_variance: torch.Tensor | None = None,
        static_variance: torch.Tensor | None = None,
        vol_input_variance: torch.Tensor | None = None,
        vol_static_variance: torch.Tensor | None = None,
        horizon: int | None = None,
        subtract_rv_measurement_noise: bool | None = None,
    ) -> JointForecastOutput:
        return self.forward_joint(
            window_x,
            static_x,
            vol_window_x=vol_window_x,
            vol_static_x=vol_static_x,
            input_variance=input_variance,
            static_variance=static_variance,
            vol_input_variance=vol_input_variance,
            vol_static_variance=vol_static_variance,
            horizon=horizon,
            subtract_rv_measurement_noise=subtract_rv_measurement_noise,
        )

    def validate(self) -> None:
        self.return_model.validate()
        self.vol_model.validate()
        _require_positive_int(self.horizon, "horizon")
        _require_positive_float(self.return_target_scale, "return_target_scale")
        _require_finite_float(self.return_target_center, "return_target_center")
        _require_positive_float(self.vol_target_scale, "vol_target_scale")
        _require_finite_float(self.vol_target_center, "vol_target_center")
        _require_bool(self.subtract_rv_measurement_noise, "subtract_rv_measurement_noise")


__all__ = [
    "JointForecastOutput",
    "PairedReturnVolatilityModel",
    "joint_output_from_model_outputs",
]
