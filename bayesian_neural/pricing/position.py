"""Pure-math position profitability, Law-of-Total-Variance decomposition, and sizing."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri, polygamma

# Precomputed 16-node Gauss-Hermite quadrature nodes/weights for standard normal Z ~ N(0, 1).
_GH_RAW_NODES, _GH_RAW_WEIGHTS = np.polynomial.hermite.hermgauss(16)
_GH_Z_NODES = np.ascontiguousarray(_GH_RAW_NODES * math.sqrt(2.0), dtype=np.float64)
_GH_WEIGHTS = np.ascontiguousarray(_GH_RAW_WEIGHTS / math.sqrt(math.pi), dtype=np.float64)
_GH_WEIGHTS_INV_SQRT2PI = np.ascontiguousarray(
    _GH_WEIGHTS / math.sqrt(2.0 * math.pi), dtype=np.float64
)
# Bounded volatility shock half-width: log S_a(Z) = log(sigma_a) + s_max * tanh((s * Z) / s_max),
# bounding S_a in [sigma_a * exp(-3), sigma_a * exp(+3)] so E[exp(k * R)] < inf for all k in R.
_MAX_LOG_SIGMA_DEV: float = 3.0

_INTERVAL_LEVELS: tuple[tuple[str, float], ...] = (
    ("pnl_interval_50", 0.50),
    ("pnl_interval_80", 0.80),
    ("pnl_interval_95", 0.95),
)
_LO_INTERVAL_PROBS = np.array([0.25, 0.10, 0.025], dtype=np.float64)
_LO_INTERVAL_ZS = np.ascontiguousarray(ndtri(_LO_INTERVAL_PROBS), dtype=np.float64)
_ALL_INTERVAL_ZS = np.ascontiguousarray(
    ndtri(np.array([0.25, 0.75, 0.10, 0.90, 0.025, 0.975], dtype=np.float64)),
    dtype=np.float64,
)


class PositionSide(Enum):
    """Current position side."""

    LONG = 1
    SHORT = -1
    FLAT = 0


class PositionSignal(Enum):
    """Actionable position decision emitted by the profitability engine."""

    TRADE_LONG = "TRADE_LONG"
    TRADE_SHORT = "TRADE_SHORT"
    HOLD = "HOLD"
    EXIT = "EXIT"
    ABSTAIN = "ABSTAIN"


class PositionSignalCode(IntEnum):
    """Compact integer codes for ``PositionSignal`` in SoA batch assessments."""

    ABSTAIN = 0
    TRADE_LONG = 1
    TRADE_SHORT = 2
    HOLD = 3
    EXIT = 4


_SIGNAL_BY_CODE: tuple[PositionSignal, ...] = (
    PositionSignal.ABSTAIN,
    PositionSignal.TRADE_LONG,
    PositionSignal.TRADE_SHORT,
    PositionSignal.HOLD,
    PositionSignal.EXIT,
)


def _require_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _require_non_negative(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return val


def _require_positive(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return val


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class PositionSpec:
    """Specification of an existing or candidate position."""

    side: PositionSide
    size: float
    entry_price: float
    current_price: float
    fee_bps: float = 0.0
    horizon: int = 15
    entry_fee_paid: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.side, PositionSide):
            raise ValueError(f"side must be PositionSide, got {self.side!r}")
        size = _require_non_negative(self.size, "size")
        entry_price = _require_positive(self.entry_price, "entry_price")
        current_price = _require_positive(self.current_price, "current_price")
        fee_bps = _require_non_negative(self.fee_bps, "fee_bps")
        if fee_bps >= 10_000.0:
            raise ValueError(f"fee_bps must be < 10000, got {self.fee_bps!r}")
        horizon = _require_positive_int(self.horizon, "horizon")
        entry_fee_paid = _require_non_negative(self.entry_fee_paid, "entry_fee_paid")
        if self.side is PositionSide.FLAT and entry_fee_paid > 0.0:
            raise ValueError("FLAT position cannot have entry_fee_paid > 0")
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "entry_price", entry_price)
        object.__setattr__(self, "current_price", current_price)
        object.__setattr__(self, "fee_bps", fee_bps)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "entry_fee_paid", entry_fee_paid)


@dataclass(frozen=True, slots=True)
class ReturnForecast:
    """Predictive log-return moments over ``horizon`` bars.

    ``aleatoric_variance`` is the authoritative expected aleatoric variance
    ``A_H = E[S_a^2]`` (matching ``PairedReturnVolatilityModel.return_aleatoric_variance``),
    so ``total_variance = aleatoric_variance + epistemic_variance`` always satisfies
    the exact Law of Total Variance ``E[(R - mu)^2] = A_H + E``.
    """

    mean: float
    aleatoric_variance: float
    epistemic_variance: float
    horizon: int
    log_sigma_std: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", _require_finite(self.mean, "mean"))
        object.__setattr__(
            self,
            "aleatoric_variance",
            _require_non_negative(self.aleatoric_variance, "aleatoric_variance"),
        )
        object.__setattr__(
            self,
            "epistemic_variance",
            _require_non_negative(self.epistemic_variance, "epistemic_variance"),
        )
        object.__setattr__(self, "horizon", _require_positive_int(self.horizon, "horizon"))
        object.__setattr__(
            self,
            "log_sigma_std",
            _require_non_negative(self.log_sigma_std, "log_sigma_std"),
        )

    @property
    def total_variance(self) -> float:
        """Exact predictive log-return variance ``A_H + E``."""
        return self.aleatoric_variance + self.epistemic_variance


@dataclass(frozen=True, slots=True)
class DecisionPolicy:
    """Gating and uncertainty-aware fractional Kelly sizing policy."""

    min_edge_prob: float = 0.55
    max_epistemic_share: float = 0.50
    min_expected_net_pnl: float = 0.0
    kelly_multiplier: float = 0.25
    max_kelly_fraction: float = 1.0

    def __post_init__(self) -> None:
        min_edge_prob = _require_finite(self.min_edge_prob, "min_edge_prob")
        if not 0.0 <= min_edge_prob <= 1.0:
            raise ValueError(f"min_edge_prob must be in [0, 1], got {self.min_edge_prob!r}")
        max_epistemic_share = _require_finite(self.max_epistemic_share, "max_epistemic_share")
        if not 0.0 <= max_epistemic_share <= 1.0:
            raise ValueError(
                f"max_epistemic_share must be in [0, 1], got {self.max_epistemic_share!r}"
            )
        object.__setattr__(self, "min_edge_prob", min_edge_prob)
        object.__setattr__(self, "max_epistemic_share", max_epistemic_share)
        object.__setattr__(
            self,
            "min_expected_net_pnl",
            _require_finite(self.min_expected_net_pnl, "min_expected_net_pnl"),
        )
        object.__setattr__(
            self,
            "kelly_multiplier",
            _require_non_negative(self.kelly_multiplier, "kelly_multiplier"),
        )
        object.__setattr__(
            self,
            "max_kelly_fraction",
            _require_non_negative(self.max_kelly_fraction, "max_kelly_fraction"),
        )


@dataclass(frozen=True, slots=True)
class PositionAssessment:
    """Complete analytical PnL, uncertainty decomposition, and trading decision."""

    expected_net_pnl: float
    expected_incremental_pnl: float
    aleatoric_pnl_variance: float
    epistemic_pnl_variance: float
    total_pnl_variance: float
    epistemic_variance_share: float
    probability_profitable: float
    probability_hold_beats_exit: float
    pnl_interval_50: tuple[float, float]
    pnl_interval_80: tuple[float, float]
    pnl_interval_95: tuple[float, float]
    kelly_fraction: float
    signal: PositionSignal
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the assessment."""
        return {
            "expected_net_pnl": self.expected_net_pnl,
            "expected_incremental_pnl": self.expected_incremental_pnl,
            "aleatoric_pnl_variance": self.aleatoric_pnl_variance,
            "epistemic_pnl_variance": self.epistemic_pnl_variance,
            "total_pnl_variance": self.total_pnl_variance,
            "epistemic_variance_share": self.epistemic_variance_share,
            "probability_profitable": self.probability_profitable,
            "probability_hold_beats_exit": self.probability_hold_beats_exit,
            "pnl_interval_50": list(self.pnl_interval_50),
            "pnl_interval_80": list(self.pnl_interval_80),
            "pnl_interval_95": list(self.pnl_interval_95),
            "kelly_fraction": self.kelly_fraction,
            "signal": self.signal.value,
            "reason": self.reason,
        }


def bounded_lognormal_variance_factor(log_sigma_std: float) -> float:
    """Return the GH16 expectation ``E[exp(2 * s_max * tanh((s * Z) / s_max))]``."""
    lss = _require_non_negative(log_sigma_std, "log_sigma_std")
    if lss == 0.0:
        return 1.0
    bounded_dev = _MAX_LOG_SIGMA_DEV * np.tanh((lss * _GH_Z_NODES) / _MAX_LOG_SIGMA_DEV)
    return float(np.dot(_GH_WEIGHTS, np.exp(2.0 * bounded_dev)))


def rv_measurement_log_variance(horizon: int) -> float:
    """Exact chi-square log-RV measurement noise variance ``psi_1(H / 2)``."""
    resolved = _require_positive_int(horizon, "horizon")
    return float(polygamma(1, float(resolved) / 2.0))


def _gh_sigma_nodes(
    aleatoric_variance: float, log_sigma_std: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return quadrature weights and mean-preserving node-wise aleatoric variances.

    Volatility shock follows ``S_a^2(Z) = A_H * exp(2 * b(Z)) / E[exp(2 * b(Z))]``
    where ``b(Z) = s_max * tanh((s * Z) / s_max)``, ``s = log_sigma_std``, and
    ``s_max = _MAX_LOG_SIGMA_DEV = 3.0``. Normalizing by ``E[exp(2 * b(Z))]``
    guarantees ``sum_i w_i * A_i == A_H`` identically for all ``log_sigma_std >= 0``
    while keeping ``S_a`` bounded and ensuring finite exponential moments
    ``E[exp(k * R)] < inf`` for all ``k`` in ``R``.
    """
    if log_sigma_std == 0.0 or aleatoric_variance == 0.0:
        return np.array([1.0], dtype=np.float64), np.array([aleatoric_variance], dtype=np.float64)
    bounded_dev = _MAX_LOG_SIGMA_DEV * np.tanh((log_sigma_std * _GH_Z_NODES) / _MAX_LOG_SIGMA_DEV)
    raw_factors = np.exp(2.0 * bounded_dev)
    norm = float(np.dot(_GH_WEIGHTS, raw_factors))
    ale_var_nodes = (aleatoric_variance / norm) * raw_factors
    return _GH_WEIGHTS, ale_var_nodes


def _exp_return_moments(
    mean: float,
    aleatoric_variance: float,
    epistemic_variance: float,
    log_sigma_std: float,
) -> tuple[float, float, float, float]:
    """Exact moments & Law-of-Total-Variance decomposition of Y = exp(R).

    For R = M + eps with M ~ N(mean, sigma_e^2) and eps | S_a ~ N(0, S_a^2),
    where ``S_a^2(Z) = A_H * exp(2 * b(Z)) / E[exp(2 * b(Z))]`` with
    ``b(Z) = s_max * tanh((log_sigma_std * Z) / s_max)`` and ``s_max = _MAX_LOG_SIGMA_DEV = 3.0``
    on 16-node Gauss-Hermite quadrature, preserving ``E[S_a^2] = A_H`` identically
    while guaranteeing finite exponential moments ``E[exp(k * R)] < inf`` for all ``k`` in ``R``:
      E[Y | M, S_a]   = exp(M + 0.5 * S_a^2)
      Var(Y | M, S_a) = exp(2*M + S_a^2) * expm1(S_a^2)
    Integrating analytically over M and via GH16 over S_a preserves
    aleatoric_var + epistemic_var == total_var identically.
    """
    weights, ale_nodes = _gh_sigma_nodes(aleatoric_variance, log_sigma_std)

    exp_mu_nodes = np.exp(mean + 0.5 * (ale_nodes + epistemic_variance))
    mean_y = float(np.dot(weights, exp_mu_nodes))

    # Aleatoric: E_{M, S_a}[Var(Y | M, S_a)]
    ale_terms = np.exp(2.0 * mean + 2.0 * epistemic_variance + ale_nodes) * np.expm1(ale_nodes)
    ale_var_y = float(np.dot(weights, ale_terms))

    # Epistemic: E_{S_a}[Var_M(E[Y | M, S_a])] + Var_{S_a}(E_M[E[Y | M, S_a]])
    epi_m_terms = np.exp(2.0 * mean + ale_nodes + epistemic_variance) * np.expm1(epistemic_variance)
    epi_var_y = float(np.dot(weights, epi_m_terms) + np.dot(weights, (exp_mu_nodes - mean_y) ** 2))
    total_var_y = ale_var_y + epi_var_y
    if not (
        math.isfinite(mean_y)
        and math.isfinite(ale_var_y)
        and math.isfinite(epi_var_y)
        and math.isfinite(total_var_y)
    ):
        raise OverflowError("log-normal PnL moment overflowed float64")
    return mean_y, ale_var_y, epi_var_y, total_var_y


def _prob_exceeds(
    mean: float,
    threshold: float,
    weights: np.ndarray,
    total_std_nodes: np.ndarray,
) -> float:
    """Exact P(R > threshold) under the (GH16 mixture of) Gaussian(s)."""
    probs = np.empty_like(total_std_nodes)
    pos = total_std_nodes > 0.0
    if np.any(pos):
        probs[pos] = ndtr((mean - threshold) / total_std_nodes[pos])
    if np.any(~pos):
        probs[~pos] = 1.0 if mean > threshold else 0.0
    return float(np.dot(weights, probs))


def _prob_below(
    mean: float,
    threshold: float,
    weights: np.ndarray,
    total_std_nodes: np.ndarray,
) -> float:
    """Exact P(R < threshold) under the (GH16 mixture of) Gaussian(s)."""
    probs = np.empty_like(total_std_nodes)
    pos = total_std_nodes > 0.0
    if np.any(pos):
        probs[pos] = ndtr((threshold - mean) / total_std_nodes[pos])
    if np.any(~pos):
        probs[~pos] = 1.0 if mean < threshold else 0.0
    return float(np.dot(weights, probs))


def _return_quantile(
    p: float,
    mean: float,
    weights: np.ndarray,
    total_std_nodes: np.ndarray,
) -> float:
    """Exact p-quantile of R via ndtri (or monotone bisection for GH16 mixture)."""
    if np.all(total_std_nodes == 0.0):
        return mean
    if len(total_std_nodes) == 1 or np.all(total_std_nodes == total_std_nodes[0]):
        return float(mean + total_std_nodes[0] * float(ndtri(p)))
    if p == 0.5:
        return mean
    z_p = float(ndtri(p))
    sig_min = float(np.min(total_std_nodes))
    sig_max = float(np.max(total_std_nodes))
    lo = min(mean + sig_min * z_p, mean + sig_max * z_p)
    hi = max(mean + sig_min * z_p, mean + sig_max * z_p)
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        cdf = float(np.dot(weights, ndtr((mid - mean) / total_std_nodes)))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def assess_position(
    position: PositionSpec,
    forecast: ReturnForecast,
    policy: DecisionPolicy = DecisionPolicy(),
) -> PositionAssessment:
    """Assess expected net PnL, variance decomposition, edge probabilities, and sizing."""
    if position.horizon != forecast.horizon:
        raise ValueError(
            f"horizon mismatch: position={position.horizon} vs forecast={forecast.horizon}"
        )

    fee_rate = position.fee_bps / 10_000.0
    notional_now = position.size * position.current_price
    notional_entry = position.size * position.entry_price

    weights, ale_nodes = _gh_sigma_nodes(forecast.aleatoric_variance, forecast.log_sigma_std)
    total_std_nodes = np.sqrt(ale_nodes + forecast.epistemic_variance)
    mean_y, ale_var_y, epi_var_y, total_var_y = _exp_return_moments(
        forecast.mean,
        forecast.aleatoric_variance,
        forecast.epistemic_variance,
        forecast.log_sigma_std,
    )

    if position.side is PositionSide.LONG:
        direction = 1
        scale = notional_now * (1.0 - fee_rate)
        fixed_offset = -notional_entry - position.entry_fee_paid
        exit_now_pnl = scale - notional_entry - position.entry_fee_paid
        expected_net_pnl = scale * mean_y + fixed_offset
        expected_incremental_pnl = scale * (mean_y - 1.0)
        pnl_fn = lambda r: scale * math.exp(r) + fixed_offset  # noqa: E731
        prob_profitable = (
            _prob_exceeds(
                forecast.mean,
                math.log((-fixed_offset) / scale),
                weights,
                total_std_nodes,
            )
            if scale > 0.0
            else 0.0
        )
        prob_hold_beats_exit = (
            _prob_exceeds(forecast.mean, 0.0, weights, total_std_nodes) if scale > 0.0 else 0.0
        )
        increasing_in_r = True
    elif position.side is PositionSide.SHORT:
        direction = -1
        scale = notional_now * (1.0 + fee_rate)
        fixed_offset = notional_entry - position.entry_fee_paid
        exit_now_pnl = fixed_offset - scale
        expected_net_pnl = fixed_offset - scale * mean_y
        expected_incremental_pnl = scale * (1.0 - mean_y)
        pnl_fn = lambda r: fixed_offset - scale * math.exp(r)  # noqa: E731
        if scale <= 0.0:
            prob_profitable = 1.0 if fixed_offset > 0.0 else 0.0
            prob_hold_beats_exit = 0.0
        elif fixed_offset <= 0.0:
            prob_profitable = 0.0
            prob_hold_beats_exit = _prob_below(forecast.mean, 0.0, weights, total_std_nodes)
        else:
            prob_profitable = _prob_below(
                forecast.mean,
                math.log(fixed_offset / scale),
                weights,
                total_std_nodes,
            )
            prob_hold_beats_exit = _prob_below(forecast.mean, 0.0, weights, total_std_nodes)
        increasing_in_r = False
    else:
        # FLAT: evaluate entering a candidate position at current_price.
        if forecast.mean >= 0.0:
            # Keep PnL moments continuous as mean -> 0+; direction == 0 enforces ABSTAIN in policy.
            direction = 1 if forecast.mean > 0.0 else 0
            scale = notional_now * (1.0 - fee_rate)
            entry_cost = notional_now * (1.0 + fee_rate)
            expected_net_pnl = scale * mean_y - entry_cost
            expected_incremental_pnl = expected_net_pnl
            pnl_fn = lambda r: scale * math.exp(r) - entry_cost  # noqa: E731
            hurdle = math.log((1.0 + fee_rate) / (1.0 - fee_rate))
            prob_profitable = (
                _prob_exceeds(forecast.mean, hurdle, weights, total_std_nodes)
                if scale > 0.0
                else 0.0
            )
            prob_hold_beats_exit = prob_profitable
            increasing_in_r = True
        else:
            direction = -1
            scale = notional_now * (1.0 + fee_rate)
            entry_proceeds = notional_now * (1.0 - fee_rate)
            expected_net_pnl = entry_proceeds - scale * mean_y
            expected_incremental_pnl = expected_net_pnl
            pnl_fn = lambda r: entry_proceeds - scale * math.exp(r)  # noqa: E731
            hurdle = math.log((1.0 - fee_rate) / (1.0 + fee_rate))
            prob_profitable = (
                _prob_below(forecast.mean, hurdle, weights, total_std_nodes) if scale > 0.0 else 0.0
            )
            prob_hold_beats_exit = prob_profitable
            increasing_in_r = False

    scale_sq = scale * scale
    aleatoric_pnl_variance = scale_sq * ale_var_y
    epistemic_pnl_variance = scale_sq * epi_var_y
    total_pnl_variance = aleatoric_pnl_variance + epistemic_pnl_variance
    if total_pnl_variance > 0.0:
        epistemic_share = epistemic_pnl_variance / total_pnl_variance
    else:
        epistemic_share = 0.0

    intervals: dict[str, tuple[float, float]] = {}
    for key, coverage in _INTERVAL_LEVELS:
        alpha = 1.0 - coverage
        q_lo = _return_quantile(0.5 * alpha, forecast.mean, weights, total_std_nodes)
        q_hi = _return_quantile(1.0 - 0.5 * alpha, forecast.mean, weights, total_std_nodes)
        v_lo = pnl_fn(q_lo)
        v_hi = pnl_fn(q_hi)
        intervals[key] = (v_lo, v_hi) if increasing_in_r else (v_hi, v_lo)

    # Decision gating.
    if epistemic_share > policy.max_epistemic_share:
        signal = PositionSignal.ABSTAIN
        reason = (
            f"epistemic share {epistemic_share:.3f} exceeds "
            f"max_epistemic_share {policy.max_epistemic_share:.3f}"
        )
    elif position.side is PositionSide.FLAT:
        if direction == 0:
            signal = PositionSignal.ABSTAIN
            reason = "zero directional forecast mean"
        elif expected_net_pnl <= policy.min_expected_net_pnl:
            signal = PositionSignal.ABSTAIN
            reason = (
                f"expected net PnL {expected_net_pnl:.6g} <= "
                f"min_expected_net_pnl {policy.min_expected_net_pnl:.6g}"
            )
        elif prob_profitable < policy.min_edge_prob:
            signal = PositionSignal.ABSTAIN
            reason = (
                f"edge probability {prob_profitable:.3f} < min_edge_prob {policy.min_edge_prob:.3f}"
            )
        else:
            signal = PositionSignal.TRADE_LONG if direction > 0 else PositionSignal.TRADE_SHORT
            reason = "positive net edge and acceptable epistemic uncertainty"
    else:
        if (
            expected_incremental_pnl > policy.min_expected_net_pnl
            and prob_hold_beats_exit >= policy.min_edge_prob
        ):
            signal = PositionSignal.HOLD
            reason = (
                f"holding beats exiting by {expected_incremental_pnl:.6g} "
                f"(exit_now={exit_now_pnl:.6g})"
            )
        else:
            signal = PositionSignal.EXIT
            reason = (
                f"incremental PnL {expected_incremental_pnl:.6g} or hold prob "
                f"{prob_hold_beats_exit:.3f} below threshold"
            )

    if (
        signal in (PositionSignal.ABSTAIN, PositionSignal.EXIT)
        or direction == 0
        or notional_now <= 0.0
    ):
        kelly_fraction = 0.0
    elif total_pnl_variance == 0.0:
        kelly_fraction = (
            float(direction) * policy.max_kelly_fraction if expected_incremental_pnl > 0.0 else 0.0
        )
    else:
        exp_net_ret = expected_incremental_pnl / notional_now
        var_net_ret = total_pnl_variance / (notional_now * notional_now)
        raw_kelly = float(direction) * policy.kelly_multiplier * (exp_net_ret / var_net_ret)
        kelly_fraction = float(
            max(-policy.max_kelly_fraction, min(policy.max_kelly_fraction, raw_kelly))
        )

    return PositionAssessment(
        expected_net_pnl=float(expected_net_pnl),
        expected_incremental_pnl=float(expected_incremental_pnl),
        aleatoric_pnl_variance=float(aleatoric_pnl_variance),
        epistemic_pnl_variance=float(epistemic_pnl_variance),
        total_pnl_variance=float(total_pnl_variance),
        epistemic_variance_share=float(epistemic_share),
        probability_profitable=float(prob_profitable),
        probability_hold_beats_exit=float(prob_hold_beats_exit),
        pnl_interval_50=intervals["pnl_interval_50"],
        pnl_interval_80=intervals["pnl_interval_80"],
        pnl_interval_95=intervals["pnl_interval_95"],
        kelly_fraction=kelly_fraction,
        signal=signal,
        reason=reason,
    )


@dataclass(frozen=True, slots=True)
class PositionBatchAssessment:
    """Structure-of-Arrays (SoA) batch assessment of position PnL, LTV, and decisions."""

    expected_net_pnl: np.ndarray
    expected_incremental_pnl: np.ndarray
    aleatoric_pnl_variance: np.ndarray
    epistemic_pnl_variance: np.ndarray
    total_pnl_variance: np.ndarray
    epistemic_variance_share: np.ndarray
    probability_profitable: np.ndarray
    probability_hold_beats_exit: np.ndarray
    pnl_interval_50: np.ndarray
    pnl_interval_80: np.ndarray
    pnl_interval_95: np.ndarray
    kelly_fraction: np.ndarray
    signal_codes: np.ndarray

    def __len__(self) -> int:
        return int(self.expected_net_pnl.shape[0])

    @property
    def signals(self) -> tuple[PositionSignal, ...]:
        """Decode integer ``signal_codes`` into a tuple of ``PositionSignal`` values."""
        return tuple(_SIGNAL_BY_CODE[int(code)] for code in self.signal_codes)

    def signal_at(self, index: int) -> PositionSignal:
        """Return ``PositionSignal`` at row ``index``."""
        return _SIGNAL_BY_CODE[int(self.signal_codes[index])]


def _as_finite_float_array(
    value: Any,
    name: str,
    n: int | None = None,
    *,
    non_negative: bool = False,
    positive: bool = False,
    max_exclusive: float | None = None,
) -> np.ndarray:
    """Coerce scalar or 1-D input to a validated contiguous ``float64`` array."""
    if np.ndim(value) == 0:
        if n is None:
            raise ValueError(f"{name} must be a 1-D sequence")
        val = _require_finite(value, name)
        if non_negative and val < 0.0:
            raise ValueError(f"{name} must be non-negative, got {value!r}")
        if positive and val <= 0.0:
            raise ValueError(f"{name} must be positive, got {value!r}")
        if max_exclusive is not None and val >= max_exclusive:
            raise ValueError(f"{name} must be < {max_exclusive:g}, got {value!r}")
        return np.full(n, val, dtype=np.float64)

    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if n is not None and arr.size != n:
        raise ValueError(f"{name} length {arr.size} does not match expected length {n}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be positive")
    if max_exclusive is not None and np.any(arr >= max_exclusive):
        raise ValueError(f"{name} must be < {max_exclusive:g}")
    return np.ascontiguousarray(arr)


def _as_side_array(value: Any, n: int) -> np.ndarray:
    """Coerce scalar or 1-D ``PositionSide`` / integer values into contiguous ``int8`` codes."""
    if isinstance(value, PositionSide):
        return np.full(n, value.value, dtype=np.int8)
    if np.ndim(value) == 0:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"side must be PositionSide or integer in {{-1, 0, 1}}, got {value!r}")
        code = int(value)
        if code not in (-1, 0, 1):
            raise ValueError(f"side must be in {{-1, 0, 1}}, got {value!r}")
        return np.full(n, code, dtype=np.int8)

    if isinstance(value, np.ndarray):
        raw = value
    else:
        seq = list(value)
        if len(seq) != n:
            raise ValueError(f"side length {len(seq)} does not match expected length {n}")
        if seq and isinstance(seq[0], PositionSide):
            codes = [item.value if isinstance(item, PositionSide) else -99 for item in seq]
            if any(code not in (-1, 0, 1) for code in codes):
                raise ValueError("all side elements must be PositionSide")
            return np.asarray(codes, dtype=np.int8)
        raw = np.asarray(seq)

    if raw.ndim != 1 or raw.size != n:
        raise ValueError(f"side must be 1-D of length {n}, got shape {raw.shape}")
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"side array must have integer dtype, got {raw.dtype}")
    if not np.all((raw == -1) | (raw == 0) | (raw == 1)):
        raise ValueError("side values must be in {-1, 0, 1}")
    return np.ascontiguousarray(raw, dtype=np.int8)


def _as_horizon_array(value: Any, name: str, n: int) -> np.ndarray:
    """Coerce scalar or 1-D positive integer horizon values into contiguous ``int64`` array."""
    if np.ndim(value) == 0:
        return np.full(n, _require_positive_int(value, name), dtype=np.int64)
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.size != n:
        raise ValueError(f"{name} must be 1-D of length {n}, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must contain integers, got dtype {arr.dtype}")
    if np.any(arr < 1):
        raise ValueError(f"{name} must be positive")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _prob_directional_batch(
    mu: np.ndarray,
    thresh: np.ndarray,
    sign: np.ndarray,
    total_std_nodes: np.ndarray,
    use_gh16: bool,
) -> np.ndarray:
    """Vectorized P(R > thresh) when sign == 1 or P(R < thresh) when sign == -1."""
    diff = sign * (mu - thresh)
    if not use_gh16:
        pos = total_std_nodes > 0.0
        out = np.empty_like(mu)
        if np.any(pos):
            out[pos] = ndtr(diff[pos] / total_std_nodes[pos])
        if np.any(~pos):
            d_zero = diff[~pos]
            out[~pos] = np.where(d_zero > 0.0, 1.0, 0.0)
        return out

    # total_std_nodes has shape (N, 16)
    pos = total_std_nodes > 0.0
    probs = np.empty_like(total_std_nodes)
    if np.any(pos):
        safe_std = np.where(pos, total_std_nodes, 1.0)
        probs = np.where(pos, ndtr(diff[:, None] / safe_std), 0.0)
    if np.any(~pos):
        zero_probs = np.where(diff > 0.0, 1.0, 0.0)[:, None]
        probs = np.where(pos, probs, zero_probs)
    return probs @ _GH_WEIGHTS


def _mixture_return_quantiles(
    mu: np.ndarray,
    ale: np.ndarray,
    epi: np.ndarray,
    total_std_nodes: np.ndarray,
) -> np.ndarray:
    """Compute exact (M, 6) quantiles [25, 75, 10, 90, 2.5, 97.5]% for GH16 mixture rows."""
    m = mu.shape[0]
    std_m = total_std_nodes[:, None, :]  # (M, 1, 16)
    sig_min = np.min(total_std_nodes, axis=1, keepdims=True)
    sig_max = np.max(total_std_nodes, axis=1, keepdims=True)

    lo_d = sig_max * _LO_INTERVAL_ZS[None, :]
    hi_d = sig_min * _LO_INTERVAL_ZS[None, :]
    d = np.clip(np.sqrt(ale + epi)[:, None] * _LO_INTERVAL_ZS[None, :], lo_d, hi_d)
    done = np.zeros_like(d, dtype=bool)

    for _ in range(56):
        u = d[:, :, None] / std_m
        cdf = ndtr(u) @ _GH_WEIGHTS
        err = cdf - _LO_INTERVAL_PROBS[None, :]
        neg = err < 0.0
        lo_d = np.where(neg, d, lo_d)
        hi_d = np.where(neg, hi_d, d)
        pdf = (np.exp(-0.5 * u * u) / std_m) @ _GH_WEIGHTS_INV_SQRT2PI
        safe_pdf = np.where(pdf > 0.0, pdf, 1.0)
        d_newton = d - err / safe_pdf
        in_bounds = (pdf > 0.0) & (d_newton >= lo_d) & (d_newton <= hi_d)
        strict_in = (pdf > 0.0) & (d_newton > lo_d) & (d_newton < hi_d)
        step_done = (in_bounds & (np.abs(d_newton - d) <= 1e-14 * (1.0 + np.abs(d)))) | (
            (hi_d - lo_d) <= 1e-14 * (1.0 + np.abs(d))
        )
        newly_done = (~done) & step_done
        d_final = np.where(in_bounds, d_newton, d)
        d_cand = np.where(strict_in, d_newton, 0.5 * (lo_d + hi_d))
        d = np.where(done, d, np.where(newly_done, d_final, d_cand))
        done = done | step_done
        if np.all(done):
            break

    q_all = np.empty((m, 6), dtype=np.float64)
    mu_col = mu[:, None]
    q_all[:, 0::2] = mu_col + d
    q_all[:, 1::2] = mu_col - d
    return q_all


_GH16_CHUNK = 4096


def _assess_positions_chunk(
    mu: np.ndarray,
    ale: np.ndarray,
    epi: np.ndarray,
    lss: np.ndarray,
    side_arr: np.ndarray,
    size_arr: np.ndarray,
    entry_arr: np.ndarray,
    curr_arr: np.ndarray,
    fee_bps_arr: np.ndarray,
    entry_fee_arr: np.ndarray,
    policy: DecisionPolicy,
) -> PositionBatchAssessment:
    """Compute Steps 1-7 vectorized position assessment on one validated chunk."""
    n = mu.size
    # 1. Exact moments & LTV decomposition of Y = exp(R).
    has_lss = bool(np.any(lss > 0.0))
    if has_lss:
        bounded_dev = _MAX_LOG_SIGMA_DEV * np.tanh(
            (lss[:, None] * _GH_Z_NODES[None, :]) / _MAX_LOG_SIGMA_DEV
        )
        raw_factors = np.exp(2.0 * bounded_dev)
        norm = raw_factors @ _GH_WEIGHTS
        ale_nodes = (ale / norm)[:, None] * raw_factors
        total_std_nodes = np.sqrt(ale_nodes + epi[:, None])
        exp_mu_nodes = np.exp(mu[:, None] + 0.5 * (ale_nodes + epi[:, None]))
        mean_y = exp_mu_nodes @ _GH_WEIGHTS
        ale_var_y = (
            np.exp(2.0 * mu[:, None] + 2.0 * epi[:, None] + ale_nodes) * np.expm1(ale_nodes)
        ) @ _GH_WEIGHTS
        epi_m_terms = np.exp(2.0 * mu[:, None] + ale_nodes + epi[:, None]) * np.expm1(epi[:, None])
        epi_var_y = (epi_m_terms @ _GH_WEIGHTS) + (
            (exp_mu_nodes - mean_y[:, None]) ** 2
        ) @ _GH_WEIGHTS
    else:
        total_std_nodes = np.sqrt(ale + epi)
        mean_y = np.exp(mu + 0.5 * (ale + epi))
        ale_var_y = np.exp(2.0 * mu + 2.0 * epi + ale) * np.expm1(ale)
        epi_var_y = np.exp(2.0 * mu + ale + epi) * np.expm1(epi)

    total_var_y = ale_var_y + epi_var_y
    if not (
        np.isfinite(mean_y).all()
        and np.isfinite(ale_var_y).all()
        and np.isfinite(epi_var_y).all()
        and np.isfinite(total_var_y).all()
    ):
        raise OverflowError("log-normal PnL moment overflowed float64")

    # 2. Position geometry & expected PnL.
    fee_rate = fee_bps_arr / 10_000.0
    notional_now = size_arr * curr_arr
    notional_entry = size_arr * entry_arr

    is_long = side_arr == 1
    is_short = side_arr == -1
    is_flat = side_arr == 0

    direction = np.where(
        is_long | (is_flat & (mu > 0.0)),
        1,
        np.where(is_short | (is_flat & (mu < 0.0)), -1, 0),
    )
    increasing_in_r = direction >= 0
    sign = np.where(increasing_in_r, 1.0, -1.0)

    scale = np.where(
        increasing_in_r,
        notional_now * (1.0 - fee_rate),
        notional_now * (1.0 + fee_rate),
    )
    fixed_offset = np.where(
        is_long,
        -notional_entry - entry_fee_arr,
        np.where(
            is_short,
            notional_entry - entry_fee_arr,
            np.where(
                mu >= 0.0,
                -notional_now * (1.0 + fee_rate),
                notional_now * (1.0 - fee_rate),
            ),
        ),
    )

    expected_net_pnl = np.where(
        increasing_in_r, scale * mean_y + fixed_offset, fixed_offset - scale * mean_y
    )
    expected_incremental_pnl = np.where(
        is_long,
        scale * (mean_y - 1.0),
        np.where(is_short, scale * (1.0 - mean_y), expected_net_pnl),
    )

    # 3. PnL variance decomposition & epistemic share.
    scale_sq = scale * scale
    ale_pnl_var = np.ascontiguousarray(scale_sq * ale_var_y, dtype=np.float64)
    epi_pnl_var = np.ascontiguousarray(scale_sq * epi_var_y, dtype=np.float64)
    tot_pnl_var = np.ascontiguousarray(ale_pnl_var + epi_pnl_var, dtype=np.float64)
    epistemic_share = np.zeros(n, dtype=np.float64)
    pos_tot = tot_pnl_var > 0.0
    if np.any(pos_tot):
        epistemic_share[pos_tot] = epi_pnl_var[pos_tot] / tot_pnl_var[pos_tot]

    # 4. Exact profitable & hold-vs-exit probabilities.
    pos_scale = scale > 0.0
    ratio_num = np.where(is_long, -fixed_offset, fixed_offset)
    ratio_valid = pos_scale & ((is_long & (ratio_num > 0.0)) | (is_short & (fixed_offset > 0.0)))
    safe_num = np.where(ratio_valid, ratio_num, 1.0)
    safe_scale = np.where(ratio_valid, scale, 1.0)
    thresh_prof = np.where(
        is_flat,
        np.where(
            mu >= 0.0,
            np.log((1.0 + fee_rate) / (1.0 - fee_rate)),
            np.log((1.0 - fee_rate) / (1.0 + fee_rate)),
        ),
        np.log(safe_num / safe_scale),
    )
    prob_prof_raw = _prob_directional_batch(mu, thresh_prof, sign, total_std_nodes, has_lss)
    prob_profitable = np.where(
        pos_scale,
        np.where(is_short & (fixed_offset <= 0.0), 0.0, prob_prof_raw),
        np.where(is_short & (fixed_offset > 0.0), 1.0, 0.0),
    )

    prob_hold_raw = _prob_directional_batch(
        mu, np.zeros(n, dtype=np.float64), sign, total_std_nodes, has_lss
    )
    prob_hold_beats_exit = np.where(
        is_flat,
        prob_profitable,
        np.where(pos_scale, prob_hold_raw, 0.0),
    )

    # 5. Quantile intervals (50%, 80%, 95%).
    if not has_lss:
        q_ret = mu[:, None] + total_std_nodes[:, None] * _ALL_INTERVAL_ZS[None, :]
    else:
        mix_mask = (lss > 0.0) & (ale > 0.0)
        q_ret = np.empty((n, 6), dtype=np.float64)
        if np.any(~mix_mask):
            homog = ~mix_mask
            std_h = np.sqrt(ale[homog] + epi[homog])
            q_ret[homog] = mu[homog, None] + std_h[:, None] * _ALL_INTERVAL_ZS[None, :]
        if np.any(mix_mask):
            q_ret[mix_mask] = _mixture_return_quantiles(
                mu[mix_mask], ale[mix_mask], epi[mix_mask], total_std_nodes[mix_mask]
            )

    exp_q = np.exp(q_ret)
    pnl_q = np.where(
        increasing_in_r[:, None],
        scale[:, None] * exp_q + fixed_offset[:, None],
        fixed_offset[:, None] - scale[:, None] * exp_q,
    )
    # Swap (lo, hi) columns for SHORT / bearish FLAT where PnL decreases with R.
    flip = ~increasing_in_r
    pnl_50 = np.ascontiguousarray(
        np.where(flip[:, None], pnl_q[:, [1, 0]], pnl_q[:, [0, 1]]), dtype=np.float64
    )
    pnl_80 = np.ascontiguousarray(
        np.where(flip[:, None], pnl_q[:, [3, 2]], pnl_q[:, [2, 3]]), dtype=np.float64
    )
    pnl_95 = np.ascontiguousarray(
        np.where(flip[:, None], pnl_q[:, [5, 4]], pnl_q[:, [4, 5]]), dtype=np.float64
    )

    # 6. Decision gating.
    high_epi = epistemic_share > policy.max_epistemic_share
    flat_trade = (
        is_flat
        & (~high_epi)
        & (direction != 0)
        & (expected_net_pnl > policy.min_expected_net_pnl)
        & (prob_profitable >= policy.min_edge_prob)
    )
    hold_ok = (
        (~is_flat)
        & (~high_epi)
        & (expected_incremental_pnl > policy.min_expected_net_pnl)
        & (prob_hold_beats_exit >= policy.min_edge_prob)
    )
    signal_codes = np.where(
        high_epi,
        PositionSignalCode.ABSTAIN,
        np.where(
            is_flat,
            np.where(
                flat_trade,
                np.where(
                    direction > 0,
                    PositionSignalCode.TRADE_LONG,
                    PositionSignalCode.TRADE_SHORT,
                ),
                PositionSignalCode.ABSTAIN,
            ),
            np.where(hold_ok, PositionSignalCode.HOLD, PositionSignalCode.EXIT),
        ),
    ).astype(np.int8, copy=False)

    # 7. Uncertainty-aware fractional Kelly sizing.
    active = (
        (
            (signal_codes == PositionSignalCode.TRADE_LONG)
            | (signal_codes == PositionSignalCode.TRADE_SHORT)
            | (signal_codes == PositionSignalCode.HOLD)
        )
        & (direction != 0)
        & (notional_now > 0.0)
    )
    zero_var = active & (tot_pnl_var == 0.0)
    pos_var = active & (tot_pnl_var > 0.0)

    kelly = np.zeros(n, dtype=np.float64)
    if np.any(zero_var):
        kelly[zero_var] = np.where(
            expected_incremental_pnl[zero_var] > 0.0,
            direction[zero_var].astype(np.float64) * policy.max_kelly_fraction,
            0.0,
        )
    if np.any(pos_var):
        n_pos = notional_now[pos_var]
        exp_net_ret = expected_incremental_pnl[pos_var] / n_pos
        var_net_ret = tot_pnl_var[pos_var] / (n_pos * n_pos)
        raw_kelly = (
            direction[pos_var].astype(np.float64)
            * policy.kelly_multiplier
            * (exp_net_ret / var_net_ret)
        )
        kelly[pos_var] = np.clip(raw_kelly, -policy.max_kelly_fraction, policy.max_kelly_fraction)

    return PositionBatchAssessment(
        expected_net_pnl=np.ascontiguousarray(expected_net_pnl, dtype=np.float64),
        expected_incremental_pnl=np.ascontiguousarray(expected_incremental_pnl, dtype=np.float64),
        aleatoric_pnl_variance=ale_pnl_var,
        epistemic_pnl_variance=epi_pnl_var,
        total_pnl_variance=tot_pnl_var,
        epistemic_variance_share=epistemic_share,
        probability_profitable=np.ascontiguousarray(prob_profitable, dtype=np.float64),
        probability_hold_beats_exit=np.ascontiguousarray(prob_hold_beats_exit, dtype=np.float64),
        pnl_interval_50=pnl_50,
        pnl_interval_80=pnl_80,
        pnl_interval_95=pnl_95,
        kelly_fraction=kelly,
        signal_codes=np.ascontiguousarray(signal_codes, dtype=np.int8),
    )


def assess_positions_batch(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    *,
    log_sigma_std: Any = 0.0,
    side: PositionSide | int | Any = None,
    size: Any = None,
    entry_price: Any = None,
    current_price: Any = None,
    fee_bps: Any = None,
    entry_fee_paid: Any = None,
    horizon: Any = None,
    forecast_horizon: Any = None,
    position: PositionSpec | None = None,
    policy: DecisionPolicy = DecisionPolicy(),
) -> PositionBatchAssessment:
    """Vectorized SoA batch assessment matching ``assess_position`` analytically."""
    if not isinstance(policy, DecisionPolicy):
        raise ValueError(f"policy must be DecisionPolicy, got {policy!r}")

    if position is not None:
        if not isinstance(position, PositionSpec):
            raise ValueError(f"position must be PositionSpec, got {position!r}")
        if any(
            x is not None
            for x in (side, size, entry_price, current_price, fee_bps, entry_fee_paid, horizon)
        ):
            raise ValueError("Cannot specify both position and individual position fields")
        side_val: Any = position.side
        size_val: Any = position.size
        entry_val: Any = position.entry_price
        curr_val: Any = position.current_price
        fee_val: Any = position.fee_bps
        entry_fee_val: Any = position.entry_fee_paid
        horizon_val: Any = position.horizon
    else:
        side_val = PositionSide.FLAT if side is None else side
        size_val = 1.0 if size is None else size
        entry_val = 1.0 if entry_price is None else entry_price
        curr_val = 1.0 if current_price is None else current_price
        fee_val = 0.0 if fee_bps is None else fee_bps
        entry_fee_val = 0.0 if entry_fee_paid is None else entry_fee_paid
        horizon_val = 15 if horizon is None else horizon

    mu = _as_finite_float_array(mean, "mean")
    n = mu.size
    ale = _as_finite_float_array(aleatoric_variance, "aleatoric_variance", n, non_negative=True)
    epi = _as_finite_float_array(epistemic_variance, "epistemic_variance", n, non_negative=True)
    lss = _as_finite_float_array(log_sigma_std, "log_sigma_std", n, non_negative=True)

    side_arr = _as_side_array(side_val, n)
    size_arr = _as_finite_float_array(size_val, "size", n, non_negative=True)
    entry_arr = _as_finite_float_array(entry_val, "entry_price", n, positive=True)
    curr_arr = _as_finite_float_array(curr_val, "current_price", n, positive=True)
    fee_bps_arr = _as_finite_float_array(
        fee_val, "fee_bps", n, non_negative=True, max_exclusive=10_000.0
    )
    entry_fee_arr = _as_finite_float_array(entry_fee_val, "entry_fee_paid", n, non_negative=True)
    pos_horizon = _as_horizon_array(horizon_val, "horizon", n)
    if forecast_horizon is not None:
        fc_horizon = _as_horizon_array(forecast_horizon, "forecast_horizon", n)
        mismatch = pos_horizon != fc_horizon
        if np.any(mismatch):
            idx = int(np.flatnonzero(mismatch)[0])
            raise ValueError(
                f"horizon mismatch: position={int(pos_horizon[idx])} "
                f"vs forecast={int(fc_horizon[idx])}"
            )
    if np.any((side_arr == 0) & (entry_fee_arr > 0.0)):
        raise ValueError("FLAT position cannot have entry_fee_paid > 0")

    has_lss = bool(np.any(lss > 0.0))
    if not has_lss or n <= _GH16_CHUNK:
        return _assess_positions_chunk(
            mu,
            ale,
            epi,
            lss,
            side_arr,
            size_arr,
            entry_arr,
            curr_arr,
            fee_bps_arr,
            entry_fee_arr,
            policy,
        )

    expected_net_pnl = np.empty(n, dtype=np.float64)
    expected_incremental_pnl = np.empty(n, dtype=np.float64)
    ale_pnl_var = np.empty(n, dtype=np.float64)
    epi_pnl_var = np.empty(n, dtype=np.float64)
    tot_pnl_var = np.empty(n, dtype=np.float64)
    epistemic_share = np.empty(n, dtype=np.float64)
    prob_profitable = np.empty(n, dtype=np.float64)
    prob_hold_beats_exit = np.empty(n, dtype=np.float64)
    pnl_50 = np.empty((n, 2), dtype=np.float64)
    pnl_80 = np.empty((n, 2), dtype=np.float64)
    pnl_95 = np.empty((n, 2), dtype=np.float64)
    kelly = np.empty(n, dtype=np.float64)
    signal_codes = np.empty(n, dtype=np.int8)

    for start in range(0, n, _GH16_CHUNK):
        end = min(start + _GH16_CHUNK, n)
        chunk = _assess_positions_chunk(
            mu[start:end],
            ale[start:end],
            epi[start:end],
            lss[start:end],
            side_arr[start:end],
            size_arr[start:end],
            entry_arr[start:end],
            curr_arr[start:end],
            fee_bps_arr[start:end],
            entry_fee_arr[start:end],
            policy,
        )
        expected_net_pnl[start:end] = chunk.expected_net_pnl
        expected_incremental_pnl[start:end] = chunk.expected_incremental_pnl
        ale_pnl_var[start:end] = chunk.aleatoric_pnl_variance
        epi_pnl_var[start:end] = chunk.epistemic_pnl_variance
        tot_pnl_var[start:end] = chunk.total_pnl_variance
        epistemic_share[start:end] = chunk.epistemic_variance_share
        prob_profitable[start:end] = chunk.probability_profitable
        prob_hold_beats_exit[start:end] = chunk.probability_hold_beats_exit
        pnl_50[start:end] = chunk.pnl_interval_50
        pnl_80[start:end] = chunk.pnl_interval_80
        pnl_95[start:end] = chunk.pnl_interval_95
        kelly[start:end] = chunk.kelly_fraction
        signal_codes[start:end] = chunk.signal_codes

    return PositionBatchAssessment(
        expected_net_pnl=expected_net_pnl,
        expected_incremental_pnl=expected_incremental_pnl,
        aleatoric_pnl_variance=ale_pnl_var,
        epistemic_pnl_variance=epi_pnl_var,
        total_pnl_variance=tot_pnl_var,
        epistemic_variance_share=epistemic_share,
        probability_profitable=prob_profitable,
        probability_hold_beats_exit=prob_hold_beats_exit,
        pnl_interval_50=pnl_50,
        pnl_interval_80=pnl_80,
        pnl_interval_95=pnl_95,
        kelly_fraction=kelly,
        signal_codes=signal_codes,
    )


def main(argv: list[str] | None = None) -> None:
    """Print position assessment from explicitly supplied inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--side",
        type=str,
        choices=["long", "short", "flat"],
        default="flat",
    )
    parser.add_argument("--size", type=float, required=True)
    parser.add_argument("--entry-price", type=float, required=True)
    parser.add_argument("--current-price", type=float, required=True)
    parser.add_argument("--fee-bps", type=float, default=0.0)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--entry-fee-paid", type=float, default=0.0)
    parser.add_argument("--mean", type=float, required=True)
    parser.add_argument("--aleatoric-var", type=float, required=True)
    parser.add_argument("--epistemic-var", type=float, required=True)
    parser.add_argument("--log-sigma-std", type=float, default=0.0)
    parser.add_argument("--min-edge-prob", type=float, default=0.55)
    parser.add_argument("--max-epistemic-share", type=float, default=0.50)
    parser.add_argument("--min-expected-net-pnl", type=float, default=0.0)
    parser.add_argument("--kelly-multiplier", type=float, default=0.25)
    parser.add_argument("--max-kelly-fraction", type=float, default=1.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    side = PositionSide[args.side.upper()]
    position = PositionSpec(
        side=side,
        size=args.size,
        entry_price=args.entry_price,
        current_price=args.current_price,
        fee_bps=args.fee_bps,
        horizon=args.horizon,
        entry_fee_paid=args.entry_fee_paid,
    )
    forecast = ReturnForecast(
        mean=args.mean,
        aleatoric_variance=args.aleatoric_var,
        epistemic_variance=args.epistemic_var,
        horizon=args.horizon,
        log_sigma_std=args.log_sigma_std,
    )
    policy = DecisionPolicy(
        min_edge_prob=args.min_edge_prob,
        max_epistemic_share=args.max_epistemic_share,
        min_expected_net_pnl=args.min_expected_net_pnl,
        kelly_multiplier=args.kelly_multiplier,
        max_kelly_fraction=args.max_kelly_fraction,
    )
    result = assess_position(position, forecast, policy)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return
    print(f"Signal: {result.signal.value} ({result.reason})")
    print(
        f"Expected net PnL: {result.expected_net_pnl:+.6f} | "
        f"Incremental PnL: {result.expected_incremental_pnl:+.6f}"
    )
    print(
        f"P(profitable): {result.probability_profitable:.2%} | "
        f"P(hold > exit): {result.probability_hold_beats_exit:.2%}"
    )
    print(
        f"Epistemic share: {result.epistemic_variance_share:.2%} | "
        f"Kelly fraction: {result.kelly_fraction:+.4f}"
    )


__all__ = [
    "DecisionPolicy",
    "PositionAssessment",
    "PositionBatchAssessment",
    "PositionSide",
    "PositionSignal",
    "PositionSignalCode",
    "PositionSpec",
    "ReturnForecast",
    "assess_position",
    "assess_positions_batch",
    "bounded_lognormal_variance_factor",
    "main",
    "rv_measurement_log_variance",
]


if __name__ == "__main__":
    main()
