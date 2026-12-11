"""Pure-math position profitability, Law-of-Total-Variance decomposition, and sizing."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri

# Precomputed 16-node Gauss-Hermite quadrature nodes/weights for standard normal Z ~ N(0, 1).
_GH_RAW_NODES, _GH_RAW_WEIGHTS = np.polynomial.hermite.hermgauss(16)
_GH_Z_NODES = _GH_RAW_NODES * math.sqrt(2.0)
_GH_WEIGHTS = _GH_RAW_WEIGHTS / math.sqrt(math.pi)

_INTERVAL_LEVELS: tuple[tuple[str, float], ...] = (
    ("pnl_interval_50", 0.50),
    ("pnl_interval_80", 0.80),
    ("pnl_interval_95", 0.95),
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
    """Predictive log-return moments over ``horizon`` bars."""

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
        object.__setattr__(
            self, "horizon", _require_positive_int(self.horizon, "horizon")
        )
        object.__setattr__(
            self,
            "log_sigma_std",
            _require_non_negative(self.log_sigma_std, "log_sigma_std"),
        )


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
            raise ValueError(
                f"min_edge_prob must be in [0, 1], got {self.min_edge_prob!r}"
            )
        max_epistemic_share = _require_finite(
            self.max_epistemic_share, "max_epistemic_share"
        )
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


def _gh_sigma_nodes(
    aleatoric_variance: float, log_sigma_std: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return quadrature weights and node-wise aleatoric variances."""
    if log_sigma_std == 0.0 or aleatoric_variance == 0.0:
        return np.array([1.0], dtype=np.float64), np.array(
            [aleatoric_variance], dtype=np.float64
        )
    ale_var_nodes = aleatoric_variance * np.exp(2.0 * log_sigma_std * _GH_Z_NODES)
    return _GH_WEIGHTS, ale_var_nodes


def _exp_return_moments(
    mean: float,
    aleatoric_variance: float,
    epistemic_variance: float,
    log_sigma_std: float,
) -> tuple[float, float, float, float]:
    """Exact moments & Law-of-Total-Variance decomposition of Y = exp(R).

    For R = M + eps with M ~ N(mean, sigma_e^2) and eps | S_a ~ N(0, S_a^2),
    where S_a = sigma_a * exp(log_sigma_std * Z) on 16-node Gauss-Hermite
    quadrature:
      E[Y | M, S_a]   = exp(M + 0.5 * S_a^2)
      Var(Y | M, S_a) = exp(2*M + S_a^2) * expm1(S_a^2)
    Integrating analytically over M and via GH16 over S_a preserves
    aleatoric_var + epistemic_var == total_var identically.
    """
    weights, ale_nodes = _gh_sigma_nodes(aleatoric_variance, log_sigma_std)

    exp_mu_nodes = np.exp(mean + 0.5 * (ale_nodes + epistemic_variance))
    mean_y = float(np.dot(weights, exp_mu_nodes))

    # Aleatoric: E_{M, S_a}[Var(Y | M, S_a)]
    ale_terms = (
        np.exp(2.0 * mean + 2.0 * epistemic_variance + ale_nodes)
        * np.expm1(ale_nodes)
    )
    ale_var_y = float(np.dot(weights, ale_terms))

    # Epistemic: E_{S_a}[Var_M(E[Y | M, S_a])] + Var_{S_a}(E_M[E[Y | M, S_a]])
    epi_m_terms = (
        np.exp(2.0 * mean + ale_nodes + epistemic_variance)
        * np.expm1(epistemic_variance)
    )
    epi_var_y = float(
        np.dot(weights, epi_m_terms) + np.dot(weights, (exp_mu_nodes - mean_y) ** 2)
    )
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
        probs[~pos] = 1.0 if mean > threshold else 0.0 if mean < threshold else 0.5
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
        probs[~pos] = 1.0 if mean < threshold else 0.0 if mean > threshold else 0.5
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

    weights, ale_nodes = _gh_sigma_nodes(
        forecast.aleatoric_variance, forecast.log_sigma_std
    )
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
            _prob_exceeds(forecast.mean, 0.0, weights, total_std_nodes)
            if scale > 0.0
            else 0.0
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
            prob_hold_beats_exit = _prob_below(
                forecast.mean, 0.0, weights, total_std_nodes
            )
        else:
            prob_profitable = _prob_below(
                forecast.mean,
                math.log(fixed_offset / scale),
                weights,
                total_std_nodes,
            )
            prob_hold_beats_exit = _prob_below(
                forecast.mean, 0.0, weights, total_std_nodes
            )
        increasing_in_r = False
    else:
        # FLAT: evaluate entering a candidate position at current_price.
        if forecast.mean > 0.0:
            direction = 1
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
        elif forecast.mean < 0.0:
            direction = -1
            scale = notional_now * (1.0 + fee_rate)
            entry_proceeds = notional_now * (1.0 - fee_rate)
            expected_net_pnl = entry_proceeds - scale * mean_y
            expected_incremental_pnl = expected_net_pnl
            pnl_fn = lambda r: entry_proceeds - scale * math.exp(r)  # noqa: E731
            hurdle = math.log((1.0 - fee_rate) / (1.0 + fee_rate))
            prob_profitable = (
                _prob_below(forecast.mean, hurdle, weights, total_std_nodes)
                if scale > 0.0
                else 0.0
            )
            prob_hold_beats_exit = prob_profitable
            increasing_in_r = False
        else:
            # Zero directional drift: no directional free lunch from lognormal convexity.
            direction = 0
            scale = notional_now * (1.0 - fee_rate)
            expected_net_pnl = -2.0 * fee_rate * notional_now
            expected_incremental_pnl = expected_net_pnl
            pnl_fn = lambda r: scale * math.expm1(r) - 2.0 * fee_rate * notional_now  # noqa: E731
            hurdle = math.log((1.0 + fee_rate) / (1.0 - fee_rate))
            prob_profitable = (
                _prob_exceeds(0.0, hurdle, weights, total_std_nodes)
                if scale > 0.0
                else 0.0
            )
            prob_hold_beats_exit = prob_profitable
            increasing_in_r = True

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
        q_hi = _return_quantile(
            1.0 - 0.5 * alpha, forecast.mean, weights, total_std_nodes
        )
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
                f"edge probability {prob_profitable:.3f} < "
                f"min_edge_prob {policy.min_edge_prob:.3f}"
            )
        else:
            signal = (
                PositionSignal.TRADE_LONG
                if direction > 0
                else PositionSignal.TRADE_SHORT
            )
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

    if signal in (PositionSignal.ABSTAIN, PositionSignal.EXIT) or direction == 0:
        kelly_fraction = 0.0
    elif notional_now <= 0.0:
        kelly_fraction = 0.0
    elif total_pnl_variance == 0.0:
        kelly_fraction = (
            float(direction) * policy.max_kelly_fraction
            if expected_incremental_pnl > 0.0
            else 0.0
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
    "PositionSide",
    "PositionSignal",
    "PositionSpec",
    "ReturnForecast",
    "assess_position",
    "main",
]


if __name__ == "__main__":
    main()
