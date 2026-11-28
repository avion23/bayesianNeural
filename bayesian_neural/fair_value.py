"""Fair probabilities for a 15-minute up/down window, with Gauss-Hermite marginalization."""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.special import ndtr

# Precomputed 16-node Gauss-Hermite quadrature nodes/weights for standard normal Z ~ N(0, 1).
_GH_RAW_NODES, _GH_RAW_WEIGHTS = np.polynomial.hermite.hermgauss(16)
_GH_Z_NODES = _GH_RAW_NODES * math.sqrt(2.0)
_GH_WEIGHTS = _GH_RAW_WEIGHTS / math.sqrt(math.pi)


def prob_up(
    log_move_so_far: float,
    sigma_remaining: float,
    *,
    log_sigma_std: float = 0.0,
) -> float:
    """Turn known log move and remaining log-return std into P(up).

    When ``log_sigma_std > 0``, integrates ``Phi(x / sigma)`` analytically over
    the log-normal posterior ``log(sigma) ~ N(log(sigma_remaining), log_sigma_std^2)``
    using 16-node deterministic Gauss-Hermite quadrature (zero Monte Carlo).
    """
    if not math.isfinite(log_move_so_far):
        raise ValueError("log_move_so_far must be finite")
    if not math.isfinite(sigma_remaining):
        raise ValueError("sigma_remaining must be finite")
    if not math.isfinite(log_sigma_std) or log_sigma_std < 0.0:
        raise ValueError("log_sigma_std must be non-negative and finite")
    if sigma_remaining <= 0.0:
        return 1.0 if log_move_so_far > 0.0 else 0.0 if log_move_so_far < 0.0 else 0.5
    if log_sigma_std == 0.0:
        return float(ndtr(log_move_so_far / sigma_remaining))

    sigma_nodes = sigma_remaining * np.exp(log_sigma_std * _GH_Z_NODES)
    probs = ndtr(log_move_so_far / np.maximum(sigma_nodes, np.finfo(np.float64).tiny))
    return float(np.dot(_GH_WEIGHTS, probs))


def sigma_remaining(
    sigma_15m: float,
    minutes_remaining: float,
    window_minutes: float = 15.0,
) -> float:
    """Scale total-window log-return std assuming constant variance per minute."""
    if not math.isfinite(window_minutes) or window_minutes <= 0.0:
        raise ValueError("window_minutes must be positive and finite")
    if not math.isfinite(sigma_15m) or sigma_15m < 0.0:
        raise ValueError("sigma_15m must be non-negative and finite")
    if not math.isfinite(minutes_remaining):
        raise ValueError("minutes_remaining must be finite")
    if minutes_remaining <= 0.0:
        return 0.0
    return sigma_15m * math.sqrt(minutes_remaining / window_minutes)


def fair_value(
    strike: float,
    current_price: float,
    minutes_remaining: float,
    sigma_15m: float,
    window_minutes: float = 15.0,
    *,
    log_sigma_std: float = 0.0,
    market_yes: float | None = None,
) -> dict[str, float]:
    """Price complementary unit-payout claims; positive edge means above market."""
    if any(not math.isfinite(p) or p <= 0.0 for p in (strike, current_price)):
        raise ValueError("strike and current_price must be positive and finite")
    if market_yes is not None and (
        not math.isfinite(market_yes) or not 0.0 <= market_yes <= 1.0
    ):
        raise ValueError("market_yes must be finite and in [0, 1]")
    rem_sigma = sigma_remaining(sigma_15m, minutes_remaining, window_minutes)
    p = prob_up(
        math.log(current_price) - math.log(strike),
        rem_sigma,
        log_sigma_std=log_sigma_std,
    )
    result = {"p_up": p, "p_down": 1.0 - p, "fair_yes": p, "fair_no": 1.0 - p}
    if market_yes is not None:
        result["edge"] = p - market_yes
    return result


def main(argv: list[str] | None = None) -> None:
    """Print calculator result from explicitly supplied inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strike", type=float, required=True)
    parser.add_argument("--current", type=float, required=True)
    parser.add_argument("--minutes-left", type=float, required=True)
    parser.add_argument("--sigma15", type=float, required=True)
    parser.add_argument("--log-sigma-std", type=float, default=0.0)
    parser.add_argument("--market-yes", type=float)
    args = parser.parse_args(argv)
    result = fair_value(
        args.strike,
        args.current,
        args.minutes_left,
        args.sigma15,
        log_sigma_std=args.log_sigma_std,
        market_yes=args.market_yes,
    )
    print(f"Probability up: {result['p_up']:.2%}")
    print(f"Fair YES: {result['fair_yes']:.6f} | Fair NO: {result['fair_no']:.6f}")
    if "edge" in result:
        print(f"Edge (fair minus market): {result['edge']:+.6f}")


if __name__ == "__main__":
    main()
