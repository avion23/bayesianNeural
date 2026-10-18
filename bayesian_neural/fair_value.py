"""Fair probabilities for a 15-minute up/down window, not direction forecasts.

The strike is the price at window start. The known log move x and remaining
uncertainty give P(up) = Phi(x / sigma_remaining). We assume a driftless log
random walk: drift over 15 minutes is negligible compared with volatility.
THE scaling assumption is constant per-minute variance across the window;
volatility persistence makes this reasonable within 15 minutes, not guaranteed.
Thus sigma_remaining = sigma_15m * sqrt(minutes_remaining / 15).

For sigma_15m=0.0027 (0.27%), x=0.0005 (up about 0.05%), and 15 minutes
left, Phi(0.0005 / 0.0027) = 0.573458. Prices are per unit payout, before
fees/spreads; actual market settlement rules must be checked independently.
At zero uncertainty an exact tie returns 0.5 by convention, not a settlement
rule. No directional model or drift estimate is used.
"""

from __future__ import annotations

import argparse
import math

from scipy.stats import norm


def prob_up(log_move_so_far: float, sigma_remaining: float) -> float:
    """Turn the known log move and remaining log-return std into P(up).

    Nonpositive uncertainty uses the sign limit, with an exact tie worth 0.5.
    """
    if sigma_remaining <= 0:
        return 1.0 if log_move_so_far > 0 else 0.0 if log_move_so_far < 0 else 0.5
    return float(norm.cdf(log_move_so_far / sigma_remaining))


def sigma_remaining(
    sigma_15m: float, minutes_remaining: float, window_minutes: float = 15.0,
) -> float:
    """Scale total-window log-return std assuming constant variance per minute."""
    if not math.isfinite(window_minutes) or window_minutes <= 0:
        raise ValueError("window_minutes must be positive and finite")
    if minutes_remaining <= 0:
        return 0.0
    return sigma_15m * math.sqrt(minutes_remaining / window_minutes)


def fair_value(
    strike: float, current_price: float, minutes_remaining: float,
    sigma_15m: float, window_minutes: float = 15.0, *, market_yes: float | None = None,
) -> dict[str, float]:
    """Price complementary unit-payout claims; positive edge means above market.

    Supply total-window log-return volatility, not variance or percent units.
    These are idealized probabilities, not verified exchange settlement prices.
    """
    if any(not math.isfinite(p) or p <= 0 for p in (strike, current_price)):
        raise ValueError("strike and current_price must be positive and finite")
    p = prob_up(math.log(current_price) - math.log(strike),
                sigma_remaining(sigma_15m, minutes_remaining, window_minutes))
    result = {"p_up": p, "p_down": 1 - p, "fair_yes": p, "fair_no": 1 - p}
    if market_yes is not None:
        result["edge"] = p - market_yes
    return result


def main(argv: list[str] | None = None) -> None:
    """Print a small calculator result from explicitly supplied inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strike", type=float, required=True)
    parser.add_argument("--current", type=float, required=True)
    parser.add_argument("--minutes-left", type=float, required=True)
    parser.add_argument("--sigma15", type=float, required=True)
    parser.add_argument("--market-yes", type=float)
    args = parser.parse_args(argv)
    result = fair_value(args.strike, args.current, args.minutes_left, args.sigma15,
                        market_yes=args.market_yes)
    print(f"Probability up: {result['p_up']:.2%}")
    print(f"Fair YES: {result['fair_yes']:.6f} | Fair NO: {result['fair_no']:.6f}")
    if "edge" in result:
        print(f"Edge (fair minus market): {result['edge']:+.6f}")


if __name__ == "__main__":
    main()
