"""Pure target-to-head parameterization rules."""
from __future__ import annotations


def return_horizon_factors(config: dict) -> tuple[float, float]:
    """Return location and variance factors for the configured head semantics."""
    horizon = int(config.get("horizon", 1))
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    parameterization = config.get("target_parameterization")
    if parameterization == "aggregate_normalized":
        return 1.0, 1.0
    if parameterization not in {None, "per_step"}:
        raise ValueError(
            "target_parameterization must be 'aggregate_normalized' or 'per_step'"
        )
    if config.get("target_mode", "forward_return") == "delayed_reward":
        gamma = float(config.get("gamma", 1.0))
        return (
            float(sum(gamma**index for index in range(horizon))),
            float(sum(gamma ** (2 * index) for index in range(horizon))),
        )
    return float(horizon), float(horizon)


def return_horizon_kwargs(config: dict) -> dict[str, float]:
    location, variance = return_horizon_factors(config)
    return {
        "horizon_steps": location,
        "horizon_variance_steps": variance,
    }
