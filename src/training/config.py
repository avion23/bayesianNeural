"""Validated configuration for the canonical Bayesian return pipeline."""
from __future__ import annotations

from copy import deepcopy

from ..bayesian_last_layer import (
    MODEL_SCHEMA_VERSION,
    MODEL_TYPE,
    supported_activations,
)
from ..target_spec import return_horizon_factors, return_horizon_kwargs


def get_default_config() -> dict:
    """Return conservative defaults without claiming trading performance."""
    return {
        "model_type": MODEL_TYPE,
        "model_schema_version": MODEL_SCHEMA_VERSION,
        # Historical data/target defaults are retained. They are starting
        # values, not evidence that this horizon is profitable.
        "window_size": 61,
        "batch_size": 256,
        "learning_rate": 0.003,
        "epochs": 100,
        "gamma": 0.9998,
        "horizon": 549,
        "hidden_size": 128,
        "patience": 20,
        "min_epochs": 5,
        "beta_warmup_epochs": 10,
        "beta_schedule": "cosine",
        # The final objective is the ordinary variational objective. Values
        # below one are generalized/tempered Bayes, not the stated model.
        "max_beta": 1.0,
        "prior_std": 0.05,
        "rho_init": -3.0,
        "eval_interval": 1,
        "num_threads": 1,
        "data_loader_workers": 0,
        "rho_grad_clip": 0.0,
        "grad_clip": 1.0,
        "likelihood": "gaussian",
        "activation": "silu",
        "target_mode": "delayed_reward",
        "allow_discounted_return_target": True,
        "target_price_col": "close",
        "target_parameterization": "aggregate_normalized",
        "fee_bps": 0.0,
        "trade_threshold": 0.0,
        # Sweeps are diagnostics only. They never select checkpoints or replace
        # metrics at the fixed threshold.
        "threshold_sweep": [],
        "selection_metric": "predictive_nll",
        "num_features": 6,
        "volatility_window": 30,
        "student_t_df": 3.0,
        "predict_mu": True,
        # Changing the prior from posterior moments changes the model during
        # optimization and is deliberately unsupported in the canonical path.
        "eb_enabled": False,
    }


PRESETS = {
    "fast": {
        "epochs": 50,
        "hidden_size": 64,
        "batch_size": 128,
        "window_size": 128,
        "horizon": 10,
    },
    "research": {
        "epochs": 500,
        "hidden_size": 512,
        "batch_size": 128,
        "window_size": 512,
        "horizon": 10,
        "learning_rate": 0.0005,
    },
    "cma_optimized": {
        "epochs": 50,
        "hidden_size": 210,
        "batch_size": 200,
        "learning_rate": 0.0092,
        "gamma": 0.9998,
        "horizon": 10,
        "patience": 15,
        "window_size": 61,
    },
    "short_directional": {
        "epochs": 50,
        "hidden_size": 96,
        "batch_size": 512,
        "learning_rate": 0.003,
        "gamma": 1.0,
        "horizon": 5,
        "patience": 12,
        "window_size": 60,
        "target_mode": "forward_return",
        "fee_bps": 4.0,
        "threshold_sweep": [0.0, 0.00002, 0.00005, 0.0001, 0.0002, 0.0005],
    },
    "breakthrough": {
        "epochs": 100,
        "hidden_size": 67,
        "batch_size": 256,
        "learning_rate": 0.0039,
        "gamma": 0.9004,
        "horizon": 10,
        "patience": 20,
        "window_size": 60,
    },
    "microstructure": {
        "window_size": 30,
        "num_features": 6,
        "hidden_size": 128,
        "learning_rate": 0.001,
        "epochs": 50,
        "batch_size": 256,
        "target_mode": "forward_return",
        "gamma": 1.0,
        "horizon": 5,
    },
}


_REMOVED_PRESETS = {
    "multiframe",
    "reversal_1m",
    "reversal_5m",
    "reversal_15m",
    "reversal_with_features",
    "reversal_enhanced",
    "volatility",
}


def get_preset_config(preset: str) -> dict:
    if preset in _REMOVED_PRESETS:
        raise ValueError(
            f"preset {preset!r} was removed because its target is not a "
            "conditional return distribution or its feature path is disabled"
        )
    try:
        overrides = PRESETS[preset]
    except KeyError as error:
        raise ValueError(
            f"Unknown preset: {preset}. Available: {sorted(PRESETS)}"
        ) from error
    config = get_default_config()
    config.update(deepcopy(overrides))
    return validate_config(config)


def _positive_int(config: dict, key: str) -> None:
    config[key] = int(config[key])
    if config[key] <= 0:
        raise ValueError(f"{key} must be positive")


def _non_negative_float(config: dict, key: str) -> None:
    config[key] = float(config[key])
    if config[key] < 0.0:
        raise ValueError(f"{key} must be non-negative")


def validate_config(config: dict) -> dict:
    required = (
        "window_size",
        "batch_size",
        "learning_rate",
        "epochs",
        "gamma",
        "horizon",
        "hidden_size",
        "likelihood",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("Missing required config keys: " + ", ".join(missing))

    merged = get_default_config()
    merged.update(config)
    config = merged

    for key in (
        "window_size",
        "batch_size",
        "epochs",
        "horizon",
        "hidden_size",
        "patience",
        "min_epochs",
        "beta_warmup_epochs",
        "eval_interval",
        "num_threads",
        "volatility_window",
        "num_features",
    ):
        _positive_int(config, key)

    config["data_loader_workers"] = int(config.get("data_loader_workers", 0))
    if config["data_loader_workers"] < 0:
        raise ValueError("data_loader_workers must be non-negative")

    config["learning_rate"] = float(config["learning_rate"])
    if config["learning_rate"] <= 0.0:
        raise ValueError("learning_rate must be positive")
    config["gamma"] = float(config["gamma"])
    if not 0.0 < config["gamma"] <= 1.0:
        raise ValueError("gamma must be between 0 and 1 (inclusive)")

    config["prior_std"] = float(config["prior_std"])
    if config["prior_std"] <= 0.0:
        raise ValueError("prior_std must be positive")
    config["rho_init"] = float(config["rho_init"])
    if not -8.0 <= config["rho_init"] <= 2.0:
        raise ValueError("rho_init must be between -8 and 2")
    config["student_t_df"] = float(config["student_t_df"])
    if config["student_t_df"] <= 2.0001:
        raise ValueError("student_t_df must be greater than 2.0001")

    for key in ("fee_bps", "trade_threshold", "grad_clip", "rho_grad_clip"):
        _non_negative_float(config, key)

    config["max_beta"] = float(config.get("max_beta", 1.0))
    if config["max_beta"] != 1.0:
        raise ValueError(
            "max_beta must be 1.0; smaller values are tempered Bayes, not the "
            "declared variational model"
        )

    if str(config.get("model_type", MODEL_TYPE)) != MODEL_TYPE:
        raise ValueError(f"model_type must be {MODEL_TYPE!r}")
    config["model_type"] = MODEL_TYPE
    config["model_schema_version"] = MODEL_SCHEMA_VERSION

    activation = str(config.get("activation", "silu"))
    if activation not in supported_activations():
        raise ValueError(
            "activation must be one of: " + ", ".join(supported_activations())
        )
    config["activation"] = activation

    if config["likelihood"] != "gaussian":
        raise ValueError(
            "unified Student-t training requires a positive scale head"
        )
    if config.get("predict_mu", True) is not True:
        raise ValueError("unified Student-t directional BNN requires predict_mu=True")

    target_mode = str(config.get("target_mode", "delayed_reward"))
    if target_mode not in {"delayed_reward", "forward_return"}:
        raise ValueError(
            "binary and volatility targets are not conditional return distributions"
        )
    if target_mode == "delayed_reward" and not config.get(
        "allow_discounted_return_target", False
    ):
        raise ValueError(
            "target_mode='delayed_reward' is an internally derived discounted "
            "sum of future log returns; set allow_discounted_return_target=True "
            "to opt in explicitly"
        )
    config["target_mode"] = target_mode

    target_price_col = str(config.get("target_price_col", "close"))
    if target_price_col not in {"open", "high", "low", "close"}:
        raise ValueError("target_price_col must be one of: open, high, low, close")
    config["target_price_col"] = target_price_col

    parameterization = str(
        config.get("target_parameterization", "aggregate_normalized")
    )
    if parameterization not in {"aggregate_normalized", "per_step"}:
        raise ValueError(
            "target_parameterization must be 'aggregate_normalized' or 'per_step'"
        )
    config["target_parameterization"] = parameterization

    if config.get("selection_metric", "predictive_nll") != "predictive_nll":
        raise ValueError("selection_metric must be 'predictive_nll'")

    beta_schedule = str(config.get("beta_schedule", "cosine"))
    if beta_schedule not in {"linear", "cosine", "exponential"}:
        raise ValueError(
            "beta_schedule must be linear, cosine, or exponential; the final "
            "coefficient must reach one"
        )
    config["beta_schedule"] = beta_schedule

    sweep = config.get("threshold_sweep", [])
    if sweep is None:
        sweep = []
    config["threshold_sweep"] = [float(value) for value in sweep]
    if any(value < 0.0 for value in config["threshold_sweep"]):
        raise ValueError("threshold_sweep values must be non-negative")

    if bool(config.get("eb_enabled", False)):
        raise ValueError(
            "empirical-Bayes prior updates are disabled because they change the "
            "prior and objective during training"
        )
    config["eb_enabled"] = False
    return config


def merge_configs(*configs: dict) -> dict:
    result = {}
    for config in configs:
        result.update(config)
    return result
