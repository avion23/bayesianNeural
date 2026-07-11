def get_default_config():
    return {
        # These delayed-reward settings come from the repository's historical
        # CMA result (0b8d081); they are starting values, not a performance claim.
        "window_size": 61,
        "batch_size": 256,
        "learning_rate": 0.003,
        "epochs": 100,
        "gamma": 0.9998,
        "horizon": 549,
        "hidden_size": 128,
        "patience": 20,
        "beta_warmup_epochs": 10,
        "prior_std": 0.05,
        "rho_init": -3.0,
        "eval_interval": 1,
        "num_threads": 1,
        "rho_grad_clip": 0.0,
        "beta_schedule": "cosine",
        "min_epochs": 5,
        "likelihood": "gaussian",
        "activation": "npn",
        # The project target is a discounted sum of future log returns. It is
        # derived from raw close prices and never reads a reward column.
        "target_mode": "delayed_reward",
        "allow_discounted_return_target": True,
        "target_price_col": "close",
        "fee_bps": 0.0,
        "trade_threshold": 0.0,
        "threshold_sweep": [
            0.0,
            0.000036,
            0.00009,
            0.00018,
            0.00027,
            0.00036,
        ],
        "max_beta": 0.01,
        "num_features": 6,
        "grad_clip": 1.0,
        "volatility_window": 30,
        "student_t_df": 3.0,
        "predict_mu": True,
        "model_schema_version": 2,
        "target_parameterization": "aggregate_normalized",
    }


MICROSTRUCTURE_CONFIG = {
    "window_size": 30,
    "num_features": 6,
    "hidden_size": 128,
    "prior_std": 0.05,
    "rho_init": -3.0,
    "likelihood": "gaussian",
    "activation": "npn",
    "learning_rate": 0.001,
    "epochs": 50,
    "batch_size": 256,
    "beta_schedule": "cosine",
    "beta_warmup_epochs": 5,
    "max_beta": 0.01,
    "target_mode": "forward_return",
    "gamma": 0.99,
    "horizon": 5,
    "eb_enabled": True,
    "eb_burnin_epochs": 3,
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
        "likelihood": "gaussian",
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
        "likelihood": "gaussian",
        "window_size": 60,
        "target_mode": "forward_return",
        "fee_bps": 4.0,
        "trade_threshold": 0.0,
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
        "likelihood": "gaussian",
        "window_size": 60,
    },
    "multiframe": {
        "epochs": 80,
        "hidden_size": 180,
        "batch_size": 256,
        "learning_rate": 0.003,
        "gamma": 0.9992,
        "horizon": 10,
        "patience": 25,
        "likelihood": "gaussian",
        "window_size": 134,
        "num_features": 18,
    },
    "reversal_1m": {
        "epochs": 50,
        "hidden_size": 96,
        "batch_size": 256,
        "learning_rate": 0.003,
        "gamma": 1.0,
        "horizon": 1,
        "window_size": 60,
        "patience": 15,
        "likelihood": "mse",
        "target_mode": "direction",
        "beta_warmup_epochs": 3,
    },
    "reversal_5m": {
        "epochs": 50,
        "hidden_size": 96,
        "batch_size": 256,
        "learning_rate": 0.003,
        "gamma": 1.0,
        "horizon": 5,
        "window_size": 60,
        "patience": 15,
        "likelihood": "mse",
        "target_mode": "reversal",
        "beta_warmup_epochs": 3,
    },
    "reversal_15m": {
        "epochs": 50,
        "hidden_size": 96,
        "batch_size": 256,
        "learning_rate": 0.003,
        "gamma": 1.0,
        "horizon": 15,
        "window_size": 60,
        "patience": 15,
        "likelihood": "mse",
        "target_mode": "reversal",
        "beta_warmup_epochs": 3,
    },
    "reversal_with_features": {
        "epochs": 80,
        "hidden_size": 128,
        "batch_size": 256,
        "learning_rate": 0.002,
        "gamma": 1.0,
        "horizon": 5,
        "window_size": 60,
        "patience": 20,
        "likelihood": "mse",
        "target_mode": "reversal",
        "use_enhanced_features": True,
        "num_features": 17,
        "beta_warmup_epochs": 3,
    },
    "reversal_enhanced": {
        "epochs": 80,
        "hidden_size": 128,
        "batch_size": 256,
        "learning_rate": 0.002,
        "gamma": 1.0,
        "horizon": 5,
        "window_size": 60,
        "patience": 20,
        "likelihood": "mse",
        "target_mode": "reversal",
        "use_enhanced_features": True,
        "num_features": 17,
        "beta_warmup_epochs": 3,
    },
    "microstructure": MICROSTRUCTURE_CONFIG,
    "volatility": {
        "epochs": 50,
        "hidden_size": 128,
        "batch_size": 256,
        "window_size": 30,
        "horizon": 30,
        "learning_rate": 0.001,
        "gamma": 1.0,
        "likelihood": "gaussian",
        "activation": "npn",
        "prior_std": 0.05,
        "rho_init": -3.0,
        "max_beta": 0.01,
        "beta_warmup_epochs": 5,
        "beta_schedule": "cosine",
        "target_mode": "volatility",
        "eb_enabled": True,
        "eb_burnin_epochs": 3,
        "num_features": 6,
        "grad_clip": 1.0,
        "fee_bps": 0.0,
        "threshold_sweep": [0.0, 0.000036, 0.00009, 0.00018, 0.00027, 0.00036],
    },
}


def get_preset_config(preset):
    base = get_default_config()

    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(PRESETS.keys())}")

    config = base.copy()
    config.update(PRESETS[preset])
    return config


def validate_config(config):
    required_keys = [
        "window_size",
        "batch_size",
        "learning_rate",
        "epochs",
        "gamma",
        "horizon",
        "hidden_size",
        "likelihood",
    ]

    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")

    # Merge with defaults so all optional keys are present
    defaults = get_default_config()
    merged = dict(defaults)
    merged.update(config)
    config = merged
    config["prior_std"] = float(config.get("prior_std", 0.05))
    config["window_size"] = int(config["window_size"])
    config["batch_size"] = int(config["batch_size"])
    config["activation"] = config.get("activation", "npn")
    if config["activation"] != "npn":
        raise ValueError("activation must be 'npn'")
    config["target_mode"] = config.get("target_mode", "delayed_reward")
    if config["target_mode"] not in {"delayed_reward", "forward_return"}:
        raise ValueError(
            "unified Student-t return training supports only "
            "'delayed_reward' or 'forward_return'; binary/volatility targets "
            "are not conditional return distributions"
        )
    config["target_parameterization"] = config.get(
        "target_parameterization", "aggregate_normalized"
    )
    if config["target_parameterization"] not in {
        "aggregate_normalized", "per_step"
    }:
        raise ValueError(
            "target_parameterization must be 'aggregate_normalized' or 'per_step'"
        )
    if (
        config["target_mode"] == "delayed_reward"
        and not config.get("allow_discounted_return_target", False)
    ):
        raise ValueError(
            "target_mode='delayed_reward' is an internally derived discounted "
            "sum of future log returns, not the input reward column; set "
            "allow_discounted_return_target=True to opt in explicitly"
        )
    config["target_price_col"] = config.get("target_price_col", "close")
    if config["target_price_col"] not in {"open", "high", "low", "close"}:
        raise ValueError("target_price_col must be one of: open, high, low, close")
    config["epochs"] = int(config["epochs"])
    config["hidden_size"] = int(config["hidden_size"])
    config["horizon"] = int(config["horizon"])
    config["rho_init"] = float(config.get("rho_init", -3.0))
    config["student_t_df"] = float(config.get("student_t_df", 3.0))
    if config["student_t_df"] <= 2.0001:
        raise ValueError("student_t_df must be greater than 2.0001")
    if config.get("predict_mu", True) is not True:
        raise ValueError("unified Student-t directional BNN requires predict_mu=True")
    config["eval_interval"] = int(config.get("eval_interval", 1))
    config["num_threads"] = int(config.get("num_threads", 1))
    config["rho_grad_clip"] = float(config.get("rho_grad_clip", 0.0))
    config["fee_bps"] = float(config.get("fee_bps", 0.0))
    config["trade_threshold"] = float(config.get("trade_threshold", 0.0))
    config["volatility_window"] = int(config.get("volatility_window", 30))
    threshold_sweep = config.get("threshold_sweep", [])
    if threshold_sweep is None:
        threshold_sweep = []
    config["threshold_sweep"] = [float(threshold) for threshold in threshold_sweep]

    if config["epochs"] <= 0:
        raise ValueError("epochs must be positive")
    if config["batch_size"] <= 0:
        raise ValueError("batch_size must be positive")
    if not -8.0 <= config["rho_init"] <= 2.0:
        raise ValueError("rho_init must be between -8 and 2")
    if config["eval_interval"] <= 0:
        raise ValueError("eval_interval must be positive")
    if config["num_threads"] <= 0:
        raise ValueError("num_threads must be positive")
    if config["rho_grad_clip"] < 0:
        raise ValueError("rho_grad_clip must be non-negative")
    if not 0 < config["gamma"] <= 1:
        raise ValueError("gamma must be between 0 and 1 (inclusive)")
    if config["fee_bps"] < 0:
        raise ValueError("fee_bps must be non-negative")
    if config["trade_threshold"] < 0:
        raise ValueError("trade_threshold must be non-negative")
    if any(threshold < 0 for threshold in config["threshold_sweep"]):
        raise ValueError("threshold_sweep values must be non-negative")
    if config["likelihood"] != "gaussian":
        raise ValueError(
            "unified Student-t training requires likelihood='gaussian' so "
            "the positive scale head is present"
        )

    return config


def return_horizon_factors(config):
    """Return factors for the model head's aggregate normalized target.

    Preprocessing constructs and normalizes the complete horizon target before
    training. The head therefore predicts that aggregate directly; applying
    horizon accumulation again would double-count the target horizon.
    """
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
    # Checkpoints predating the explicit parameterization stored per-step
    # heads. Preserve their inference contract rather than silently changing
    # exported predictions.
    if config.get("target_mode", "forward_return") == "delayed_reward":
        gamma = float(config.get("gamma", 1.0))
        return (
            float(sum(gamma ** i for i in range(horizon))),
            float(sum(gamma ** (2 * i) for i in range(horizon))),
        )
    return float(horizon), float(horizon)


def return_horizon_kwargs(config):
    location, variance = return_horizon_factors(config)
    return {
        "horizon_steps": location,
        "horizon_variance_steps": variance,
    }


def merge_configs(*configs):
    result = {}
    for config in configs:
        result.update(config)
    return result
