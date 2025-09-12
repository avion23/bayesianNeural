def get_default_config():
    return {
        "window_size": 134,
        "batch_size": 512,
        "learning_rate": 0.0056,
        "epochs": 100,
        "gamma": 0.9992,
        "horizon": 1905,
        "hidden_size": 66,
        "patience": 30,
        "beta_warmup_epochs": 20,
        "prior_std": 1.222,
        "beta_schedule": "cyclical",
        "min_epochs": 10,
        "likelihood": "gaussian",
    }


def get_preset_config(preset):
    base = get_default_config()

    presets = {
        "fast": {
            "epochs": 50,
            "hidden_size": 64,
            "batch_size": 128,
            "window_size": 128,
            "horizon": 500,
        },
        "research": {
            "epochs": 500,
            "hidden_size": 512,
            "batch_size": 128,
            "window_size": 512,
            "horizon": 2000,
            "learning_rate": 0.0005,
        },
        "cma_optimized": {
            "epochs": 50,
            "hidden_size": 210,
            "batch_size": 200,
            "learning_rate": 0.0092,
            "gamma": 0.9998,
            "horizon": 549,
            "patience": 15,
            "beta_warmup_epochs": 10,
            "prior_std": 1.164,
            "beta_schedule": "cosine",
            "likelihood": "gaussian",
            "window_size": 61,
        },
        "breakthrough": {
            "epochs": 100,
            "hidden_size": 67,
            "batch_size": 256,
            "learning_rate": 0.0039,
            "gamma": 0.9004,
            "horizon": 1426,
            "patience": 20,
            "beta_warmup_epochs": 15,
            "prior_std": 2.590,
            "beta_schedule": "cyclical",
            "likelihood": "gaussian",
            "window_size": 60,
        },
    }

    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(presets.keys())}")

    config = base.copy()
    config.update(presets[preset])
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

    config = config.copy()
    config["window_size"] = int(config["window_size"])
    config["batch_size"] = int(config["batch_size"])
    config["epochs"] = int(config["epochs"])
    config["hidden_size"] = int(config["hidden_size"])

    if config["epochs"] <= 0:
        raise ValueError("epochs must be positive")
    if config["batch_size"] <= 0:
        raise ValueError("batch_size must be positive")
    if not 0 < config["gamma"] <= 1:
        raise ValueError("gamma must be between 0 and 1 (inclusive)")
    if config["likelihood"] not in ["mse", "gaussian"]:
        raise ValueError("likelihood must be 'mse' or 'gaussian'")

    return config


def merge_configs(*configs):
    result = {}
    for config in configs:
        result.update(config)
    return result
