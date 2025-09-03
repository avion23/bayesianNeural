from typing import Dict, Any


def get_default_config() -> Dict[str, Any]:
    return {
        "window_size": 248,
        "batch_size": 256,
        "learning_rate": 0.0031,
        "epochs": 100,
        "gamma": 0.9957,
        "horizon": 1198,
        "hidden_size": 308,
        "patience": 30,
        "beta_warmup_epochs": 20,
        "prior_std": 1.993,
        "beta_schedule": "cyclical",
        "min_epochs": 10,
        "likelihood": "gaussian",
    }


def get_preset_config(preset: str) -> Dict[str, Any]:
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
            "hidden_size": 350,
            "batch_size": 200,
            "learning_rate": 0.001,
            "gamma": 0.995,
            "horizon": 1000,
            "patience": 15,
            "beta_warmup_epochs": 10,
            "prior_std": 1.0,
            "beta_schedule": "cosine",
            "likelihood": "gaussian",
        },
    }

    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(presets.keys())}")

    config = base.copy()
    config.update(presets[preset])
    return config


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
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
    if not 0 < config["gamma"] < 1:
        raise ValueError("gamma must be between 0 and 1")
    if config["likelihood"] not in ["mse", "gaussian"]:
        raise ValueError("likelihood must be 'mse' or 'gaussian'")

    return config


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    result = {}
    for config in configs:
        result.update(config)
    return result
