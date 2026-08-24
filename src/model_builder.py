"""Single construction point for the canonical Bayesian model."""
from __future__ import annotations

from .bayesian_last_layer import BayesianReturnModel, MODEL_TYPE
from .target_spec import return_horizon_kwargs


def build_model(config: dict) -> BayesianReturnModel:
    if config.get("model_type", MODEL_TYPE) != MODEL_TYPE:
        raise ValueError(f"unsupported model_type: {config.get('model_type')!r}")
    hidden = int(config["hidden_size"])
    return BayesianReturnModel(
        window_size=int(config["window_size"]),
        hidden_sizes=[hidden, max(1, hidden // 2)],
        prior_std=float(config.get("prior_std", 0.1)),
        num_features=int(config.get("num_features", 5)),
        activation=config.get("activation", "silu"),
        rho_init=float(config.get("rho_init", -3.0)),
        student_t_df=float(config.get("student_t_df", 4.0)),
        **return_horizon_kwargs(config),
    )
