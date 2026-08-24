"""Optimization loop for the canonical sampling-free Bayesian return model."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from ..model_builder import build_model
from ..utils import beta_schedule, compute_loss
from .config import validate_config
from .evaluation import (
    calibrate_uncertainty,
    compute_coverage_metrics,
    evaluate_model,
    predictive_selection_score,
    score_metrics,
)


def _assert_finite_gradients(model) -> None:
    invalid = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    if invalid:
        raise FloatingPointError(
            "Non-finite gradients in parameters: " + ", ".join(invalid[:8])
        )


def _validate_and_clip_gradients(model, config: dict | None) -> None:
    grad_clip = 0.0 if config is None else float(config.get("grad_clip", 0.0))
    if grad_clip > 0.0:
        try:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip, error_if_nonfinite=True
            )
        except RuntimeError as error:
            _assert_finite_gradients(model)
            raise FloatingPointError("Non-finite gradients") from error
    else:
        _assert_finite_gradients(model)

    rho_clip = 0.0 if config is None else float(config.get("rho_grad_clip", 0.0))
    if rho_clip <= 0.0:
        return
    parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if "rho" in name and parameter.grad is not None
    ]
    if not parameters:
        return
    try:
        torch.nn.utils.clip_grad_norm_(
            parameters, rho_clip, error_if_nonfinite=True
        )
    except RuntimeError as error:
        _assert_finite_gradients(model)
        raise FloatingPointError("Non-finite gradients in rho parameters") from error


def _batch_train_step(
    model,
    optimizer,
    x_price,
    target,
    dataset_size,
    beta,
    scaler=None,
    config=None,
):
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=x_price.device.type,
        enabled=scaler is not None,
    ):
        output = model.forward_pfp_train(x_price)
        data_loss, kl_divergence = compute_loss(
            output, target, likelihood=model.likelihood
        )
        total_loss = data_loss + beta * kl_divergence / dataset_size

    if not torch.isfinite(total_loss):
        raise FloatingPointError(
            "Non-finite training loss: "
            f"total={float(total_loss.detach())}, "
            f"likelihood={float(data_loss.detach())}, "
            f"kl={float(kl_divergence.detach())}, beta={beta}, "
            f"dataset_size={dataset_size}"
        )

    if scaler is None:
        total_loss.backward()
        _validate_and_clip_gradients(model, config)
        optimizer.step()
    else:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        _validate_and_clip_gradients(model, config)
        scaler.step(optimizer)
        scaler.update()
    return total_loss.detach()


def _as_dataset(value):
    if isinstance(value, Dataset):
        return value
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(item, torch.Tensor) for item in value)
    ):
        return TensorDataset(value[0], value[1])
    raise TypeError("dataset must be a Dataset or a pair of tensors")


def _infer_input_shape(config, train_dataset) -> None:
    sample, _ = train_dataset[0]
    if sample.dim() != 2:
        return
    actual_window, actual_features = map(int, sample.shape)
    if actual_window != int(config["window_size"]):
        raise ValueError(
            f"dataset window is {actual_window}, config window_size is "
            f"{config['window_size']}"
        )
    config["num_features"] = actual_features


def _optimizer(model, learning_rate):
    posterior_mean = []
    posterior_rho = []
    point_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "rho" in name:
            posterior_rho.append(parameter)
        elif "location_head" in name and "mu" in name:
            posterior_mean.append(parameter)
        else:
            point_parameters.append(parameter)
    groups = []
    if posterior_mean:
        groups.append({"params": posterior_mean, "weight_decay": 0.0})
    if posterior_rho:
        groups.append({"params": posterior_rho, "weight_decay": 0.0})
    if point_parameters:
        groups.append({"params": point_parameters, "weight_decay": 1e-5})
    return torch.optim.AdamW(groups, lr=learning_rate)


def _resolve_device(device):
    if device not in (None, "auto"):
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _data_loaders(train_dataset, validation_dataset, config, device):
    workers = int(config.get("data_loader_workers", 0))
    common = {
        "batch_size": config["batch_size"],
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(validation_dataset, shuffle=False, **common),
    )


def run_training(config, asset_files=None, device=None, preloaded_data=None):
    """Train and return in-memory artifacts; persistence belongs to the caller."""
    config = validate_config(dict(config))
    device = _resolve_device(device)

    if preloaded_data is None:
        from ..data_preparation import prepare_tensors

        train_value, validation_value, asset_stats = prepare_tensors(
            asset_files, config
        )
    else:
        train_value, validation_value, asset_stats = preloaded_data
    train_dataset = _as_dataset(train_value)
    validation_dataset = _as_dataset(validation_value)
    if len(train_dataset) == 0 or len(validation_dataset) == 0:
        raise ValueError("training and validation datasets must be non-empty")
    _infer_input_shape(config, train_dataset)
    train_loader, validation_loader = _data_loaders(
        train_dataset, validation_dataset, config, device
    )

    model = build_model(config).to(device)
    optimizer = _optimizer(model, config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.8, patience=10
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    history = {
        key: []
        for key in (
            "train_loss",
            "val_loss",
            "main_correlation",
            "combined_fitness",
            "selection_score",
            "beta_values",
            "learning_rates",
        )
    }
    best_score = -float("inf")
    best_metrics = None
    best_train_loss = None
    best_state = None
    stale_evaluations = 0
    last_metrics = None
    start_time = time.time()

    requested_threads = int(config["num_threads"])
    original_threads = torch.get_num_threads()
    if requested_threads != original_threads:
        torch.set_num_threads(requested_threads)

    try:
        for epoch in range(config["epochs"]):
            model.train()
            beta = beta_schedule(
                epoch + 1,
                config["epochs"],
                len(train_dataset),
                by="epoch",
                schedule_type=config["beta_schedule"],
                warmup_ratio=min(
                    1.0, config["beta_warmup_epochs"] / config["epochs"]
                ),
                max_beta=1.0,
            )
            weighted_train_loss = 0.0
            trained_samples = 0
            for x_price, target in train_loader:
                batch_size = int(target.numel())
                loss = _batch_train_step(
                    model,
                    optimizer,
                    x_price.to(device),
                    target.to(device),
                    len(train_dataset),
                    beta,
                    scaler=scaler,
                    config=config,
                )
                weighted_train_loss += float(loss) * batch_size
                trained_samples += batch_size

            should_evaluate = (
                epoch == config["epochs"] - 1
                or epoch % config["eval_interval"] == 0
            )
            if should_evaluate:
                last_metrics = evaluate_model(
                    model,
                    validation_loader,
                    device,
                    asset_stats,
                    config,
                )
            metrics = last_metrics
            train_loss = weighted_train_loss / trained_samples
            validation_loss = metrics["val_loss"] if metrics else float("nan")
            selection_score = (
                predictive_selection_score(metrics)
                if metrics
                else -float("inf")
            )
            economic_score = (
                score_metrics(metrics, config["target_mode"])
                if metrics
                else 0.0
            )
            history["train_loss"].append(train_loss)
            history["val_loss"].append(validation_loss)
            history["main_correlation"].append(
                metrics["main_correlation"] if metrics else 0.0
            )
            history["combined_fitness"].append(economic_score)
            history["selection_score"].append(selection_score)
            history["beta_values"].append(beta)
            history["learning_rates"].append(optimizer.param_groups[0]["lr"])

            if should_evaluate:
                scheduler.step(validation_loss)
                if selection_score > best_score:
                    best_score = selection_score
                    best_metrics = dict(metrics)
                    best_train_loss = train_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    stale_evaluations = 0
                else:
                    stale_evaluations += 1
            if (
                stale_evaluations >= config["patience"]
                and epoch + 1 >= config["min_epochs"]
            ):
                break
    finally:
        if torch.get_num_threads() != original_threads:
            torch.set_num_threads(original_threads)

    if best_state is not None:
        model.load_state_dict(best_state)
    validation = best_metrics or last_metrics or {}
    with torch.no_grad():
        final_kl = float(model.kl_divergence().detach())
    final_metrics = {
        "train_loss": (
            best_train_loss
            if best_train_loss is not None
            else history["train_loss"][-1]
        ),
        "selection_score": best_score if np.isfinite(best_score) else 0.0,
        "combined_fitness": score_metrics(validation, config["target_mode"]),
        "kl_divergence": final_kl,
        **validation,
    }
    return {
        "model": model,
        "config": dict(config),
        "history": history,
        "final_metrics": final_metrics,
        "asset_stats": asset_stats,
        "duration": time.time() - start_time,
    }
