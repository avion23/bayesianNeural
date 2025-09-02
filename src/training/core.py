import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset
from typing import Dict, Any, List, Optional

from ..models import BNN
from ..datasets import SinglePassDataset
from ..preprocessing import BitcoinPreprocessor
from ..utils import beta_schedule, compute_loss, compute_metrics

from .results import TrainingResult, TrainingMetrics
from .config import validate_config


def _batch_train_step(
    model, optimizer, x_price, target, dataset_size, beta, scaler=None
):
    model.train()
    optimizer.zero_grad()

    with torch.autocast(device_type=x_price.device.type, enabled=(scaler is not None)):
        outputs = model(x_price)
        main_loss, kl_div = compute_loss(outputs, target, likelihood=model.likelihood)
        total_loss = main_loss + beta * kl_div / x_price.size(0)

    if scaler is not None:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    return total_loss.item()


class MultiAssetDataset(torch.utils.data.Dataset):
    def __init__(
        self, asset_data, window, stride=1, config: Optional[Dict[str, Any]] = None
    ):
        datasets = []
        self.asset_stats = {}

        for asset, (data, _, preprocessor) in asset_data.items():
            if data is None:
                continue

            ds = SinglePassDataset(
                data,
                window,
                stride,
                gamma=preprocessor.gamma,
                horizon=preprocessor.horizon,
                preprocessor=preprocessor,
                input_stats=preprocessor.input_stats,
                target_stats=preprocessor.target_stats,
                config=config,
            )
            self_asset_stats = {
                "input_stats": ds.input_stats,
                "target_stats": (ds.target_median, ds.target_iqr),
            }
            if len(ds) > 0:
                self.asset_stats[asset] = self_asset_stats
                datasets.append(ds)
            else:
                print(
                    f"Warning: Asset {asset} has no valid samples after preprocessing for window={window}, horizon={preprocessor.horizon}. Skipping."
                )

        self.dataset = (
            ConcatDataset(datasets) if datasets else torch.utils.data.Dataset()
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def load_asset_data(asset_files: List[str], config: Dict[str, Any]) -> tuple:
    asset_splits = {}

    for i, asset_file in enumerate(asset_files):
        asset_name = f"asset_{i}"

        df = pd.read_csv(asset_file)
        slice_len = 150000 if "btc" in asset_file.lower() else 200000
        df = df.tail(slice_len).reset_index(drop=True)

        split_point = int(len(df) * 0.8)
        gap = config["horizon"] + config["window_size"] + 100
        train_df, val_df = df.iloc[: split_point - gap], df.iloc[split_point:]

        preprocessor = BitcoinPreprocessor(
            gamma=config["gamma"], horizon=config["horizon"]
        )
        preprocessor.preprocess_for_training(
            train_df, config["window_size"], fit_stats=True
        )
        asset_splits[asset_name] = (train_df, val_df, preprocessor)

    train_data = {a: (data[0], None, data[2]) for a, data in asset_splits.items()}
    val_data = {a: (data[1], None, data[2]) for a, data in asset_splits.items()}

    train_dataset = MultiAssetDataset(
        train_data, config["window_size"], stride=8, config=config
    )
    val_dataset = MultiAssetDataset(
        val_data, config["window_size"], stride=25, config=config
    )

    return train_dataset, val_dataset


def evaluate_model(model, loader, device):
    model.eval()

    losses = []
    predictions_main = []
    actuals_main = []

    with torch.no_grad():
        for x_price, target in loader:
            x_price, target = x_price.to(device), target.to(device)

            outputs = model(x_price)
            main_loss, kl_div = compute_loss(
                outputs, target, likelihood=model.likelihood
            )

            losses.append(main_loss.item())
            predictions_main.append(outputs["mean"])
            actuals_main.append(target)

    predictions_main = torch.cat(predictions_main)
    actuals_main = torch.cat(actuals_main)

    val_metrics_dict = compute_metrics(predictions_main, actuals_main)

    return {
        "val_loss": np.mean(losses),
        "main_correlation": np.nan_to_num(val_metrics_dict["correlation"]),
    }


def run_training(
    config: Dict[str, Any],
    asset_files: List[str] = None,
    device: Optional[str] = None,
    preloaded_data: Optional[tuple] = None,
) -> TrainingResult:
    import time
    import torch as torch_module

    config["likelihood"] = config.get("likelihood", "gaussian")
    config = validate_config(config)

    if device is None:
        if torch_module.backends.mps.is_available():
            device = "mps"
        elif torch_module.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    torch_module.set_float32_matmul_precision("high")

    if preloaded_data:
        train_dataset, val_dataset, asset_stats = preloaded_data
    else:
        train_dataset, val_dataset = load_asset_data(asset_files, config)
        asset_stats = train_dataset.asset_stats

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=2 if device == "cpu" else 4,
        pin_memory=device == "cuda",
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=2 if device == "cpu" else 4,
        pin_memory=device == "cuda",
        persistent_workers=True,
    )

    model = BNN(
        window_size=config["window_size"],
        bnn_sizes=[
            config["hidden_size"],
            config["hidden_size"] // 2,
            (2 if config["likelihood"] == "gaussian" else 1),
        ],
        prior_std=config["prior_std"],
        likelihood=config["likelihood"],
    ).to(device)

    optimizer = torch_module.optim.AdamW(
        list(model.parameters()), lr=config["learning_rate"], weight_decay=1e-5
    )
    scheduler = torch_module.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.8, patience=10
    )
    scaler = torch_module.cuda.amp.GradScaler() if device == "cuda" else None

    history = {
        k: []
        for k in [
            "train_loss",
            "val_loss",
            "main_correlation",
            "beta_values",
            "learning_rates",
        ]
    }

    best_fitness = -float("inf")
    plateau_counter = 0
    start_time = time.time()

    for epoch in range(config["epochs"]):
        model.train()

        beta_warmup_epochs = config.get("beta_warmup_epochs", 10)
        warmup_ratio = (
            beta_warmup_epochs / config["epochs"] if config["epochs"] > 0 else 0.0
        )

        beta = beta_schedule(
            epoch,
            config["epochs"],
            len(train_loader.dataset),
            by="epoch",
            schedule_type=config["beta_schedule"],
            warmup_ratio=warmup_ratio,
            max_beta=1.0,
        )

        epoch_train_losses = []
        for x_price, target in train_loader:
            x_price, target = x_price.to(device), target.to(device)
            loss_tensor = _batch_train_step(
                model,
                optimizer,
                x_price,
                target,
                len(train_loader.dataset),
                beta,
                scaler=scaler,
            )
            epoch_train_losses.append(loss_tensor)

        val_metrics = evaluate_model(model, val_loader, device)

        main_correlation = val_metrics["main_correlation"]

        avg_train_loss = np.mean(epoch_train_losses)
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_metrics["val_loss"])
        history["main_correlation"].append(main_correlation)
        history["beta_values"].append(beta)
        history["learning_rates"].append(optimizer.param_groups[0]["lr"])

        scheduler.step(main_correlation)

        if main_correlation > best_fitness:
            best_fitness = main_correlation
            plateau_counter = 0
        else:
            plateau_counter += 1

        patience = config.get("patience", 30)
        if plateau_counter >= patience and epoch >= config.get("min_epochs", 10):
            break

    final_metrics = TrainingMetrics(
        train_loss=history["train_loss"][-1] if history["train_loss"] else 0.0,
        val_loss=history["val_loss"][-1] if history["val_loss"] else 0.0,
        main_correlation=(
            history["main_correlation"][-1] if history["main_correlation"] else 0.0
        ),
        combined_fitness=(
            history["main_correlation"][-1] if history["main_correlation"] else 0.0
        ),
        kl_divergence=history["beta_values"][-1] if history["beta_values"] else 0.0,
    )

    result = TrainingResult(
        model=model,
        multitask_wrapper=None,
        config=config,
        history=history,
        final_metrics=final_metrics,
        asset_stats=asset_stats,
        duration=time.time() - start_time,
    )

    del train_loader, val_loader
    if device == "mps" and torch_module.backends.mps.is_available():
        torch_module.mps.empty_cache()
    elif device == "cuda" and torch_module.cuda.is_available():
        torch_module.cuda.empty_cache()
    __import__("gc").collect()

    return result
