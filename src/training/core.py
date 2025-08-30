import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset
from typing import Dict, Any, List, Optional

from ..models import BNN
from ..datasets import SinglePassDataset
from ..multitask_loss import MultiTaskLossWrapper
from ..preprocessing import BitcoinPreprocessor
from ..utils import beta_schedule, compute_loss

from .results import TrainingResult, TrainingMetrics
from .config import validate_config


def _batch_train_step(model, optimizer, x_price, x_volume, target, vol_target=None, dataset_size=1, beta=1.0, scaler=None, vol_weight=0.2, multitask_wrapper=None):
    model.train()
    optimizer.zero_grad()
    outputs = model(x_price, x_volume)

    main_nll, vol_loss, kl_div = compute_loss(outputs, target, vol_target, model.likelihood)

    if multitask_wrapper is not None:
        combined_nll, main_precision, vol_precision = multitask_wrapper(main_nll, vol_loss)
    else:
        combined_nll = main_nll + vol_weight * vol_loss
        main_precision, vol_precision = 1.0, vol_weight

    total_loss = combined_nll + beta * kl_div / dataset_size
    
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
    
    return total_loss.item(), vol_loss.item(), main_precision, vol_precision


class MultiAssetDataset(torch.utils.data.Dataset):
    def __init__(self, asset_data, window, stride=1):
        datasets = []
        self.asset_stats = {}
        
        for asset, (data, _, preprocessor) in asset_data.items():
            if data is None or len(data) < window + preprocessor.horizon + 100:
                continue
            
            ds = SinglePassDataset(
                data, window, stride,
                gamma=preprocessor.gamma,
                horizon=preprocessor.horizon,
                preprocessor=preprocessor,
                input_stats=preprocessor.input_stats,
                target_stats=preprocessor.target_stats
            )
            self.asset_stats[asset] = {
                'input_stats': preprocessor.input_stats, 
                'target_stats': preprocessor.target_stats, 
                'vol_stats': getattr(preprocessor, 'volatility_stats', None)
            }
            datasets.append(ds)
        
        self.dataset = ConcatDataset(datasets) if datasets else torch.utils.data.Dataset()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def load_asset_data(asset_files: List[str], config: Dict[str, Any]) -> tuple:
    asset_splits = {}
    
    for i, asset_file in enumerate(asset_files):
        asset_name = f"asset_{i}"
        
        df = pd.read_csv(asset_file)
        slice_len = 150000 if 'btc' in asset_file.lower() else 200000
        df = df.tail(slice_len).reset_index(drop=True)
        
        split_point = int(len(df) * 0.8)
        gap = config['horizon'] + config['window_size'] + 100
        train_df, val_df = df.iloc[:split_point-gap], df.iloc[split_point:]
        
        preprocessor = BitcoinPreprocessor(gamma=config['gamma'], horizon=config['horizon'])
        preprocessor.preprocess_for_training(train_df, config['window_size'], fit_stats=True)
        asset_splits[asset_name] = (train_df, val_df, preprocessor)

    train_data = {a: (data[0], None, data[2]) for a, data in asset_splits.items()}
    val_data = {a: (data[1], None, data[2]) for a, data in asset_splits.items()}
    
    train_dataset = MultiAssetDataset(train_data, config['window_size'], stride=8)
    val_dataset = MultiAssetDataset(val_data, config['window_size'], stride=25)
    
    return train_dataset, val_dataset


def evaluate_model(model, loader, multitask_wrapper, beta, device):
    model.eval()
    multitask_wrapper.eval()
    
    losses = {'total': [], 'vol': []}
    predictions_main = []
    predictions_vol = []
    actuals_main = []
    actuals_vol = []
    
    with torch.no_grad():
        for x_price, x_volume, target, vol_target in loader:
            x_price, x_volume, target, vol_target = x_price.to(device), x_volume.to(device), target.to(device), vol_target.to(device)
            
            outputs = model(x_price, x_volume)
            main_loss, vol_loss, kl_div = compute_loss(outputs, target, vol_target, model.likelihood)
            total_loss, _, _ = multitask_wrapper(main_loss, vol_loss)
            
            losses['total'].append(total_loss)
            losses['vol'].append(vol_loss if torch.is_tensor(vol_loss) else torch.tensor(vol_loss))
            predictions_main.append(outputs["mean"])
            predictions_vol.append(outputs["volatility"])
            actuals_main.append(target)
            actuals_vol.append(vol_target)

    predictions_main = torch.cat(predictions_main)
    predictions_vol = torch.cat(predictions_vol)
    actuals_main = torch.cat(actuals_main)
    actuals_vol = torch.cat(actuals_vol)
    
    def torch_corrcoef(x, y):
        if len(x) <= 1:
            return 0.0
        x_mean = x.mean()
        y_mean = y.mean()
        x_centered = x - x_mean
        y_centered = y - y_mean
        numerator = (x_centered * y_centered).sum()
        denominator = (x_centered.square().sum() * y_centered.square().sum()).sqrt()
        return (numerator / (denominator + 1e-8)).item()
    
    main_corr = torch_corrcoef(predictions_main, actuals_main)
    vol_corr = torch_corrcoef(predictions_vol, actuals_vol)
    
    return {
        'val_loss': torch.stack(losses['total']).mean().item(),
        'val_vol_loss': torch.stack(losses['vol']).mean().item(),
        'main_correlation': np.nan_to_num(main_corr),
        'vol_correlation': np.nan_to_num(vol_corr),
    }


def run_training(
    config: Dict[str, Any],
    asset_files: List[str] = None,
    device: Optional[str] = None,
    preloaded_data: Optional[tuple] = None
) -> TrainingResult:
    import torch as torch_module
    
    config = validate_config(config)
    
    if device is None:
        if torch_module.backends.mps.is_available():
            device = 'mps'
        elif torch_module.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'
    
    torch_module.set_float32_matmul_precision('high')
    
    if preloaded_data:
        train_dataset, val_dataset, asset_stats = preloaded_data
    else:
        train_dataset, val_dataset = load_asset_data(asset_files, config)
        asset_stats = train_dataset.asset_stats
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False
    )
    
    model = BNN(
        window_size=config['window_size'],
        bnn_sizes=[config['hidden_size'], config['hidden_size']//2, 3],
        likelihood="student-t", 
        predict_volatility=True, 
        prior_std=config['prior_std']
    ).to(device)
    
    multitask_wrapper = MultiTaskLossWrapper().to(device)
    optimizer = torch_module.optim.AdamW(
        list(model.parameters()) + list(multitask_wrapper.parameters()),
        lr=config['learning_rate'], weight_decay=1e-5
    )
    scheduler = torch_module.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.8, patience=10)
    scaler = torch_module.cuda.amp.GradScaler() if device == 'cuda' else None

    history = {k: [] for k in ['train_loss', 'val_loss', 'train_vol_loss', 'val_vol_loss', 
                               'main_correlation', 'vol_correlation', 'main_precision', 'vol_precision',
                               'combined_fitness', 'beta_values', 'learning_rates']}
    
    best_fitness = -float('inf')
    plateau_counter = 0

    for epoch in range(config['epochs']):
        model.train()
        multitask_wrapper.train()
        
        beta_warmup = config.get('beta_warmup_epochs', 10)
        beta = 0.0 if epoch < beta_warmup else beta_schedule(
            epoch - beta_warmup, config['epochs'] - beta_warmup, len(train_loader.dataset),
            "epoch", config['beta_schedule'], max_beta=0.1
        )

        epoch_train_losses, epoch_train_vol_losses, epoch_main_prec, epoch_vol_prec = [], [], [], []
        for x_price, x_volume, target, vol_target in train_loader:
            x_price, x_volume, target, vol_target = x_price.to(device), x_volume.to(device), target.to(device), vol_target.to(device)
            loss_tensor, vol_loss_tensor, main_prec, vol_prec = _batch_train_step(
                model, optimizer, x_price, x_volume, target, vol_target,
                len(train_loader.dataset), beta, scaler=scaler, vol_weight=config['vol_weight'],
                multitask_wrapper=multitask_wrapper
            )
            epoch_train_losses.append(loss_tensor)
            epoch_train_vol_losses.append(vol_loss_tensor if torch_module.is_tensor(vol_loss_tensor) else torch_module.tensor(vol_loss_tensor))
            epoch_main_prec.append(main_prec)
            epoch_vol_prec.append(vol_prec)

        val_metrics = evaluate_model(model, val_loader, multitask_wrapper, beta, device)

        combined_fitness = (
            0.8 * val_metrics['main_correlation'] + 
            0.2 * val_metrics['vol_correlation']
        )
        
        avg_train_loss = np.mean(epoch_train_losses)
        avg_train_vol_loss = np.mean([x.item() if torch_module.is_tensor(x) else x for x in epoch_train_vol_losses])
        history['train_loss'].append(avg_train_loss)
        history['train_vol_loss'].append(avg_train_vol_loss)
        history['val_loss'].append(val_metrics['val_loss'])
        history['val_vol_loss'].append(val_metrics['val_vol_loss'])
        history['main_correlation'].append(val_metrics['main_correlation'])
        history['vol_correlation'].append(val_metrics['vol_correlation'])
        history['main_precision'].append(np.mean(epoch_main_prec))
        history['vol_precision'].append(np.mean(epoch_vol_prec))
        history['combined_fitness'].append(combined_fitness)
        history['beta_values'].append(beta)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])

        scheduler.step(combined_fitness)

        if combined_fitness > best_fitness:
            best_fitness = combined_fitness
            plateau_counter = 0
        else:
            plateau_counter += 1

        patience = config.get('patience', 30)
        if plateau_counter >= patience and epoch >= config.get('min_epochs', 10):
            break

    final_metrics = TrainingMetrics(
        train_loss=history['train_loss'][-1] if history['train_loss'] else 0.0,
        val_loss=history['val_loss'][-1] if history['val_loss'] else 0.0,
        train_vol_loss=history['train_vol_loss'][-1] if history['train_vol_loss'] else 0.0,
        val_vol_loss=history['val_vol_loss'][-1] if history['val_vol_loss'] else 0.0,
        main_correlation=history['main_correlation'][-1] if history['main_correlation'] else 0.0,
        vol_correlation=history['vol_correlation'][-1] if history['vol_correlation'] else 0.0,
        combined_fitness=history['combined_fitness'][-1] if history['combined_fitness'] else 0.0,
        main_precision=history['main_precision'][-1] if history['main_precision'] else 1.0,
        vol_precision=history['vol_precision'][-1] if history['vol_precision'] else 1.0,
        kl_divergence=history['beta_values'][-1] if history['beta_values'] else 0.0,
        loss=history['train_loss'][-1] if history['train_loss'] else 0.0
    )

    result = TrainingResult(
        model=model,
        multitask_wrapper=multitask_wrapper,
        config=config,
        history=history,
        final_metrics=final_metrics,
        asset_stats=asset_stats
    )
    
    del model, multitask_wrapper, train_loader, val_loader
    if device == 'mps' and torch_module.backends.mps.is_available():
        torch_module.mps.empty_cache()
    elif device == 'cuda' and torch_module.cuda.is_available():
        torch_module.cuda.empty_cache()
    __import__('gc').collect()
    
    return result