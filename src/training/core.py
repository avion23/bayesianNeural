import time
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Optional

from ..models import BNN
from ..datasets import SinglePassDataset
from ..trainer import batch_train_step
from ..multitask_loss import MultiTaskLossWrapper
from ..preprocessing import BitcoinPreprocessor
from ..utils import beta_schedule, compute_loss
from ..utils.grokking import GrokkingTracker, MultiTaskGrokkingCoordinator, GrokkingMetricsLogger

from .results import TrainingResult, TrainingMetrics
from .config import validate_config

class MultiAssetDataset(torch.utils.data.Dataset):
    def __init__(self, asset_data, window, stride=1):
        self.samples = []
        self.asset_stats = {}
        for asset, (data, _, preprocessor) in asset_data.items():
            if data is None or len(data) < window + preprocessor.horizon + 100:
                continue
            
            ds = SinglePassDataset(
                data, window, stride, preprocessor.gamma, preprocessor.horizon,
                preprocessor, preprocessor.input_stats, preprocessor.target_stats
            )
            self.asset_stats[asset] = {
                'input_stats': preprocessor.input_stats, 
                'target_stats': preprocessor.target_stats, 
                'vol_stats': getattr(preprocessor, 'volatility_stats', None)
            }
            for i in range(len(ds)):
                self.samples.append(ds[i])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def load_asset_data(asset_files: List[str], config: Dict[str, Any]) -> tuple:
    """Load and preprocess asset data from CSV files"""
    asset_splits = {}
    
    for i, asset_file in enumerate(asset_files):
        asset_name = f"asset_{i}"  # Simple naming
        
        df = pd.read_csv(asset_file)
        df = df.iloc[-150000:] if 'btc' in asset_file.lower() else df.iloc[-200000:]
        df = df.reset_index(drop=True)
        
        split_point = int(len(df) * 0.8)
        gap = config['horizon'] + config['window_size'] + 100
        train_df, val_df = df.iloc[:split_point-gap], df.iloc[split_point:]
        
        preprocessor = BitcoinPreprocessor(gamma=config['gamma'], horizon=config['horizon'])
        preprocessor.preprocess_for_training(train_df, config['window_size'], fit_stats=True)
        asset_splits[asset_name] = (train_df, val_df, preprocessor)

    train_data = {a: (d[0], None, d[2]) for a, d in asset_splits.items()}
    val_data = {a: (d[1], None, d[2]) for a, d in asset_splits.items()}
    
    train_dataset = MultiAssetDataset(train_data, config['window_size'], stride=8)
    val_dataset = MultiAssetDataset(val_data, config['window_size'], stride=25)
    
    return train_dataset, val_dataset

def evaluate_model(model, loader, multitask_wrapper, beta, device):
    """Pure evaluation function - returns metrics only"""
    model.eval()
    multitask_wrapper.eval()
    
    predictions, actuals = {'main': [], 'vol': []}, {'main': [], 'vol': []}
    losses = {'total': [], 'vol': []}
    
    with torch.no_grad():
        for x_price, x_volume, target, vol_target in loader:
            x_price, x_volume = x_price.to(device), x_volume.to(device)
            target, vol_target = target.to(device), vol_target.to(device)
            
            outputs = model(x_price, x_volume)
            main_loss, vol_loss = compute_loss(outputs, target, vol_target, model.likelihood, len(loader.dataset), beta, 0.0)
            total_loss, _, _ = multitask_wrapper(main_loss, vol_loss)
            
            losses['total'].append(total_loss.item())
            losses['vol'].append(vol_loss.item())
            predictions['main'].extend(outputs["mean"].cpu().numpy())
            predictions['vol'].extend(outputs["volatility"].cpu().numpy())
            actuals['main'].extend(target.cpu().numpy())
            actuals['vol'].extend(vol_target.cpu().numpy())

    main_corr = np.corrcoef(predictions['main'], actuals['main'])[0, 1] if len(predictions['main']) > 1 else 0.0
    vol_corr = np.corrcoef(predictions['vol'], actuals['vol'])[0, 1] if len(predictions['vol']) > 1 else 0.0
    
    return {
        'val_loss': np.nan_to_num(np.mean(losses['total'])),
        'val_vol_loss': np.nan_to_num(np.mean(losses['vol'])),
        'main_correlation': np.nan_to_num(main_corr),
        'vol_correlation': np.nan_to_num(vol_corr),
    }

def run_training(
    config: Dict[str, Any],
    asset_files: List[str],
    device: Optional[str] = None
) -> TrainingResult:
    """
    Pure training function - no side effects, returns complete result
    
    Args:
        config: Training configuration (validated)
        asset_files: List of CSV file paths
        device: Optional device specification
    
    Returns:
        TrainingResult with model, metrics, history
    """
    start_time = time.time()
    
    # Validate and normalize config
    config = validate_config(config)
    
    # Device selection
    if device is None:
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    # Load data
    train_dataset, val_dataset = load_asset_data(asset_files, config)
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    
    # Create model
    model = BNN(
        window_size=config['window_size'],
        feature_sizes=[config['hidden_size'] * 2, config['hidden_size']],
        bnn_sizes=[config['hidden_size'], 3],
        likelihood="student-t", 
        predict_volatility=True, 
        prior_std=config['prior_std']
    ).to(device)

    multitask_wrapper = MultiTaskLossWrapper().to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(multitask_wrapper.parameters()),
        lr=config['learning_rate'], weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.8, patience=10)

    # Initialize grokking if enabled
    grok_tracker, multitask_coordinator, metrics_logger = None, None, None
    if config.get('grokking', False):
        grok_tracker = GrokkingTracker(vol_task_weight=config['vol_weight'])
        multitask_coordinator = MultiTaskGrokkingCoordinator()
        metrics_logger = GrokkingMetricsLogger('/tmp/grokking_metrics.json')  # Temp location

    # Training history
    history = {k: [] for k in ['train_loss', 'val_loss', 'train_vol_loss', 'val_vol_loss', 
                               'main_correlation', 'vol_correlation', 'main_precision', 'vol_precision',
                               'combined_fitness', 'beta_values', 'learning_rates']}
    
    best_fitness = -float('inf')
    plateau_counter = 0
    grokking_events = []

    # Training loop
    for epoch in range(config['epochs']):
        model.train()
        multitask_wrapper.train()
        
        # Beta schedule
        beta_warmup = config.get('beta_warmup_epochs', 10)
        beta = 0.0 if epoch < beta_warmup else beta_schedule(
            epoch - beta_warmup, config['epochs'] - beta_warmup, len(train_loader.dataset),
            "epoch", config['beta_schedule'], max_beta=0.1, grokking_mode=config.get('grokking', False)
        )

        # Training epoch
        epoch_train_losses, epoch_train_vol_losses, epoch_main_prec, epoch_vol_prec = [], [], [], []
        for x_price, x_volume, target, vol_target in train_loader:
            loss, vol_loss, main_prec, vol_prec = batch_train_step(
                model, optimizer, x_price, x_volume, target, vol_target,
                len(train_loader.dataset), beta, multitask_wrapper
            )
            epoch_train_losses.append(loss)
            epoch_train_vol_losses.append(vol_loss)
            epoch_main_prec.append(main_prec)
            epoch_vol_prec.append(vol_prec)

        # Validation
        val_metrics = evaluate_model(model, val_loader, multitask_wrapper, beta, device)

        # Task weights
        main_weight, vol_weight = 1.0, config['vol_weight']
        if config.get('grokking', False) and multitask_coordinator:
            main_weight, vol_weight = multitask_coordinator.get_task_weights()
        
        combined_fitness = val_metrics['main_correlation'] * main_weight + val_metrics['vol_correlation'] * vol_weight
        
        # Update history
        avg_train_loss = np.mean(epoch_train_losses)
        history['train_loss'].append(avg_train_loss)
        history['train_vol_loss'].append(np.mean(epoch_train_vol_losses))
        history['val_loss'].append(val_metrics['val_loss'])
        history['val_vol_loss'].append(val_metrics['val_vol_loss'])
        history['main_correlation'].append(val_metrics['main_correlation'])
        history['vol_correlation'].append(val_metrics['vol_correlation'])
        history['main_precision'].append(np.mean(epoch_main_prec))
        history['vol_precision'].append(np.mean(epoch_vol_prec))
        history['combined_fitness'].append(combined_fitness)
        history['beta_values'].append(beta)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])

        # Grokking detection
        if config.get('grokking', False) and grok_tracker:
            grok_event = grok_tracker.update(epoch, val_metrics['main_correlation'], val_metrics['vol_correlation'])
            if grok_event:
                grokking_events.append(grok_event)
            
            if multitask_coordinator:
                multitask_coordinator.update(epoch, val_metrics['main_correlation'], val_metrics['vol_correlation'], grok_event)

        scheduler.step(combined_fitness)

        # Simple early stopping
        if combined_fitness > best_fitness:
            best_fitness = combined_fitness
            plateau_counter = 0
        else:
            plateau_counter += 1

        # Early stopping logic
        if config.get('grokking', False) and grok_tracker:
            if not grok_tracker.should_continue_training(epoch, plateau_counter >= config.get('patience_limit', 30)):
                break
        else:
            patience = config.get('grokking_patience', 30)
            if plateau_counter >= patience and epoch >= config.get('min_epochs', 10):
                break

    # Create final metrics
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
    )

    # Grokking data
    grokking_data = {
        'enabled': config.get('grokking', False),
        'events': grokking_events,
        'tracker_status': grok_tracker.get_status() if grok_tracker else {},
        'coordinator_status': multitask_coordinator.get_status() if multitask_coordinator else {}
    }

    # Create result
    result = TrainingResult(
        model=model,
        multitask_wrapper=multitask_wrapper,
        config=config,
        history=history,
        final_metrics=final_metrics,
        asset_stats=train_dataset.asset_stats,
        grokking_data=grokking_data
    )
    
    result.duration = time.time() - start_time
    
    return result