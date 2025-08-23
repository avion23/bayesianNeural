import argparse
import time
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from src.models import BNN
from src.datasets import SinglePassDataset
from src.trainer import batch_train_step
from src.multitask_loss import MultiTaskLossWrapper
from src.preprocessing import BitcoinPreprocessor
from src.utils import (
    beta_schedule, compute_loss, GrokkingTracker, 
    MultiTaskGrokkingCoordinator, GrokkingMetricsLogger
)
from src.logging_utils import setup_logging

def get_config(mode='default'):
    """Provides configuration for different training modes."""
    if mode == 'cma-es':
        return {
            'window_size': 256, 'batch_size': 256, 'learning_rate': 0.0006903557223267853,
            'epochs': 500, 'gamma': 0.995710015296936, 'horizon': 992, 'hidden_size': 176,
            'grokking_patience': 75, 'grokking_threshold': 0.08, 'beta_warmup_epochs': 100,
            'vol_weight': 0.15275435149669647, 'prior_std': 0.9929341673851013, 'beta_schedule': 'cosine'
        }
    if mode == 'grokking':
        return {
            'window_size': 256, 'batch_size': 152, 'learning_rate': 0.0008654675407006002,
            'epochs': 250, 'gamma': 0.9982562772725936, 'horizon': 1952, 'hidden_size': 344,
            'patience_limit': 35, 'min_epochs': 50, 'plateau_patience': 25,
            'prior_std': 0.5, 'beta_schedule': 'sigmoid', 'vol_weight': 0.3
        }
    return {
        'window_size': 256, 'batch_size': 256, 'learning_rate': 0.001,
        'epochs': 100, 'gamma': 0.99, 'horizon': 1000, 'hidden_size': 128,
        'grokking_patience': 50, 'grokking_threshold': 0.08, 'beta_warmup_epochs': 20,
        'vol_weight': 0.1, 'prior_std': 1.0, 'beta_schedule': 'linear'
    }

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

def load_and_prepare_data(config, assets):
    ASSET_FILES = {
        'btc': "btc_training_fixed.csv", 'eth': "ethusdt_training_data_full.csv",
        'doge': "doge_training_data.csv", 'bnb': "bnb_training_data.csv"
    }
    asset_splits = {}
    for asset in assets:
        df = pd.read_csv(ASSET_FILES[asset])
        df = df.iloc[-150000:] if asset == 'btc' else df.iloc[-200000:]
        df = df.reset_index(drop=True)
        split_point = int(len(df) * 0.8)
        gap = config['horizon'] + config['window_size'] + 100
        train_df, val_df = df.iloc[:split_point-gap], df.iloc[split_point:]
        
        preprocessor = BitcoinPreprocessor(gamma=config['gamma'], horizon=config['horizon'])
        preprocessor.preprocess_for_training(train_df, config['window_size'], fit_stats=True)
        asset_splits[asset] = (train_df, val_df, preprocessor)

    train_data = {a: (d[0], None, d[2]) for a, d in asset_splits.items()}
    val_data = {a: (d[1], None, d[2]) for a, d in asset_splits.items()}
    
    train_dataset = MultiAssetDataset(train_data, config['window_size'], stride=8)
    val_dataset = MultiAssetDataset(val_data, config['window_size'], stride=25)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    
    return train_loader, val_loader, train_dataset.asset_stats

def evaluate_model(model, loader, multitask_wrapper, beta, device):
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

def save_checkpoint(model, multitask_wrapper, asset_stats, epoch, config, metrics, mode, is_grok_save=False):
    checkpoint_dir = 'results/checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    filename = "grokking_model.pth" if is_grok_save else f"{mode}_best_model.pth"
    filepath = os.path.join(checkpoint_dir, filename)

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'multitask_wrapper_state_dict': multitask_wrapper.state_dict(),
        'window_size': config['window_size'],
        'feature_sizes': [config['hidden_size'] * 2, config['hidden_size']],
        'bnn_sizes': [config['hidden_size'], 3],
        'use_student_t': True,
        'predict_volatility': True,
        'gamma': config['gamma'],
        'horizon': config['horizon'],
        'asset_stats': asset_stats,
        'epoch': epoch,
        'config': config,
        'metrics': metrics,
        'mode': mode,
    }
    if is_grok_save:
        checkpoint['grokking_event'] = True

    torch.save(checkpoint, filepath)

def run_training_session(config, mode, assets):
    logger = setup_logging()
    logger.info(f"Training Mode: {mode.upper()}")
    logger.info(f"Assets: {', '.join(assets)}")
    
    device = config.get('device', 'mps' if torch.backends.mps.is_available() else 'cpu')
    train_loader, val_loader, asset_stats = load_and_prepare_data(config, assets)
    
    model = BNN(
        window_size=config['window_size'],
        feature_sizes=[config['hidden_size'] * 2, config['hidden_size']],
        bnn_sizes=[config['hidden_size'], 3],
        likelihood="student-t", predict_volatility=True, prior_std=config['prior_std']
    ).to(device)

    multitask_wrapper = MultiTaskLossWrapper().to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(multitask_wrapper.parameters()),
        lr=config['learning_rate'], weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.8, patience=10)

    grok_tracker, multitask_coordinator, metrics_logger = None, None, None
    if mode == 'grokking':
        grok_tracker = GrokkingTracker(vol_task_weight=config['vol_weight'])
        multitask_coordinator = MultiTaskGrokkingCoordinator()
        metrics_logger = GrokkingMetricsLogger(f'results/{mode}_metrics.json')

    history = {k: [] for k in ['train_loss', 'val_loss', 'train_vol_loss', 'val_vol_loss', 
                               'main_correlation', 'vol_correlation', 'main_precision', 'vol_precision',
                               'combined_fitness', 'beta_values', 'learning_rates']}
    best_fitness = -float('inf')
    plateau_counter = 0
    grokking_event_detected = False

    for epoch in range(config['epochs']):
        start_time = time.time()
        model.train()
        multitask_wrapper.train()
        
        beta_warmup = config.get('beta_warmup_epochs', 10)
        is_grokking_mode = (mode == 'grokking')
        beta = 0.0 if epoch < beta_warmup else beta_schedule(
            epoch - beta_warmup, config['epochs'] - beta_warmup, len(train_loader.dataset),
            "epoch", config['beta_schedule'], max_beta=0.1, grokking_mode=is_grokking_mode
        )

        epoch_train_losses, epoch_train_vol_losses, epoch_main_prec, epoch_vol_prec = [], [], [], []
        for batch_idx, (x_price, x_volume, target, vol_target) in enumerate(train_loader):
            loss, vol_loss, main_prec, vol_prec = batch_train_step(
                model, optimizer, x_price, x_volume, target, vol_target,
                len(train_loader.dataset), beta, multitask_wrapper
            )
            epoch_train_losses.append(loss)
            epoch_train_vol_losses.append(vol_loss)
            epoch_main_prec.append(main_prec)
            epoch_vol_prec.append(vol_prec)
            
            logger.debug("Batch processed", extra={
                "epoch": epoch,
                "batch": batch_idx,
                "loss": round(loss, 4),
                "vol_loss": round(vol_loss, 4),
                "main_precision": round(main_prec, 4),
                "vol_precision": round(vol_prec, 4),
                "beta": round(beta, 4)
            })

        val_metrics = evaluate_model(model, val_loader, multitask_wrapper, beta, device)

        main_weight = 1.0
        vol_weight = config['vol_weight']
        if mode == 'grokking':
            main_weight, vol_weight = multitask_coordinator.get_task_weights()
        
        combined_fitness = val_metrics['main_correlation'] * main_weight + val_metrics['vol_correlation'] * vol_weight
        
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

        epoch_time = time.time() - start_time
        
        if mode == 'grokking' and grok_tracker:
            grok_event = grok_tracker.update(epoch, val_metrics['main_correlation'], val_metrics['vol_correlation'])
            multitask_coordinator.update(epoch, val_metrics['main_correlation'], val_metrics['vol_correlation'], grok_event)
            
            grok_status = grok_tracker.get_status()
            coord_status = multitask_coordinator.get_status()
            
            plateau_flag = "🏔️" if grok_status['combined_plateau'] else ""
            phase_info = f"Phase: {coord_status['current_phase']}"
            
            if grok_event:
                if grok_event.get('main_grok', False):
                    logger.grokking(f"Main task grokking detected at epoch {epoch+1}")
                if grok_event.get('vol_grok', False):
                    logger.grokking(f"Vol task grokking detected at epoch {epoch+1}")
            
            logger.info(f"E{epoch+1}/{config['epochs']} ({epoch_time:.1f}s) {plateau_flag} | "
                       f"Fit={combined_fitness:.4f} | Main={val_metrics['main_correlation']:.4f} | "
                       f"Vol={val_metrics['vol_correlation']:.4f} | Loss={avg_train_loss:.4f} | "
                       f"Beta={beta:.4f} | {phase_info}")
        else:
            logger.info(f"E{epoch+1}/{config['epochs']} ({epoch_time:.1f}s) | "
                       f"Fit={combined_fitness:.4f} | Main={val_metrics['main_correlation']:.4f} | "
                       f"Vol={val_metrics['vol_correlation']:.4f} | Loss={avg_train_loss:.4f} | Beta={beta:.4f}")

        scheduler.step(combined_fitness)

        if combined_fitness > best_fitness:
            best_fitness = combined_fitness
            plateau_counter = 0
            save_checkpoint(model, multitask_wrapper, asset_stats, epoch, config, val_metrics, mode)
        else:
            plateau_counter += 1

        if mode == 'grokking' and grok_tracker:
            if not grok_tracker.should_continue_training(epoch, plateau_counter >= config['patience_limit']):
                logger.info("Early stopping: grokking analysis complete")
                break
        else:
            if not grokking_event_detected and len(history['main_correlation']) > 5:
                recent_corr = np.mean(history['main_correlation'][-3:])
                prev_corr = np.mean(history['main_correlation'][-6:-3])
                if recent_corr > 0.05 and (recent_corr - prev_corr) > config['grokking_threshold']:
                    grokking_event_detected = True
                    logger.grokking(f"Grokking detected at epoch {epoch+1}")
                    save_checkpoint(model, multitask_wrapper, asset_stats, epoch, config, val_metrics, mode, is_grok_save=True)
            
            patience = config.get('grokking_patience', 30)
            if plateau_counter >= patience and epoch >= config.get('min_epochs', 10):
                logger.info(f"Early stopping: no improvement for {patience} epochs")
                break

    plot_results(history, mode)
    
    if mode == 'grokking' and metrics_logger:
        metrics_logger.save_logs()
        metrics_logger.print_summary()
    
    return model, multitask_wrapper, history, config

def plot_results(history, mode):
    num_rows = 3 if mode == 'grokking' else 2
    fig, axes = plt.subplots(num_rows, 2, figsize=(16, 6 * num_rows))
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    axes[0, 0].plot(epochs_range, history['train_loss'], label='Train Loss')
    axes[0, 0].plot(epochs_range, history['val_loss'], label='Val Loss')
    axes[0, 0].set_title(f'Total Loss ({mode.upper()})')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(epochs_range, history['main_correlation'], label='Main Corr')
    axes[0, 1].plot(epochs_range, history['vol_correlation'], label='Vol Corr')
    axes[0, 1].plot(epochs_range, history['combined_fitness'], label='Fitness', lw=2)
    axes[0, 1].set_title('Validation Correlation & Fitness')
    axes[0, 1].axhline(0, color='k', linestyle='--', alpha=0.5)
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].plot(epochs_range, history['main_precision'], label='Main Precision')
    axes[1, 0].plot(epochs_range, history['vol_precision'], label='Vol Precision')
    axes[1, 0].set_title('Learned Task Precisions')
    axes[1, 0].set_yscale('log')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].plot(epochs_range, history['beta_values'], label='Beta Value')
    axes[1, 1].set_title('Beta Annealing Schedule')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    if mode == 'grokking':
        axes[2, 0].semilogy(epochs_range, history['learning_rates'], label='Learning Rate')
        axes[2, 0].set_title('Learning Rate Schedule')
        axes[2, 0].legend()
        axes[2, 0].grid(True)
        axes[2, 1].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'results/{mode}_training_summary.png', dpi=150)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified BNN Training Script")
    parser.add_argument(
        '--mode', type=str, default='default',
        choices=['default', 'cma-es', 'grokking'],
        help='Select the training mode.'
    )
    parser.add_argument(
        '--assets', type=str, default='btc,eth,doge,bnb',
        help='Comma-separated list of assets to train on.'
    )
    args = parser.parse_args()

    os.makedirs('results', exist_ok=True)
    
    config = get_config(args.mode)
    asset_list = args.assets.split(',')
    
    run_training_session(config, args.mode, asset_list)