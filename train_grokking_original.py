import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
import time
import os
from src.models import BNN
from src.datasets import SinglePassDataset
from src.trainer import batch_train_step
from src.multitask_loss import MultiTaskLossWrapper
from src.utils import (beta_schedule, GrokkingTracker, MultiTaskGrokkingCoordinator, 
                       GrokkingMetricsLogger)
import matplotlib.pyplot as plt

def train_grokking_enabled_multitask():
    """Enhanced BNN training with grokking mechanisms for extended epochs"""
    print(" Training Grokking-Enabled Multi-Task BNN")
    print("=" * 60)
    
    # Extended configuration for grokking
    config = {
        'window_size': 256,
        'batch_size': 152,
        'learning_rate': 0.0008654675407006002,
        'epochs': 250,  # Extended for grokking
        'gamma': 0.9982562772725936,
        'horizon': 1952,
        'hidden_size': 344,
        'device': 'mps' if torch.backends.mps.is_available() else 'cpu',
        
        # Grokking-specific parameters
        'grokking_mode': True,
        'patience_limit': 35,  # Increased patience for grokking
        'min_epochs': 50,  # Minimum epochs before early stopping
        'plateau_patience': 25,  # Continue training through plateaus
    }
    
    print(f"Grokking Configuration:")
    print(f"  Extended epochs: {config['epochs']}")
    print(f"  Plateau patience: {config['plateau_patience']}")
    print(f"  Minimum epochs: {config['min_epochs']}")
    print(f"  Grokking beta schedule: enabled")
    print(f"  Multi-task coordination: enabled")
    
    # Load multi-asset data (same as before)
    print("\n Loading multi-asset data with per-asset normalization...")
    from src.preprocessing import BitcoinPreprocessor
    ASSETS = {
        'btc':"btc_training_fixed.csv",
        'eth':"ethusdt_training_data_full.csv",
        'doge':"doge_training_data.csv",
        'bnb':"bnb_training_data.csv"
    }
    
    asset_splits = {}
    total_samples = 0
    for asset in ['btc', 'eth', 'doge', 'bnb']:
        d = pd.read_csv(ASSETS[asset])
        d = d.iloc[-150000:] if asset=='btc' else d.iloc[-200000:]
        d = d.reset_index(drop=True)
        sp = int(len(d)*0.8)
        gap = config['horizon'] + config['window_size'] + 100
        tr, va = d.iloc[:sp-gap], d.iloc[sp:]
        pre = BitcoinPreprocessor(gamma=config['gamma'], horizon=config['horizon'])
        _ = pre.preprocess_for_training(tr, config['window_size'], fit_stats=True)
        asset_splits[asset] = (tr, va, pre)
        total_samples += len(d)
    
    print(f"Using {total_samples} samples from 4 assets (per-asset normalization)")
    
    # Create datasets (same MultiAssetDataset class)
    print("\n Creating multi-asset datasets...")
    
    class MultiAssetDataset(torch.utils.data.Dataset):
        def __init__(self, asset_data, window, stride=1):
            self.samples = []
            self.asset_stats = {}
            for a,(tr,va,pre) in asset_data.items():
                if tr is None or len(tr) < window + pre.horizon + 100:
                    continue
                ds = SinglePassDataset(tr, window, stride=stride, gamma=pre.gamma, horizon=pre.horizon,
                                       preprocessor=pre, input_stats=pre.input_stats, 
                                       target_stats=pre.target_stats)
                self.asset_stats[a] = {'input_stats': pre.input_stats, 'target_stats': pre.target_stats, 'vol_stats': getattr(pre, 'volatility_stats', None)}
                for i in range(len(ds)):
                    self.samples.append((a, ds, i))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            asset, ds, i = self.samples[idx]
            return ds[i]
    
    train_dataset = MultiAssetDataset({a:(tr,None,pre) for a,(tr,va,pre) in asset_splits.items()}, 
                                    config['window_size'], stride=8)
    val_dataset = MultiAssetDataset({a:(va,None,pre) for a,(tr,va,pre) in asset_splits.items()}, 
                                   config['window_size'], stride=25)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model
    print("\n Creating optimized model...")
    model = BNN(
        window_size=config['window_size'],
        feature_sizes=[config['hidden_size'] * 2, config['hidden_size']],
        bnn_sizes=[config['hidden_size'], 3],
        likelihood="student-t",
        predict_volatility=True,
        prior_std=0.5
    )
    
    model = model.to(config['device'])
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    multitask_wrapper = MultiTaskLossWrapper().to(config['device'])
    
    all_params = list(model.parameters()) + list(multitask_wrapper.parameters())
    optimizer = torch.optim.Adam(all_params, lr=config['learning_rate'], weight_decay=1e-5)
    
    # Grokking-friendly scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.85, patience=15, min_lr=1e-6
    )
    
    # Initialize grokking systems
    print("\n Initializing grokking detection systems...")
    grok_tracker = GrokkingTracker(main_task_weight=0.7, vol_task_weight=0.3)
    multitask_coordinator = MultiTaskGrokkingCoordinator(main_priority=True, switch_delay=12)
    metrics_logger = GrokkingMetricsLogger('results/grokking_metrics.json')
    
    # Training history
    history = {
        'train_loss': [], 'train_vol_loss': [], 'val_loss': [], 'val_vol_loss': [],
        'main_correlation': [], 'vol_correlation': [], 'main_precision': [], 'vol_precision': [],
        'combined_fitness': [], 'beta_values': [], 'learning_rates': [],
        'grok_events': [], 'plateau_status': [], 'training_phases': []
    }
    
    best_fitness = -float('inf')
    best_main_corr = -float('inf')
    patience_counter = 0
    epochs_since_grok = 0
    
    print("\n Starting grokking-enabled training...")
    for epoch in range(config['epochs']):
        start_time = time.time()
        
        model.train()
        multitask_wrapper.train()
        train_losses = []
        train_vol_losses = []
        main_precisions = []
        vol_precisions = []
        
        # Grokking-enabled beta schedule
        beta = beta_schedule(
            epoch, config['epochs'], len(train_dataset), 
            by="epoch", schedule_type="sigmoid", 
            max_beta=0.08, grokking_mode=config['grokking_mode']
        )
        
        # Get dynamic task weights from coordinator
        main_weight, vol_weight = multitask_coordinator.get_task_weights()
        
        for batch_idx, (x_price, x_volume, target, vol_target) in enumerate(train_loader):
            loss, vol_loss, main_prec, vol_prec = batch_train_step(
                model, optimizer, x_price, x_volume, target, vol_target,
                dataset_size=len(train_dataset), beta=beta,
                multitask_wrapper=multitask_wrapper
            )
            train_losses.append(loss)
            train_vol_losses.append(vol_loss)
            main_precisions.append(main_prec)
            vol_precisions.append(vol_prec)
            
            if batch_idx % 50 == 0:
                print(f"  Batch {batch_idx}: Loss={loss:.4f}, Vol={vol_loss:.4f}, MainPrec={main_prec:.3f}, VolPrec={vol_prec:.3f}, Beta={beta:.4f}")
        
        # Validation
        model.eval()
        multitask_wrapper.eval()
        val_losses = []
        val_vol_losses = []
        main_predictions = []
        main_actuals = []
        vol_predictions = []
        vol_actuals = []
        
        with torch.no_grad():
            for x_price, x_volume, target, vol_target in val_loader:
                x_price = x_price.to(config['device'])
                x_volume = x_volume.to(config['device'])
                target = target.to(config['device'])
                vol_target = vol_target.to(config['device'])
                
                outputs = model(x_price, x_volume)
                from src.utils import compute_loss
                main_loss, vol_loss = compute_loss(outputs, target, vol_target, model.likelihood, len(val_dataset), beta, vol_weight=0.0)
                total_loss, _, _ = multitask_wrapper(main_loss, vol_loss)
                
                val_losses.append(total_loss.item())
                pred_mean = outputs["mean"]
                vol_pred = outputs["volatility"]
                val_vol_losses.append(vol_loss.item())
                
                main_predictions.extend(pred_mean.cpu().numpy())
                main_actuals.extend(target.cpu().numpy())
                vol_predictions.extend(vol_pred.cpu().numpy())
                vol_actuals.extend(vol_target.cpu().numpy())
        
        # Compute correlations
        if len(main_predictions) > 10:
            main_corr = np.corrcoef(main_predictions, main_actuals)[0, 1]
            vol_corr = np.corrcoef(vol_predictions, vol_actuals)[0, 1]
            if np.isnan(main_corr): main_corr = 0.0
            if np.isnan(vol_corr): vol_corr = 0.0
        else:
            main_corr = 0.0
            vol_corr = 0.0
        
        combined_fitness = main_corr * main_weight + vol_corr * vol_weight
        
        # Update grokking systems
        grok_event = grok_tracker.update(epoch, main_corr, vol_corr)
        task_weights = multitask_coordinator.update(epoch, main_corr, vol_corr, grok_event)
        
        # Log comprehensive metrics
        epoch_metrics = {
            'train_loss': np.mean(train_losses),
            'train_vol_loss': np.mean(train_vol_losses),
            'val_loss': np.mean(val_losses),
            'val_vol_loss': np.mean(val_vol_losses),
            'main_correlation': main_corr,
            'vol_correlation': vol_corr,
            'combined_fitness': combined_fitness,
            'main_precision': np.mean(main_precisions),
            'vol_precision': np.mean(vol_precisions),
            'beta': beta,
            'learning_rate': optimizer.param_groups[0]['lr'],
            'plateau_status': grok_tracker.get_status(),
            'grok_status': multitask_coordinator.get_status(),
            'task_weights': task_weights,
            'training_phase': multitask_coordinator.current_phase
        }
        
        metrics_logger.log_epoch(epoch, epoch_metrics)
        
        if grok_event:
            metrics_logger.log_grok_event(grok_event)
            epochs_since_grok = 0
            history['grok_events'].append(grok_event)
        else:
            epochs_since_grok += 1
        
        # Update history
        for key in ['train_loss', 'train_vol_loss', 'val_loss', 'val_vol_loss', 
                   'main_correlation', 'vol_correlation', 'main_precision', 'vol_precision',
                   'combined_fitness']:
            history[key].append(epoch_metrics[key])
        
        history['beta_values'].append(beta)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        history['plateau_status'].append(grok_tracker.get_status())
        history['training_phases'].append(multitask_coordinator.current_phase)
        
        epoch_time = time.time() - start_time
        
        # Enhanced logging with grokking info
        grok_status = grok_tracker.get_status()
        coord_status = multitask_coordinator.get_status()
        
        plateau_info = "🏔️" if grok_status['combined_plateau'] else ""
        grok_info = f" | Groks: M:{coord_status['main_grokked']}, V:{coord_status['vol_grokked']}"
        phase_info = f" | Phase: {coord_status['current_phase']}"
        
        print(f"Epoch {epoch+1}/{config['epochs']} ({epoch_time:.1f}s) {plateau_info}")
        print(f"  Train: Loss={epoch_metrics['train_loss']:.4f}, Vol={epoch_metrics['train_vol_loss']:.4f}")
        print(f"  Val:   Loss={epoch_metrics['val_loss']:.4f}, Vol={epoch_metrics['val_vol_loss']:.4f}")
        print(f"  Corr:  Main={main_corr:.4f}, Vol={vol_corr:.4f}, Combined={combined_fitness:.4f}")
        print(f"  Weights: Main={main_weight:.1f}, Vol={vol_weight:.1f}, Beta={beta:.4f}, LR={optimizer.param_groups[0]['lr']:.2e}")
        print(f"  Status: {grok_info}{phase_info}")
        
        scheduler.step(combined_fitness)
        
        # Enhanced early stopping with grokking considerations
        if combined_fitness > best_fitness:
            best_fitness = combined_fitness
            best_main_corr = main_corr
            patience_counter = 0
            print(f"   New best fitness! Saving...")
            
            os.makedirs('results/checkpoints', exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'multitask_wrapper_state_dict': multitask_wrapper.state_dict(),
                'window_size': config['window_size'],
                'feature_sizes': [config['hidden_size'] * 2, config['hidden_size']],
                'bnn_sizes': [config['hidden_size'], 3],
                'use_student_t': True,
                'predict_volatility': True,
                'gamma': config['gamma'],
                'horizon': config['horizon'],
                'asset_stats': train_dataset.asset_stats,
                'best_main_correlation': main_corr,
                'best_vol_correlation': vol_corr,
                'best_fitness': combined_fitness,
                'epoch': epoch,
                'config': config,
                'grokking_enabled': True,
                'grok_tracker_state': grok_tracker.get_status(),
                'coordinator_state': multitask_coordinator.get_status()
            }, 'results/checkpoints/grokking_multitask_bnn_model.pth')
        else:
            patience_counter += 1
        
        # Grokking-aware early stopping
        should_continue = grok_tracker.should_continue_training(epoch, patience_counter >= config['patience_limit'])
        
        if patience_counter >= config['patience_limit'] and epoch >= config['min_epochs']:
            if should_continue:
                print(f"   Continuing through plateau for potential grokking (patience: {patience_counter})")
                patience_counter = max(0, patience_counter - 5)  # Reset patience partially
            else:
                print(f"  🛑 Early stopping: no improvement for {patience_counter} epochs (grokking analysis complete)")
                break
        
        print()
    
    print(" Grokking-enabled training completed!")
    
    # Save comprehensive logs and analysis
    metrics_logger.save_logs()
    metrics_logger.print_summary()
    
    # Enhanced plotting with grokking visualization
    print("\n Plotting training history with grokking analysis...")
    fig, axes = plt.subplots(3, 2, figsize=(18, 15))
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    # Loss plots
    axes[0,0].plot(epochs_range, history['train_loss'], 'b-', label='Train Total', alpha=0.7)
    axes[0,0].plot(epochs_range, history['val_loss'], 'r-', label='Val Total', alpha=0.7)
    axes[0,0].set_title('Total Loss (Grokking-Enabled)')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Loss')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Correlation plots with grokking events
    axes[0,1].plot(epochs_range, history['main_correlation'], 'g-', label='Main Task', linewidth=2)
    axes[0,1].plot(epochs_range, history['vol_correlation'], 'orange', label='Vol Task', linewidth=2)
    axes[0,1].plot(epochs_range, history['combined_fitness'], 'purple', label='Combined Fitness', linewidth=2)
    
    # Mark grokking events
    for grok_event in history['grok_events']:
        grok_epoch = grok_event['epoch']
        if grok_event.get('main_grok', False):
            axes[0,1].axvline(x=grok_epoch, color='green', linestyle='--', alpha=0.7, label='Main Grok' if grok_epoch == history['grok_events'][0]['epoch'] else "")
        if grok_event.get('vol_grok', False):
            axes[0,1].axvline(x=grok_epoch, color='orange', linestyle='--', alpha=0.7, label='Vol Grok' if grok_epoch == history['grok_events'][0]['epoch'] else "")
    
    axes[0,1].set_title('Correlations with Grokking Events')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('Correlation')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Beta schedule
    axes[1,0].plot(epochs_range, history['beta_values'], 'purple', label='Beta Schedule', linewidth=2)
    axes[1,0].set_title('Grokking-Enabled Beta Schedule')
    axes[1,0].set_xlabel('Epoch')
    axes[1,0].set_ylabel('Beta')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # Learning rate
    axes[1,1].semilogy(epochs_range, history['learning_rates'], 'red', label='Learning Rate')
    axes[1,1].set_title('Learning Rate Schedule')
    axes[1,1].set_xlabel('Epoch')
    axes[1,1].set_ylabel('Learning Rate (log)')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    # Precision evolution
    axes[2,0].semilogy(epochs_range, history['main_precision'], 'b-', label='Main Precision')
    axes[2,0].semilogy(epochs_range, history['vol_precision'], 'r-', label='Vol Precision')
    axes[2,0].set_title('Learned Task Precisions (Grokking)')
    axes[2,0].set_xlabel('Epoch')
    axes[2,0].set_ylabel('Precision (log)')
    axes[2,0].legend()
    axes[2,0].grid(True, alpha=0.3)
    
    # Training phases
    phase_colors = {'main_focus': 'blue', 'vol_focus': 'orange', 'balanced': 'green'}
    phase_nums = [{'main_focus': 0, 'vol_focus': 1, 'balanced': 2}[phase] for phase in history['training_phases']]
    axes[2,1].plot(epochs_range, phase_nums, 'k-', linewidth=2)
    axes[2,1].set_title('Training Phase Evolution')
    axes[2,1].set_xlabel('Epoch')
    axes[2,1].set_ylabel('Phase')
    axes[2,1].set_yticks([0, 1, 2])
    axes[2,1].set_yticklabels(['Main Focus', 'Vol Focus', 'Balanced'])
    axes[2,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('grokking_multitask_training_analysis.png', dpi=150, bbox_inches='tight')
    print("Saved enhanced training plots to 'grokking_multitask_training_analysis.png'")
    
    # Print comprehensive results
    print(f"\n Grokking Training Results:")
    print(f"Best combined fitness: {best_fitness:.4f}")
    print(f"Best main correlation: {best_main_corr:.4f}")
    print(f"Final vol correlation: {history['vol_correlation'][-1]:.4f}")
    print(f"Grokking events detected: {len(history['grok_events'])}")
    print(f"Training phases used: {len(set(history['training_phases']))}")
    
    return model, multitask_wrapper, history, config

if __name__ == "__main__":
    train_grokking_enabled_multitask()