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
from src.utils import beta_schedule
import matplotlib.pyplot as plt
def train_cma_optimized_multitask():
    print("🚀 Training CMA-ES Optimized Multi-Task BNN")
    print("=" * 50)
    
    config = {
        'window_size': 256,
        'batch_size': 152,
        'learning_rate': 0.0008654675407006002,
        'epochs': 35,
        'gamma': 0.9982562772725936,
        'horizon': 1952,
        'hidden_size': 344,
        'device': 'mps' if torch.backends.mps.is_available() else 'cpu'
    }
    
    print(f"CMA-ES Optimized Configuration:")
    print(f"  Gamma: {config['gamma']:.6f}")
    print(f"  Horizon: {config['horizon']}")
    print(f"  Learning Rate: {config['learning_rate']:.6f}")
    print(f"  Hidden Size: {config['hidden_size']}")
    print(f"  Batch Size: {config['batch_size']}")
    print(f"  Expected fitness: 34.55% (18.8% main + 52.5% vol)")
    
    
    print("\n📊 Loading multi-asset data with per-asset normalization...")
    from src.preprocessing import BitcoinPreprocessor
    ASSETS = {'btc':"btc_training_fixed.csv",'eth':"ethusdt_training_data_full.csv",'doge':"doge_training_data.csv",'bnb':"bnb_training_data.csv"}
    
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
    
    print("\n🔧 Creating multi-asset datasets...")
    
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
    
    print("\n🧠 Creating optimized model...")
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
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.8, patience=8
    )
    
    history = {
        'train_loss': [],
        'train_vol_loss': [],
        'val_loss': [],
        'val_vol_loss': [],
        'main_correlation': [],
        'vol_correlation': [],
        'main_precision': [],
        'vol_precision': [],
        'combined_fitness': []
    }
    
    best_fitness = -float('inf')
    best_main_corr = -float('inf')
    patience_counter = 0
    patience_limit = config.get('patience_limit', 12)
    
    print("\n🎯 Starting optimized training...")
    for epoch in range(config['epochs']):
        start_time = time.time()
        
        model.train()
        multitask_wrapper.train()
        train_losses = []
        train_vol_losses = []
        main_precisions = []
        vol_precisions = []
        beta = beta_schedule(epoch, config['epochs'], len(train_dataset), "epoch", "sigmoid", max_beta=0.1)
        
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
            
            if batch_idx % 40 == 0:
                print(f"  Batch {batch_idx}: Loss={loss:.4f}, Vol={vol_loss:.4f}, MainPrec={main_prec:.3f}, VolPrec={vol_prec:.3f}")
        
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
        
        if len(main_predictions) > 10:
            main_corr = np.corrcoef(main_predictions, main_actuals)[0, 1]
            vol_corr = np.corrcoef(vol_predictions, vol_actuals)[0, 1]
            if np.isnan(main_corr): main_corr = 0.0
            if np.isnan(vol_corr): vol_corr = 0.0
        else:
            main_corr = 0.0
            vol_corr = 0.0
        
        vol_weight = 0.3
        combined_fitness = main_corr + vol_weight * vol_corr
        
        avg_train_loss = np.mean(train_losses)
        avg_train_vol_loss = np.mean(train_vol_losses)
        avg_val_loss = np.mean(val_losses)
        avg_val_vol_loss = np.mean(val_vol_losses)
        avg_main_prec = np.mean(main_precisions)
        avg_vol_prec = np.mean(vol_precisions)
        
        history['train_loss'].append(avg_train_loss)
        history['train_vol_loss'].append(avg_train_vol_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_vol_loss'].append(avg_val_vol_loss)
        history['main_correlation'].append(main_corr)
        history['vol_correlation'].append(vol_corr)
        history['main_precision'].append(avg_main_prec)
        history['vol_precision'].append(avg_vol_prec)
        history['combined_fitness'].append(combined_fitness)
        
        epoch_time = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{config['epochs']} ({epoch_time:.1f}s)")
        print(f"  Train: Loss={avg_train_loss:.4f}, Vol={avg_train_vol_loss:.4f}")
        print(f"  Val:   Loss={avg_val_loss:.4f}, Vol={avg_val_vol_loss:.4f}")
        print(f"  Corr:  Main={main_corr:.4f}, Vol={vol_corr:.4f}")
        print(f"  Fitness: {combined_fitness:.4f} (target: 0.3455)")
        print(f"  Prec:  Main={avg_main_prec:.3f}, Vol={avg_vol_prec:.3f}, Beta={beta:.4f}")
        
        scheduler.step(combined_fitness)
        
        if combined_fitness > best_fitness:
            best_fitness = combined_fitness
            best_main_corr = main_corr
            patience_counter = 0
            print(f"  💾 New best fitness! Saving...")
            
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
        'cma_optimized': True
            }, 'results/checkpoints/cma_optimized_multitask_bnn_model.pth')
        else:
            patience_counter += 1
            
        if patience_counter >= patience_limit:
            print(f"  Early stopping: no improvement for {patience_limit} epochs")
            break
        
        print()
    
    print("🎉 CMA-ES optimized training completed!")
    
    print("\n📈 Plotting training history...")
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs_range, history['train_loss'], 'b-', label='Train Total')
    ax1.plot(epochs_range, history['val_loss'], 'r-', label='Val Total')
    ax1.set_title('Total Loss (CMA-ES Optimized)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(epochs_range, history['main_correlation'], 'g-', label='Main Task')
    ax2.plot(epochs_range, history['vol_correlation'], 'orange', label='Vol Task')
    ax2.plot(epochs_range, history['combined_fitness'], 'purple', label='Combined Fitness')
    ax2.axhline(y=0.3455, color='red', linestyle='--', alpha=0.7, label='CMA Target (34.55%)')
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax2.set_title('Validation Correlations vs CMA Target')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Correlation')
    ax2.legend()
    ax2.grid(True)
    
    ax3.plot(epochs_range, history['main_precision'], 'b-', label='Main Precision')
    ax3.plot(epochs_range, history['vol_precision'], 'r-', label='Vol Precision')
    ax3.set_title('Learned Task Precisions (CMA Optimized)')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Precision')
    ax3.legend()
    ax3.grid(True)
    ax3.set_yscale('log')
    
    ax4.plot(epochs_range, history['train_vol_loss'], 'b-', label='Train Vol')
    ax4.plot(epochs_range, history['val_vol_loss'], 'r-', label='Val Vol')
    ax4.set_title('Volatility Task Loss')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Vol Loss')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('cma_optimized_multitask_training.png', dpi=150, bbox_inches='tight')
    print("Saved training plots to 'cma_optimized_multitask_training.png'")
    
    print(f"\n📊 CMA-ES Optimization Results:")
    print(f"Target fitness: 34.55%")
    print(f"Achieved fitness: {best_fitness:.4f} ({best_fitness*100:.2f}%)")
    print(f"Best main correlation: {best_main_corr:.4f}")
    print(f"Final vol correlation: {history['vol_correlation'][-1]:.4f}")
    print(f"Final main precision: {history['main_precision'][-1]:.3f}")
    print(f"Final vol precision: {history['vol_precision'][-1]:.3f}")
    
    baseline_fitness = 0.3026
    improvement = (best_fitness - baseline_fitness) / baseline_fitness * 100
    print(f"\nImprovement vs baseline: {improvement:+.1f}%")
    
    print(f"\n🔧 CMA-ES Optimized Parameters Applied:")
    print(f"1. Gamma: 0.997 → {config['gamma']:.6f}")
    print(f"2. Horizon: 1710 → {config['horizon']}")
    print(f"3. Learning rate: 0.001 → {config['learning_rate']:.6f}")
    print(f"4. Hidden size: 256 → {config['hidden_size']}")
    print(f"5. Batch size: 128 → {config['batch_size']}")
    
    return model, multitask_wrapper, history, config
if __name__ == "__main__":
    train_cma_optimized_multitask()