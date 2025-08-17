import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
import time
import os
from src.models import BNN
from src.datasets import SinglePassDataset
from src.trainer import batch_train_step
from src.utils import smooth_kl_annealing
import matplotlib.pyplot as plt
def train_multitask_bnn():
    """Train the improved multi-task BNN with volatility prediction"""
    print("🚀 Training Multi-Task BNN with Volatility Prediction")
    print("=" * 60)
    
    
    config = {
        'window_size': 256,
        'batch_size': 128,
        'learning_rate': 0.001,
        'epochs': 20,
        'gamma': 0.9983,
        'horizon': 1710,
        'vol_weight': 0.2,
        'device': 'mps' if torch.backends.mps.is_available() else 'cpu'
    }
    
    print(f"Configuration: {config}")
    
    
    print("\n📊 Loading and preparing data...")
    data = pd.read_csv('btc_training_fixed.csv')
    
    
    if len(data) > 100000:
        data = data.iloc[-100000:].reset_index(drop=True)
    
    print(f"Using {len(data)} samples")
    
    
    train_size = int(0.8 * len(data))
    train_data = data.iloc[:train_size]
    val_data = data.iloc[train_size:]
    
    print(f"Train: {len(train_data)} samples, Val: {len(val_data)} samples")
    
    
    print("\n🔧 Creating datasets...")
    train_dataset = SinglePassDataset(
        train_data, config['window_size'], stride=10,
        gamma=config['gamma'], horizon=config['horizon']
    )
    
    
    val_preprocessor = train_dataset.preprocessor  
    val_dataset = SinglePassDataset(
        val_data, config['window_size'], stride=50,
        gamma=config['gamma'], horizon=config['horizon'],
        input_stats=train_dataset.input_stats,
        target_stats=(train_dataset.target_mean, train_dataset.target_std),
        preprocessor=val_preprocessor
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    
    print("\n🧠 Creating multi-task BNN model...")
    model = BNN(
        window_size=config['window_size'],
        feature_sizes=[512, 256],
        bnn_sizes=[256, 3],  
        use_student_t=True,
        predict_volatility=True,
        prior_std=0.5
    )
    
    model = model.to(config['device'])
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    
    history = {
        'train_loss': [],
        'train_vol_loss': [],
        'val_loss': [],
        'val_vol_loss': [],
        'correlation': []
    }
    
    best_val_loss = float('inf')
    
    
    print("\n🎯 Starting training...")
    for epoch in range(config['epochs']):
        start_time = time.time()
        
        
        model.train()
        train_losses = []
        train_vol_losses = []
        beta = smooth_kl_annealing(epoch, config['epochs'], max_beta=0.1)
        
        for batch_idx, (x_price, x_volume, target, vol_target) in enumerate(train_loader):
            loss, vol_loss = batch_train_step(
                model, optimizer, x_price, x_volume, target, vol_target,
                dataset_size=len(train_dataset), beta=beta,
                use_student_t=True, vol_weight=config['vol_weight']
            )
            train_losses.append(loss)
            train_vol_losses.append(vol_loss)
            
            if batch_idx % 50 == 0:
                print(f"  Batch {batch_idx}/{len(train_loader)}: Loss={loss:.4f}, Vol={vol_loss:.4f}")
        
        
        model.eval()
        val_losses = []
        val_vol_losses = []
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for x_price, x_volume, target, vol_target in val_loader:
                x_price = x_price.to(config['device'])
                x_volume = x_volume.to(config['device'])
                target = target.to(config['device'])
                vol_target = vol_target.to(config['device'])
                
                outputs = model(x_price, x_volume)
                pred_mean, pred_log_scale, pred_log_df, vol_pred, kl_div = outputs
                
                
                from src.utils import student_t_nll_loss
                main_loss = student_t_nll_loss(pred_mean, pred_log_scale, pred_log_df, target, kl_div, len(val_dataset), beta)
                vol_loss = torch.nn.functional.mse_loss(vol_pred, vol_target)
                total_loss = main_loss + config['vol_weight'] * vol_loss
                
                val_losses.append(total_loss.item())
                val_vol_losses.append(vol_loss.item())
                
                predictions.extend(pred_mean.cpu().numpy())
                actuals.extend(target.cpu().numpy())
        
        
        if len(predictions) > 10:
            correlation = np.corrcoef(predictions, actuals)[0, 1]
        else:
            correlation = 0.0
        
        
        avg_train_loss = np.mean(train_losses)
        avg_train_vol_loss = np.mean(train_vol_losses)
        avg_val_loss = np.mean(val_losses)
        avg_val_vol_loss = np.mean(val_vol_losses)
        
        history['train_loss'].append(avg_train_loss)
        history['train_vol_loss'].append(avg_train_vol_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_vol_loss'].append(avg_val_vol_loss)
        history['correlation'].append(correlation)
        
        epoch_time = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{config['epochs']} ({epoch_time:.1f}s)")
        print(f"  Train: Loss={avg_train_loss:.4f}, Vol={avg_train_vol_loss:.4f}")
        print(f"  Val:   Loss={avg_val_loss:.4f}, Vol={avg_val_vol_loss:.4f}")
        print(f"  Correlation: {correlation:.4f}, Beta: {beta:.4f}")
        
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(f"  💾 New best model! Saving...")
            
            
            os.makedirs('results/checkpoints', exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'window_size': config['window_size'],
                'feature_sizes': [512, 256],
                'bnn_sizes': [256, 3],
                'use_student_t': True,
                'predict_volatility': True,
                'gamma': config['gamma'],
                'horizon': config['horizon'],
                'input_stats': train_dataset.input_stats,
                'target_stats': (train_dataset.target_mean, train_dataset.target_std),
                'volatility_stats': train_dataset.vol_stats,
                'best_correlation': correlation,
                'epoch': epoch,
                'config': config
            }, 'results/checkpoints/multitask_bnn_model.pth')
        
        print()
    
    print("🎉 Training completed!")
    
    
    print("\n📈 Plotting training history...")
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    
    ax1.plot(epochs_range, history['train_loss'], 'b-', label='Train')
    ax1.plot(epochs_range, history['val_loss'], 'r-', label='Val')
    ax1.set_title('Total Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    
    ax2.plot(epochs_range, history['train_vol_loss'], 'b-', label='Train Vol')
    ax2.plot(epochs_range, history['val_vol_loss'], 'r-', label='Val Vol')
    ax2.set_title('Volatility Loss (Auxiliary Task)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Vol Loss')
    ax2.legend()
    ax2.grid(True)
    
    
    ax3.plot(epochs_range, history['correlation'], 'g-')
    ax3.set_title('Validation Correlation')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Correlation')
    ax3.grid(True)
    
    
    ax4.semilogy(epochs_range, history['train_loss'], 'b-', label='Train Total')
    ax4.semilogy(epochs_range, history['val_loss'], 'r-', label='Val Total')
    ax4.set_title('Loss (Log Scale)')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Log Loss')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('multitask_training_history.png', dpi=150, bbox_inches='tight')
    print("Saved training history plot to 'multitask_training_history.png'")
    
    
    print(f"\n📊 Final Results:")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Final correlation: {history['correlation'][-1]:.4f}")
    print(f"Final vol loss: {history['val_vol_loss'][-1]:.4f}")
    
    return model, history
if __name__ == "__main__":
    train_multitask_bnn()