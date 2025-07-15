"""Scalable training for full datasets using on-the-fly data generation"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import pyro
from pyro.nn import PyroModule, PyroSample
from pyro.distributions import Normal, StudentT
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.optim import PyroOptim
from muon_optimizer import MuonWithAuxAdam
from torch.utils.data import Dataset, DataLoader, random_split
import logging
import argparse
import time
import os
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
logger = logging.getLogger(__name__)

class TemporalSequenceDataset(Dataset):
    """On-the-fly temporal sequence generation for massive datasets"""
    def __init__(self, prices, rewards, window_size, stride=1, normalize=True):
        self.window_size = window_size
        self.stride = stride
        
        # Pre-calculate smoothed log returns once
        log_returns = torch.log(prices[1:] / prices[:-1])
        log_returns = torch.cat([torch.tensor([0.0]), log_returns])
        
        if len(log_returns) > 3:
            self.source_data = F.conv1d(
                log_returns.unsqueeze(0).unsqueeze(0), 
                torch.tensor([[[0.25, 0.5, 0.25]]]), 
                padding=1
            ).squeeze()
        else:
            self.source_data = log_returns
        
        # Normalize rewards
        if normalize:
            median_reward = torch.median(rewards)
            mad = torch.median(torch.abs(rewards - median_reward))
            self.rewards = (rewards - median_reward) / (mad + 1e-7)
        else:
            self.rewards = rewards
        
        # Calculate valid samples
        self.num_samples = (len(self.source_data) - self.window_size) // self.stride
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        start_idx = idx * self.stride
        end_idx = start_idx + self.window_size
        
        sequence = self.source_data[start_idx:end_idx]
        target_idx = end_idx
        target = self.rewards[target_idx]
        
        return sequence, target

class ScalableTemporalBNN(PyroModule):
    """Scalable BNN with adaptive pooling - window size independent"""
    def __init__(self, hidden_size=128, dropout_rate=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.dropout_rate = dropout_rate
        
        # Multi-scale temporal convolutions
        self.conv_short = PyroModule[nn.Conv1d](1, 16, kernel_size=3, padding=1)
        self.conv_medium = PyroModule[nn.Conv1d](1, 16, kernel_size=7, padding=3)
        self.conv_long = PyroModule[nn.Conv1d](1, 16, kernel_size=15, padding=7)
        
        # Adaptive pooling: window size independent
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        # Compact predictor: fixed 48 input size
        self.predictor = PyroModule[nn.Sequential](
            PyroModule[nn.Linear](48, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            PyroModule[nn.Linear](hidden_size, hidden_size // 2),
            nn.ReLU(),
            PyroModule[nn.Linear](hidden_size // 2, 2)
        )
        
        self._register_priors()
    
    def _register_priors(self):
        """Hierarchical Student-t priors for different temporal scales"""
        short_prior = StudentT(df=7.0, loc=0., scale=0.02)
        medium_prior = StudentT(df=8.0, loc=0., scale=0.015)
        long_prior = StudentT(df=9.0, loc=0., scale=0.01)
        main_prior = StudentT(df=6.0, loc=0., scale=0.02)
        
        self._register_layer_priors(self.conv_short, short_prior)
        self._register_layer_priors(self.conv_medium, medium_prior)
        self._register_layer_priors(self.conv_long, long_prior)
        self._register_layer_priors(self.predictor, main_prior)
    
    def _register_layer_priors(self, module, prior):
        """Register priors for PyroModule layers"""
        if hasattr(module, '__iter__') and not hasattr(module, 'weight'):
            for layer in module:
                if hasattr(layer, 'weight'):
                    layer.weight = PyroSample(
                        prior.expand(layer.weight.shape).to_event(len(layer.weight.shape))
                    )
                if hasattr(layer, 'bias'):
                    layer.bias = PyroSample(
                        prior.expand(layer.bias.shape).to_event(len(layer.bias.shape))
                    )
        else:
            if hasattr(module, 'weight'):
                module.weight = PyroSample(
                    prior.expand(module.weight.shape).to_event(len(module.weight.shape))
                )
            if hasattr(module, 'bias'):
                module.bias = PyroSample(
                    prior.expand(module.bias.shape).to_event(len(module.bias.shape))
                )
    
    def forward(self, x, y=None):
        batch_size = x.shape[0]
        x_conv = x.unsqueeze(1)
        
        # Multi-scale feature extraction
        f_short = F.relu(self.conv_short(x_conv))
        f_medium = F.relu(self.conv_medium(x_conv))
        f_long = F.relu(self.conv_long(x_conv))
        
        features = torch.cat([f_short, f_medium, f_long], dim=1)
        
        # Adaptive pooling: window size independent
        pooled_features = self.pool(features).squeeze(-1)  # (batch_size, 48)
        
        prediction = self.predictor(pooled_features)
        loc, raw_scale = prediction.chunk(2, dim=-1)
        scale = F.softplus(raw_scale) + 1e-4
        
        with pyro.plate("data", batch_size):
            obs_dist = Normal(loc.squeeze(-1), scale.squeeze(-1))
            pyro.sample("obs", obs_dist, obs=y)
            
        return obs_dist

def load_full_dataset(path, max_samples=None):
    """Load raw data without pre-processing sequences"""
    logger.info(f"Loading full dataset from {path}")
    data = pd.read_csv(path)
    
    if max_samples and len(data) > max_samples:
        logger.info(f"Subsampling {len(data)} -> {max_samples} samples")
        step = len(data) // max_samples
        data = data.iloc[::step].reset_index(drop=True)
    
    prices = torch.tensor(data['midprice'].values, dtype=torch.float32)
    rewards = torch.tensor(data['reward'].values, dtype=torch.float32)
    
    logger.info(f"Loaded {len(prices)} price points")
    return prices, rewards

def fit_scalable_regressor(train_loader, val_loader, params, save_checkpoints=True):
    """Scalable training with on-the-fly data generation"""
    lr, hidden_size = params
    
    model = ScalableTemporalBNN(hidden_size=hidden_size, dropout_rate=0.1)
    pyro.clear_param_store()
    
    guide = AutoDiagonalNormal(model)
    
    optim = PyroOptim(MuonWithAuxAdam, {
        "lr": lr,
        "momentum": 0.95,
        "weight_decay": 1e-5,
    })
    
    loss_fn = Trace_ELBO(num_particles=1)  # Reduce particles for speed
    svi = SVI(model, guide, optim, loss=loss_fn)
    
    # Initialize guide to count parameters
    dummy_x, dummy_y = next(iter(train_loader))
    guide(dummy_x[:1], dummy_y[:1])  # Initialize guide with small batch
    
    total_params = sum(p.numel() for name, p in pyro.get_param_store().items() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,}")
    logger.info("Starting scalable training...")
    
    start_time = time.time()
    history = {'train': [], 'val': []}
    
    for epoch in range(10):  # Quick test
        epoch_start = time.time()
        
        # Training
        train_losses = []
        model.train()
        for batch_idx, (x, y) in enumerate(train_loader):
            loss = svi.step(x, y)
            train_losses.append(loss)
            
            if batch_idx == 0:  # Log first batch timing
                logger.info(f"First batch took {time.time() - epoch_start:.1f}s")
        
        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                val_loss = svi.evaluate_loss(x, y)
                val_losses.append(val_loss)
        
        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        
        history['train'].append(train_loss)
        history['val'].append(val_loss)
        
        epoch_time = time.time() - epoch_start
        
        if epoch % 1 == 0:  # Log every epoch for debugging
            elapsed = time.time() - start_time
            logger.info(f"Epoch {epoch:2d} | train: {train_loss:.2e} | val: {val_loss:.2e} | "
                       f"time: {epoch_time:.1f}s | total: {elapsed/60:.1f}m")
    
    total_time = time.time() - start_time
    logger.info(f"Scalable training completed in {total_time:.1f}s")
    
    # Save final checkpoint
    if save_checkpoints:
        from simple_checkpoint import save_simple_checkpoint
        save_simple_checkpoint(model, guide, history, "final")
    
    return model, guide, history

def save_model_checkpoint(model, guide, history, suffix="", total_params=0):
    """Save model checkpoint with metadata"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint_path = os.path.join(checkpoint_dir, f"temporal_bnn_{timestamp}_{suffix}.pt")
    
    # Extract Pyro parameters safely
    pyro_params = {}
    for name, param in pyro.get_param_store().items():
        if hasattr(param, 'data'):
            pyro_params[name] = param.data.clone()
        else:
            pyro_params[name] = param.clone() if torch.is_tensor(param) else param
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'guide_state_dict': guide.state_dict(),
        'pyro_params': pyro_params,
        'history': history,
        'model_config': {
            'hidden_size': model.hidden_size,
            'dropout_rate': model.dropout_rate,
            'total_params': total_params
        },
        'timestamp': timestamp,
        'architecture': 'ScalableTemporalBNN',
        'optimizer': 'MuonWithAuxAdam'
    }
    
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"✅ Model checkpoint saved: {checkpoint_path}")
    return checkpoint_path

def load_model_checkpoint(checkpoint_path, device='cpu'):
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Recreate model with saved config
    config = checkpoint['model_config']
    model = ScalableTemporalBNN(
        hidden_size=config['hidden_size'],
        dropout_rate=config['dropout_rate']
    )
    
    # Load states
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Recreate guide
    guide = AutoDiagonalNormal(model)
    guide.load_state_dict(checkpoint['guide_state_dict'])
    
    # Restore Pyro parameter store
    pyro.clear_param_store()
    for name, param in checkpoint['pyro_params'].items():
        if torch.is_tensor(param):
            pyro.param(name, param.clone())
        else:
            pyro.param(name, param)
    
    logger.info(f"✅ Model loaded from: {checkpoint_path}")
    logger.info(f"   Architecture: {checkpoint['architecture']}")
    logger.info(f"   Parameters: {config['total_params']:,}")
    logger.info(f"   Trained: {checkpoint['timestamp']}")
    
    return model, guide, checkpoint['history']

def scalable_train_pipeline():
    """Main scalable training pipeline"""
    parser = argparse.ArgumentParser(description='Scalable Temporal BNN Training')
    parser.add_argument('--csv', required=True, help='Path to CSV data file')
    parser.add_argument('--max_samples', type=int, help='Max samples to use (None for full dataset)')
    parser.add_argument('--window', type=int, default=128, help='Window size')
    parser.add_argument('--stride', type=int, default=2, help='Stride for sequence generation')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size')
    parser.add_argument('--hidden', type=int, default=128, help='Hidden size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--no_checkpoints', action='store_true', help='Disable checkpoint saving')
    
    args = parser.parse_args()
    
    # Load raw data
    prices, rewards = load_full_dataset(args.csv, args.max_samples)
    
    # Create scalable dataset
    full_dataset = TemporalSequenceDataset(prices, rewards, args.window, args.stride)
    logger.info(f"Generated dataset with {len(full_dataset)} sequences")
    
    # Split dataset
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Create data loaders with multiprocessing
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Disable multiprocessing for debugging
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Train model
    params = [args.lr, args.hidden]
    save_checkpoints = not args.no_checkpoints
    model, guide, history = fit_scalable_regressor(train_loader, val_loader, params, save_checkpoints)
    
    logger.info("Scalable training pipeline completed successfully")
    return model, guide, history

if __name__ == "__main__":
    scalable_train_pipeline()