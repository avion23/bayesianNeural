#!/usr/bin/env python3
"""Enhanced BNN training with volume integration - parallel paths architecture"""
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

class RobustVolumeNormalizer:
    """Robust volume normalization using median/IQR"""
    def __init__(self, window_size=2000):
        self.window_size = window_size
        self.volume_history = []
        self.median = 0
        self.iqr = 1
        
    def update(self, volume):
        log_volume = np.log1p(volume)  # log(1 + volume)
        self.volume_history.append(log_volume)
        
        if len(self.volume_history) > self.window_size:
            self.volume_history.pop(0)
        
        if len(self.volume_history) >= 10:
            q75, q25 = np.percentile(self.volume_history, [75, 25])
            self.median = np.median(self.volume_history)
            self.iqr = q75 - q25 if q75 > q25 else 1
    
    def normalize(self, volume):
        log_volume = np.log1p(volume)
        normalized = (log_volume - self.median) / self.iqr
        # Winsorize extreme values (keep but cap at 6 IQR)
        return np.clip(normalized, -6, 6)

class EnhancedTemporalDataset(Dataset):
    """Dataset with both price and volume sequences"""
    def __init__(self, data, window_size, stride=1, normalize=True):
        self.window_size = window_size
        self.stride = stride
        
        # Extract price and volume
        self.prices = torch.tensor(data['midprice'].values, dtype=torch.float32)
        self.volumes = data['volume'].values
        self.rewards = torch.tensor(data['reward'].values, dtype=torch.float32)
        
        # Normalize price (existing method)
        if normalize:
            log_returns = torch.log(self.prices[1:] / self.prices[:-1])
            log_returns = torch.cat([torch.tensor([0.0]), log_returns])
            
            if len(log_returns) > 3:
                self.price_data = F.conv1d(
                    log_returns.unsqueeze(0).unsqueeze(0), 
                    torch.tensor([[[0.25, 0.5, 0.25]]]), 
                    padding=1
                ).squeeze()
            else:
                self.price_data = log_returns
        else:
            self.price_data = self.prices
        
        # Initialize volume normalizer
        self.volume_normalizer = RobustVolumeNormalizer()
        
        # Pre-normalize all volumes to avoid doing it during training
        self.normalized_volumes = []
        for vol in self.volumes:
            self.volume_normalizer.update(vol)
            self.normalized_volumes.append(self.volume_normalizer.normalize(vol))
        
        self.normalized_volumes = torch.tensor(self.normalized_volumes, dtype=torch.float32)
        
        # Calculate valid samples
        self.num_samples = (len(self.price_data) - self.window_size) // self.stride
        
        logger.info(f"Dataset created: {self.num_samples} samples, price range: {self.price_data.min():.3f} to {self.price_data.max():.3f}")
        logger.info(f"Volume range: {self.normalized_volumes.min():.3f} to {self.normalized_volumes.max():.3f}")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        start_idx = idx * self.stride
        end_idx = start_idx + self.window_size
        
        price_sequence = self.price_data[start_idx:end_idx]
        volume_sequence = self.normalized_volumes[start_idx:end_idx]
        target_idx = end_idx
        target = self.rewards[target_idx]
        
        return price_sequence, volume_sequence, target

class EnhancedTemporalBNN(PyroModule):
    """Enhanced BNN with parallel price and volume processing"""
    def __init__(self, hidden_size=128, dropout_rate=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.dropout_rate = dropout_rate
        
        # Price path: Multi-scale temporal convolutions
        self.price_conv_short = PyroModule[nn.Conv1d](1, 16, kernel_size=3, padding=1)
        self.price_conv_medium = PyroModule[nn.Conv1d](1, 16, kernel_size=7, padding=3)
        self.price_conv_long = PyroModule[nn.Conv1d](1, 16, kernel_size=15, padding=7)
        
        # Volume path: Dilated convolutions for burst detection
        self.volume_conv = PyroModule[nn.Conv1d](1, 16, kernel_size=3, dilation=2, padding=2)
        
        # Adaptive pooling: window size independent
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        # Cross-attention for volume weighting
        self.cross_attention = PyroModule[nn.Linear](64, 1)  # 48 price + 16 volume -> 1 weight
        
        # Enhanced predictor: 64 input size (48 price + 16 volume)
        self.predictor = PyroModule[nn.Sequential](
            PyroModule[nn.Linear](64, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            PyroModule[nn.Linear](hidden_size, hidden_size // 2),
            nn.ReLU(),
            PyroModule[nn.Linear](hidden_size // 2, 2)
        )
        
        self._register_priors()
    
    def _register_priors(self):
        """Modal-specific priors for price and volume"""
        # Price priors (tighter, more stable)
        price_prior = StudentT(df=7.0, loc=0., scale=0.02)
        
        # Volume priors (more permissive for bursts)
        volume_prior = StudentT(df=5.0, loc=0., scale=0.03)
        
        # Main predictor prior
        main_prior = StudentT(df=6.0, loc=0., scale=0.02)
        
        # Register price path priors
        self._register_layer_priors(self.price_conv_short, price_prior)
        self._register_layer_priors(self.price_conv_medium, price_prior)
        self._register_layer_priors(self.price_conv_long, price_prior)
        
        # Register volume path priors
        self._register_layer_priors(self.volume_conv, volume_prior)
        
        # Register fusion priors
        self._register_layer_priors(self.cross_attention, main_prior)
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
    
    def forward(self, x_price, x_volume, y=None):
        batch_size = x_price.shape[0]
        
        # Price processing (multi-scale)
        x_price_conv = x_price.unsqueeze(1)
        f_short = F.relu(self.price_conv_short(x_price_conv))
        f_medium = F.relu(self.price_conv_medium(x_price_conv))
        f_long = F.relu(self.price_conv_long(x_price_conv))
        price_features = torch.cat([f_short, f_medium, f_long], dim=1)  # (B, 48, T)
        
        # Volume processing (dilated convolution)
        x_volume_conv = x_volume.unsqueeze(1)
        volume_features = F.relu(self.volume_conv(x_volume_conv))  # (B, 16, T)
        
        # Adaptive pooling
        price_pooled = self.pool(price_features).squeeze(-1)  # (B, 48)
        volume_pooled = self.pool(volume_features).squeeze(-1)  # (B, 16)
        
        # Cross-attention: learn volume importance
        combined_features = torch.cat([price_pooled, volume_pooled], dim=1)  # (B, 64)
        volume_weight = torch.sigmoid(self.cross_attention(combined_features))  # (B, 1)
        
        # Weighted combination
        weighted_volume = volume_weight * volume_pooled  # (B, 16)
        final_features = torch.cat([price_pooled, weighted_volume], dim=1)  # (B, 64)
        
        # Prediction
        prediction = self.predictor(final_features)
        loc, raw_scale = prediction.chunk(2, dim=-1)
        scale = F.softplus(raw_scale) + 1e-4
        
        with pyro.plate("data", batch_size):
            obs_dist = Normal(loc.squeeze(-1), scale.squeeze(-1))
            pyro.sample("obs", obs_dist, obs=y)
            
        return obs_dist

def load_enhanced_dataset(path, max_samples=None):
    """Load dataset with both price and volume"""
    logger.info(f"Loading enhanced dataset from {path}")
    data = pd.read_csv(path)
    
    if max_samples and len(data) > max_samples:
        logger.info(f"Subsampling {len(data)} -> {max_samples} samples")
        step = len(data) // max_samples
        data = data.iloc[::step].reset_index(drop=True)
    
    logger.info(f"Loaded {len(data)} records")
    return data

def train_enhanced_model(train_loader, val_loader, params, save_checkpoints=True):
    """Train enhanced BNN with volume"""
    lr, hidden_size = params
    
    model = EnhancedTemporalBNN(hidden_size=hidden_size, dropout_rate=0.1)
    pyro.clear_param_store()
    
    guide = AutoDiagonalNormal(model)
    
    optim = PyroOptim(MuonWithAuxAdam, {
        "lr": lr,
        "momentum": 0.95,
        "weight_decay": 1e-5,
    })
    
    loss_fn = Trace_ELBO(num_particles=1)
    svi = SVI(model, guide, optim, loss=loss_fn)
    
    # Initialize guide to count parameters
    dummy_price, dummy_volume, dummy_y = next(iter(train_loader))
    guide(dummy_price[:1], dummy_volume[:1], dummy_y[:1])
    
    total_params = sum(p.numel() for name, p in pyro.get_param_store().items() if p.requires_grad)
    logger.info(f"Enhanced model parameters: {total_params:,}")
    logger.info("Starting enhanced training with volume...")
    
    start_time = time.time()
    history = {'train': [], 'val': []}
    
    for epoch in range(10):
        epoch_start = time.time()
        
        # Training
        train_losses = []
        model.train()
        for batch_idx, (x_price, x_volume, y) in enumerate(train_loader):
            loss = svi.step(x_price, x_volume, y)
            train_losses.append(loss)
            
            if batch_idx == 0:
                logger.info(f"First batch took {time.time() - epoch_start:.1f}s")
        
        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_price, x_volume, y in val_loader:
                val_loss = svi.evaluate_loss(x_price, x_volume, y)
                val_losses.append(val_loss)
        
        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        
        history['train'].append(train_loss)
        history['val'].append(val_loss)
        
        epoch_time = time.time() - epoch_start
        elapsed = time.time() - start_time
        
        logger.info(f"Epoch {epoch:2d} | train: {train_loss:.2e} | val: {val_loss:.2e} | "
                   f"time: {epoch_time:.1f}s | total: {elapsed/60:.1f}m")
    
    total_time = time.time() - start_time
    logger.info(f"Enhanced training completed in {total_time:.1f}s")
    
    # Save checkpoint
    if save_checkpoints:
        from simple_checkpoint import save_simple_checkpoint
        save_simple_checkpoint(model, guide, history, "enhanced_final")
    
    return model, guide, history

def main():
    """Main enhanced training pipeline"""
    parser = argparse.ArgumentParser(description='Enhanced BNN Training with Volume')
    parser.add_argument('--csv', required=True, help='Path to CSV data file')
    parser.add_argument('--max_samples', type=int, help='Max samples to use')
    parser.add_argument('--window', type=int, default=64, help='Window size')
    parser.add_argument('--stride', type=int, default=2, help='Stride for sequence generation')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size')
    parser.add_argument('--hidden', type=int, default=128, help='Hidden size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--no_checkpoints', action='store_true', help='Disable checkpoint saving')
    
    args = parser.parse_args()
    
    # Load data
    data = load_enhanced_dataset(args.csv, args.max_samples)
    
    # Create enhanced dataset
    full_dataset = EnhancedTemporalDataset(data, args.window, args.stride)
    logger.info(f"Generated enhanced dataset with {len(full_dataset)} sequences")
    
    # Split dataset
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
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
    model, guide, history = train_enhanced_model(train_loader, val_loader, params, save_checkpoints)
    
    logger.info("Enhanced training pipeline completed successfully")
    return model, guide, history

if __name__ == "__main__":
    main()