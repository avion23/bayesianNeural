#!/usr/bin/env python3
"""Single-pass training - no epochs, process entire dataset with stride"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import pyro
from pyro.nn import PyroModule, PyroSample
from pyro.distributions import Normal, StudentT
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal, AutoLowRankMultivariateNormal
from pyro.optim import PyroOptim, ClippedAdam
from muon_optimizer import MuonWithAuxAdam
from torch.utils.data import Dataset, DataLoader, random_split
import logging
import argparse
import time
import os
import json
import math
from datetime import datetime
import matplotlib.pyplot as plt

# Setup logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('single_pass_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SinglePassLogger:
    """Logger for single-pass training"""
    def __init__(self, log_file='single_pass_progress.json'):
        self.log_file = log_file
        self.data = {
            'config': {},
            'batches': [],
            'start_time': None,
            'end_time': None,
            'total_batches': 0,
            'current_batch': 0
        }
        self.batch_times = []
        self.start_time = None
        
    def log_config(self, config):
        """Log training configuration"""
        self.data['config'] = config
        self.data['start_time'] = datetime.now().isoformat()
        self.start_time = time.time()
        logger.info(f"Single-pass config: {config}")
        
    def log_batch(self, batch_idx, loss, dataset_progress):
        """Log individual batch progress"""
        current_time = time.time()
        elapsed = current_time - self.start_time if self.start_time else 0
        
        batch_data = {
            'batch': batch_idx,
            'loss': float(loss),
            'elapsed_time': elapsed,
            'dataset_progress': dataset_progress,
            'timestamp': datetime.now().isoformat()
        }
        
        self.data['batches'].append(batch_data)
        self.data['current_batch'] = batch_idx
        self.batch_times.append(elapsed)
        
        # Log progress every 50 batches
        if batch_idx % 50 == 0:
            avg_time = np.mean(self.batch_times[-50:]) if len(self.batch_times) >= 50 else np.mean(self.batch_times)
            logger.info(f"  Batch {batch_idx}: loss={loss:.2e}, progress={dataset_progress:.1f}%, time={elapsed:.1f}s")
        
        # Save progress periodically
        if batch_idx % 100 == 0:
            self.save_progress()
    
    def save_progress(self):
        """Save current progress to file"""
        try:
            with open(self.log_file, 'w') as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save progress: {e}")
    
    def finish_training(self):
        """Finish training and save final results"""
        self.data['end_time'] = datetime.now().isoformat()
        total_time = time.time() - self.start_time if self.start_time else 0
        
        logger.info(f"Single-pass training completed in {total_time:.1f}s")
        logger.info(f"Final loss: {self.data['batches'][-1]['loss']:.2e}")
        
        # Calculate improvement
        if len(self.data['batches']) > 1:
            initial_loss = self.data['batches'][0]['loss']
            final_loss = self.data['batches'][-1]['loss']
            improvement = (initial_loss - final_loss) / initial_loss * 100
            logger.info(f"Total improvement: {improvement:.1f}%")
        
        self.save_progress()

class SinglePassDataset(Dataset):
    """Dataset for single-pass training with stride"""
    def __init__(self, data, window_size, stride=1):
        self.window_size = window_size
        self.stride = stride
        
        # Extract raw data
        prices = data['midprice'].values
        volumes = data['volume'].values
        self.rewards = torch.tensor(data['reward'].values, dtype=torch.float32)
        
        # Price processing: log returns with robust normalization
        log_returns = np.log(prices[1:] / prices[:-1])
        log_returns = np.concatenate([[0.0], log_returns])
        
        # Robust IQR normalization for prices
        price_q25, price_q75 = np.percentile(log_returns, [25, 75])
        price_iqr = price_q75 - price_q25
        price_median = np.median(log_returns)
        self.normalized_prices = (log_returns - price_median) / (price_iqr * 1.5)
        self.normalized_prices = np.clip(self.normalized_prices, -1, 1)
        
        # Volume processing: log transform with robust normalization
        log_volumes = np.log1p(volumes)
        volume_q25, volume_q75 = np.percentile(log_volumes, [25, 75])
        volume_iqr = volume_q75 - volume_q25
        volume_median = np.median(log_volumes)
        self.normalized_volumes = (log_volumes - volume_median) / (volume_iqr * 1.5)
        self.normalized_volumes = np.clip(self.normalized_volumes, -1, 1)
        
        # Convert to tensors
        self.normalized_prices = torch.tensor(self.normalized_prices, dtype=torch.float32)
        self.normalized_volumes = torch.tensor(self.normalized_volumes, dtype=torch.float32)
        
        # Calculate total samples based on stride
        self.num_samples = (len(self.normalized_prices) - self.window_size) // self.stride
        
        logger.info(f"Single-pass dataset: {self.num_samples:,} samples with stride {stride}")
        logger.info(f"Price range: [{self.normalized_prices.min():.3f}, {self.normalized_prices.max():.3f}]")
        logger.info(f"Volume range: [{self.normalized_volumes.min():.3f}, {self.normalized_volumes.max():.3f}]")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        start_idx = idx * self.stride
        end_idx = start_idx + self.window_size
        
        price_sequence = self.normalized_prices[start_idx:end_idx]
        volume_sequence = self.normalized_volumes[start_idx:end_idx]
        target = self.rewards[end_idx]
        
        return price_sequence, volume_sequence, target

class SinglePassBNN(PyroModule):
    """BNN for single-pass training - no dropout needed in true BNNs"""
    def __init__(self, window_size=512, hidden_size=256):
        super().__init__()
        self.window_size = window_size
        self.hidden_size = hidden_size
        
        # Multi-scale convolutions for price and volume
        self.price_conv_short = PyroModule[nn.Conv1d](1, 24, kernel_size=3, padding=1)
        self.price_conv_medium = PyroModule[nn.Conv1d](1, 24, kernel_size=7, padding=3)
        self.price_conv_long = PyroModule[nn.Conv1d](1, 24, kernel_size=15, padding=7)
        
        self.volume_conv_short = PyroModule[nn.Conv1d](1, 24, kernel_size=3, padding=1)
        self.volume_conv_medium = PyroModule[nn.Conv1d](1, 24, kernel_size=7, padding=3)
        self.volume_conv_long = PyroModule[nn.Conv1d](1, 24, kernel_size=15, padding=7)
        
        # Adaptive pooling
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        # Cross-attention for price-volume fusion
        self.price_attention = PyroModule[nn.Linear](72, 1)
        self.volume_attention = PyroModule[nn.Linear](72, 1)
        
        # Predictor network (no dropout - BNN priors provide regularization)
        self.predictor = PyroModule[nn.Sequential](
            PyroModule[nn.Linear](144, hidden_size),
            nn.ReLU(),
            PyroModule[nn.Linear](hidden_size, hidden_size // 2),
            nn.ReLU(),
            PyroModule[nn.Linear](hidden_size // 2, 2)
        )
        
        self._register_priors()
    
    def _register_predictor_priors(self):
        """Register layer-specific priors for predictor network"""
        dense_prior = StudentT(df=5.0, loc=0., scale=0.01)
        output_prior = StudentT(df=3.0, loc=0., scale=0.05)
        
        # Hidden layers get dense prior
        for i, layer in enumerate(self.predictor):
            if isinstance(layer, PyroModule) and hasattr(layer, 'weight'):
                if i == len(self.predictor) - 1:  # Output layer
                    self._register_layer_priors(layer, output_prior)
                else:  # Hidden layers
                    self._register_layer_priors(layer, dense_prior)
    
    def _register_priors(self):
        """Register optimized Student-t priors per Kimi-K2 recommendations"""
        # Conv layer priors: more uncertainty for feature extraction
        conv_prior = StudentT(df=4.0, loc=0., scale=0.02)
        
        # Dense layer priors: tighter control for predictions
        dense_prior = StudentT(df=5.0, loc=0., scale=0.01)
        
        # Output layer prior: allow wider range for final predictions
        output_prior = StudentT(df=3.0, loc=0., scale=0.05)
        
        # Conv layer priors: adaptive scales for different temporal patterns
        for module in [self.price_conv_short, self.price_conv_medium, self.price_conv_long]:
            self._register_layer_priors(module, conv_prior)
        
        for module in [self.volume_conv_short, self.volume_conv_medium, self.volume_conv_long]:
            self._register_layer_priors(module, conv_prior)
        
        # Attention priors: tighter for cross-modal weighting
        self._register_layer_priors(self.price_attention, dense_prior)
        self._register_layer_priors(self.volume_attention, dense_prior)
        
        # Predictor priors: layer-specific
        self._register_predictor_priors()
    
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
        
        # Multi-scale price processing
        x_price_conv = x_price.unsqueeze(1)
        price_short = F.relu(self.price_conv_short(x_price_conv))
        price_medium = F.relu(self.price_conv_medium(x_price_conv))
        price_long = F.relu(self.price_conv_long(x_price_conv))
        price_features = torch.cat([price_short, price_medium, price_long], dim=1)
        
        # Multi-scale volume processing
        x_volume_conv = x_volume.unsqueeze(1)
        volume_short = F.relu(self.volume_conv_short(x_volume_conv))
        volume_medium = F.relu(self.volume_conv_medium(x_volume_conv))
        volume_long = F.relu(self.volume_conv_long(x_volume_conv))
        volume_features = torch.cat([volume_short, volume_medium, volume_long], dim=1)
        
        # Adaptive pooling
        price_pooled = self.pool(price_features).squeeze(-1)
        volume_pooled = self.pool(volume_features).squeeze(-1)
        
        # Cross-attention weighting
        price_weight = torch.sigmoid(self.price_attention(price_pooled))
        volume_weight = torch.sigmoid(self.volume_attention(volume_pooled))
        
        # Weighted combination
        weighted_price = price_weight * price_pooled
        weighted_volume = volume_weight * volume_pooled
        combined = torch.cat([weighted_price, weighted_volume], dim=1)
        
        # Prediction
        prediction = self.predictor(combined)
        loc, raw_scale = prediction.chunk(2, dim=-1)
        scale = F.softplus(raw_scale) + 1e-6
        
        with pyro.plate("data", batch_size):
            obs_dist = Normal(loc.squeeze(-1), scale.squeeze(-1))
            pyro.sample("obs", obs_dist, obs=y)
        
        return obs_dist

def train_single_pass(data_loader, config, progress_logger):
    """Single-pass training through entire dataset"""
    
    model = SinglePassBNN(
        window_size=config['window_size'],
        hidden_size=config['hidden_size']
    )
    
    # Compile model for better performance
    model = torch.compile(model)
    pyro.clear_param_store()
    
    guide = AutoLowRankMultivariateNormal(model, rank=3)
    
    optim = PyroOptim(MuonWithAuxAdam, {
        "lr": config['lr'],
        "lrd": math.log(0.10) / config['total_batches'],  # cosine LR decay to 10%
        "weight_decay": 1e-5,
        "momentum": 0.95,
        "clip_norm": 1.0,
    })
    
    # Start with 4 particles, increase to 8 for final 20%
    loss_fn = Trace_ELBO(num_particles=4)
    svi = SVI(model, guide, optim, loss=loss_fn)
    
    # Initialize parameters
    dummy_price, dummy_volume, dummy_y = next(iter(data_loader))
    guide(dummy_price[:1], dummy_volume[:1], dummy_y[:1])
    
    total_params = sum(p.numel() for name, p in pyro.get_param_store().items() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,}")
    
    config['total_params'] = total_params
    progress_logger.log_config(config)
    
    # Single pass through dataset
    model.train()
    total_batches = len(data_loader)
    
    for batch_idx, (x_price, x_volume, y) in enumerate(data_loader):
        # Dynamic particles: 4 for first 80%, 8 for final 20%
        if batch_idx >= int(total_batches * 0.8):
            if loss_fn.num_particles != 8:
                loss_fn = Trace_ELBO(num_particles=8)
                svi = SVI(model, guide, optim, loss=loss_fn)
        
        loss = svi.step(x_price, x_volume, y)
        
        # Calculate progress
        dataset_progress = (batch_idx + 1) / total_batches * 100
        progress_logger.log_batch(batch_idx, loss, dataset_progress)
    
    progress_logger.finish_training()
    
    # Save final model
    from simple_checkpoint import save_simple_checkpoint
    save_simple_checkpoint(model, guide, {'single_pass': True}, "single_pass")
    
    return model, guide

def plot_single_pass_progress(log_file='single_pass_progress.json'):
    """Plot single-pass training progress"""
    try:
        with open(log_file, 'r') as f:
            data = json.load(f)
        
        if not data['batches']:
            logger.warning("No batch data to plot")
            return
        
        batches = [b['batch'] for b in data['batches']]
        losses = [b['loss'] for b in data['batches']]
        times = [b['elapsed_time'] for b in data['batches']]
        progress = [b['dataset_progress'] for b in data['batches']]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Single-Pass Training Progress', fontsize=16)
        
        # Loss vs batches
        axes[0, 0].plot(batches, losses, 'b-', alpha=0.7)
        axes[0, 0].set_title('Loss vs Batch')
        axes[0, 0].set_xlabel('Batch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Loss vs dataset progress
        axes[0, 1].plot(progress, losses, 'g-', alpha=0.7)
        axes[0, 1].set_title('Loss vs Dataset Progress')
        axes[0, 1].set_xlabel('Dataset Progress %')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Training time
        axes[1, 0].plot(batches, times, 'r-', alpha=0.7)
        axes[1, 0].set_title('Training Time')
        axes[1, 0].set_xlabel('Batch')
        axes[1, 0].set_ylabel('Elapsed Time (s)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Loss improvement
        if len(losses) > 1:
            improvements = [(losses[0] - loss) / losses[0] * 100 for loss in losses]
            axes[1, 1].plot(progress, improvements, 'purple', alpha=0.7)
            axes[1, 1].set_title('Loss Improvement')
            axes[1, 1].set_xlabel('Dataset Progress %')
            axes[1, 1].set_ylabel('Improvement %')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('single_pass_progress.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info("Single-pass progress plot saved to single_pass_progress.png")
        
    except Exception as e:
        logger.error(f"Could not plot progress: {e}")

def main():
    """Main single-pass training pipeline"""
    parser = argparse.ArgumentParser(description='Single-Pass BNN Training')
    parser.add_argument('--csv', required=True, help='CSV data file')
    parser.add_argument('--window', type=int, default=512, help='Window size')
    parser.add_argument('--stride', type=int, default=1, help='Stride (key parameter for dataset coverage)')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--hidden', type=int, default=256, help='Hidden size')
    parser.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
    parser.add_argument('--max_samples', type=int, help='Max samples to use')
    parser.add_argument('--plot', action='store_true', help='Plot results after training')
    
    args = parser.parse_args()
    
    # Setup
    progress_logger = SinglePassLogger()
    
    # Load data
    logger.info(f"Loading data from {args.csv}")
    data = pd.read_csv(args.csv)
    
    if args.max_samples and len(data) > args.max_samples:
        logger.info(f"Subsampling {len(data)} -> {args.max_samples} samples")
        step = len(data) // args.max_samples
        data = data.iloc[::step].reset_index(drop=True)
    
    # Create dataset
    dataset = SinglePassDataset(data, args.window, args.stride)
    
    # Create data loader
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,  # No shuffle for single pass
        num_workers=8,
        pin_memory=True,
        persistent_workers=True
    )
    
    # Training config
    config = {
        'window_size': args.window,
        'hidden_size': args.hidden,
        'lr': args.lr,
        'stride': args.stride,
        'batch_size': args.batch_size,
        'total_batches': len(data_loader),
        'total_samples': len(dataset),
        'dataset_size': len(data)
    }
    
    # Train
    logger.info("Starting single-pass training...")
    model, guide = train_single_pass(data_loader, config, progress_logger)
    
    # Plot results
    if args.plot:
        plot_single_pass_progress()
    
    logger.info("Single-pass training completed successfully!")

if __name__ == "__main__":
    main()