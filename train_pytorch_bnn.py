#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.distributions.normal import Normal
from torch.distributions.kl import kl_divergence
import logging
import argparse
import time
import os
import json
import math
from datetime import datetime
import matplotlib.pyplot as plt
from muon_optimizer import MuonWithAuxAdam

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('pytorch_bnn_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SinglePassLogger:
    def __init__(self, log_file='pytorch_bnn_progress.json'):
        self.log_file = log_file
        self.data = {
            'config': {},
            'batches': [],
            'start_time': None,
            'end_time': None,
            'total_batches': 0,
            'current_batch': 0
        }
        self.start_time = None
        
    def log_config(self, config):
        
        self.data['config'] = config
        self.data['start_time'] = datetime.now().isoformat()
        self.start_time = time.time()
        logger.info(f"PyTorch BNN config: {config}")
        
    def log_batch(self, batch_idx, loss, dataset_progress):
        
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
        
        if batch_idx % 50 == 0:
            logger.info(f"  Batch {batch_idx}: loss={loss:.2e}, progress={dataset_progress:.1f}%, time={elapsed:.1f}s")
        
        if batch_idx % 100 == 0:
            self.save_progress()
    
    def save_progress(self):
        
        try:
            with open(self.log_file, 'w') as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save progress: {e}")
    
    def finish_training(self):
        
        self.data['end_time'] = datetime.now().isoformat()
        total_time = time.time() - self.start_time if self.start_time else 0
        
        logger.info(f"PyTorch BNN training completed in {total_time:.1f}s")
        if self.data['batches']:
            logger.info(f"Final loss: {self.data['batches'][-1]['loss']:.2e}")
        
            if len(self.data['batches']) > 1:
                initial_loss = self.data['batches'][0]['loss']
                final_loss = self.data['batches'][-1]['loss']
                improvement = (initial_loss - final_loss) / initial_loss * 100
                logger.info(f"Total improvement: {improvement:.1f}%")
        
        self.save_progress()

class SinglePassDataset(Dataset):
    
    def __init__(self, data, window_size, stride=1):
        self.window_size = window_size
        self.stride = stride
        
        prices = data['midprice'].values
        volumes = data['volume'].values
        self.rewards = torch.tensor(data['reward'].values, dtype=torch.float32)
        
        log_returns = np.log(prices[1:] / prices[:-1])
        log_returns = np.concatenate([[0.0], log_returns])
        
        price_q25, price_q75 = np.percentile(log_returns, [25, 75])
        price_iqr = price_q75 - price_q25
        price_median = np.median(log_returns)
        self.normalized_prices = (log_returns - price_median) / (price_iqr * 1.5 if price_iqr > 0 else 1.0)
        self.normalized_prices = np.clip(self.normalized_prices, -1, 1)
        
        log_volumes = np.log1p(volumes)
        volume_q25, volume_q75 = np.percentile(log_volumes, [25, 75])
        volume_iqr = volume_q75 - volume_q25
        volume_median = np.median(log_volumes)
        self.normalized_volumes = (log_volumes - volume_median) / (volume_iqr * 1.5 if volume_iqr > 0 else 1.0)
        self.normalized_volumes = np.clip(self.normalized_volumes, -1, 1)
        
        self.normalized_prices = torch.tensor(self.normalized_prices, dtype=torch.float32)
        self.normalized_volumes = torch.tensor(self.normalized_volumes, dtype=torch.float32)
        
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

class VariationalLayer(nn.Module):
    
    def __init__(self, in_features, out_features, prior_std=1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight_mu = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.weight_logvar = nn.Parameter(torch.zeros(out_features, in_features) - 5.0)
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_logvar = nn.Parameter(torch.zeros(out_features) - 5.0)
        
        self.register_buffer('prior_std', torch.tensor(prior_std, dtype=torch.get_default_dtype()))
        
    def forward(self, x):
        if self.training:
            weight_sigma = torch.exp(0.5 * self.weight_logvar)
            bias_sigma = torch.exp(0.5 * self.bias_logvar)
            
            weight = self.weight_mu + torch.randn_like(weight_sigma) * weight_sigma
            bias = self.bias_mu + torch.randn_like(bias_sigma) * bias_sigma
            
            weight_prior = Normal(torch.zeros_like(self.weight_mu), self.prior_std)
            bias_prior = Normal(torch.zeros_like(self.bias_mu), self.prior_std)
            
            weight_post = Normal(self.weight_mu, weight_sigma)
            bias_post = Normal(self.bias_mu, bias_sigma)
            
            kl_weight = kl_divergence(weight_post, weight_prior).sum()
            kl_bias = kl_divergence(bias_post, bias_prior).sum()
            self.kl = kl_weight + kl_bias
        else:
            weight = self.weight_mu
            bias = self.bias_mu
            self.kl = 0
            
        return F.linear(x, weight, bias)

class PytorchBNN(nn.Module):
    
    def __init__(self, window_size=512, hidden_size=256):
        super().__init__()
        self.window_size = window_size
        self.hidden_size = hidden_size
        
        self.price_conv_short = nn.Conv1d(1, 24, kernel_size=3, padding=1)
        self.price_conv_medium = nn.Conv1d(1, 24, kernel_size=7, padding=3)
        self.price_conv_long = nn.Conv1d(1, 24, kernel_size=15, padding=7)
        
        self.volume_conv_short = nn.Conv1d(1, 24, kernel_size=3, padding=1)
        self.volume_conv_medium = nn.Conv1d(1, 24, kernel_size=7, padding=3)
        self.volume_conv_long = nn.Conv1d(1, 24, kernel_size=15, padding=7)
        
        self.price_attention = nn.Linear(72, 1)
        self.volume_attention = nn.Linear(72, 1)
        
        self.predictor = nn.Sequential(
            VariationalLayer(144, hidden_size, prior_std=0.1),
            nn.ReLU(),
            VariationalLayer(hidden_size, hidden_size // 2, prior_std=0.1),
            nn.ReLU(),
            VariationalLayer(hidden_size // 2, 2, prior_std=0.05)
        )
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x_price, x_volume):
        batch_size = x_price.shape[0]
        
        x_price_conv = x_price.unsqueeze(1)
        price_short = F.relu(self.price_conv_short(x_price_conv))
        price_medium = F.relu(self.price_conv_medium(x_price_conv))
        price_long = F.relu(self.price_conv_long(x_price_conv))
        price_features = torch.cat([price_short, price_medium, price_long], dim=1)
        
        x_volume_conv = x_volume.unsqueeze(1)
        volume_short = F.relu(self.volume_conv_short(x_volume_conv))
        volume_medium = F.relu(self.volume_conv_medium(x_volume_conv))
        volume_long = F.relu(self.volume_conv_long(x_volume_conv))
        volume_features = torch.cat([volume_short, volume_medium, volume_long], dim=1)
        
        price_pooled = self.pool(price_features).squeeze(-1)
        volume_pooled = self.pool(volume_features).squeeze(-1)
        
        price_weight = torch.sigmoid(self.price_attention(price_pooled))
        volume_weight = torch.sigmoid(self.volume_attention(volume_pooled))
        
        weighted_price = price_weight * price_pooled
        weighted_volume = volume_weight * volume_pooled
        combined = torch.cat([weighted_price, weighted_volume], dim=1)
        
        prediction = self.predictor(combined)
        loc, raw_scale = prediction.chunk(2, dim=-1)
        scale = F.softplus(raw_scale) + torch.tensor(1e-6, dtype=raw_scale.dtype, device=raw_scale.device)
        
        return loc.squeeze(-1), scale.squeeze(-1)

class ELBOLoss:
    
    def __init__(self, num_particles=4):
        self.num_particles = num_particles
        
    def __call__(self, model, x_price, x_volume, y, beta=1.0):
        total_kl = 0
        total_log_likelihood = 0
        
        for _ in range(self.num_particles):
            loc, scale = model(x_price, x_volume)
            dist = Normal(loc, scale)
            
            kl_div = 0
            for module in model.modules():
                if isinstance(module, VariationalLayer):
                    kl_div += module.kl
            total_kl += kl_div
            
            log_likelihood = dist.log_prob(y).sum()
            total_log_likelihood += log_likelihood
        
        kl = total_kl / self.num_particles
        log_likelihood = total_log_likelihood / self.num_particles
        
        elbo = -beta * kl + log_likelihood
        
        return -elbo

def train_pytorch_bnn(data_loader, config, progress_logger, device):
    
    
    model = PytorchBNN(
        window_size=config['window_size'],
        hidden_size=config['hidden_size']
    )
    
    model.to(device)
    logger.info(f"Model moved to device: {device}")
    
    if device.type == "mps":
        try:
            import torch._dynamo
            torch._dynamo.config.suppress_errors = True
            model = torch.compile(model, mode="reduce-overhead")
            logger.info(f"Model compiled for optimization on {device}")
        except Exception as e:
            logger.warning(f"torch.compile failed on MPS, using eager mode: {e}")
    else:
        try:
            model = torch.compile(model)
            logger.info(f"Model compiled for optimization on {device}")
        except Exception as e:
            logger.warning(f"Could not compile model: {e}")
    
    muon_params = []
    adam_params = []
    
    for name, param in model.named_parameters():
        if param.dim() >= 2 and 'mu' in name:  # Weight parameters
            muon_params.append(param)
        else:  # Bias and logvar parameters
            adam_params.append(param)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=1e-5
    )
    logger.info(f"Using AdamW optimizer on {device}")
    
    loss_fn = ELBOLoss(num_particles=4)
    
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    
    config['total_params'] = total_params
    progress_logger.log_config(config)
    
    model.train()
    total_batches = len(data_loader)
    
    for batch_idx, (x_price, x_volume, y) in enumerate(data_loader):
        if batch_idx >= int(total_batches * 0.8) and loss_fn.num_particles != 8:
            loss_fn.num_particles = 8
            logger.info("Increased particles to 8 for final training phase")
        
        x_price = x_price.to(device, non_blocking=True)
        x_volume = x_volume.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        
        if device.type == "mps":
            with torch.autocast(device_type="mps", dtype=torch.float16):
                loss = loss_fn(model, x_price, x_volume, y)
        else:
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                loss = loss_fn(model, x_price, x_volume, y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if batch_idx % 50 == 0:
            dataset_progress = (batch_idx + 1) / total_batches * 100
            progress_logger.log_batch(batch_idx, loss.item(), dataset_progress)
    
    progress_logger.finish_training()
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config
    }, 'pytorch_bnn_model.pth')
    
    logger.info("Model saved to pytorch_bnn_model.pth")
    
    return model

def plot_pytorch_bnn_progress(log_file='pytorch_bnn_progress.json'):
    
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
        fig.suptitle('PyTorch BNN Training Progress - M1 Max MPS', fontsize=16)
        
        axes[0, 0].plot(batches, losses, 'b-', alpha=0.7)
        axes[0, 0].set_title('ELBO Loss vs Batch')
        axes[0, 0].set_xlabel('Batch')
        axes[0, 0].set_ylabel('ELBO Loss')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(progress, losses, 'g-', alpha=0.7)
        axes[0, 1].set_title('ELBO Loss vs Dataset Progress')
        axes[0, 1].set_xlabel('Dataset Progress %')
        axes[0, 1].set_ylabel('ELBO Loss')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(batches, times, 'r-', alpha=0.7)
        axes[1, 0].set_title('Training Time (MPS Accelerated)')
        axes[1, 0].set_xlabel('Batch')
        axes[1, 0].set_ylabel('Elapsed Time (s)')
        axes[1, 0].grid(True, alpha=0.3)
        
        if len(losses) > 1:
            improvements = [(losses[0] - loss) / losses[0] * 100 for loss in losses]
            axes[1, 1].plot(progress, improvements, 'purple', alpha=0.7)
            axes[1, 1].set_title('Loss Improvement')
            axes[1, 1].set_xlabel('Dataset Progress %')
            axes[1, 1].set_ylabel('Improvement %')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('pytorch_bnn_progress.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info("PyTorch BNN progress plot saved to pytorch_bnn_progress.png")
        
    except Exception as e:
        logger.error(f"Could not plot progress: {e}")

def main():
    
    
    torch.set_num_threads(6)  # 6 P-cores optimal for M1 Max
    logger.info(f"PyTorch threads set to: {torch.get_num_threads()}")
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("MPS backend available - using Apple Silicon GPU acceleration")
    else:
        device = torch.device("cpu")
        logger.info("MPS not available - using CPU with optimizations")
    
    parser = argparse.ArgumentParser(description='PyTorch BNN Single-Pass Training for M1 Max')
    parser.add_argument('--csv', required=True, help='CSV data file')
    parser.add_argument('--window', type=int, default=512, help='Window size')
    parser.add_argument('--stride', type=int, default=1, help='Stride for dataset coverage')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--hidden', type=int, default=256, help='Hidden size')
    parser.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
    parser.add_argument('--max_samples', type=int, help='Max samples to use')
    parser.add_argument('--plot', action='store_true', help='Plot results after training')
    
    args = parser.parse_args()
    
    progress_logger = SinglePassLogger()
    
    logger.info(f"Loading data from {args.csv}")
    data = pd.read_csv(args.csv)
    
    if args.max_samples and len(data) > args.max_samples:
        logger.info(f"Subsampling {len(data)} -> {args.max_samples} samples")
        step = len(data) // args.max_samples
        data = data.iloc[::step].reset_index(drop=True)
    
    dataset = SinglePassDataset(data, args.window, args.stride)
    
    num_workers = 0 if device.type == "mps" else 4
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type != "cpu",
        persistent_workers=num_workers > 0,
    )
    
    config = {
        'device': str(device),
        'window_size': args.window,
        'hidden_size': args.hidden,
        'lr': args.lr,
        'stride': args.stride,
        'batch_size': args.batch_size,
        'total_batches': len(data_loader),
        'total_samples': len(dataset),
        'dataset_size': len(data)
    }
    
    logger.info("Starting MPS-accelerated PyTorch BNN training...")
    model = train_pytorch_bnn(data_loader, config, progress_logger, device)
    
    if args.plot:
        plot_pytorch_bnn_progress()
    
    logger.info(f"PyTorch BNN training completed successfully on {device}!")

if __name__ == "__main__":
    main()