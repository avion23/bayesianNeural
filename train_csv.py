import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pyro
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.infer.autoguide import AutoDiagonalNormal
from nn import BayesianRegressor
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.sampler import SubsetRandomSampler
import logging
import argparse

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# Constants
EPSILON = 1e-7
EARLY_STOP_PATIENCE = 25
MAX_EPOCHS = 150
BATCH_SIZE = 512

def sliding_window(tensor, window, stride=1):
    dims = ((len(tensor) - window) // stride + 1, window)
    strides = (tensor.stride(0) * stride, tensor.stride(0))
    return torch.as_strided(tensor, dims, strides)

def extract_sequences(prices, rewards, window, stride=1):
    # Convert to log returns instead of per-window normalization
    log_returns = torch.log(prices[1:] / prices[:-1])
    
    # Pad the first value to maintain alignment
    log_returns = torch.cat([torch.tensor([0.0]), log_returns])
    
    seqs = sliding_window(log_returns, window, stride)
    # Fixed: ensure target indices don't exceed bounds
    target_indices = torch.arange(len(seqs)) * stride + window - 1
    target_indices = torch.clamp(target_indices, 0, len(rewards) - 1)
    target_rewards = rewards[target_indices]
    return seqs, target_rewards, target_rewards.mean(), target_rewards.std()

def load_market_data(path, window, stride=4):
    data = pd.read_csv(path)
    prices = torch.tensor(data['midprice'].values, dtype=torch.float32)
    rewards = torch.tensor(data['reward'].values, dtype=torch.float32)
    features, targets, tmean, tstd = extract_sequences(prices, rewards, window, stride)
    logger.info(f"shape: {features.shape} | target_mean: {tmean:.2e} | target_std: {tstd:.2e}")
    return features, (targets - tmean) / (tstd + EPSILON), prices, rewards, tmean, tstd

def fit_regressor(features, targets, params):
    lr, hidden, _ = params
    train_size = int(0.8 * len(features))
    
    # Time series split - no shuffling
    train_features, train_targets = features[:train_size], targets[:train_size]
    val_features, val_targets = features[train_size:], targets[train_size:]
    
    train_dataset = TensorDataset(train_features, train_targets)
    val_dataset = TensorDataset(val_features, val_targets)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    val_indices = torch.arange(train_size, len(features))
    
    model = BayesianRegressor(features.shape[1], hidden)
    pyro.clear_param_store()
    guide = AutoDiagonalNormal(model)
    
    optim = pyro.optim.ClippedAdam({"lr": lr, "clip_norm": 1.0})
    svi = SVI(model, guide, optim, loss=Trace_ELBO(num_particles=3))
    
    best_val_loss = float('inf')
    stall_cnt = 0
    best_state = None
    history = {'train': [], 'val': [], 'std': []}

    for epoch in range(MAX_EPOCHS):
        train_loss = sum(svi.step(x, y) for x, y in train_loader) / len(train_loader.dataset)
        val_loss = sum(svi.evaluate_loss(x, y) for x, y in val_loader) / len(val_loader.dataset)
        
        with torch.no_grad():
            x_sample = next(iter(train_loader))[0]
            dist = model(x_sample)
            mu = dist.loc.mean().item()  # Fixed: access loc instead of mean
            sigma = dist.scale.mean().item()
            
        history['train'].append(train_loss)
        history['val'].append(val_loss)
        history['std'].append(sigma)
        
        logger.info(f"{epoch:3d} | t: {train_loss:.2e} | v: {val_loss:.2e} | μ: {mu:.2e} | σ: {sigma:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stall_cnt = 0
            best_state = {
                'model': model.state_dict(),
                'guide': guide.state_dict(),
                'epoch': epoch,
                'loss': val_loss
            }
        else:
            stall_cnt += 1
            if stall_cnt >= EARLY_STOP_PATIENCE:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    if best_state:
        model.load_state_dict(best_state['model'])
        guide.load_state_dict(best_state['guide'])
    
    plot_history(history)
    return model, guide, val_indices

def plot_history(hist):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(hist['train'], label='Train')
    ax1.plot(hist['val'], label='Val')
    ax1.set_yscale('log')
    ax1.set_title('Loss Evolution')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(hist['std'], label='σ')
    ax2.set_title('Prediction Uncertainty')
    ax2.grid(True)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

def plot_predictions(model, guide, features, rewards, tmean, tstd, window_size, stride=4, n_pred=200):
    model.eval()
    n_pred = min(n_pred, len(features))  # Bounds check
    
    with torch.no_grad():
        pred = Predictive(model, guide=guide, num_samples=1000)
        samples = pred(features[:n_pred])
        preds = samples['obs']
        
        means = preds.mean(0).numpy() * tstd.numpy() + tmean.numpy()
        stds = preds.std(0).numpy() * tstd.numpy()

    # Fix hardcoded offset - align with target indices
    actual_indices = torch.arange(n_pred) * stride + window_size - 1
    # Ensure indices don't exceed bounds
    actual_indices = torch.clamp(actual_indices, 0, len(rewards) - 1)
    actual = rewards[actual_indices].numpy()
    plt.figure(figsize=(12, 4))
    plt.plot(actual, 'g-', alpha=0.4, label='Actual')
    plt.plot(means, 'r-', label='Predicted')
    plt.fill_between(range(len(means)), means - 2*stds, means + 2*stds, alpha=0.2, color='red')
    plt.legend()
    plt.grid(True)
    plt.show()

def train_pipeline(data_path=None):
    if data_path is None:
        parser = argparse.ArgumentParser(description='Train BNN on market data')
        parser.add_argument('--csv', default='test_data.csv', help='Path to CSV data file')
        args = parser.parse_args()
        data_path = args.csv
        
    params = [0.001, 256, 64]
    window_size = params[2]
    features, targets, prices, rewards, tmean, tstd = load_market_data(data_path, window_size)
    model, guide, _ = fit_regressor(features, targets, params)
    plot_predictions(model, guide, features, rewards, tmean, tstd, window_size)
    return model, guide

if __name__ == "__main__":
    train_pipeline()