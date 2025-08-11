#!/usr/bin/env python3
import torch
import torch.nn.functional as F
import numpy as np
import logging
from scipy.stats import pearsonr
from .models import BNN
from .utils import elbo_loss

logger = logging.getLogger(__name__)

def batch_train_step(model, optimizer, x_price, x_volume, target, dataset_size, beta):
    model.train()
    device = next(model.parameters()).device
    x_price, x_volume, target = x_price.to(device), x_volume.to(device), target.to(device)
    
    optimizer.zero_grad()
    prediction, kl_div = model(x_price, x_volume)
    loss = elbo_loss(prediction, target, kl_div, dataset_size, beta)
    loss.backward()
    
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()

def compute_metrics(predictions, targets, target_stats=None):
    if target_stats:
        target_mean, target_std = target_stats
        predictions = predictions * target_std.item() + target_mean.item()
        targets = targets * target_std.item() + target_mean.item()
    
    if np.std(targets) > 1e-8 and np.std(predictions) > 1e-8:
        correlation, correlation_p = pearsonr(targets, predictions)
    else:
        correlation, correlation_p = 0.0, 1.0
        
    mae = np.mean(np.abs(targets - predictions))
    mse = np.mean((targets - predictions) ** 2)
    
    return {
        'loss': mse,
        'correlation': correlation,
        'correlation_p': correlation_p,
        'mae': mae
    }

def get_beta_schedule(epoch, total_epochs, dataset_size):
    max_beta = min(1.0, 100000.0 / dataset_size)
    warmup_epochs = 3
    if epoch < warmup_epochs:
        return 0.01
    else:
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return min(max_beta, 0.01 + (max_beta - 0.01) * progress)

class BNNTrainer:
    def __init__(self, model, optimizer, scheduler=None, patience=10):
        self.model = model
        self.optimizer = optimizer  
        self.scheduler = scheduler
        self.patience = patience
        self.best_correlation = -1
        self.patience_counter = 0
        
    def train_epoch(self, train_loader, beta):
        dataset_size = len(train_loader.dataset)
        losses = [
            batch_train_step(self.model, self.optimizer, x_price, x_volume, target, dataset_size, beta)
            for x_price, x_volume, target in train_loader
        ]
        return sum(losses) / len(losses)
    
    def validate(self, val_loader, target_stats=None):
        self.model.eval()
        predictions, targets = [], []
        
        with torch.no_grad():
            for x_price, x_volume, target in val_loader:
                device = next(self.model.parameters()).device
                x_price, x_volume, target = x_price.to(device), x_volume.to(device), target.to(device)
                prediction, _ = self.model(x_price, x_volume)
                predictions.append(prediction.cpu().numpy())
                targets.append(target.cpu().numpy())
        
        return compute_metrics(np.concatenate(predictions), np.concatenate(targets), target_stats)
    
    
    def train(self, train_loader, val_loader, num_epochs, progress_logger=None, target_stats=None):        
        dataset_size = len(train_loader.dataset)
        for epoch in range(num_epochs):
            beta = get_beta_schedule(epoch, num_epochs, dataset_size)
            train_loss = self.train_epoch(train_loader, beta)
            
            val_metrics = self.validate(val_loader, target_stats)
            correlation = val_metrics['correlation']
            
            if self.scheduler:
                self.scheduler.step()
            
            if correlation > self.best_correlation:
                self.best_correlation = correlation
                self.patience_counter = 0
                import copy
                best_model_state = copy.deepcopy(self.model.state_dict())
            else:
                self.patience_counter += 1
                
            logger.info(f"Epoch {epoch+1:2d}: loss={train_loss:.4e}, val_corr={correlation:.4f}, beta={beta:.3f}")
            
            if self.patience_counter >= self.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
                
        self.model.load_state_dict(best_model_state)
        return self.model