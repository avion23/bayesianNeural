#!/usr/bin/env python3
"""
Centralized preprocessing pipeline for Bitcoin price prediction.
Ensures identical preprocessing in training and inference.
"""
import numpy as np
import pandas as pd
import torch
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class BitcoinPreprocessor:
    """Centralized preprocessing for Bitcoin price and volume data."""
    
    def __init__(self, gamma: float = 0.9995, horizon: int = 2000):
        self.gamma = gamma
        self.horizon = horizon
        self.input_stats = None
        self.target_stats = None
        
    def compute_log_returns(self, prices: np.ndarray) -> np.ndarray:
        """Compute log returns from price series."""
        if len(prices) < 2:
            raise ValueError("Need at least 2 price points")
        if np.any(prices <= 0):
            raise ValueError("All prices must be positive")
            
        return np.diff(np.log(prices))
    
    def compute_log_volumes(self, volumes: np.ndarray) -> np.ndarray:
        """Compute log volumes with small epsilon to avoid log(0)."""
        if np.any(volumes < 0):
            raise ValueError("All volumes must be non-negative")
            
        return np.log(volumes + 1e-8)
    
    def compute_delayed_rewards(self, returns: np.ndarray, window_size: int) -> np.ndarray:
        """Compute gamma-discounted future returns for each window."""
        targets = []
        
        for i in range(len(returns) - window_size):
            target_idx = i + window_size
            actual_end = min(target_idx + self.horizon, len(returns))
            future_returns = returns[target_idx:actual_end]
            
            # Compute discounted reward
            discounted_returns = []
            for j, ret in enumerate(future_returns):
                discounted_returns.append(ret * (self.gamma ** j))
            
            target_return = sum(discounted_returns)
            targets.append(target_return)
        
        return np.array(targets)
    
    def fit_normalization_stats(self, data: pd.DataFrame, window_size: int) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """Fit normalization statistics on training data."""
        if 'midprice' not in data.columns or 'volume' not in data.columns:
            raise ValueError("Data must contain 'midprice' and 'volume' columns")
            
        # Compute features
        returns = self.compute_log_returns(data['midprice'].values)
        log_volumes = self.compute_log_volumes(data['volume'].values[1:])  # Match returns length
        targets = self.compute_delayed_rewards(returns, window_size)
        
        # Compute statistics
        price_mean, price_std = np.mean(returns), np.std(returns)
        volume_mean, volume_std = np.mean(log_volumes), np.std(log_volumes)
        target_mean, target_std = np.mean(targets), np.std(targets)
        
        # Store for later use
        self.input_stats = (price_mean, price_std, volume_mean, volume_std)
        self.target_stats = (target_mean, target_std)
        
        return self.input_stats, self.target_stats
    
    def normalize_features(self, returns: np.ndarray, log_volumes: np.ndarray,
                          input_stats: Optional[Tuple[float, float, float, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize features using provided or fitted statistics."""
        if input_stats is None:
            if self.input_stats is None:
                raise ValueError("Must fit statistics first or provide input_stats")
            input_stats = self.input_stats
            
        price_mean, price_std, volume_mean, volume_std = input_stats
        
        normalized_returns = (returns - price_mean) / (price_std + 1e-8)
        normalized_volumes = (log_volumes - volume_mean) / (volume_std + 1e-8)
        
        return normalized_returns, normalized_volumes
    
    def normalize_targets(self, targets: np.ndarray,
                         target_stats: Optional[Tuple[float, float]] = None) -> np.ndarray:
        """Normalize targets using provided or fitted statistics."""
        if target_stats is None:
            if self.target_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self.target_stats
            
        target_mean, target_std = target_stats
        return (targets - target_mean) / (target_std + 1e-8)
    
    def denormalize_prediction(self, normalized_pred: float,
                              target_stats: Optional[Tuple[float, float]] = None) -> float:
        """Denormalize a prediction back to original scale."""
        if target_stats is None:
            if self.target_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self.target_stats
            
        target_mean, target_std = target_stats
        return normalized_pred * target_std + target_mean
    
    def preprocess_for_training(self, data: pd.DataFrame, window_size: int,
                               fit_stats: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Complete preprocessing pipeline for training data."""
        # Validate input
        if len(data) < window_size + self.horizon:
            raise ValueError(f"Need at least {window_size + self.horizon} data points")
            
        # Compute features
        returns = self.compute_log_returns(data['midprice'].values)
        log_volumes = self.compute_log_volumes(data['volume'].values[1:])
        targets = self.compute_delayed_rewards(returns, window_size)
        
        # Fit statistics if requested
        if fit_stats:
            self.fit_normalization_stats(data, window_size)
            
        # Normalize
        normalized_returns, normalized_volumes = self.normalize_features(returns, log_volumes)
        normalized_targets = self.normalize_targets(targets)
        
        return normalized_returns, normalized_volumes, normalized_targets
    
    def preprocess_for_inference(self, prices: np.ndarray, volumes: np.ndarray,
                                window_size: int, input_stats: Tuple[float, float, float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Preprocessing pipeline for inference - matches training exactly."""
        # Compute features (same as training)
        returns = self.compute_log_returns(prices)
        log_volumes = self.compute_log_volumes(volumes[1:])  # Match returns length
        
        # Normalize using provided stats
        normalized_returns, normalized_volumes = self.normalize_features(returns, log_volumes, input_stats)
        
        # Extract last window_size points for prediction
        if len(normalized_returns) < window_size:
            raise ValueError(f"Need at least {window_size} data points for inference")
            
        x_price = torch.tensor(normalized_returns[-window_size:], dtype=torch.float32).unsqueeze(0)
        x_volume = torch.tensor(normalized_volumes[-window_size:], dtype=torch.float32).unsqueeze(0)
        
        return x_price, x_volume