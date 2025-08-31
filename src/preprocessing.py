import numpy as np
import pandas as pd
import torch
from typing import Tuple, Optional

class BitcoinPreprocessor:
    
    def __init__(self, gamma: float = 0.997, horizon: int = 1710, volatility_window: int = 60):
        self.gamma = gamma
        self.horizon = horizon
        self.volatility_window = volatility_window
        self.input_stats = None
        self.target_stats = None
        
    def compute_log_returns(self, prices: np.ndarray) -> np.ndarray:
        if len(prices) < 2:
            return np.zeros_like(prices[:-1], dtype=np.float32) if len(prices) > 0 else np.array([], dtype=np.float32)
        if np.any(prices <= 0):
            raise ValueError("All prices must be positive for log returns")
            
        return np.diff(np.log(prices))
    
    def compute_input_volatility(self, returns: np.ndarray) -> np.ndarray:
        if len(returns) < self.volatility_window:
            return np.zeros_like(returns, dtype=np.float32)
        
        shape = (len(returns) - self.volatility_window + 1, self.volatility_window)
        strides = (returns.strides[0], returns.strides[0])
        rolling_windows = np.lib.stride_tricks.as_strided(returns, shape=shape, strides=strides)
        
        volatilities = np.std(rolling_windows, axis=1)
        
        padded_volatilities = np.pad(volatilities, (self.volatility_window - 1, 0), mode='edge')
        return padded_volatilities.astype(np.float32)
    
    def compute_delayed_rewards(self, returns: np.ndarray, window_size: int) -> np.ndarray:
        min_returns_len = window_size + 1 + self.horizon 

        if len(returns) < min_returns_len:
            return np.array([], dtype=np.float32)

        n_samples = len(returns) - window_size - self.horizon
        
        if n_samples <= 0:
            return np.array([], dtype=np.float32)
        
        gamma_powers = self.gamma ** np.arange(self.horizon)
        
        future_returns_matrix = np.lib.stride_tricks.as_strided(
            returns[window_size:],
            shape=(n_samples, self.horizon),
            strides=(returns.strides[0], returns.strides[0])
        )
        targets = np.dot(future_returns_matrix, gamma_powers)
        return targets.astype(np.float32)
    
    def fit_normalization_stats(self, data: pd.DataFrame, window_size: int) -> Tuple[Tuple[float, float, float, float], Tuple[float, float]]:
        if 'open' not in data.columns:
            raise ValueError("Data must contain 'open' column")
            
        returns = self.compute_log_returns(data['open'].values)
        input_vols = self.compute_input_volatility(returns)
        targets = self.compute_delayed_rewards(returns, window_size)
        
        price_median, price_iqr = np.median(returns), np.percentile(returns, 75) - np.percentile(returns, 25)
        vol_median, vol_iqr = np.median(input_vols), np.percentile(input_vols, 75) - np.percentile(input_vols, 25)
        target_median, target_iqr = np.median(targets), np.percentile(targets, 75) - np.percentile(targets, 25)
        
        self.input_stats = (price_median, price_iqr, vol_median, vol_iqr)
        self.target_stats = (target_median, target_iqr)
        
        return self.input_stats, self.target_stats
    
    def normalize_features(self, returns: np.ndarray, input_vols: np.ndarray,
                          input_stats: Optional[Tuple[float, float, float, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
        if input_stats is None:
            if self.input_stats is None:
                raise ValueError("Must fit statistics first or provide input_stats")
            input_stats = self.input_stats
            
        price_median, price_iqr, vol_median, vol_iqr = input_stats
        
        normalized_returns = (returns - price_median) / (price_iqr + 1e-8)
        normalized_vols = (input_vols - vol_median) / (vol_iqr + 1e-8)
        
        return normalized_returns, normalized_vols
    
    def normalize_targets(self, targets: np.ndarray,
                         target_stats: Optional[Tuple[float, float]] = None) -> np.ndarray:
        if target_stats is None:
            if self.target_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self.target_stats
            
        target_median, target_iqr = target_stats
        return (targets - target_median) / (target_iqr + 1e-8)
    
    def denormalize_prediction(self, normalized_pred: float,
                              target_stats: Optional[Tuple[float, float]] = None) -> float:
        if target_stats is None:
            if self.target_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self.target_stats
            
        target_median, target_iqr = target_stats
        return normalized_pred * target_iqr + target_median
    
    def preprocess_for_training(self, data: pd.DataFrame, window_size: int,
                               fit_stats: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        min_required = window_size + self.horizon + self.volatility_window + 1 
        if len(data) < min_required:
            raise ValueError(f"Need at least {min_required} data points for training (window_size + horizon + volatility_window + 1), got {len(data)}")
        
        returns = self.compute_log_returns(data['open'].values)
        input_vols = self.compute_input_volatility(returns) 
        targets = self.compute_delayed_rewards(returns, window_size)
        
        required_feature_len = len(targets) + window_size
        returns = returns[:required_feature_len]
        input_vols = input_vols[:required_feature_len]
        
        if fit_stats:
            self.fit_normalization_stats(data, window_size)
        
        normalized_returns, normalized_input_vols = self.normalize_features(returns, input_vols)
        normalized_targets = self.normalize_targets(targets)
        
        return normalized_returns, normalized_input_vols, normalized_targets
    
    def preprocess_for_inference(self, prices: np.ndarray, 
                                window_size: int, 
                                input_stats: Tuple[float, float, float, float],
                                volumes: Optional[np.ndarray] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        returns = self.compute_log_returns(prices)
        input_vols = self.compute_input_volatility(returns)
        
        min_len = min(len(returns), len(input_vols))
        returns = returns[:min_len]
        input_vols = input_vols[:min_len]
        
        normalized_returns, normalized_input_vols = self.normalize_features(returns, input_vols, input_stats)
        
        if len(normalized_returns) < window_size:
            raise ValueError(f"Need at least {window_size} data points for inference")
            
        x_price = torch.tensor(normalized_returns[-window_size:], dtype=torch.float32).unsqueeze(0)
        x_volatility = torch.tensor(normalized_input_vols[-window_size:], dtype=torch.float32).unsqueeze(0)
        
        return x_price, x_volatility