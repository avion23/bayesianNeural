import numpy as np
import pandas as pd
import torch
from typing import Tuple, Optional
import logging
logger = logging.getLogger(__name__)
class BitcoinPreprocessor:
    
    def __init__(self, gamma: float = 0.997, horizon: int = 1710):
        self.gamma = gamma
        self.horizon = horizon
        self.input_stats = None
        self.target_stats = None
        
    def compute_log_returns(self, prices: np.ndarray) -> np.ndarray:
        if len(prices) < 2:
            raise ValueError("Need at least 2 price points")
        if np.any(prices <= 0):
            raise ValueError("All prices must be positive")
            
        return np.diff(np.log(prices))
    
    def compute_log_volumes(self, volumes: np.ndarray) -> np.ndarray:
        if np.any(volumes < 0):
            raise ValueError("All volumes must be non-negative")
            
        return np.log1p(volumes)
    
    def compute_delayed_rewards(self, returns: np.ndarray, window_size: int) -> np.ndarray:
        n_samples = int(len(returns) - window_size - self.horizon)
        if n_samples <= 0:
            return np.array([])
        
        import torch
        import torch.nn.functional as F
        
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        future_returns = torch.from_numpy(returns[window_size:]).float().to(device)
        gamma_powers = (self.gamma ** torch.arange(self.horizon, device=device).float()).flip(0)

        future_returns = future_returns.view(1, 1, -1)
        kernel = gamma_powers.view(1, 1, -1)
        
        targets_tensor = F.conv1d(future_returns, kernel, padding=0).squeeze()
        
        return targets_tensor[:n_samples].cpu().numpy()
    
    def compute_volatility_targets(self, returns: np.ndarray, window_size: int, vol_horizon: int = 60) -> np.ndarray:
        """Compute realized volatility over next vol_horizon minutes as auxiliary target"""
        
        n_samples = int(len(returns) - window_size - self.horizon)
        if n_samples <= 0:
            return np.array([])
        
        if vol_horizon <= 0:
            return np.zeros(n_samples)
        
        start_idx = window_size
        end_idx = min(len(returns), start_idx + n_samples + vol_horizon)
        
        if end_idx - start_idx < vol_horizon:
            return np.zeros(n_samples)
        
        future_returns = returns[start_idx:end_idx]
        
        from scipy.ndimage import uniform_filter1d
        mean_window = uniform_filter1d(future_returns.astype(np.float64), size=vol_horizon, mode='constant')
        sq_window = uniform_filter1d(future_returns.astype(np.float64)**2, size=vol_horizon, mode='constant')
        
        var_window = sq_window - mean_window**2
        std_window = np.sqrt(np.maximum(var_window, 0))
        
        vol_targets = std_window[:n_samples]
        
        return vol_targets
    
    def fit_normalization_stats(self, data: pd.DataFrame, window_size: int) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        if 'open' not in data.columns or 'volume' not in data.columns:
            raise ValueError("Data must contain 'open' and 'volume' columns")
            
        returns = self.compute_log_returns(data['open'].values)
        log_volumes = self.compute_log_volumes(data['volume'].values[1:])
        targets = self.compute_delayed_rewards(returns, window_size)
        
        
        volatility_targets = self.compute_volatility_targets(returns, window_size)
        
        
        price_median, price_iqr = np.median(returns), np.percentile(returns, 75) - np.percentile(returns, 25)
        volume_median, volume_iqr = np.median(log_volumes), np.percentile(log_volumes, 75) - np.percentile(log_volumes, 25)
        target_median, target_iqr = np.median(targets), np.percentile(targets, 75) - np.percentile(targets, 25)
        vol_median, vol_iqr = np.median(volatility_targets), np.percentile(volatility_targets, 75) - np.percentile(volatility_targets, 25)
        
        self.input_stats = (price_median, price_iqr, volume_median, volume_iqr)
        self.target_stats = (target_median, target_iqr)
        self.volatility_stats = (vol_median, vol_iqr)
        
        return self.input_stats, self.target_stats
    
    def normalize_features(self, returns: np.ndarray, log_volumes: np.ndarray,
                          input_stats: Optional[Tuple[float, float, float, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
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
        if target_stats is None:
            if self.target_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self.target_stats
            
        target_mean, target_std = target_stats
        return (targets - target_mean) / (target_std + 1e-8)
    
    def denormalize_prediction(self, normalized_pred: float,
                              target_stats: Optional[Tuple[float, float]] = None) -> float:
        if target_stats is None:
            if self.target_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self.target_stats
            
        target_mean, target_std = target_stats
        return normalized_pred * target_std + target_mean
    
    def normalize_volatility_targets(self, vol_targets: np.ndarray) -> np.ndarray:
        """Normalize volatility targets using robust scaling"""
        if not hasattr(self, 'volatility_stats') or self.volatility_stats is None:
            raise ValueError("Must fit volatility statistics first")
        
        vol_median, vol_iqr = self.volatility_stats
        return (vol_targets - vol_median) / (vol_iqr + 1e-8)
    
    def preprocess_for_training(self, data: pd.DataFrame, window_size: int,
                               fit_stats: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        min_required = window_size + max(self.horizon, 60) + 1  
        if len(data) < min_required:
            raise ValueError(f"Need at least {min_required} data points")
        
        returns = self.compute_log_returns(data['open'].values)
        
        log_volumes = self.compute_log_volumes(data['volume'].values[:-1])  
        
        
        min_len = min(len(returns), len(log_volumes))
        returns = returns[:min_len]
        log_volumes = log_volumes[:min_len]
        
        targets = self.compute_delayed_rewards(returns, window_size)
        vol_targets = self.compute_volatility_targets(returns, window_size)
        
        
        input_len = len(targets)
        returns = returns[:input_len + window_size]
        log_volumes = log_volumes[:input_len + window_size]
        
        if fit_stats:
            self.fit_normalization_stats(data, window_size)
        
        normalized_returns, normalized_volumes = self.normalize_features(returns, log_volumes)
        normalized_targets = self.normalize_targets(targets)
        normalized_vol_targets = self.normalize_volatility_targets(vol_targets)
        
        
        normalized_returns = normalized_returns[:input_len + window_size]
        normalized_volumes = normalized_volumes[:input_len + window_size]
        
        return normalized_returns, normalized_volumes, normalized_targets, normalized_vol_targets
    
    def preprocess_for_inference(self, prices: np.ndarray, volumes: np.ndarray,
                                window_size: int, input_stats: Tuple[float, float, float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        returns = self.compute_log_returns(prices)
        
        log_volumes = self.compute_log_volumes(volumes[:-1])  
        
        
        min_len = min(len(returns), len(log_volumes))
        returns = returns[:min_len]
        log_volumes = log_volumes[:min_len]
        
        normalized_returns, normalized_volumes = self.normalize_features(returns, log_volumes, input_stats)
        
        if len(normalized_returns) < window_size:
            raise ValueError(f"Need at least {window_size} data points for inference")
            
        x_price = torch.tensor(normalized_returns[-window_size:], dtype=torch.float32).unsqueeze(0)
        x_volume = torch.tensor(normalized_volumes[-window_size:], dtype=torch.float32).unsqueeze(0)
        
        return x_price, x_volume