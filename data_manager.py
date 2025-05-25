import logging
import torch
import pandas as pd
from typing import Tuple, Dict, Optional
from functools import lru_cache
import numpy as np

logger = logging.getLogger(__name__)

class DataManager:
    """DOD-inspired data cache for evolve.py optimization"""
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self._raw_data: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._processed_full: Optional[Tuple[torch.Tensor, torch.Tensor, float, float, torch.Tensor]] = None
        self._sequence_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        
    def _load_raw(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._raw_data is None:
            logger.info(f"Loading raw CSV: {self.csv_path}")
            df = pd.read_csv(self.csv_path)
            prices = torch.tensor(df['midprice'].values, dtype=torch.float32)
            rewards = torch.tensor(df['reward'].values, dtype=torch.float32)
            self._raw_data = (prices, rewards)
        return self._raw_data
    
    def _get_processed_full(self) -> Tuple[torch.Tensor, torch.Tensor, float, float, torch.Tensor]:
        if self._processed_full is None:
            prices, rewards = self._load_raw()
            
            log_returns = torch.log(prices[1:] / prices[:-1])  
            log_returns = torch.cat([torch.tensor([0.0]), log_returns])
            
            tmean, tstd = rewards.mean().item(), rewards.std().item()
            normalized_rewards = (rewards - tmean) / (tstd + 1e-7)
            
            self._processed_full = (log_returns, rewards, tmean, tstd, normalized_rewards)
        return self._processed_full
    
    def get_sequences(self, window_size: int, stride: int = 4) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """Get windowed sequences for given window_size"""
        cache_key = (window_size, stride)
        
        if cache_key not in self._sequence_cache:
            log_returns, raw_rewards, tmean, tstd, norm_rewards = self._get_processed_full()
            
            # Sliding window using as_strided (DOD: efficient memory access)
            num_seqs = (len(log_returns) - window_size) // stride + 1
            feature_seqs = torch.as_strided(
                log_returns, 
                (num_seqs, window_size),
                (log_returns.stride(0) * stride, log_returns.stride(0))
            )
            
            # Target alignment - predict reward AFTER the window
            potential_target_indices = torch.arange(num_seqs) * stride + window_size
            valid_mask = potential_target_indices < len(norm_rewards)
            
            feature_seqs = feature_seqs[valid_mask]
            target_indices = potential_target_indices[valid_mask]
            
            if len(feature_seqs) == 0:
                logger.warning(f"No valid sequences for window={window_size}, stride={stride}")
                return torch.empty((0, window_size)), torch.empty((0,)), tmean, tstd
            
            target_seqs = norm_rewards[target_indices]
            
            self._sequence_cache[cache_key] = (feature_seqs, target_seqs)
            logger.info(f"Cached sequences for window={window_size}: {feature_seqs.shape}")
        
        features, targets = self._sequence_cache[cache_key]
        _, _, tmean, tstd, _ = self._get_processed_full()
        return features.clone(), targets.clone(), tmean, tstd

# Global instance for evolve.py
_data_manager: Optional[DataManager] = None

def get_data_manager(csv_path: str) -> DataManager:
    global _data_manager
    if _data_manager is None or _data_manager.csv_path != csv_path:
        _data_manager = DataManager(csv_path)
    return _data_manager
