import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from .preprocessing import BitcoinPreprocessor
class SinglePassDataset(Dataset):
    def __init__(self, data, window_size, stride=1, gamma=0.9983, horizon=1710, 
                 target_stats=None, input_stats=None, preprocessor=None):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")
        if 'open' not in data.columns or 'volume' not in data.columns:
            raise ValueError("Data must contain 'open' and 'volume' columns")
            
        self.data = data.copy()
        self.window_size = window_size
        self.stride = stride
        
        if preprocessor is None:
            self.preprocessor = BitcoinPreprocessor(gamma=gamma, horizon=horizon)
        else:
            self.preprocessor = preprocessor
        
        if len(data) < window_size + 50:
            raise ValueError(f"Need at least {window_size + 50} data points, got {len(data)}")
        
        if input_stats is None and target_stats is None:
            normalized_returns, normalized_volumes, normalized_targets, normalized_vol_targets = self.preprocessor.preprocess_for_training(
                data, window_size, fit_stats=True
            )
            self.input_stats = self.preprocessor.input_stats
            self.target_mean, self.target_std = self.preprocessor.target_stats
            self.vol_stats = self.preprocessor.volatility_stats
        else:
            self.preprocessor.input_stats = input_stats
            self.preprocessor.target_stats = target_stats
            if hasattr(self.preprocessor, 'volatility_stats'):
                self.vol_stats = self.preprocessor.volatility_stats
            normalized_returns, normalized_volumes, normalized_targets, normalized_vol_targets = self.preprocessor.preprocess_for_training(
                data, window_size, fit_stats=False
            )
            self.input_stats = input_stats
            self.target_mean, self.target_std = target_stats
        
        self.normalized_prices = normalized_returns
        self.normalized_volumes = normalized_volumes
        self.targets = normalized_targets
        self.vol_targets = normalized_vol_targets
        
        
        max_valid_idx = len(self.targets) - 1
        if max_valid_idx < 0:
            raise ValueError("No valid samples after preprocessing")
        self.valid_indices = list(range(0, len(self.targets), stride))
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        data_idx = self.valid_indices[idx]
        input_start_idx = data_idx
        input_end_idx = data_idx + self.window_size
        target_idx = data_idx
        
        price_sequence = torch.tensor(self.normalized_prices[input_start_idx:input_end_idx], dtype=torch.float32)
        volume_sequence = torch.tensor(self.normalized_volumes[input_start_idx:input_end_idx], dtype=torch.float32)
        target = torch.tensor(self.targets[target_idx], dtype=torch.float32)
        vol_target = torch.tensor(self.vol_targets[target_idx], dtype=torch.float32)
        return price_sequence, volume_sequence, target, vol_target