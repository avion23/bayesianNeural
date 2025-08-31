import torch
import pandas as pd
from torch.utils.data import Dataset
from typing import Tuple, Optional, Dict, Any
from .preprocessing import BitcoinPreprocessor

class SinglePassDataset(Dataset):
    def __init__(self, data: pd.DataFrame, window_size: int, stride: int = 1, 
                 gamma: float = 0.9983, horizon: int = 1710, 
                 target_stats: Optional[Tuple[float, float]] = None, 
                 input_stats: Optional[Tuple[float, float, float, float]] = None, 
                 preprocessor: Optional[BitcoinPreprocessor] = None,
                 config: Optional[Dict[str,Any]] = None):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")
        if 'open' not in data.columns:
            raise ValueError("Data must contain 'open' column")
            
        self.data = data.copy()
        self.window_size = window_size
        self.stride = stride
        
        if preprocessor is None:
            self.preprocessor = BitcoinPreprocessor(
                gamma=gamma, 
                horizon=horizon, 
                volatility_window=config.get('volatility_window', 60) if config else 60
            ) 
        else:
            self.preprocessor = preprocessor
        
        min_required = window_size + self.preprocessor.horizon + self.preprocessor.volatility_window + 1
        if len(data) < min_required:
            raise ValueError(f"Need at least {min_required} data points, got {len(data)}")
        
        normalized_returns, normalized_input_vols, normalized_targets = self.preprocessor.preprocess_for_training(
            data, window_size, fit_stats= (input_stats is None and target_stats is None)
        )

        if input_stats is None and target_stats is None:
            self.input_stats = self.preprocessor.input_stats
            self.target_median, self.target_iqr = self.preprocessor.target_stats
        else:
            self.input_stats = input_stats
            self.target_median, self.target_iqr = target_stats
        
        self.normalized_prices = torch.from_numpy(normalized_returns).float().contiguous()
        self.normalized_input_vols = torch.from_numpy(normalized_input_vols).float().contiguous()
        self.targets = torch.from_numpy(normalized_targets).float().contiguous()
        
        max_valid_idx = len(self.targets) - 1
        if max_valid_idx < 0:
            raise ValueError("No valid samples after preprocessing")
        self.valid_indices = list(range(0, len(self.targets), stride))
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data_idx = self.valid_indices[idx]
        input_end_idx = data_idx + self.window_size
        
        price_sequence = self.normalized_prices[data_idx:input_end_idx]
        volatility_sequence = self.normalized_input_vols[data_idx:input_end_idx]
        target = self.targets[data_idx]
        return price_sequence, volatility_sequence, target