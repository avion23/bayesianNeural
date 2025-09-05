import torch
import numpy as np
from torch.utils.data import Dataset
from .preprocessing import BitcoinPreprocessor


class SinglePassDataset(Dataset):
    def __init__(
        self,
        data,
        window_size,
        stride = 1,
        gamma = 0.9983,
        horizon = 1710,
        target_stats = None,
        input_stats = None,
        preprocessor = None,
        config = None,
    ):
        if isinstance(data, np.ndarray):
            prices = data
        else:
            if "open" not in data.columns:
                raise ValueError("Data must contain 'open' column")
            prices = data["open"].values

        self.prices = prices
        self.window_size = window_size
        self.stride = stride

        if preprocessor is None:
            self.preprocessor = BitcoinPreprocessor(gamma=gamma, horizon=horizon)
        else:
            self.preprocessor = preprocessor

        min_required = window_size + self.preprocessor.horizon + 1
        if len(prices) < min_required:
            raise ValueError(
                f"Need at least {min_required} data points, got {len(prices)}"
            )

        normalized_returns, normalized_targets = (
            self.preprocessor.preprocess_for_training_from_prices(
                prices,
                window_size,
                fit_stats=(input_stats is None and target_stats is None),
            )
        )

        if len(normalized_returns) == 0 or len(normalized_targets) == 0:
            raise ValueError("No valid samples after preprocessing - insufficient data")

        if input_stats is None and target_stats is None:
            self.input_stats = self.preprocessor.input_stats
            self.target_median, self.target_iqr = self.preprocessor.target_stats
        else:
            self.input_stats = input_stats
            self.target_median, self.target_iqr = target_stats

        self.normalized_prices = (
            torch.from_numpy(normalized_returns).float().contiguous()
        )
        self.targets = torch.from_numpy(normalized_targets).float().contiguous()

        max_valid_idx = len(self.targets) - 1
        if max_valid_idx < 0:
            raise ValueError("No valid samples after preprocessing")
        self.valid_indices = list(range(0, len(self.targets), stride))

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        data_idx = self.valid_indices[idx]
        input_end_idx = data_idx + self.window_size

        price_sequence = self.normalized_prices[data_idx:input_end_idx]
        target = self.targets[data_idx]
        return price_sequence, target
