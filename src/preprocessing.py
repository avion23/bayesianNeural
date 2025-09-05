import numpy as np
import torch
import hashlib
import os


class BitcoinPreprocessor:

    def __init__(self, gamma = 0.997, horizon = 1710):
        self.gamma = gamma
        self.horizon = horizon
        self.input_stats = None
        self.target_stats = None

    def compute_log_returns(self, prices: np.ndarray):
        if len(prices) < 2:
            return (
                np.zeros_like(prices[:-1], dtype=np.float32)
                if len(prices) > 0
                else np.array([], dtype=np.float32)
            )
        if np.any(prices <= 0):
            raise ValueError("All prices must be positive for log returns")

        return np.diff(np.log(prices))

    def _get_cache_key(self, returns: np.ndarray, window_size):
        data_hash = hashlib.md5(returns.tobytes()).hexdigest()[:8]
        return f"rewards_{data_hash}_{self.gamma:.6f}_{self.horizon}_{window_size}"
    
    def compute_delayed_rewards(
        self, returns: np.ndarray, window_size
    ):
        cache_dir = ".preprocessing_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = self._get_cache_key(returns, window_size)
        cache_file = os.path.join(cache_dir, f"{cache_key}.npy")
        
        if os.path.exists(cache_file):
            try:
                return np.load(cache_file)
            except:
                pass
        
        min_returns_len = window_size + 1 + self.horizon

        if len(returns) < min_returns_len:
            return np.array([], dtype=np.float32)

        n_samples = len(returns) - window_size - self.horizon

        if n_samples <= 0:
            return np.array([], dtype=np.float32)

        gamma_powers = self.gamma ** np.arange(self.horizon, dtype=np.float32)
        
        future_returns_matrix = np.lib.stride_tricks.as_strided(
            returns[window_size:],
            shape=(n_samples, self.horizon),
            strides=(returns.strides[0], returns.strides[0]),
            writeable=False
        )
        result = np.dot(future_returns_matrix, gamma_powers).astype(np.float32)
        
        try:
            np.save(cache_file, result)
        except IOError:
            pass
            
        return result

    def fit_normalization_stats(
        self, data, window_size
    ):
        if hasattr(data, 'columns') and "open" not in data.columns:
            raise ValueError("Data must contain 'open' column")

        prices = data["open"].values if hasattr(data, 'columns') else data
        returns = self.compute_log_returns(prices)
        targets = self.compute_delayed_rewards(returns, window_size)

        price_median = np.median(returns)
        price_iqr = np.percentile(returns, 75) - np.percentile(returns, 25) + 1e-8
        target_median = np.median(targets)
        target_iqr = np.percentile(targets, 75) - np.percentile(targets, 25) + 1e-8

        self.input_stats = (price_median, price_iqr)
        self.target_stats = (target_median, target_iqr)

        return self.input_stats, self.target_stats

    def normalize_features(
        self, returns: np.ndarray, input_stats = None
    ):
        if input_stats is None:
            if self.input_stats is None:
                raise ValueError("Must fit statistics first or provide input_stats")
            input_stats = self.input_stats

        price_median, price_iqr = input_stats

        normalized_returns = (returns - price_median) / (price_iqr + 1e-8)

        return normalized_returns

    def normalize_targets(
        self, targets: np.ndarray, target_stats = None
    ):
        if target_stats is None:
            if self.target_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self.target_stats

        target_median, target_iqr = target_stats
        return (targets - target_median) / (target_iqr + 1e-8)

    def denormalize_prediction(
        self, normalized_pred, target_stats = None
    ):
        if target_stats is None:
            if self.target_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self.target_stats

        target_median, target_iqr = target_stats
        return normalized_pred * target_iqr + target_median

    def _get_preprocessing_cache_key(self, data, window_size, fit_stats: bool):
        prices = data["open"].values if hasattr(data, 'columns') else data
        data_hash = hashlib.md5(prices.tobytes()).hexdigest()[:8]
        return f"preproc_{data_hash}_{self.gamma:.6f}_{self.horizon}_{window_size}_{fit_stats}"

    def preprocess_for_training_from_prices(
        self, prices, window_size, fit_stats: bool = True
    ):
        cache_dir = ".preprocessing_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = f"preproc_{hashlib.md5(prices.tobytes()).hexdigest()[:8]}_{self.gamma:.6f}_{self.horizon}_{window_size}_{fit_stats}"
        cache_file = os.path.join(cache_dir, f"{cache_key}.npz")
        
        if os.path.exists(cache_file):
            try:
                cached = np.load(cache_file)
                if fit_stats and 'input_median' in cached:
                    self.input_stats = (float(cached['input_median']), float(cached['input_iqr']))
                    self.target_stats = (float(cached['target_median']), float(cached['target_iqr']))
                return cached['returns'], cached['targets']
            except:
                pass
        
        min_required = window_size + self.horizon + 1
        if len(prices) < min_required:
            raise ValueError(
                f"Need at least {min_required} data points for training (window_size + horizon + 1), got {len(prices)}"
            )

        returns = self.compute_log_returns(prices)
        targets = self.compute_delayed_rewards(returns, window_size)

        if len(targets) == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        required_feature_len = len(targets) + window_size - 1
        returns = returns[:required_feature_len]

        if fit_stats:
            returns = self.compute_log_returns(prices)
            targets = self.compute_delayed_rewards(returns, window_size)
            price_median = np.median(returns)
            price_iqr = np.percentile(returns, 75) - np.percentile(returns, 25) + 1e-8
            target_median = np.median(targets)
            target_iqr = np.percentile(targets, 75) - np.percentile(targets, 25) + 1e-8
            self.input_stats = (price_median, price_iqr)
            self.target_stats = (target_median, target_iqr)

        normalized_returns = self.normalize_features(returns)
        normalized_targets = self.normalize_targets(targets)

        try:
            if fit_stats:
                np.savez(cache_file, 
                        returns=normalized_returns, 
                        targets=normalized_targets,
                        input_median=self.input_stats[0],
                        input_iqr=self.input_stats[1],
                        target_median=self.target_stats[0],
                        target_iqr=self.target_stats[1])
            else:
                np.savez(cache_file, returns=normalized_returns, targets=normalized_targets)
        except IOError:
            pass

        return normalized_returns, normalized_targets

    def preprocess_for_training(
        self, data, window_size, fit_stats: bool = True
    ):
        # Check high-level cache first
        cache_dir = ".preprocessing_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = self._get_preprocessing_cache_key(data, window_size, fit_stats)
        cache_file = os.path.join(cache_dir, f"{cache_key}.npz")
        
        if os.path.exists(cache_file):
            try:
                cached = np.load(cache_file)
                if fit_stats and 'input_median' in cached:
                    self.input_stats = (float(cached['input_median']), float(cached['input_iqr']))
                    self.target_stats = (float(cached['target_median']), float(cached['target_iqr']))
                return cached['returns'], cached['targets']
            except:
                pass
        min_required = window_size + self.horizon + 1
        if len(data) < min_required:
            raise ValueError(
                f"Need at least {min_required} data points for training (window_size + horizon + 1), got {len(data)}"
            )

        returns = self.compute_log_returns(data["open"].values)
        targets = self.compute_delayed_rewards(returns, window_size)

        if len(targets) == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        required_feature_len = len(targets) + window_size - 1
        returns = returns[:required_feature_len]

        if fit_stats:
            self.fit_normalization_stats(data, window_size)

        normalized_returns = self.normalize_features(returns)
        normalized_targets = self.normalize_targets(targets)

        # Cache the complete preprocessing result
        try:
            if fit_stats:
                np.savez(cache_file, 
                        returns=normalized_returns, 
                        targets=normalized_targets,
                        input_median=self.input_stats[0],
                        input_iqr=self.input_stats[1],
                        target_median=self.target_stats[0],
                        target_iqr=self.target_stats[1])
            else:
                np.savez(cache_file, returns=normalized_returns, targets=normalized_targets)
        except IOError:
            pass

        return normalized_returns, normalized_targets

    def preprocess_for_inference(
        self, prices: np.ndarray, window_size, input_stats
    ):
        returns = self.compute_log_returns(prices)

        normalized_returns = self.normalize_features(returns, input_stats)

        if len(normalized_returns) < window_size:
            raise ValueError(f"Need at least {window_size} data points for inference")

        x_price = torch.tensor(
            normalized_returns[-window_size:], dtype=torch.float32
        ).unsqueeze(0)

        return x_price
