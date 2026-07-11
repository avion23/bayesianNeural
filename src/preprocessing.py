import numpy as np
import torch
import hashlib
import os
import polars as pl
from dataclasses import dataclass, field
from typing import Optional, Tuple

from src.features import compute_reversal_features


# ---------------------------------------------------------------------------
# Frozen dataclasses for immutable pipeline state
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NormalizationStats:
    """Immutable normalization statistics (median / IQR)."""
    median: np.ndarray
    iqr: np.ndarray

    def __post_init__(self):
        # Deep-copy arrays so external references can't corrupt internal state
        object.__setattr__(self, 'median', np.array(self.median, copy=True))
        object.__setattr__(self, 'iqr', np.array(self.iqr, copy=True))

    @classmethod
    def from_arrays(cls, median: np.ndarray, iqr: np.ndarray) -> "NormalizationStats":
        return cls(median=np.asarray(median, dtype=np.float32),
                   iqr=np.asarray(iqr, dtype=np.float32))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.median) / (self.iqr + 1e-8)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        return x * self.iqr + self.median


@dataclass(frozen=True)
class TargetNormalizationStats:
    """Immutable target normalization statistics."""
    median: float
    iqr: float

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.median) / (self.iqr + 1e-8)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        return x * self.iqr + self.median


@dataclass(frozen=True)
class PreprocessingResult:
    """Immutable result from preprocessing pipeline.

    Supports tuple unpacking for backward compatibility:
        features, targets = result
    """
    features: np.ndarray
    targets: np.ndarray
    input_stats: Optional[NormalizationStats] = None
    target_stats: Optional[TargetNormalizationStats] = None
    skip_mask: Optional[np.ndarray] = field(default=None, repr=False)
    magnitude_mask: Optional[np.ndarray] = field(default=None, repr=False)

    def __iter__(self):
        """Backward-compat: allows `x, y = result`."""
        return iter((self.features, self.targets))

    def __getitem__(self, idx):
        """Backward-compat: allows indexing like a tuple."""
        if idx == 0:
            return self.features
        if idx == 1:
            return self.targets
        raise IndexError(f"PreprocessingResult index {idx} out of range (0-1)")

    def __len__(self):
        return 2


def detect_gaps(timestamps, expected_interval_ms=60000, max_gap_multiplier=5):
    """Detect gaps in timestamp series. Returns boolean mask (True = gap before this row)."""
    ts = np.array(timestamps, dtype=np.int64)
    diffs = np.diff(ts)
    threshold = expected_interval_ms * max_gap_multiplier
    gaps = np.zeros(len(ts), dtype=bool)
    gaps[1:] = diffs > threshold
    return gaps


def clip_returns(returns, sigma_clip=10.0):
    """Clip extreme values in returns using robust sigma clipping. Modifies in-place."""
    median = np.median(returns, axis=0)
    mad = np.median(np.abs(returns - median), axis=0) * 1.4826  # MAD to sigma
    mad = np.maximum(mad, 1e-10)
    z_scores = np.abs((returns - median) / mad)
    mask = z_scores > sigma_clip
    clipped = np.sum(mask)
    if clipped > 0:
        print(f"clip_returns: clipped {clipped} values ({clipped/returns.size*100:.2f}%)")
    np.clip(returns, median - sigma_clip * mad, median + sigma_clip * mad, out=returns)
    return returns


PRICE_COLUMN_TO_INDEX = {"open": 0, "high": 1, "low": 2, "close": 3}


class BitcoinPreprocessor:

    def __init__(
        self,
        gamma=0.997,
        horizon=1710,
        target_mode="delayed_reward",
        target_price_col="close",
        use_enhanced_features=False,
    ):
        self.gamma = gamma
        self.horizon = horizon
        self.target_mode = target_mode
        self.target_price_col = target_price_col
        self.use_enhanced_features = use_enhanced_features
        self._norm_stats: Optional[Tuple[NormalizationStats, TargetNormalizationStats]] = None
        self._skip_mask: Optional[np.ndarray] = None
        self._magnitude_mask: Optional[np.ndarray] = None
        self._return_clip_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if target_mode not in {"delayed_reward", "forward_return", "direction", "reversal", "magnitude_reversal", "volatility"}:
            raise ValueError("target_mode must be 'delayed_reward', 'forward_return', 'direction', 'reversal', 'magnitude_reversal', or 'volatility'")
        if target_price_col not in PRICE_COLUMN_TO_INDEX:
            raise ValueError(
                "target_price_col must be one of "
                f"{sorted(PRICE_COLUMN_TO_INDEX)}"
            )
        self.target_price_idx = PRICE_COLUMN_TO_INDEX[target_price_col]

    # Backward-compat properties: delegate to _norm_stats
    @property
    def input_stats(self):
        if self._norm_stats is None:
            return None
        ns = self._norm_stats[0]
        return (ns.median, ns.iqr)

    @input_stats.setter
    def input_stats(self, value):
        if value is None:
            self._norm_stats = None
        else:
            median, iqr = value
            if self._norm_stats is None or self._norm_stats[1] is None:
                self._norm_stats = (
                    NormalizationStats(median, iqr),
                    TargetNormalizationStats(0.0, 1.0),
                )
            else:
                self._norm_stats = (
                    NormalizationStats(median, iqr),
                    self._norm_stats[1],
                )

    @property
    def target_stats(self):
        if self._norm_stats is None:
            return None
        ts = self._norm_stats[1]
        return (ts.median, ts.iqr)

    @target_stats.setter
    def target_stats(self, value):
        if value is None:
            self._norm_stats = None
        else:
            median, iqr = value
            if self._norm_stats is None or self._norm_stats[0] is None:
                self._norm_stats = (
                    NormalizationStats(np.zeros(1), np.ones(1)),
                    TargetNormalizationStats(median, iqr),
                )
            else:
                self._norm_stats = (
                    self._norm_stats[0],
                    TargetNormalizationStats(median, iqr),
                )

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
    
    def compute_log_returns_ohlcv(self, data: np.ndarray, fit_clip: bool = False):
        if data.shape[0] < 2:
            return np.zeros((0, data.shape[1]), dtype=np.float32)

        data_clean = data.copy()
        volume_col = 4
        if data.shape[1] > volume_col:
            volume_mask = data_clean[:, volume_col] <= 0
            if np.any(volume_mask):
                for i in range(len(data_clean)):
                    if data_clean[i, volume_col] <= 0:
                        if i > 0 and data_clean[i-1, volume_col] > 0:
                            data_clean[i, volume_col] = data_clean[i-1, volume_col]
                        else:
                            data_clean[i, volume_col] = 1e-8

        ohlc_data = data_clean[:, :4] if data_clean.shape[1] >= 4 else data_clean
        if np.any(ohlc_data <= 0):
            raise ValueError("OHLC values must be positive for log returns")

        returns = np.diff(np.log(data_clean), axis=0).astype(np.float32)

        if fit_clip or self._return_clip_bounds is None:
            median = np.median(returns, axis=0)
            mad = np.median(np.abs(returns - median), axis=0) * 1.4826
            mad = np.maximum(mad, 1e-10)
            lower = median - 10.0 * mad
            upper = median + 10.0 * mad
            if returns.shape[1] > volume_col:
                lower[volume_col], upper[volume_col] = np.percentile(
                    returns[:, volume_col], [1, 99]
                )
            if fit_clip:
                self._return_clip_bounds = (lower.copy(), upper.copy())
        else:
            lower, upper = self._return_clip_bounds
        np.clip(returns, lower, upper, out=returns)

        return returns

    def compute_target_returns(self, data: np.ndarray) -> np.ndarray:
        """Compute observed, unclipped returns used to construct targets.

        Clipping is feature preprocessing. Clipping future returns would alter
        the economic outcome the model is asked to predict.
        """
        prices = np.asarray(data)[:, self.target_price_idx]
        return self.compute_log_returns(prices).astype(np.float32)

    def compute_enhanced_features(self, ohlcv_returns):
        """Compute OHLCV log returns + reversal features.
        
        Args:
            ohlcv_returns: (T, 5) array of OHLCV log returns
        Returns:
            (T, 17) array: 5 original + 12 reversal features
        """
        base_features = ohlcv_returns  # already (T, 5)
        reversal_features = compute_reversal_features(ohlcv_returns)
        return np.hstack([base_features, reversal_features])

    def _append_lag1_return(self, ohlcv_returns: np.ndarray) -> np.ndarray:
        """Append an explicit lag-1 close-return column to OHLCV returns.

        BTC 1-min returns have ~-0.67 lag-1 autocorrelation (bid-ask bounce),
        the strongest single predictor of the next return. Surfacing it as a
        dedicated column lets the model weight it directly instead of having to
        recover it from the window.

        Per-timestep, causal (no lookahead):
            lag1_ret[t] = close_ret[t-1]
            lag1_ret[0] = 0.0  (no preceding bar)

        Because lag1_ret[t] only ever reads index t-1, the value at the last
        feature timestep t reads close_ret[t-1], which lies strictly inside the
        feature window — it never touches the target region that starts at t+1.

        Args:
            ohlcv_returns: (T, 5) OHLCV log returns
        Returns:
            (T, 6) array: OHLCV returns + lag1 close return
        """
        close = ohlcv_returns[:, self.target_price_idx].astype(np.float32)
        lag1 = np.zeros_like(close)
        lag1[1:] = close[:-1]
        return np.hstack([ohlcv_returns.astype(np.float32), lag1.reshape(-1, 1)])

    def _get_cache_key(self, returns: np.ndarray, window_size):
        returns_view = np.ascontiguousarray(returns)
        data_hash = hashlib.blake2b(returns_view.view(np.uint8), digest_size=8).hexdigest()
        return (
            f"rewards_{self.target_mode}_{self.target_price_col}_{data_hash}_"
            f"{self.gamma:.6f}_{self.horizon}_{window_size}"
        )
    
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
            except (IOError, OSError, ValueError) as e:
                print(f"Warning: Failed to load cache file {cache_file}: {e}")
                # Remove corrupted cache file
                try:
                    os.remove(cache_file)
                except OSError:
                    pass
        
        min_returns_len = window_size + self.horizon

        if len(returns) < min_returns_len:
            return np.array([], dtype=np.float32)

        n_samples = len(returns) - window_size - self.horizon + 1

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
        except (IOError, OSError) as e:
            print(f"Warning: Failed to save cache file {cache_file}: {e}")
            
        return result

    def compute_forward_returns(self, returns: np.ndarray, window_size):
        min_returns_len = window_size + self.horizon
        if len(returns) < min_returns_len:
            return np.array([], dtype=np.float32)

        n_samples = len(returns) - window_size - self.horizon + 1
        if n_samples <= 0:
            return np.array([], dtype=np.float32)

        future_returns_matrix = np.lib.stride_tricks.as_strided(
            returns[window_size:],
            shape=(n_samples, self.horizon),
            strides=(returns.strides[0], returns.strides[0]),
            writeable=False,
        )
        return future_returns_matrix.sum(axis=1).astype(np.float32)

    def compute_direction_targets(self, close_returns, window_size):
        """Binary classification: 1 if cumulative horizon return > 0, else 0.
        
        Args:
            close_returns: 1D array of close-to-close log returns
            window_size: input window size (for alignment)
        Returns:
            1D float32 array of binary targets, aligned with windows
        """
        n = len(close_returns) - window_size - self.horizon + 1
        if n <= 0:
            return np.array([], dtype=np.float32)
        future = np.lib.stride_tricks.sliding_window_view(
            close_returns[window_size:], self.horizon
        )[:n]
        return (future.sum(axis=1) > 0).astype(np.float32)


    def compute_reversal_targets(self, close_returns, window_size, horizon=None):
        """Binary classification: 1 if price reverses direction within next `horizon` bars.
        
        Reversal = sign of cumulative future return opposes sign of current bar's return.
        Bars with near-zero current return (|r| < 1e-10) are marked with target=-1 (skip).
        
        Args:
            close_returns: 1D array of close-to-close log returns
            window_size: input window size
            horizon: how many future bars to check for reversal
        Returns:
            1D float32 array: 0/1 for reversal, -1 for skip
        """
        horizon = self.horizon if horizon is None else horizon
        n = len(close_returns) - window_size - horizon + 1
        if n <= 0:
            return np.array([], dtype=np.float32)
        
        current_returns = close_returns[window_size - 1 : window_size - 1 + n]
        
        # Build future cumulative returns using stride tricks
        future_matrix = np.lib.stride_tricks.as_strided(
            close_returns[window_size:],
            shape=(n, horizon),
            strides=(close_returns.strides[0], close_returns.strides[0]),
        )
        future_cumulative = future_matrix.sum(axis=1)
        
        # Reversal: sign mismatch
        reversal = (np.sign(current_returns) * np.sign(future_cumulative) < 0).astype(np.float32)
        
        # Mask near-zero current moves
        tiny_mask = np.abs(current_returns) < 1e-10
        reversal[tiny_mask] = -1.0
        
        return reversal


    def compute_magnitude_reversal_targets(self, close_returns, window_size, horizon=None, move_threshold_sigma=1.0):
        """Predict reversal magnitude conditional on large moves.
        
        For each bar where |current_return| > threshold, the target is the
        cumulative return over the following horizon.
        For bars below threshold:
            target = 0, mask = False
        
        Args:
            close_returns: 1D array of close-to-close log returns
            window_size: input window size
            horizon: future bars
            move_threshold_sigma: threshold in units of return std
        Returns:
            (targets, mask) both 1D float32
        """
        horizon = self.horizon if horizon is None else horizon
        n = len(close_returns) - window_size - horizon + 1
        if n <= 0:
            return np.array([], dtype=np.float32), np.array([], dtype=bool)
        
        current_returns = close_returns[window_size - 1 : window_size - 1 + n]
        
        sigma = np.std(current_returns)
        threshold = move_threshold_sigma * sigma
        
        future_matrix = np.lib.stride_tricks.sliding_window_view(
            close_returns[window_size:], horizon
        )[:n]
        targets = future_matrix.sum(axis=1)
        mask = np.abs(current_returns) > threshold
        
        return targets.astype(np.float32), mask

    def compute_volatility_targets(self, returns: np.ndarray, window_size):
        """Realized variance of next `horizon` close returns.
        
        Volatility (variance) is autocorrelated and predictable even when
        direction is not. This is the GLM-recommended target for 1-min data.
        
        Args:
            returns: 1D array of close-to-close log returns
            window_size: input window size
        Returns:
            1D float32 array of realized variance targets
        """
        n = len(returns) - window_size - self.horizon + 1
        if n <= 0:
            return np.array([], dtype=np.float32)
        
        # Future returns matrix: (n, horizon)
        future_matrix = np.lib.stride_tricks.as_strided(
            returns[window_size:window_size + n + self.horizon],
            shape=(n, self.horizon),
            strides=(returns.strides[0], returns.strides[0]),
            writeable=False,
        )
        # Realized variance = mean of squared future returns
        realized_var = np.mean(future_matrix ** 2, axis=1).astype(np.float32)
        return realized_var

    def compute_targets(self, returns: np.ndarray, window_size):
        """Compute targets for the configured mode.

        Returns:
            np.ndarray of target values.
        """
        if self.target_mode == "forward_return":
            return self.compute_forward_returns(returns, window_size)
        elif self.target_mode == "direction":
            return self.compute_direction_targets(returns, window_size)
        elif self.target_mode == "reversal":
            return self.compute_reversal_targets(returns, window_size, self.horizon)
        elif self.target_mode == "magnitude_reversal":
            targets, _mask = self.compute_magnitude_reversal_targets(returns, window_size, self.horizon)
            return targets
        elif self.target_mode == "volatility":
            return self.compute_volatility_targets(returns, window_size)
        return self.compute_delayed_rewards(returns, window_size)

    def compute_target_masks(self, returns: np.ndarray, window_size):
        """Compute skip/magnitude masks for target filtering.

        Returns:
            (skip_mask, magnitude_mask) tuple. Unused masks are None.
        """
        if self.target_mode == "reversal":
            targets = self.compute_reversal_targets(returns, window_size, self.horizon)
            return (targets == -1.0, None)
        elif self.target_mode == "magnitude_reversal":
            _targets, mag_mask = self.compute_magnitude_reversal_targets(
                returns, window_size, self.horizon
            )
            return (None, mag_mask)
        return (None, None)

    def fit_normalization_stats(
        self, data, window_size
    ) -> Tuple[NormalizationStats, TargetNormalizationStats]:
        """Compute normalization statistics from data.

        Returns:
            (input_stats, target_stats) as frozen dataclasses.
            Also stores them on self for backward compatibility.
        """
        if hasattr(data, 'columns'):
            required_cols = ["open","high","low","close","volume"]
            if not all(c in data.columns for c in required_cols):
                raise ValueError("Data must contain OHLCV columns")
            features = data[required_cols].to_numpy()
        else:
            features = data
        
        target_returns = self.compute_target_returns(features)
        returns = self.compute_log_returns_ohlcv(features, fit_clip=True)
        targets = self.compute_targets(target_returns, window_size)

        return self._fit_stats_from_returns(returns, targets)

    def _fit_stats_from_returns(self, returns, targets):
        """Fit normalization from already clipped returns without recomputing them."""

        # Match the feature columns produced by preprocess_for_training:
        # the non-enhanced path appends a lag-1 close-return column.
        if not self.use_enhanced_features:
            returns = self._append_lag1_return(returns)

        med = np.median(returns, axis=0)
        iqr = (
            np.percentile(returns, 75, axis=0)
            - np.percentile(returns, 25, axis=0)
            + 1e-8
        )
        t_med = 0.0 if self.target_mode in ("delayed_reward", "forward_return", "direction", "reversal", "magnitude_reversal") else float(np.median(targets))
        t_iqr = 1.0 if self.target_mode in ("direction", "reversal", "magnitude_reversal") else float(np.percentile(targets, 75) - np.percentile(targets, 25) + 1e-8)

        input_stats = NormalizationStats.from_arrays(med, iqr)
        target_stats = TargetNormalizationStats(median=t_med, iqr=t_iqr)

        # Store for backward compatibility
        self._norm_stats = (input_stats, target_stats)

        return input_stats, target_stats

    def fit_preprocess_for_training(self, data, window_size):
        """Fit train-only statistics and transform with one OHLCV return pass.

        This is equivalent to ``fit_normalization_stats`` followed by
        ``preprocess_for_training(..., fit_stats=False)`` but avoids converting
        OHLCV and calculating/clipping log returns twice.
        """
        required = window_size + self.horizon + 1
        if len(data) < required:
            raise ValueError(f"Need at least {required} data points")
        if hasattr(data, "columns"):
            columns = ["open", "high", "low", "close", "volume"]
            if not all(c in data.columns for c in columns):
                raise ValueError("Data must contain OHLCV columns")
            features = data[columns].to_numpy()
        else:
            features = data

        target_returns = self.compute_target_returns(features)
        returns = self.compute_log_returns_ohlcv(features, fit_clip=True)
        targets = self.compute_targets(target_returns, window_size)
        skip_mask, magnitude_mask = self.compute_target_masks(
            target_returns, window_size
        )
        input_stats, target_stats = self._fit_stats_from_returns(returns, targets)

        needed = len(targets) + window_size - 1
        transformed = returns[:needed]
        if self.use_enhanced_features:
            normalized = self.compute_enhanced_features(transformed).astype(np.float32)
        else:
            transformed = self._append_lag1_return(transformed)
            normalized = self.normalize_features(transformed, input_stats)
        return PreprocessingResult(
            features=normalized,
            targets=self.normalize_targets(targets, target_stats),
            input_stats=input_stats,
            target_stats=target_stats,
            skip_mask=skip_mask,
            magnitude_mask=magnitude_mask,
        )

    def normalize_features(
        self, returns: np.ndarray, input_stats=None
    ):
        if input_stats is None:
            if self._norm_stats is None:
                raise ValueError("Must fit statistics first or provide input_stats")
            input_stats = self._norm_stats[0]
        elif isinstance(input_stats, tuple):
            input_stats = NormalizationStats(input_stats[0], input_stats[1])

        return input_stats.normalize(returns)

    def normalize_targets(
        self, targets: np.ndarray, target_stats=None
    ):
        if target_stats is None:
            if self._norm_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self._norm_stats[1]
        elif isinstance(target_stats, tuple):
            target_stats = TargetNormalizationStats(target_stats[0], target_stats[1])

        return target_stats.normalize(targets)

    def denormalize_prediction(
        self, normalized_pred, target_stats=None
    ):
        if target_stats is None:
            if self._norm_stats is None:
                raise ValueError("Must fit statistics first or provide target_stats")
            target_stats = self._norm_stats[1]
        elif isinstance(target_stats, tuple):
            target_stats = TargetNormalizationStats(target_stats[0], target_stats[1])

        return target_stats.denormalize(normalized_pred)

    def _get_preprocessing_cache_key(self, data, window_size, fit_stats: bool):
        if hasattr(data, "columns"):
            columns = [c for c in ("open", "high", "low", "close", "volume") if c in data.columns]
            values = data.select(columns).to_numpy() if hasattr(data, "select") else data[columns].to_numpy()
        else:
            values = np.asarray(data)
        values = np.ascontiguousarray(values)
        data_hash = hashlib.blake2b(values.view(np.uint8), digest_size=8).hexdigest()
        return (
            f"preproc_v4_{data_hash}_{self.target_mode}_{self.target_price_col}_"
            f"{self.gamma:.6f}_{self.horizon}_{window_size}_{fit_stats}"
        )

    def preprocess_for_training_from_prices(
        self, prices, window_size, fit_stats: bool = True
    ):
        cache_dir = ".preprocessing_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = f"preproc_v3_{hashlib.md5(prices.tobytes()).hexdigest()[:8]}_{self.target_mode}_{self.gamma:.6f}_{self.horizon}_{window_size}_{fit_stats}"
        cache_file = os.path.join(cache_dir, f"{cache_key}.npz")
        
        if os.path.exists(cache_file):
            try:
                cached = np.load(cache_file)
                if fit_stats and 'input_median' in cached:
                    ns = NormalizationStats.from_arrays(
                        float(cached['input_median']),
                        float(cached['input_iqr']),
                    )
                    ts = TargetNormalizationStats(
                        float(cached['target_median']),
                        float(cached['target_iqr']),
                    )
                    self._norm_stats = (ns, ts)
                return PreprocessingResult(
                    features=cached['returns'],
                    targets=cached['targets'],
                    input_stats=self._norm_stats[0] if self._norm_stats else None,
                    target_stats=self._norm_stats[1] if self._norm_stats else None,
                )
            except (IOError, OSError, ValueError, KeyError) as e:
                print(f"Warning: Failed to load preprocessing cache {cache_file}: {e}")
                try:
                    os.remove(cache_file)
                except OSError:
                    pass
        
        min_required = window_size + self.horizon + 1
        if len(prices) < min_required:
            raise ValueError(
                f"Need at least {min_required} data points for training (window_size + horizon + 1), got {len(prices)}"
            )

        returns = self.compute_log_returns(prices)
        targets = self.compute_targets(returns, window_size)

        if len(targets) == 0:
            return PreprocessingResult(
                features=np.zeros((0, 5), dtype=np.float32),
                targets=np.array([], dtype=np.float32),
            )

        required_feature_len = len(targets) + window_size - 1
        returns = returns[:required_feature_len]

        input_stats = None
        target_stats = None
        if fit_stats:
            returns = self.compute_log_returns(prices)
            targets = self.compute_targets(returns, window_size)
            price_median = np.median(returns)
            price_iqr = np.percentile(returns, 75) - np.percentile(returns, 25) + 1e-8
            target_median = 0.0 if self.target_mode in ("delayed_reward", "forward_return", "direction", "reversal", "magnitude_reversal") else float(np.median(targets))
            target_iqr = 1.0 if self.target_mode in ("direction", "reversal", "magnitude_reversal") else float(np.percentile(targets, 75) - np.percentile(targets, 25) + 1e-8)
            input_stats = NormalizationStats.from_arrays(price_median, price_iqr)
            target_stats = TargetNormalizationStats(median=target_median, iqr=target_iqr)
            self._norm_stats = (input_stats, target_stats)

        normalized_returns = self.normalize_features(returns, input_stats)
        normalized_targets = self.normalize_targets(targets, target_stats)

        try:
            if fit_stats:
                np.savez(cache_file,
                        returns=normalized_returns,
                        targets=normalized_targets,
                        input_median=input_stats.median,
                        input_iqr=input_stats.iqr,
                        target_median=target_stats.median,
                        target_iqr=target_stats.iqr)
            else:
                np.savez(cache_file, returns=normalized_returns, targets=normalized_targets)
        except (IOError, OSError) as e:
            print(f"Warning: Failed to save preprocessing cache {cache_file}: {e}")

        return PreprocessingResult(
            features=normalized_returns,
            targets=normalized_targets,
            input_stats=input_stats,
            target_stats=target_stats,
        )

    def preprocess_for_training(
        self, data, window_size=None, fit_stats: bool = True
    ):
        """Preprocess data for training.

        Returns:
            PreprocessingResult with features, targets, stats, and masks.
            Supports tuple unpacking: norm_x, norm_y = result
        """
        ws = window_size
        required = ws + self.horizon + 1
        if len(data) < required:
            raise ValueError(f"Need at least {required} data points")

        if hasattr(data,'columns'):
            features = data[['open','high','low','close','volume']].to_numpy()
        else:
            features = data

        target_returns = self.compute_target_returns(features)
        returns = self.compute_log_returns_ohlcv(features)
        targets = self.compute_targets(target_returns, ws)

        # Compute masks for target filtering
        skip_mask, magnitude_mask = self.compute_target_masks(
            target_returns, ws
        )

        if len(targets) == 0:
            base_cols = 17 if self.use_enhanced_features else 6
            return PreprocessingResult(
                features=np.zeros((0, base_cols), dtype=np.float32),
                targets=np.zeros((0,), dtype=np.float32),
                skip_mask=skip_mask,
                magnitude_mask=magnitude_mask,
            )

        needed = len(targets)+ws-1
        returns = returns[:needed]

        if self.use_enhanced_features:
            enhanced = self.compute_enhanced_features(returns)
            returns = enhanced
        else:
            returns = self._append_lag1_return(returns)

        input_stats = None
        target_stats = None
        if fit_stats:
            input_stats, target_stats = self.fit_normalization_stats(data, ws)
        elif self._norm_stats is not None:
            input_stats, target_stats = self._norm_stats

        if self.use_enhanced_features:
            norm_x = returns.astype(np.float32)
        else:
            norm_x = self.normalize_features(returns, input_stats)
        norm_y = self.normalize_targets(targets, target_stats)

        return PreprocessingResult(
            features=norm_x,
            targets=norm_y,
            input_stats=input_stats,
            target_stats=target_stats,
            skip_mask=skip_mask,
            magnitude_mask=magnitude_mask,
        )

    def preprocess_for_inference(
        self, features: np.ndarray, window_size, input_stats=None
    ):
        """Preprocess features for inference.

        Args:
            features: raw OHLCV data
            window_size: model window size
            input_stats: NormalizationStats, tuple, or None (uses self._norm_stats)
        """
        returns = self.compute_log_returns_ohlcv(features)
        if not self.use_enhanced_features:
            returns = self._append_lag1_return(returns)
        norm = self.normalize_features(returns, input_stats)
        if len(norm) < window_size:
            raise ValueError(f"Need at least {window_size} samples")
        x = torch.tensor(norm[-window_size:], dtype=torch.float32).unsqueeze(0)
        return x


def compute_rsi(series: pl.Series, period: int = 14) -> pl.Series:
    delta = series.diff()
    gain = delta.clip(lower_bound=0)
    loss = (-delta).clip(lower_bound=0)
    
    avg_gain = gain.ewm_mean(span=period, adjust=False)
    avg_loss = loss.ewm_mean(span=period, adjust=False)
    
    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fill_null(50.0)


class MultiTimeframePreprocessor(BitcoinPreprocessor):
    
    def __init__(
        self,
        gamma=0.997,
        horizon=1710,
        window_size=134,
        target_mode="delayed_reward",
        target_price_col="close",
    ):
        super().__init__(gamma, horizon, target_mode, target_price_col)
        self.window_size = window_size
        self.timeframes = {"1m": 1, "15m": 15, "1h": 60}

    def _resample_ohlcv(self, df: pl.DataFrame, minutes: int) -> pl.DataFrame:
        if minutes == 1:
            return df
            
        return df.group_by_dynamic(
            "time", 
            every=f"{minutes}m",
            closed="left"
        ).agg([
            pl.first("open").alias("open"),
            pl.max("high").alias("high"), 
            pl.min("low").alias("low"),
            pl.last("close").alias("close"),
            pl.sum("volume").alias("volume")
        ]).drop_nulls()
    
    def _align_timeframes(self, df_1m: pl.DataFrame, df_higher: pl.DataFrame) -> pl.DataFrame:
        return df_1m.join_asof(
            df_higher,
            on="time",
            strategy="backward"
        ).fill_null(strategy="forward")
    
    def create_features(self, df: pl.DataFrame) -> np.ndarray:
        if "timestamp" in df.columns and "time" not in df.columns:
            df = df.rename({"timestamp": "time"})
        
        if df["time"].dtype == pl.Utf8:
            df = df.with_columns(pl.col("time").str.to_datetime())
        
        df_1m = df.clone()
        df_15m = self._resample_ohlcv(df, 15)
        df_1h = self._resample_ohlcv(df, 60)
        
        rsi_1m = compute_rsi(df_1m["close"])
        rsi_15m = compute_rsi(df_15m["close"]) 
        rsi_1h = compute_rsi(df_1h["close"])
        
        df_1m = df_1m.with_columns(rsi_1m.alias("rsi_1m"))
        df_15m = df_15m.with_columns(rsi_15m.alias("rsi_15m"))
        df_1h = df_1h.with_columns(rsi_1h.alias("rsi_1h"))
        
        aligned_15m = self._align_timeframes(df_1m.select("time"), df_15m)
        aligned_1h = self._align_timeframes(df_1m.select("time"), df_1h)
        
        features = pl.concat([
            df_1m.select(["open", "high", "low", "close", "volume", "rsi_1m"]),
            aligned_15m.select(["open", "high", "low", "close", "volume", "rsi_15m"]).rename({
                "open": "open_15m", "high": "high_15m", "low": "low_15m", 
                "close": "close_15m", "volume": "volume_15m"
            }),
            aligned_1h.select(["open", "high", "low", "close", "volume", "rsi_1h"]).rename({
                "open": "open_1h", "high": "high_1h", "low": "low_1h", 
                "close": "close_1h", "volume": "volume_1h"
            })
        ], how="horizontal")
        
        return features.to_numpy()
    
    def preprocess_for_training(self, df: pl.DataFrame, fit_stats: bool = True):
        """Preprocess multi-timeframe data for training.

        Returns:
            PreprocessingResult with features, targets, stats, and masks.
            Supports tuple unpacking: norm_x, norm_y = result
        """
        required = self.window_size + self.horizon + 1
        if len(df) < required:
            raise ValueError(f"Need at least {required} data points")

        features = self.create_features(df)

        ohlcv_data = features[:, :5]
        returns = self.compute_log_returns_ohlcv(ohlcv_data)
        targets = self.compute_targets(returns[:, 0], self.window_size)

        # Compute masks for target filtering
        skip_mask, magnitude_mask = self.compute_target_masks(returns[:, 0], self.window_size)

        if len(targets) == 0:
            return PreprocessingResult(
                features=np.zeros((0, features.shape[1]), dtype=np.float32),
                targets=np.zeros((0,), dtype=np.float32),
                skip_mask=skip_mask,
                magnitude_mask=magnitude_mask,
            )

        needed = len(targets) + self.window_size - 1

        processed_features = np.zeros((needed, features.shape[1]), dtype=np.float32)

        rsi_indices = [5, 11, 17]

        ohlcv_1m = features[:, :5]
        returns_1m = self.compute_log_returns_ohlcv(ohlcv_1m)[:needed]
        processed_features[:, :5] = returns_1m

        ohlcv_15m = features[:, 6:11]
        returns_15m = self.compute_log_returns_ohlcv(ohlcv_15m)[:needed]
        processed_features[:, 6:11] = returns_15m

        ohlcv_1h = features[:, 12:17]
        returns_1h = self.compute_log_returns_ohlcv(ohlcv_1h)[:needed]
        processed_features[:, 12:17] = returns_1h

        raw_features_needed = features[:needed]
        for idx in rsi_indices:
            processed_features[:, idx] = raw_features_needed[:, idx]

        input_stats = None
        target_stats = None
        if fit_stats:
            input_stats, target_stats = self._fit_multi_stats(processed_features, targets)
        elif self._norm_stats is not None:
            input_stats, target_stats = self._norm_stats

        norm_x = self.normalize_features(processed_features, input_stats)
        norm_y = self.normalize_targets(targets, target_stats)
        
        return PreprocessingResult(
            features=norm_x,
            targets=norm_y,
            input_stats=input_stats,
            target_stats=target_stats,
            skip_mask=skip_mask,
            magnitude_mask=magnitude_mask,
        )
    
    def _fit_multi_stats(self, features: np.ndarray, targets: np.ndarray) -> Tuple[NormalizationStats, TargetNormalizationStats]:
        """Compute normalization stats for multi-timeframe features.

        Returns:
            (input_stats, target_stats) frozen dataclasses.
        """
        ohlcv_indices = list(range(5)) + list(range(6, 11)) + list(range(12, 17))
        ohlcv_features = features[:, ohlcv_indices]

        rsi_indices = [5, 11, 17]

        ohlcv_med = np.median(ohlcv_features, axis=0)
        ohlcv_iqr = np.percentile(ohlcv_features, 75, axis=0) - np.percentile(ohlcv_features, 25, axis=0) + 1e-8

        rsi_med = np.full(len(rsi_indices), 50.0)
        rsi_iqr = np.full(len(rsi_indices), 50.0)

        combined_med = np.zeros(features.shape[1])
        combined_iqr = np.zeros(features.shape[1])

        combined_med[ohlcv_indices] = ohlcv_med
        combined_med[rsi_indices] = rsi_med
        combined_iqr[ohlcv_indices] = ohlcv_iqr
        combined_iqr[rsi_indices] = rsi_iqr

        t_med = 0.0 if self.target_mode in ("delayed_reward", "forward_return", "direction", "reversal", "magnitude_reversal") else float(np.median(targets))
        t_iqr = 1.0 if self.target_mode in ("direction", "reversal", "magnitude_reversal") else float(np.percentile(targets, 75) - np.percentile(targets, 25) + 1e-8)

        input_stats = NormalizationStats.from_arrays(combined_med, combined_iqr)
        target_stats = TargetNormalizationStats(median=t_med, iqr=t_iqr)

        # Store for backward compatibility
        self._norm_stats = (input_stats, target_stats)

        return input_stats, target_stats
    
    def preprocess_for_inference(self, df: pl.DataFrame, input_stats=None) -> torch.Tensor:
        """Preprocess multi-timeframe data for inference.

        Args:
            df: input DataFrame
            input_stats: NormalizationStats, tuple, or None (uses self._norm_stats)
        """
        features = self.create_features(df)

        # Mirror training: convert OHLCV to log returns per timeframe
        ohlcv_data = features[:, :5]
        returns = self.compute_log_returns_ohlcv(ohlcv_data)
        processed = features.copy()
        processed[:, :5] = returns

        norm = self.normalize_features(processed, input_stats)

        if len(norm) < self.window_size:
            raise ValueError(f"Need at least {self.window_size} samples")

        x = torch.tensor(norm[-self.window_size:], dtype=torch.float32).unsqueeze(0)
        return x
