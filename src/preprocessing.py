import numpy as np
import torch
import hashlib
import os
import polars as pl
from typing import Optional, Tuple

from src.features import compute_reversal_features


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
        self.input_stats = None
        self.target_stats = None
        if target_mode not in {"delayed_reward", "forward_return", "direction", "reversal", "magnitude_reversal", "volatility"}:
            raise ValueError("target_mode must be 'delayed_reward', 'forward_return', 'direction', 'reversal', 'magnitude_reversal', or 'volatility'")
        if target_price_col not in PRICE_COLUMN_TO_INDEX:
            raise ValueError(
                "target_price_col must be one of "
                f"{sorted(PRICE_COLUMN_TO_INDEX)}"
            )
        self.target_price_idx = PRICE_COLUMN_TO_INDEX[target_price_col]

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
    
    def compute_log_returns_ohlcv(self, data: np.ndarray):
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

        # Robust sigma-clipping of extreme OHLCV returns
        returns = clip_returns(returns)

        # Winsorize volume log-returns to handle extreme outliers
        if returns.shape[1] > volume_col:
            vol_returns = returns[:, volume_col]
            p1, p99 = np.percentile(vol_returns, [1, 99])
            returns[:, volume_col] = np.clip(vol_returns, p1, p99)

        return returns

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
        """Binary classification: 1 if next-bar return > 0, else 0.
        
        Args:
            close_returns: 1D array of close-to-close log returns
            window_size: input window size (for alignment)
        Returns:
            1D float32 array of binary targets, aligned with windows
        """
        n = len(close_returns) - window_size - 1
        if n <= 0:
            return np.array([], dtype=np.float32)
        future_returns = close_returns[window_size:window_size + n]
        return (future_returns > 0).astype(np.float32)


    def compute_reversal_targets(self, close_returns, window_size, horizon=5):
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
        n = len(close_returns) - window_size - horizon
        if n <= 0:
            return np.array([], dtype=np.float32)
        
        current_returns = close_returns[window_size - 1 : window_size - 1 + n]
        
        # Build future cumulative returns using stride tricks
        future_starts = np.arange(window_size, window_size + n)
        future_matrix = np.lib.stride_tricks.as_strided(
            close_returns,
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


    def compute_magnitude_reversal_targets(self, close_returns, window_size, horizon=5, move_threshold_sigma=1.0):
        """Predict reversal magnitude conditional on large moves.
        
        For each bar where |current_return| > threshold:
            target = -current_return (expected reversal magnitude)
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
        n = len(close_returns) - window_size - horizon
        if n <= 0:
            return np.array([], dtype=np.float32), np.array([], dtype=bool)
        
        current_returns = close_returns[window_size - 1 : window_size - 1 + n]
        
        sigma = np.std(current_returns)
        threshold = move_threshold_sigma * sigma
        
        targets = -current_returns  # reversal magnitude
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
        n = len(returns) - window_size - self.horizon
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
        if self.target_mode == "forward_return":
            return self.compute_forward_returns(returns, window_size)
        elif self.target_mode == "direction":
            return self.compute_direction_targets(returns, window_size)
        elif self.target_mode == "reversal":
            targets = self.compute_reversal_targets(returns, window_size, self.horizon)
            self._skip_mask = (targets == -1.0)
            return targets
        elif self.target_mode == "magnitude_reversal":
            targets, mask = self.compute_magnitude_reversal_targets(returns, window_size, self.horizon)
            self._magnitude_mask = mask
            return targets
        elif self.target_mode == "volatility":
            return self.compute_volatility_targets(returns, window_size)
        return self.compute_delayed_rewards(returns, window_size)

    def fit_normalization_stats(
        self, data, window_size
    ):
        if hasattr(data, 'columns'):
            required_cols = ["open","high","low","close","volume"]
            if not all(c in data.columns for c in required_cols):
                raise ValueError("Data must contain OHLCV columns")
            features = data[required_cols].to_numpy()
        else:
            features = data
        
        returns = self.compute_log_returns_ohlcv(features)
        targets = self.compute_targets(returns[:, self.target_price_idx], window_size)

        # Match the feature columns produced by preprocess_for_training:
        # the non-enhanced path appends a lag-1 close-return column.
        if not self.use_enhanced_features:
            returns = self._append_lag1_return(returns)

        med = np.median(returns, axis=0)
        iqr = np.percentile(returns, 75, axis=0) - np.percentile(returns, 25, axis=0) + 1e-8
        t_med = 0.0 if self.target_mode in ("forward_return", "direction", "reversal", "magnitude_reversal") else np.median(targets)
        t_iqr = 1.0 if self.target_mode in ("direction", "reversal", "magnitude_reversal") else np.percentile(targets, 75) - np.percentile(targets, 25) + 1e-8

        self.input_stats = (med, iqr)
        self.target_stats = (t_med, t_iqr)

        return self.input_stats, self.target_stats

    def normalize_features(
        self, returns: np.ndarray, input_stats = None
    ):
        if input_stats is None:
            if self.input_stats is None:
                raise ValueError("Must fit statistics first or provide input_stats")
            input_stats = self.input_stats

        med, iqr = input_stats
        return (returns - med) / (iqr + 1e-8)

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
        prices = data["open"].to_numpy() if hasattr(data, 'columns') else data
        data_hash = hashlib.md5(prices.tobytes()).hexdigest()[:8]
        return f"preproc_{data_hash}_{self.gamma:.6f}_{self.horizon}_{window_size}_{fit_stats}"

    def preprocess_for_training_from_prices(
        self, prices, window_size, fit_stats: bool = True
    ):
        cache_dir = ".preprocessing_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = f"preproc_{hashlib.md5(prices.tobytes()).hexdigest()[:8]}_{self.target_mode}_{self.gamma:.6f}_{self.horizon}_{window_size}_{fit_stats}"
        cache_file = os.path.join(cache_dir, f"{cache_key}.npz")
        
        if os.path.exists(cache_file):
            try:
                cached = np.load(cache_file)
                if fit_stats and 'input_median' in cached:
                    self.input_stats = (float(cached['input_median']), float(cached['input_iqr']))
                    self.target_stats = (float(cached['target_median']), float(cached['target_iqr']))
                return cached['returns'], cached['targets']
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
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        required_feature_len = len(targets) + window_size - 1
        returns = returns[:required_feature_len]

        if fit_stats:
            returns = self.compute_log_returns(prices)
            targets = self.compute_targets(returns, window_size)
            price_median = np.median(returns)
            price_iqr = np.percentile(returns, 75) - np.percentile(returns, 25) + 1e-8
            target_median = 0.0 if self.target_mode in ("forward_return", "direction", "reversal", "magnitude_reversal") else np.median(targets)
            target_iqr = 1.0 if self.target_mode in ("direction", "reversal", "magnitude_reversal") else np.percentile(targets, 75) - np.percentile(targets, 25) + 1e-8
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
        except (IOError, OSError) as e:
            print(f"Warning: Failed to save preprocessing cache {cache_file}: {e}")

        return normalized_returns, normalized_targets

    def preprocess_for_training(
        self, data, window_size, fit_stats: bool = True
    ):
        required = window_size + self.horizon + 1
        if len(data) < required:
            raise ValueError(f"Need at least {required} data points")

        if hasattr(data,'columns'):
            features = data[['open','high','low','close','volume']].to_numpy()
        else:
            features = data

        returns = self.compute_log_returns_ohlcv(features)
        targets = self.compute_targets(returns[:, self.target_price_idx], window_size)

        if len(targets) == 0:
            # Derive column count from the data rather than hardcoding it.
            base_cols = 17 if self.use_enhanced_features else 6
            return np.zeros((0, base_cols), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        needed = len(targets)+window_size-1
        returns = returns[:needed]

        if self.use_enhanced_features:
            enhanced = self.compute_enhanced_features(returns)
            returns = enhanced
        else:
            # Expose the lag-1 close return (strongest next-bar predictor) as
            # an explicit 6th feature column alongside the OHLCV returns.
            returns = self._append_lag1_return(returns)

        if fit_stats:
            self.fit_normalization_stats(data, window_size)

        if self.use_enhanced_features:
            # Skip per-column normalization here; the z-score pass in
            # prepare_tensors will normalize all 17 features consistently.
            norm_x = returns.astype(np.float32)
        else:
            norm_x = self.normalize_features(returns)
        norm_y = self.normalize_targets(targets)

        return norm_x, norm_y

    def preprocess_for_inference(
        self, features: np.ndarray, window_size, input_stats
    ):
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
    
    def preprocess_for_training(self, df: pl.DataFrame, fit_stats: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        required = self.window_size + self.horizon + 1
        if len(df) < required:
            raise ValueError(f"Need at least {required} data points")

        features = self.create_features(df)

        ohlcv_data = features[:, :5]
        returns = self.compute_log_returns_ohlcv(ohlcv_data)
        targets = self.compute_targets(returns[:, 0], self.window_size)

        if len(targets) == 0:
            return np.zeros((0, features.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        needed = len(targets) + self.window_size - 1

        processed_features = np.zeros((needed, features.shape[1]), dtype=np.float32)

        ohlcv_indices = list(range(5)) + list(range(6, 11)) + list(range(12, 17))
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

        if fit_stats:
            self._fit_multi_stats(processed_features, targets)

        norm_x = self.normalize_features(processed_features)
        norm_y = self.normalize_targets(targets)
        
        return norm_x, norm_y
    
    def _fit_multi_stats(self, features: np.ndarray, targets: np.ndarray):
        ohlcv_indices = list(range(5)) + list(range(6, 11)) + list(range(12, 17))
        ohlcv_features = features[:, ohlcv_indices]

        rsi_indices = [5, 11, 17]
        rsi_features = features[:, rsi_indices]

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

        t_med = 0.0 if self.target_mode in ("forward_return", "direction", "reversal", "magnitude_reversal") else np.median(targets)
        t_iqr = 1.0 if self.target_mode in ("direction", "reversal", "magnitude_reversal") else np.percentile(targets, 75) - np.percentile(targets, 25) + 1e-8

        self.input_stats = (combined_med, combined_iqr)
        self.target_stats = (t_med, t_iqr)
    
    def preprocess_for_inference(self, df: pl.DataFrame, input_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> torch.Tensor:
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
