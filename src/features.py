"""Feature engineering for mean-reversion detection.

All features are causal (no lookahead). Each feature at time t uses only
data from t and before.
"""
import numpy as np


def compute_reversal_features(ohlcv_returns):
    """Compute reversal-oriented features from OHLCV log returns.
    
    Args:
        ohlcv_returns: (T, 5) array of [open, high, low, close, volume] log returns
    
    Returns:
        (T, 12) array of additional features:
        0: abs_return_5 — |sum of close returns over last 5 bars|
        1: abs_return_10 — |sum of close returns over last 10 bars|
        2: abs_return_20 — |sum of close returns over last 20 bars|
        3: abs_return_60 — |sum of close returns over last 60 bars|
        4: rv_short — std of close returns over last 5 bars
        5: rv_ratio — rv_short / (rv_long + eps), where rv_long = std over last 60 bars
        6: volume_surge — volume[t] / (mean(volume[t-20:t]) + eps)
        7: hl_range — high-low range of current bar (as log return proxy)
        8: close_position — where close sits within the bar (0=low, 1=high)
        9: dist_from_ma — z-score of close relative to 20-bar moving average
        10: consecutive_same_sign — count of consecutive same-sign close returns
        11: max_drawdown_20 — max peak-to-trough decline in last 20 bars
    """
    T = len(ohlcv_returns)
    close = ohlcv_returns[:, 3]  # close returns
    high = ohlcv_returns[:, 1]   # high returns
    low = ohlcv_returns[:, 2]    # low returns
    vol = ohlcv_returns[:, 4]    # volume returns
    
    features = np.zeros((T, 12), dtype=np.float32)
    eps = 1e-10
    
    # Rolling sum of close returns (cumulative return)
    # Use cumulative sum then difference for efficiency
    cum_close = np.cumsum(close)
    
    for k_idx, k in enumerate([5, 10, 20, 60]):
        # |sum of close returns over last k bars|
        rolled = np.roll(cum_close, k)
        rolled[:k] = cum_close[k - 1]  # fill early values
        features[:, k_idx] = np.abs(cum_close - rolled)
    
    # Realized volatility short (5-bar)
    features[:, 4] = _rolling_std(close, 5)
    
    # Volatility ratio (short/long)
    rv_long = _rolling_std(close, 60)
    features[:, 5] = features[:, 4] / (rv_long + eps)
    
    # Volume surge: volume[t] / mean(volume[t-20:t])
    vol_mean_20 = _rolling_mean(vol, 20)
    features[:, 6] = vol / (vol_mean_20 + eps)
    
    # H-L range (within-bar)
    # For log returns, approximate range as |high_return - low_return|
    features[:, 7] = np.abs(high - low)
    
    # Close position in bar (0=low, 1=high)
    hl_diff = np.abs(high - low)
    features[:, 8] = (close - low) / (hl_diff + eps)
    # Clamp to [0, 1]
    features[:, 8] = np.clip(features[:, 8], 0.0, 1.0)
    
    # Distance from 20-bar moving average (z-score style)
    # Reconstruct price from close returns for MA
    price = np.exp(np.cumsum(close))
    ma_20 = _rolling_mean(price, 20)
    std_20 = _rolling_std(price, 20)
    features[:, 9] = (price - ma_20) / (std_20 + eps)
    
    # Consecutive same-sign close returns
    signs = np.sign(close)
    consec = np.zeros(T, dtype=np.float32)
    for i in range(1, T):
        if signs[i] == signs[i - 1] and signs[i] != 0:
            consec[i] = consec[i - 1] + 1
        else:
            consec[i] = 0
    features[:, 10] = consec
    
    # Max drawdown in last 20 bars
    features[:, 11] = _rolling_max_drawdown(price, 20)
    
    return features


def _rolling_mean(x, window):
    """Rolling mean with causal window (no lookahead)."""
    result = np.zeros_like(x)
    cumsum = np.cumsum(x)
    # For i < window-1: partial window, divide by (i+1)
    result[:window - 1] = cumsum[:window - 1] / np.arange(1, window)
    # For i >= window-1: full window of size `window`
    padded = np.concatenate([[0], cumsum])  # padded[i+1] = cumsum[i]
    result[window - 1:] = (padded[window:] - padded[:-window]) / window
    return result


def _rolling_std(x, window):
    """Rolling std with causal window (no lookahead)."""
    result = np.zeros_like(x)
    for i in range(len(x)):
        start = max(0, i - window + 1)
        w = x[start:i + 1]
        if len(w) > 1:
            result[i] = np.std(w, ddof=1)
    return result


def _rolling_max_drawdown(price, window):
    """Rolling max drawdown over causal window."""
    result = np.zeros_like(price)
    for i in range(len(price)):
        start = max(0, i - window + 1)
        p = price[start:i + 1]
        if len(p) < 2:
            continue
        peak = np.maximum.accumulate(p)
        dd = (peak - p) / (peak + 1e-10)
        result[i] = dd.max()
    return result
