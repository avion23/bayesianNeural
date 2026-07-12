import polars as pl
import numpy as np
import torch
from .preprocessing import BitcoinPreprocessor, MultiTimeframePreprocessor
from .market_data import (
    canonicalize_market_data,
    contiguous_target_mask,
    purged_chronological_split,
    read_parquet_market_data,
)


def window_start_indices(features, targets, window_size, stride, mask=None):
    """Return causal window starts without materializing overlapping windows."""
    if stride <= 0:
        raise ValueError("stride must be positive")
    max_start_idx = min(len(features) - window_size, len(targets) - 1)
    if max_start_idx < 0:
        return np.empty(0, dtype=np.int64)
    starts = np.arange(0, max_start_idx + 1, stride, dtype=np.int64)
    if mask is not None:
        starts = starts[np.asarray(mask)[starts]]
    return starts


def create_windows_from_features(features: np.ndarray, targets: np.ndarray, window_size: int, stride: int, mask: np.ndarray = None):
    if len(features) < window_size or len(targets) < 1:
        return np.zeros((0, window_size, features.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    # Target k is the return stream beginning immediately after the feature
    # window that starts at k. Window [k .. k + window_size - 1] predicts
    # target[k], not target[k + window_size - 1].
    start_indices = window_start_indices(features, targets, window_size, stride, mask)
    if len(start_indices) == 0:
        return np.zeros((0, window_size, features.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    regular_starts = np.arange(0, start_indices[-1] + 1, stride, dtype=np.int64)
    if np.array_equal(start_indices, regular_starts):
        feature_shape = (len(start_indices), window_size, features.shape[1])
        feature_strides = (stride * features.strides[0], features.strides[0], features.strides[1])
        windowed_features = np.lib.stride_tricks.as_strided(
            features, shape=feature_shape, strides=feature_strides, writeable=False
        )
    else:
        windowed_features = np.stack(
            [features[start:start + window_size] for start in start_indices]
        )
    if windowed_features.dtype != np.float32:
        windowed_features = windowed_features.astype(np.float32)

    target_indices = start_indices
    windowed_targets = targets[target_indices].astype(np.float32)

    return windowed_features, windowed_targets


def evaluation_stride(window_size: int, horizon: int) -> int:
    """Return a stride whose feature and target intervals do not overlap."""
    if window_size <= 0 or horizon <= 0:
        raise ValueError("window_size and horizon must be positive")
    return max(window_size, horizon)


def prepare_tensors(asset_files=None, config=None, preloaded_data=None, use_multiframe=False):
    if use_multiframe:
        raise ValueError(
            "Multi-timeframe preprocessing is disabled until per-timeframe "
            "train-only clipping and gap masks are implemented"
        )

    asset_data_map = {}
    
    if preloaded_data:
        for i, (asset_name, df) in enumerate(preloaded_data.items()):
            asset_data_map[asset_name] = {"df": df}
    else:
        for i, asset_file in enumerate(asset_files):
            asset_name = f"asset_{i}"
            if not str(asset_file).lower().endswith(".parquet"):
                raise ValueError(
                    f"Production training accepts Parquet inputs only, got: {asset_file}"
                )
            df = read_parquet_market_data(asset_file)
            asset_data_map[asset_name] = {"df": df}
    
    # Now process each asset for train/val splits and preprocessing
    for asset_name, asset_info in asset_data_map.items():
        df = asset_info["df"]

        df = canonicalize_market_data(
            df,
            exchange=config.get("exchange"),
            symbol=config.get("symbol"),
        )

        # Detect gaps in timestamps before splitting
        if "time" in df.columns:
            ts = df["time"].to_numpy()
        elif "timestamp" in df.columns:
            ts = df["timestamp"].to_numpy()
        elif "open_time" in df.columns:
            ts = df["open_time"].to_numpy()
        else:
            ts = None

        if ts is not None:
            from .preprocessing import detect_gaps
            if hasattr(ts, 'astype'):
                if ts.dtype.kind == 'i':
                    ts_ms = ts
                elif ts.dtype.kind in ('U', 'S', 'O'):  # string or object timestamps
                    ts_ms = ts.astype('datetime64[ms]').astype(np.int64)
                else:
                    ts_ms = ts.astype('datetime64[ms]').astype(np.int64)
                gap_mask = detect_gaps(ts_ms)
                n_gaps = int(gap_mask.sum())
                if n_gaps > 0:
                    import logging
                    logging.warning(
                        f"Asset {asset_name}: detected {n_gaps} gap(s) in "
                        f"timestamps — values may contain outliers from missing bars"
                    )

        train_df, val_df = purged_chronological_split(
            df,
            train_fraction=config.get("train_fraction", 0.8),
            lookback=config["window_size"],
            horizon=config["horizon"],
            embargo=config.get("embargo", 0),
        )
        
        if use_multiframe:
            preprocessor = MultiTimeframePreprocessor(
                gamma=config["gamma"], 
                horizon=config["horizon"],
                window_size=config["window_size"],
                target_mode=config.get("target_mode", "forward_return"),
                target_price_col=config.get("target_price_col", "close"),
            )
            preprocessor.preprocess_for_training(train_df, fit_stats=True)
        else:
            preprocessor = BitcoinPreprocessor(
                gamma=config["gamma"],
                horizon=config["horizon"],
                target_mode=config.get("target_mode", "forward_return"),
                target_price_col=config.get("target_price_col", "close"),
                use_enhanced_features=config.get("use_enhanced_features", False),
            )
            fitted_train_result = preprocessor.fit_preprocess_for_training(
                train_df, config["window_size"]
            )
        
        asset_data_map[asset_name] = {
            "train": train_df,
            "val": val_df,
            "preprocessor": preprocessor,
            "fitted_train_result": (
                None if use_multiframe else fitted_train_result
            ),
        }
    
    all_train_x, all_train_y = [], []
    all_val_x, all_val_y = [], []
    all_train_win_x, all_train_win_y = [], []
    all_val_win_x, all_val_win_y = [], []
    all_val_win_target_medians, all_val_win_target_iqrs = [], []
    asset_stats = {}

    for asset, data in asset_data_map.items():
        preprocessor = data["preprocessor"]

        if use_multiframe:
            train_result = preprocessor.preprocess_for_training(data["train"], fit_stats=False)
            val_result = preprocessor.preprocess_for_training(data["val"], fit_stats=False)
            train_x, train_y = train_result.features, train_result.targets
            val_x, val_y = val_result.features, val_result.targets
            # Masks from results
            train_skip_mask = train_result.skip_mask
            train_mag_mask = train_result.magnitude_mask

        else:
            train_result = data["fitted_train_result"]
            val_result = preprocessor.preprocess_for_training(data["val"], config["window_size"], fit_stats=False)
            train_x, train_y = train_result.features, train_result.targets
            val_x, val_y = val_result.features, val_result.targets
            # Masks from results
            train_skip_mask = train_result.skip_mask
            train_mag_mask = train_result.magnitude_mask
            train_gap_mask = contiguous_target_mask(
                data["train"], lookback=config["window_size"],
                horizon=config["horizon"], target_count=len(train_y),
            )
            val_gap_mask = contiguous_target_mask(
                data["val"], lookback=config["window_size"],
                horizon=config["horizon"], target_count=len(val_y),
            )

        # Stats were fitted earlier; read from preprocessor's backward-compat properties
        asset_stats[asset] = {
            "input_stats": preprocessor.input_stats,
            "input_stats_robust": preprocessor.input_stats,
            "target_stats": preprocessor.target_stats,
            "target_stats_robust": preprocessor.target_stats,
            "return_clip_bounds": preprocessor._return_clip_bounds,
        }

        if len(train_x) > 0:
            if use_multiframe:
                # Filter skip/masked targets for new target modes
                target_mode = config.get("target_mode", "forward_return")
                if target_mode == "reversal" and train_skip_mask is not None:
                    valid = ~train_skip_mask
                    train_x = train_x[valid]
                    train_y = train_y[valid]
                elif target_mode == "magnitude_reversal" and train_mag_mask is not None:
                    valid = train_mag_mask
                    train_x = train_x[valid]
                    train_y = train_y[valid]
                all_train_x.append(train_x)
                all_train_y.append(train_y)
            else:
                target_mode = config.get("target_mode", "forward_return")
                train_mask = None
                if target_mode == "reversal" and train_skip_mask is not None:
                    train_mask = ~train_skip_mask
                elif target_mode == "magnitude_reversal" and train_mag_mask is not None:
                    train_mask = train_mag_mask
                train_mask = train_gap_mask if train_mask is None else (train_mask & train_gap_mask)
                train_windows_x, train_windows_y = create_windows_from_features(
                    train_x, train_y, config["window_size"], stride=8, mask=train_mask
                )
                if len(train_windows_x) > 0:
                    all_train_win_x.append(train_windows_x)
                    all_train_win_y.append(train_windows_y)
        if len(val_x) > 0:
            if use_multiframe:
                all_val_x.append(val_x)
                all_val_y.append(val_y)
            else:
                val_stride = evaluation_stride(
                    config["window_size"], config["horizon"]
                )
                target_mode = config.get("target_mode", "forward_return")
                val_mask = val_gap_mask
                if target_mode == "reversal" and val_result.skip_mask is not None:
                    val_mask = val_mask & ~val_result.skip_mask
                elif target_mode == "magnitude_reversal" and val_result.magnitude_mask is not None:
                    val_mask = val_mask & val_result.magnitude_mask
                val_windows_x, val_windows_y = create_windows_from_features(
                    val_x, val_y, config["window_size"], stride=val_stride,
                    mask=val_mask,
                )
                if len(val_windows_x) > 0:
                    all_val_win_x.append(val_windows_x)
                    all_val_win_y.append(val_windows_y)
                    target_median, target_iqr = preprocessor.target_stats
                    all_val_win_target_medians.append(
                        np.full(len(val_windows_y), target_median, dtype=np.float32)
                    )
                    all_val_win_target_iqrs.append(
                        np.full(len(val_windows_y), target_iqr, dtype=np.float32)
                    )

    if not (all_train_x or all_train_win_x):
        raise ValueError("No valid training data after preprocessing")

    train_windows_x = np.concatenate(all_train_win_x, axis=0)
    train_windows_y = np.concatenate(all_train_win_y, axis=0)
    # Feature count is derived from the actual preprocessed data, not
    # hardcoded — it now includes the explicit lag-1 return column.
    n_features = train_windows_x.shape[-1]
    if all_val_win_x:
        val_windows_x = np.concatenate(all_val_win_x, axis=0)
        val_windows_y = np.concatenate(all_val_win_y, axis=0)
        val_target_medians = np.concatenate(all_val_win_target_medians, axis=0)
        val_target_iqrs = np.concatenate(all_val_win_target_iqrs, axis=0)
    else:
        val_windows_x = np.zeros(
            (0, config["window_size"], n_features), dtype=np.float32
        )
        val_windows_y = np.zeros((0,), dtype=np.float32)
        val_target_medians = np.zeros((0,), dtype=np.float32)
        val_target_iqrs = np.zeros((0,), dtype=np.float32)

    # Per-feature standardization. Stats computed from train only to avoid
    # leakage; applied to both train and val. Features are 3D
    # (n_samples, window_size, n_features); statistics are reduced over the
    # first two axes to give per-feature mean/std of shape (n_features,).
    feat_mean = train_windows_x.reshape(-1, train_windows_x.shape[-1]).mean(axis=0)
    feat_std = train_windows_x.reshape(-1, train_windows_x.shape[-1]).std(axis=0)
    train_windows_x = ((train_windows_x - feat_mean) / (feat_std + 1e-8)).astype(
        np.float32
    )
    if val_windows_x.shape[0] > 0:
        val_windows_x = ((val_windows_x - feat_mean) / (feat_std + 1e-8)).astype(
            np.float32
        )
    # Preserve the original robust (median, iqr) normalization stats from
    # the preprocessor so inference can apply the two-pass pipeline.
    _ref_key = next(iter(asset_stats))
    asset_stats["input_stats_robust"] = asset_stats[_ref_key]["input_stats"]
    asset_stats["return_clip_bounds"] = asset_stats[_ref_key]["return_clip_bounds"]

    asset_stats["input_stats_zscore"] = {
        "mean": feat_mean.astype(np.float32),
        "std": feat_std.astype(np.float32),
    }
    # Backward compat: keep "input_stats" pointing to z-score stats
    asset_stats["input_stats"] = asset_stats["input_stats_zscore"]
    asset_stats["_window_shape"] = (config["window_size"], n_features)

    asset_stats["_val_target_medians"] = torch.from_numpy(val_target_medians).float()
    asset_stats["_val_target_iqrs"] = torch.from_numpy(val_target_iqrs).float()
    
    train_dataset = (
        torch.from_numpy(train_windows_x).float(),
        torch.from_numpy(train_windows_y).float()
    )
    val_dataset = (
        torch.from_numpy(val_windows_x).float(),
        torch.from_numpy(val_windows_y).float()
    )
    
    return train_dataset, val_dataset, asset_stats


def load_and_preprocess_once(asset_files, config, use_multiframe=False):
    """Load and preprocess data once, return cached datasets for repeated training runs"""
    cache_path = f"cached_data_{hash(str(sorted(asset_files)) + str(config))}.pt"

    try:
        return torch.load(cache_path, weights_only=False, mmap=True)
    except (FileNotFoundError, RuntimeError):
        print(f"Preprocessing data for first time...")
        train_dataset, val_dataset, asset_stats = prepare_tensors(
            asset_files, config, use_multiframe=use_multiframe
        )

        cached_data = (train_dataset, val_dataset, asset_stats)
        torch.save(cached_data, cache_path)
        print(f"Data cached to {cache_path}")
        return cached_data
