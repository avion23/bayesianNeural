import polars as pl
import numpy as np
import torch
from .preprocessing import BitcoinPreprocessor, MultiTimeframePreprocessor


def create_windows_from_features(features: np.ndarray, targets: np.ndarray, window_size: int, stride: int):
    max_start_idx = len(targets) - 1
    num_samples = len(range(0, max_start_idx + 1, stride))
    
    if num_samples <= 0:
        return np.zeros((0, window_size, features.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    
    # Create windowed features
    windowed_features_list = []
    windowed_targets_list = []
    
    for start_idx in range(0, max_start_idx + 1, stride):
        if start_idx + window_size <= features.shape[0]:
            window_features = features[start_idx:start_idx + window_size]
            # Target should align with END of window, not beginning
            target_idx = start_idx + window_size - 1
            if target_idx < len(targets):
                target = targets[target_idx]
                windowed_features_list.append(window_features)
                windowed_targets_list.append(target)
    
    if not windowed_features_list:
        return np.zeros((0, window_size, features.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    
    windowed_features = np.stack(windowed_features_list)
    windowed_targets = np.array(windowed_targets_list)
    
    return windowed_features, windowed_targets


def create_multibranch_windows(features: np.ndarray, targets: np.ndarray, stride: int):
    """
    Creates separate windows for each timeframe from 18-feature broadcast data:
    Features are structured as [1m_ohlcv, 1m_rsi, 15m_ohlcv, 15m_rsi, 1h_ohlcv, 1h_rsi]
    - 1m: last 134 bars of original 1m data
    - 15m: last 9 bars of 15m data (aligned)
    - 1h: last 3 bars of 1h data (aligned)
    """
    max_start_idx = len(targets) - 1
    
    if max_start_idx < 0:
        empty_1m = np.zeros((0, 134, 6), dtype=np.float32)
        empty_15m = np.zeros((0, 9, 6), dtype=np.float32)
        empty_1h = np.zeros((0, 3, 6), dtype=np.float32)
        empty_targets = np.zeros((0,), dtype=np.float32)
        return empty_1m, empty_15m, empty_1h, empty_targets
    
    windows_1m, windows_15m, windows_1h, window_targets = [], [], [], []
    
    for start_idx in range(0, max_start_idx + 1, stride):
        end_idx = start_idx + 134
        if end_idx <= features.shape[0] and end_idx - 1 < len(targets):
            # 1m window: take 134 consecutive 1m bars
            window_1m = np.column_stack([
                features[start_idx:end_idx, :5],  # OHLCV (columns 0-4)
                features[start_idx:end_idx, 5:6]  # RSI (column 5)
            ])

            # 15m window: sample every 15th row to get 9 unique 15m bars
            # Need at least 135 bars of history to get 9 proper 15m samples
            if end_idx >= 135:
                sample_start = end_idx - 135
                sample_indices = list(range(sample_start, end_idx, 15))
                if len(sample_indices) >= 9:
                    sample_indices = sample_indices[-9:]  # Last 9 intervals
                    window_15m = np.column_stack([
                        features[sample_indices, 6:11],   # 15m OHLCV (columns 6-10)
                        features[sample_indices, 11:12]   # 15m RSI (column 11)
                    ])
                else:
                    continue
            else:
                continue

            # 1h window: sample every 60th row to get 3 unique 1h bars
            # Need at least 180 bars of history to get 3 proper 1h samples
            if end_idx >= 180:
                sample_start = end_idx - 180
                sample_indices = list(range(sample_start, end_idx, 60))
                if len(sample_indices) >= 3:
                    sample_indices = sample_indices[-3:]  # Last 3 intervals
                    window_1h = np.column_stack([
                        features[sample_indices, 12:17],  # 1h OHLCV (columns 12-16)
                        features[sample_indices, 17:18]   # 1h RSI (column 17)
                    ])
                else:
                    continue
            else:
                continue

            windows_1m.append(window_1m)
            windows_15m.append(window_15m)
            windows_1h.append(window_1h)
            # Target aligns with END of 1m window
            window_targets.append(targets[end_idx - 1])
    
    if not windows_1m:
        empty_1m = np.zeros((0, 134, 6), dtype=np.float32)
        empty_15m = np.zeros((0, 9, 6), dtype=np.float32)
        empty_1h = np.zeros((0, 3, 6), dtype=np.float32)
        empty_targets = np.zeros((0,), dtype=np.float32)
        return empty_1m, empty_15m, empty_1h, empty_targets
    
    return (np.stack(windows_1m), np.stack(windows_15m), 
            np.stack(windows_1h), np.array(window_targets))


def prepare_tensors(asset_files=None, config=None, preloaded_data=None, use_multiframe=False, use_multibranch=False):
    
    asset_data_map = {}
    
    if preloaded_data:
        for i, (asset_name, df) in enumerate(preloaded_data.items()):
            df = df.tail(150000 if "btc" in str(asset_name).lower() else 200000)
            asset_data_map[asset_name] = {"df": df}
    else:
        for i, asset_file in enumerate(asset_files):
            asset_name = f"asset_{i}"
            df = pl.read_csv(asset_file).tail(150000 if "btc" in asset_file.lower() else 200000)
            asset_data_map[asset_name] = {"df": df}
    
    # Now process each asset for train/val splits and preprocessing
    for asset_name, asset_info in asset_data_map.items():
        df = asset_info["df"]
        
        split_point = int(len(df) * 0.8)
        gap = config["horizon"] + config["window_size"] + 100
        train_df, val_df = df[: split_point - gap], df[split_point:]
        
        if use_multiframe or use_multibranch:
            preprocessor = MultiTimeframePreprocessor(
                gamma=config["gamma"], 
                horizon=config["horizon"],
                window_size=config["window_size"]
            )
            preprocessor.preprocess_for_training(train_df, fit_stats=True)
        else:
            preprocessor = BitcoinPreprocessor(gamma=config["gamma"], horizon=config["horizon"])
            preprocessor.fit_normalization_stats(train_df, config["window_size"])
        
        asset_data_map[asset_name] = {
            "train": train_df,
            "val": val_df,
            "preprocessor": preprocessor
        }
    
    all_train_x, all_train_y = [], []
    all_val_x, all_val_y = [], []
    asset_stats = {}
    
    for asset, data in asset_data_map.items():
        preprocessor = data["preprocessor"]
        asset_stats[asset] = {
            "input_stats": preprocessor.input_stats,
            "target_stats": preprocessor.target_stats,
        }
        
        if use_multiframe or use_multibranch:
            train_x, train_y = preprocessor.preprocess_for_training(data["train"], fit_stats=False)
            val_x, val_y = preprocessor.preprocess_for_training(data["val"], fit_stats=False)
        else:
            train_x, train_y = preprocessor.preprocess_for_training(data["train"], config["window_size"], fit_stats=False)
            val_x, val_y = preprocessor.preprocess_for_training(data["val"], config["window_size"], fit_stats=False)
        
        if len(train_x) > 0:
            all_train_x.append(train_x)
            all_train_y.append(train_y)
        if len(val_x) > 0:
            all_val_x.append(val_x)
            all_val_y.append(val_y)
    
    if not all_train_x:
        raise ValueError("No valid training data after preprocessing")
    
    final_train_x = np.concatenate(all_train_x, axis=0)
    final_train_y = np.concatenate(all_train_y, axis=0)
    
    feature_dim = 18 if (use_multiframe or use_multibranch) else 5
    final_val_x = np.concatenate(all_val_x, axis=0) if all_val_x else np.zeros((0, feature_dim), dtype=np.float32)
    final_val_y = np.concatenate(all_val_y, axis=0) if all_val_y else np.zeros((0,), dtype=np.float32)
    
    if use_multibranch:
        train_1m, train_15m, train_1h, train_y_mb = create_multibranch_windows(
            final_train_x, final_train_y, stride=8
        )
        val_1m, val_15m, val_1h, val_y_mb = create_multibranch_windows(
            final_val_x, final_val_y, stride=25
        )
        
        train_dataset = (
            torch.from_numpy(train_1m).float(),
            torch.from_numpy(train_15m).float(), 
            torch.from_numpy(train_1h).float(),
            torch.from_numpy(train_y_mb).float()
        )
        val_dataset = (
            torch.from_numpy(val_1m).float(),
            torch.from_numpy(val_15m).float(),
            torch.from_numpy(val_1h).float(), 
            torch.from_numpy(val_y_mb).float()
        )
    else:
        train_windows_x, train_windows_y = create_windows_from_features(
            final_train_x, final_train_y, config["window_size"], stride=8
        )
        val_windows_x, val_windows_y = create_windows_from_features(
            final_val_x, final_val_y, config["window_size"], stride=25
        )
        
        train_dataset = (
            torch.from_numpy(train_windows_x).float(),
            torch.from_numpy(train_windows_y).float()
        )
        val_dataset = (
            torch.from_numpy(val_windows_x).float(),
            torch.from_numpy(val_windows_y).float()
        )
    
    return train_dataset, val_dataset, asset_stats


from torch.utils.data import TensorDataset