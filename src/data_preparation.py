import polars as pl
import numpy as np
import torch
from .preprocessing import BitcoinPreprocessor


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
            target = targets[start_idx]
            windowed_features_list.append(window_features)
            windowed_targets_list.append(target)
    
    if not windowed_features_list:
        return np.zeros((0, window_size, features.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    
    windowed_features = np.stack(windowed_features_list)
    windowed_targets = np.array(windowed_targets_list)
    
    return windowed_features, windowed_targets


def prepare_tensors(asset_files=None, config=None, preloaded_data=None):
    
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
        
        train_x, train_y = preprocessor.preprocess_for_training(data["train"], config["window_size"], fit_stats=False)
        if len(train_x) > 0:
            all_train_x.append(train_x)
            all_train_y.append(train_y)
        
        val_x, val_y = preprocessor.preprocess_for_training(data["val"], config["window_size"], fit_stats=False)
        if len(val_x) > 0:
            all_val_x.append(val_x)
            all_val_y.append(val_y)
    
    if not all_train_x:
        raise ValueError("No valid training data after preprocessing")
    
    final_train_x = np.concatenate(all_train_x, axis=0)
    final_train_y = np.concatenate(all_train_y, axis=0)
    
    final_val_x = np.concatenate(all_val_x, axis=0) if all_val_x else np.zeros((0, 5), dtype=np.float32)
    final_val_y = np.concatenate(all_val_y, axis=0) if all_val_y else np.zeros((0,), dtype=np.float32)
    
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


# Use PyTorch's built-in TensorDataset instead of rolling our own
from torch.utils.data import TensorDataset