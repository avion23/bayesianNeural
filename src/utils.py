#!/usr/bin/env python3
import torch
import random
import numpy as np
import json
import time
import logging
from datetime import datetime

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

def setup_mps_device():
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using MPS acceleration on Apple Silicon")
        return device
    else:
        raise RuntimeError("MPS not available. This system requires Apple Silicon.")

def elbo_loss(prediction, target, kl_div, dataset_size, beta=1.0):
    mse = torch.nn.functional.mse_loss(prediction, target, reduction='mean')
    return mse + beta * kl_div / dataset_size

def log_config(config, log_file='progress.json'):
    """Log training configuration to file"""
    try:
        with open(log_file, 'w') as f:
            json.dump({
                **config,
                'start_time': datetime.now().isoformat()
            }, f, indent=2)
    except Exception as e:
        logging.warning(f"Could not save config: {e}")

def validate_data_schema(data):
    required_cols = ['midprice', 'volume']
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    if data['midprice'].isna().any():
        raise ValueError("Midprice contains NaN values")
    if data['volume'].isna().any():
        raise ValueError("Volume contains NaN values")
    if (data['midprice'] <= 0).any():
        raise ValueError("Midprice contains non-positive values")
    if (data['volume'] < 0).any():
        raise ValueError("Volume contains negative values")