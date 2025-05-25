#!/usr/bin/env python3.11

import torch
import numpy as np
import pandas as pd
from train_csv import extract_sequences, load_market_data, fit_regressor
import matplotlib
matplotlib.use('Agg')

def test_extract_sequences_alignment():
    """Test that target rewards align with sequence windows correctly"""
    print("Testing extract_sequences alignment...")
    prices = torch.tensor([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    rewards = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    
    features, targets, _, _ = extract_sequences(prices, rewards, window=3, stride=1)
    
    # Expected: 3 sequences (window=3, stride=1 on 6 prices), targets after window
    # Sequence 0: features use rewards[0:3], target is rewards[3] = 0.4
    # Sequence 1: features use rewards[1:4], target is rewards[4] = 0.5  
    # Sequence 2: features use rewards[2:5], target is rewards[5] = 0.6
    expected_targets = torch.tensor([0.4, 0.5, 0.6])
    
    assert features.shape == (3, 3), f"Expected (3,3), got {features.shape}"
    assert torch.allclose(targets, expected_targets), f"Expected {expected_targets}, got {targets}"
    print("✓ Sequence alignment correct")

def test_time_series_split():
    """Test that time series split maintains chronological order"""
    print("Testing time series split...")
    
    # Create synthetic data
    np.random.seed(42)
    df = pd.DataFrame({
        'midprice': 100 + np.cumsum(np.random.randn(100) * 0.1),
        'reward': np.random.randn(100) * 0.01
    })
    df.to_csv('test_split.csv', index=False)
    
    features, targets, _, _, _, _ = load_market_data('test_split.csv', 32, stride=4)
    params = [0.001, 64, 32]
    
    model, guide, val_indices = fit_regressor(features, targets, params)
    
    # Validation indices should be chronologically after training
    train_size = int(0.8 * len(features))
    expected_val_start = train_size
    
    assert val_indices[0] == expected_val_start, f"Val should start at {expected_val_start}, got {val_indices[0]}"
    assert val_indices[-1] == len(features) - 1, f"Val should end at {len(features)-1}, got {val_indices[-1]}"
    print("✓ Time series split correct")

def test_data_bounds():
    """Test that all indexing operations respect array bounds"""
    print("Testing bounds safety...")
    
    # Small dataset to trigger edge cases
    small_df = pd.DataFrame({
        'midprice': [100.0, 101.0, 102.0, 103.0, 104.0],
        'reward': [0.1, 0.2, 0.3, 0.4, 0.5]
    })
    small_df.to_csv('test_small.csv', index=False)
    
    try:
        features, targets, _, _, _, _ = load_market_data('test_small.csv', 3, stride=1)
        print(f"✓ Small dataset handled: {features.shape}")
    except IndexError as e:
        print(f"✗ Bounds error: {e}")
        return False
    
    return True

def test_validation_mse():
    """Test that fitness function uses only validation data"""
    print("Testing validation-only MSE...")
    
    # This is harder to test directly, but we can check that val_indices are returned
    features, targets, _, _, _, _ = load_market_data('test_data.csv', 32, stride=4)
    params = [0.001, 64, 32]
    
    model, guide, val_indices = fit_regressor(features, targets, params)
    
    # Check val_indices are reasonable
    train_size = int(0.8 * len(features))
    assert len(val_indices) == len(features) - train_size, "Validation set size incorrect"
    assert val_indices[0] >= train_size, "Validation indices overlap with training"
    
    print("✓ Validation indices correct")

if __name__ == "__main__":
    print("Running comprehensive fix validation...")
    
    # Create test data
    np.random.seed(42)
    df = pd.DataFrame({
        'midprice': 100 + np.cumsum(np.random.randn(1000) * 0.1),
        'reward': np.random.randn(1000) * 0.01
    })
    df.to_csv('test_data.csv', index=False)
    
    all_passed = True
    
    try:
        test_extract_sequences_alignment()
        test_time_series_split()
        all_passed &= test_data_bounds()
        test_validation_mse()
        
        print(f"\n{'✓ All tests passed!' if all_passed else '✗ Some tests failed!'}")
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        all_passed = False
    
    # Cleanup
    import os
    for f in ['test_split.csv', 'test_small.csv']:
        if os.path.exists(f):
            os.remove(f)
