#!/usr/bin/env python3
"""
Process raw downloaded crypto data into training format
"""
import polars as pl
import numpy as np
from src.preprocessing import BitcoinPreprocessor
import os

def process_raw_file(input_file, output_file, symbol_name):
    # Read the raw data
    df = pl.read_csv(input_file)
    
    # Convert timestamp columns
    df = df.with_columns([
        pl.col("open_time").str.to_datetime(),
        pl.col("close_time").str.to_datetime()
    ])
    
    # Sort by timestamp
    df = df.sort("open_time")
    
    # Create preprocessor instance
    preprocessor = BitcoinPreprocessor(
        gamma=0.9998, horizon=549, target_price_col="close"
    )
    
    # Get OHLCV data as numpy array
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    
    # Replace zero values with interpolated values to avoid discontinuities
    df_clean = df.with_columns([
        pl.col(col).map_elements(lambda x: None if x == 0.0 else x, return_dtype=pl.Float64).interpolate()
        for col in ohlcv_cols
    ])
    
    features = df_clean.select(ohlcv_cols).to_numpy()
    df = df_clean
    
    # Compute log returns
    if len(features) < 2:
        raise ValueError(f"Not enough data points in {input_file}")
    
    returns = preprocessor.compute_log_returns_ohlcv(features)
    
    # Compute delayed rewards using close-to-close returns
    window_size = 61  # Using default from breakthrough config
    rewards = preprocessor.compute_delayed_rewards(
        returns[:, preprocessor.target_price_idx], window_size
    )
    
    # Create output dataframe with the format expected by training
    # We need to align the data properly - rewards correspond to future returns
    min_len = min(len(df) - len(df) + len(rewards), len(rewards))
    
    # Take the first part of the original data that aligns with rewards
    output_df = df.head(len(rewards) + window_size)
    
    # Add reward column - pad with zeros for the initial window_size samples
    reward_padded = np.concatenate([np.zeros(window_size), rewards])
    output_df = output_df.with_columns(
        pl.Series("reward", reward_padded[:len(output_df)]).cast(pl.Float64)
    )
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Save processed data
    output_df.write_csv(output_file)
    
def main():
    raw_files = [
        ("data/raw/dogeusdt_training_data.csv", "data/processed/doge_training.csv", "DOGE"),
        ("data/raw/bnbusdt_training_data.csv", "data/processed/bnb_training.csv", "BNB"), 
        ("data/raw/ethusdt_training_data.csv", "data/processed/ethusdt_training.csv", "ETH")
    ]
    
    for input_file, output_file, symbol in raw_files:
        if os.path.exists(input_file):
            try:
                process_raw_file(input_file, output_file, symbol)
            except Exception:
                pass
        else:
            pass

if __name__ == "__main__":
    main()
