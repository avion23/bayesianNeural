#!/usr/bin/env python3

import pandas as pd
import requests
import json
from datetime import datetime, timedelta
import time
import os

def download_binance_data(symbol, start_date="2018-01-01", end_date=None):
    """Download OHLCV data from Binance API"""
    
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    
    # Convert dates to timestamps
    start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp() * 1000)
    end_ts = int(datetime.strptime(end_date, "%Y-%m-%d").timestamp() * 1000)
    
    base_url = "https://api.binance.com/api/v3/klines"
    all_data = []
    
    current_start = start_ts
    interval = "1m"
    
    print(f"Downloading {symbol} data from {start_date} to {end_date}")
    
    while current_start < end_ts:
        # Calculate end time for this batch (max 1000 records per request)
        batch_end = min(current_start + (1000 * 60 * 1000), end_ts)  # 1000 minutes in milliseconds
        
        params = {
            'symbol': symbol,
            'interval': interval,
            'startTime': current_start,
            'endTime': batch_end,
            'limit': 1000
        }
        
        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            
            data = response.json()
            if not data:
                break
                
            all_data.extend(data)
            current_start = int(data[-1][0]) + 60000  # Move to next minute
            
            print(f"Downloaded {len(data)} records, total: {len(all_data)}")
            time.sleep(0.1)  # Rate limiting
            
        except requests.RequestException as e:
            print(f"Error downloading data: {e}")
            time.sleep(5)
            continue
    
    # Convert to DataFrame
    df = pd.DataFrame(all_data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_asset_volume', 'number_of_trades',
        'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
    ])
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    
    # Convert numeric columns
    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'quote_asset_volume', 
                   'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume']
    
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col])
    
    return df

def format_for_training(df, symbol):
    """Format data to match existing training data format"""
    
    # Match the ethusdt_training_data_full.csv format
    formatted_df = pd.DataFrame({
        'open_time': df['timestamp'],
        'open': df['open'],
        'high': df['high'], 
        'low': df['low'],
        'close': df['close'],
        'volume': df['volume'],
        'close_time': df['close_time'].apply(lambda x: pd.to_datetime(int(x), unit='ms')),
        'quote_asset_volume': df['quote_asset_volume'],
        'number_of_trades': df['number_of_trades'],
        'taker_buy_base_asset_volume': df['taker_buy_base_asset_volume'],
        'taker_buy_quote_asset_volume': df['taker_buy_quote_asset_volume'],
        'ignore': df['ignore']
    })
    
    return formatted_df

def get_symbol_info(symbol):
    """Get symbol information from Binance"""
    try:
        url = "https://api.binance.com/api/v3/exchangeInfo"
        response = requests.get(url)
        data = response.json()
        
        for s in data['symbols']:
            if s['symbol'] == symbol:
                return s
        return None
    except Exception as e:
        print(f"Error getting symbol info: {e}")
        return None

def main():
    # Check DOGE symbol availability
    doge_symbol = "DOGEUSDT"
    doge_info = get_symbol_info(doge_symbol)
    
    if doge_info and doge_info['status'] == 'TRADING':
        print(f"Downloading DOGE data using {doge_symbol}...")
        # Try from 2021 when DOGE was more popular
        doge_data = download_binance_data(doge_symbol, start_date="2021-01-01")
        doge_formatted = format_for_training(doge_data, "DOGE")
        
        doge_output = "/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/doge_training_data.csv"
        doge_formatted.to_csv(doge_output, index=False)
        print(f"DOGE data saved to {doge_output} - {len(doge_formatted)} records")
    else:
        # Try DOGEBTC if DOGEUSDT not available
        doge_symbol = "DOGEBTC"
        print(f"DOGEUSDT not available, trying {doge_symbol}...")
        doge_data = download_binance_data(doge_symbol, start_date="2018-01-01")
        doge_formatted = format_for_training(doge_data, "DOGE")
        
        doge_output = "/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/doge_training_data.csv"
        doge_formatted.to_csv(doge_output, index=False)
        print(f"DOGE data saved to {doge_output} - {len(doge_formatted)} records")
    
    # Display sample data
    print("\nDOGE data sample:")
    print(doge_formatted.head())
    
    print("\nBNB data sample:")
    # Load BNB data that was already downloaded
    bnb_output = "/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/bnb_training_data.csv"
    if os.path.exists(bnb_output):
        bnb_df = pd.read_csv(bnb_output)
        print(bnb_df.head())

if __name__ == "__main__":
    main()