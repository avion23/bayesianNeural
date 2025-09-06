#!/usr/bin/env python3

import argparse
import os
import time
from datetime import datetime
import pandas as pd
import requests


BINANCE_URL = "https://api.binance.com/api/v3/klines"
TIMEOUT = 10
RATE_LIMIT = 0.3
MAX_RETRIES = 8
LIMIT = 1000

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_asset_volume", "number_of_trades", "taker_buy_base_asset_volume", 
    "taker_buy_quote_asset_volume", "ignore"
]

NUMERIC_COLS = ["open", "high", "low", "close", "volume", "quote_asset_volume",
                "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume"]


def to_ms(date_str):
    return int(datetime.strptime(date_str, "%Y-%m-%d").timestamp() * 1000)


def now_ms():
    return int(datetime.now().timestamp() * 1000)


def safe_request(symbol, start_ts, end_ts=None):
    params = {"symbol": symbol, "interval": "1m", "startTime": start_ts, "limit": LIMIT}
    if end_ts:
        params["endTime"] = end_ts
    
    delay = RATE_LIMIT
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(BINANCE_URL, params=params, timeout=TIMEOUT)
            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", delay * 2))
                time.sleep(retry_after)
                continue
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, list) else []
        except Exception:
            time.sleep(delay)
            delay = min(delay * 2, 30)
    return []


def normalize_data(rows):
    if not rows:
        return pd.DataFrame()
    
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")
    df[NUMERIC_COLS] = df[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
    df["number_of_trades"] = df["number_of_trades"].astype(int)
    
    return df.dropna()


def get_resume_ts(file_path, start_date):
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return to_ms(start_date)
    
    try:
        with open(file_path, "rb") as f:
            f.seek(-2, os.SEEK_END)
            while f.read(1) != b"\n":
                f.seek(-2, os.SEEK_CUR)
            last_line = f.readline().decode()
        
        last_ts = pd.to_datetime(last_line.split(",")[0])
        resume_ts = int(last_ts.timestamp() * 1000) + 60000
        print(f"Resuming from {pd.to_datetime(resume_ts, unit='ms')}")
        return resume_ts
    except Exception:
        return to_ms(start_date)


def append_to_csv(file_path, df):
    if df.empty:
        return
    header = not os.path.exists(file_path) or os.path.getsize(file_path) == 0
    df.to_csv(file_path, mode="a", header=header, index=False)


def download_data(symbol, start_date, end_date, output_file):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    start_ts = get_resume_ts(output_file, start_date)
    end_ts = to_ms(end_date) if end_date else now_ms()
    
    print(f"Downloading {symbol} from {pd.to_datetime(start_ts, unit='ms')} to {pd.to_datetime(end_ts, unit='ms')}")
    
    current_ts = start_ts
    while current_ts < end_ts:
        rows = safe_request(symbol, current_ts, end_ts)
        if not rows:
            break
        
        df = normalize_data(rows)
        if df.empty:
            break
        
        append_to_csv(output_file, df)
        
        progress = (current_ts - start_ts) / (end_ts - start_ts) * 100
        print(f"\rProgress: {progress:.1f}% | Last: {df['open_time'].iloc[-1]}", end="", flush=True)
        
        current_ts = int(rows[-1][0]) + 60000
        time.sleep(RATE_LIMIT)
    
    print(f"\nDownload complete: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Download crypto data from Binance")
    parser.add_argument("--symbol", default="DOGEUSDT", help="Trading symbol")
    parser.add_argument("--output", default="data/raw", help="Output directory") 
    parser.add_argument("--start-date", default="2018-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end-date", help="End date YYYY-MM-DD (default: today)")
    
    args = parser.parse_args()
    
    output_file = os.path.join(args.output, f"{args.symbol.lower()}_training_data.csv")
    download_data(args.symbol, args.start_date, args.end_date, output_file)


if __name__ == "__main__":
    main()